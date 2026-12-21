"""Unified Rigid-Body World Coordinator (`PhysicsWorld`, v5).

Coordinates dynamic, kinematic, and static rigid bodies (`Sphere`, `Capsule`, `Box`,
`ConvexHull`, `Bvh8MeshCollider`, `HeightfieldCollider`, and `CompoundShape`),
persisted 8-wide SIMD `BroadphaseNode8` scene queries (`raycast`, `raycast_all`,
`shapecast_sphere`, `shapecast_capsule`, `shapecast_box`, `overlap_sphere`,
`overlap_aabb`), O(1) `id_to_slot` body lookup, discrete `Narrowphase` (explicitly
negating narrowphase `A -> B` normals into solver `B -> A` normals), `ContactCache`
warm starting, `IslandSet` union-find & fracture island splitting, `ConstraintGraph`
persistent 24-colouring, `Joint`s + `SixDofMotorJoint`s, Beaufort wave buoyancy &
`ForceWorld`, full-shape translational CCD and bounded angular CCD against static convex colliders,
OBB/Sphere/Capsule `TriggerVolume` (`TRIGGER_ENTER`, `TRIGGER_STAY`, `TRIGGER_EXIT`),
and bit-exact `serialize` / `deserialize` snapshots for rollback & PIE.
"""
from std.atomic import Atomic
from std.collections import Dict, List
from std.math import sqrt, abs, isfinite, min, max
from std.memory import bitcast
from flint.core.math import Vec3, Quat
from flint.core.detmath import set_sim_float_mode, det_acos, det_atan, det_sin, det_cos, PI
from flint.core.ik import angle_axis
from flint.core.detsort import stable_order, mix64
from flint.core.serial import BlobWriter, BlobReader, fourcc, float32_bits
from flint.core.jobs import JobPool, NO_JOB
from flint.core.profiler import ZONE_SOLVER
from flint.core.ecs import run_parallel_ctx
from flint.app.engine_app import Resource
from flint.ecs.world import comp_hash64
from flint.physics.filter import CollisionFilter, CAT_TERRAIN, CAT_DEBRIS, CAT_STATIC, CAT_PROP_PIECE, CAT_SENSOR, CAT_ALL
from flint.physics.broadphase import (
    BroadphaseInput,
    BroadphaseNode8,
    PairResult,
    SplitBroadphaseBvh8,
    boxes_overlap,
    _BpBinNode,
    _build_bp_bvh2,
    _collapse_bp_bvh8,
)
from flint.physics.narrowphase import (
    ContactManifold,
    ConvexHull,
    NarrowphaseScratch,
    SupportShape,
    closest_points_segments,
    collide_sphere_sphere,
    collide_sphere_capsule,
    collide_sphere_box,
    collide_capsule_capsule,
    collide_capsule_box,
    collide_box_box,
    _collide_box_axes,
    collide_convex_convex,
    collide_convex_convex_cached,
    collide_convex_sphere,
    collide_convex_sphere_cached,
    collide_convex_capsule,
    collide_convex_capsule_cached,
    collide_convex_box,
    collide_convex_box_cached,
    collide_convex_triangle,
    collide_convex_triangle_cached,
    collide_support_support,
    gjk_distance_convex_convex_cached,
    gjk_distance_support,
    reduce_manifold_candidates,
    ContactPoint as NarrowContactPoint,
    get_box_axes,
)
from flint.assets.model import NativeMesh
from flint.physics.poly_inertia import compute_mesh_inertia, jacobi_eig3x3
from flint.physics.bvh import Bvh8MeshCollider, MeshTriangle, SweepHit, EDGE_ACTIVE_ALL
from flint.physics.featherstone import ArticPairWorkspace, FeatherstoneWorkspace, _orthonormal_basis_d
from flint.physics.ccd import (
    CcdHit,
    gjk_closest_points,
    swept_sphere_moving_sphere,
    swept_sphere_obb,
)
from flint.physics.rca_ccd import RcaHit, swept_hull_rca, swept_support_rca
from flint.physics.articulation import (
    ArticulationCollider,
    FeatherstoneArticulation,
    SpatialVec6,
    Vec3d,
    ARTIC_COLLIDER_SPHERE,
    ARTIC_COLLIDER_CAPSULE,
    ARTIC_COLLIDER_BOX,
)
from flint.physics.shapes_v5 import (
    CompoundChild,
    CompoundShape,
    HeightfieldCollider,
    SixDofMotorJoint,
    COMPOUND_CHILD_SPHERE,
    COMPOUND_CHILD_CAPSULE,
    COMPOUND_CHILD_BOX,
    COMPOUND_CHILD_CONVEX,
)
from flint.physics.solver_bodies import SolverBodies, F8, LANES, rotate_vec
from flint.physics.solver import (
    SolverSettings,
    Manifold,
    ContactPoint as SolverContactPoint,
    SolveResult,
    SolverWorkspace,
    SPECULATIVE_DISTANCE,
    MAX_TURN_PER_SUBSTEP,
    STAGE_HOOK_PRE,
    STAGE_HOOK_POST,
    solve_with_workspace,
    solve_with_six_dof_workspace,
    ccd_cpus,
)
from flint.physics.joints import (
    Joint,
    JointDef,
    JointRow,
    Softness,
    JOINT_WELD,
    JOINT_DISTANCE,
    JOINT_WORLD,
    quat_conj,
    quat_product,
)
from flint.physics.islands import (
    IslandSet,
    ConstraintGraph,
    CcdToiEvent,
    SolverIslandPartition,
    SolverIslandSlice,
    partition_solver_islands,
    GRAPH_COLOURS,
    OVERFLOW_COLOUR,
    NO_ISLAND,
    ISLAND_SPLITS_PER_TICK,
    pair_key,
)
from flint.physics.events import (
    ContactCache,
    PhysicsEvent,
    Sensor,
    EVENT_SENSOR_BEGIN,
    EVENT_SENSOR_END,
    EVENT_SLEEP,
    EVENT_WAKE,
    EVENT_JOINT_BREAK,
    EVENT_WATER_ENTER,
    EVENT_WATER_EXIT,
    EVENT_KILL,
    static_other,
    sort_events,
)
from flint.physics.water import (
    BuoyancyWrench,
    NO_WATER,
    RHO_SEAWATER_SI,
    ShallowWaterGrid,
    eval_sphere_buoyancy_drag,
    eval_box_buoyancy_drag,
    eval_polyhedron_buoyancy_drag,
    eval_polyhedron_buoyancy_shallow_water,
)
from flint.physics.wind_mirror import WindMirrorBuffer
from flint.physics.forces import (
    ForceWorld,
    TARGET_FORCE,
    TARGET_VELOCITY,
    TARGET_RADIAL,
    TARGET_CURRENT,
    TARGET_KILL,
    TARGET_WAKE,
    TARGET_WATER,
    MAX_FIELD_RATE,
    cell_fill,
)
from flint.physics.vehicle import VehicleChassis
from flint.physics.aero6dof import (
    Aero6DofConfig,
    Aero6DofControls,
    Aero6DofState,
    step_aero6dof_substep,
)
from flint.physics.xpbd import (
    ChainCollider,
    RigidAttachment,
)
from flint.physics.xpbd_tear import (
    TearableCloth,
    TearableGrappleRope,
    TetMesh,
)
from flint.anim.ragdoll import ArticulatedRagdoll, SETTLE_SPEED

comptime BODY_SHAPE_SPHERE: Int = 0
comptime BODY_SHAPE_CAPSULE: Int = 1
comptime BODY_SHAPE_BOX: Int = 2
comptime BODY_SHAPE_CONVEX_HULL: Int = 3
comptime BODY_SHAPE_MESH_BVH8: Int = 4
comptime BODY_SHAPE_HEIGHTFIELD: Int = 5
comptime BODY_SHAPE_COMPOUND: Int = 6

comptime BODY_MOTION_STATIC: UInt8 = 0
comptime BODY_MOTION_KINEMATIC: UInt8 = 1
comptime BODY_MOTION_DYNAMIC: UInt8 = 2

comptime TRIGGER_SHAPE_BOX: Int = 0
comptime TRIGGER_SHAPE_SPHERE: Int = 1
comptime TRIGGER_SHAPE_CAPSULE: Int = 2

comptime TRIGGER_ENTER: Int = 20
comptime TRIGGER_STAY: Int = 21
comptime TRIGGER_EXIT: Int = 22

comptime SLEEP_TICKS_DEFAULT: Int = 60
comptime SLEEP_LIN_SPEED: Float32 = 0.05
comptime SLEEP_ANG_SPEED: Float32 = 0.08

comptime WORLD_BLOB_TAG: UInt32 = fourcc("PHYW")
comptime WORLD_BLOB_VERSION: Int = 10


@always_inline
def _geometry_word(digest: UInt64, word: UInt64) -> UInt64:
    return (digest ^ word) * UInt64(0x100000001b3)


@always_inline
def _geometry_vec(digest: UInt64, v: Vec3) -> UInt64:
    var h = _geometry_word(digest, UInt64(float32_bits(v.x)))
    h = _geometry_word(h, UInt64(float32_bits(v.y)))
    return _geometry_word(h, UInt64(float32_bits(v.z)))


@always_inline
def _safe_inv(d: Float32) -> Float32:
    if abs(d) > Float32(1.0e-8):
        return Float32(1.0) / d
    return Float32(1.0e30) if d >= Float32(0.0) else Float32(-1.0e30)


def compute_shape_inertia(shape: Int, mass: Float32, radius: Float32, half_height: Float32, half_extents: Vec3) -> Vec3:
    """Computes principal moments of inertia `(Ix, Iy, Iz)` for analytical shapes."""
    var m = max(Float32(1.0e-4), mass)
    if shape == BODY_SHAPE_SPHERE:
        var r = max(Float32(0.01), radius)
        var i_s = Float32(0.4) * m * r * r
        return Vec3(i_s, i_s, i_s)
    if shape == BODY_SHAPE_CAPSULE:
        var r = max(Float32(0.01), radius)
        var h_cyl = Float32(2.0) * max(Float32(0.0), half_height)
        var r2 = r * r
        var iy = Float32(0.5) * m * r2
        var i_perp = m * (Float32(0.25) * r2 + (Float32(1.0) / Float32(12.0)) * (h_cyl + Float32(1.5) * r) * (h_cyl + Float32(1.5) * r))
        return Vec3(i_perp, iy, i_perp)
    var hx = max(Float32(0.01), half_extents.x)
    var hy = max(Float32(0.01), half_extents.y)
    var hz = max(Float32(0.01), half_extents.z)
    var sx2 = Float32(4.0) * hx * hx
    var sy2 = Float32(4.0) * hy * hy
    var sz2 = Float32(4.0) * hz * hz
    var k = m * Float32(1.0 / 12.0)
    return Vec3(k * (sy2 + sz2), k * (sx2 + sz2), k * (sx2 + sy2))


def _hull_half_extents(hull: ConvexHull) -> Vec3:
    if len(hull.vertices) == 0:
        return Vec3(0.5, 0.5, 0.5)
    var mx = Float32(0.01)
    var my = Float32(0.01)
    var mz = Float32(0.01)
    for i in range(len(hull.vertices)):
        var v = hull.vertices[i]
        mx = max(mx, abs(v.x))
        my = max(my, abs(v.y))
        mz = max(mz, abs(v.z))
    return Vec3(mx, my, mz)


def _diagonalize_inertia(
    ixx: Float64,
    iyy: Float64,
    izz: Float64,
    ixy: Float64,
    ixz: Float64,
    iyz: Float64,
) -> Tuple[Vec3, Quat]:
    """Diagonalizes a symmetric 3x3 inertia tensor via `poly_inertia.jacobi_eig3x3`.
    Preserves body-axis ordering with identity rotation when off-diagonals are negligible."""
    var diag_sum = abs(ixx) + abs(iyy) + abs(izz)
    var off_max = max(abs(ixy), max(abs(ixz), abs(iyz)))
    if off_max <= max(Float64(1.0e-12), diag_sum * Float64(1.0e-6)):
        return (
            Vec3(
                max(Float32(1.0e-5), Float32(ixx)),
                max(Float32(1.0e-5), Float32(iyy)),
                max(Float32(1.0e-5), Float32(izz)),
            ),
            Quat(),
        )
    var eig = jacobi_eig3x3(ixx, iyy, izz, ixy, ixz, iyz)
    return (
        Vec3(
            max(Float32(1.0e-5), eig[0].x),
            max(Float32(1.0e-5), eig[0].y),
            max(Float32(1.0e-5), eig[0].z),
        ),
        eig[1].normalized(),
    )


def _hull_poly_inertia(hull: ConvexHull, mass: Float32) -> Tuple[Bool, Vec3, Vec3, Quat]:
    """Computes exact Blow & Binstock `(valid, local_com, principal_inertia, inertia_rot)`
    via `poly_inertia.compute_mesh_inertia` (Float64) with Quickhull triangulation fallback."""
    if len(hull.vertices) < 4:
        return (False, Vec3(), Vec3(), Quat())

    var verts: List[Vec3]
    var tris: List[Int32]
    if len(hull.indices) >= 12:
        verts = hull.vertices.copy()
        tris = hull.indices.copy()
    else:
        var built = ConvexHull.build_quickhull(
            hull.vertices, max_verts=max(64, len(hull.vertices)), weld_eps=Float32(1.0e-5)
        )
        verts = built.vertices.copy()
        tris = built.indices.copy()

    var n_verts = len(verts)
    var n_tris = len(tris) // 3
    if n_verts >= 4 and n_tris >= 4:
        var centroid = Vec3()
        for vi in range(n_verts):
            centroid = centroid + verts[vi]
        centroid = centroid * (Float32(1.0) / Float32(n_verts))

        var mesh = NativeMesh()
        mesh.positions.reserve(n_verts * 3)
        for vi in range(n_verts):
            mesh.positions.append(verts[vi].x)
            mesh.positions.append(verts[vi].y)
            mesh.positions.append(verts[vi].z)

        var idx_ok = True
        mesh.indices.reserve(n_tris * 3)
        for ti in range(n_tris):
            var i0 = Int(tris[ti * 3 + 0])
            var i1 = Int(tris[ti * 3 + 1])
            var i2 = Int(tris[ti * 3 + 2])
            if i0 < 0 or i0 >= n_verts or i1 < 0 or i1 >= n_verts or i2 < 0 or i2 >= n_verts:
                idx_ok = False
                break
            var a = verts[i0] - centroid
            var b = verts[i1] - centroid
            var c = verts[i2] - centroid
            if a.dot(b.cross(c)) < Float32(0.0):
                mesh.indices.append(i0)
                mesh.indices.append(i2)
                mesh.indices.append(i1)
            else:
                mesh.indices.append(i0)
                mesh.indices.append(i1)
                mesh.indices.append(i2)

        if idx_ok:
            var pi_res = compute_mesh_inertia(mesh, Float64(1.0))
            if pi_res.valid and pi_res.mass > Float64(1.0e-9):
                var scale_m = Float64(mass) / pi_res.mass
                var diag = _diagonalize_inertia(
                    pi_res.tensor_xx * scale_m,
                    pi_res.tensor_yy * scale_m,
                    pi_res.tensor_zz * scale_m,
                    pi_res.tensor_xy * scale_m,
                    pi_res.tensor_xz * scale_m,
                    pi_res.tensor_yz * scale_m,
                )
                return (True, pi_res.center_of_mass, diag[0], diag[1])

    var mp = hull.compute_polyhedral_mass_properties(Float32(1.0))
    if mp[0] > Float32(1.0e-6):
        var scale_m = Float64(mass) / Float64(mp[0])
        var diag = _diagonalize_inertia(
            Float64(mp[2].xx) * scale_m,
            Float64(mp[2].yy) * scale_m,
            Float64(mp[2].zz) * scale_m,
            Float64(mp[2].xy) * scale_m,
            Float64(mp[2].xz) * scale_m,
            Float64(mp[2].yz) * scale_m,
        )
        return (True, mp[1], diag[0], diag[1])
    return (False, Vec3(), Vec3(), Quat())


def _make_box_hull(half: Vec3) -> ConvexHull:
    var verts = List[Vec3](capacity=8)
    for sx in [-1, 1]:
        for sy in [-1, 1]:
            for sz in [-1, 1]:
                verts.append(Vec3(Float32(sx) * half.x, Float32(sy) * half.y, Float32(sz) * half.z))
    return ConvexHull(verts)


def _make_segment_hull(half_height: Float32) -> ConvexHull:
    var verts = List[Vec3](capacity=2)
    verts.append(Vec3(0.0, -half_height, 0.0))
    verts.append(Vec3(0.0, half_height, 0.0))
    return ConvexHull(verts)


def _make_point_hull() -> ConvexHull:
    var verts = List[Vec3](capacity=1)
    verts.append(Vec3())
    return ConvexHull(verts)


def _make_capsule_hull(radius: Float32, half_height: Float32) -> ConvexHull:
    var verts = List[Vec3](capacity=26)
    var dirs = [
        Vec3(1, 0, 0), Vec3(-1, 0, 0), Vec3(0, 0, 1), Vec3(0, 0, -1),
        Vec3(0.70710678, 0, 0.70710678), Vec3(-0.70710678, 0, 0.70710678),
        Vec3(0.70710678, 0, -0.70710678), Vec3(-0.70710678, 0, -0.70710678),
        Vec3(0.57735027, 0.57735027, 0.57735027), Vec3(-0.57735027, 0.57735027, 0.57735027),
        Vec3(0.57735027, 0.57735027, -0.57735027), Vec3(-0.57735027, 0.57735027, -0.57735027),
    ]
    verts.append(Vec3(0, half_height + radius, 0))
    verts.append(Vec3(0, -half_height - radius, 0))
    for i in range(8):
        var d = dirs[i]
        verts.append(Vec3(d.x * radius, half_height, d.z * radius))
        verts.append(Vec3(d.x * radius, -half_height, d.z * radius))
    for i in range(8, 12):
        var d = dirs[i]
        verts.append(Vec3(d.x * radius, half_height + d.y * radius, d.z * radius))
        verts.append(Vec3(d.x * radius, -half_height - d.y * radius, d.z * radius))
    return ConvexHull(verts)


def _swept_inflated_hull_cast(
    hull_a: ConvexHull,
    inflate_r: Float32,
    pos_a0: Vec3,
    pos_a1: Vec3,
    rot_a: Quat,
    hull_b: ConvexHull,
    pos_b0: Vec3,
    pos_b1: Vec3,
    rot_b: Quat,
) -> CcdHit:
    """Exact GJK Conservative Advancement for a spherically-inflated `hull_a` (`radius = inflate_r`)
    sweeping `pos_a0 -> pos_a1` against `hull_b` (`pos_b0 -> pos_b1`).
    Returns outward normal pointing from `hull_b` toward `hull_a`."""
    if len(hull_a.vertices) == 0 or len(hull_b.vertices) == 0:
        return CcdHit()

    var dpa = pos_a1 - pos_a0
    var dpb = pos_b1 - pos_b0
    var rel_move = dpa - dpb
    var move_len = rel_move.length()

    var gjk0 = gjk_closest_points(hull_a, pos_a0, rot_a, hull_b, pos_b0, rot_b)
    if gjk0[0] or gjk0[3] <= inflate_r + Float32(1.0e-5):
        var n0: Vec3
        var pt0: Vec3
        var pen_depth: Float32
        if not gjk0[0] and gjk0[3] > Float32(1.0e-6):
            n0 = (gjk0[1] - gjk0[2]) * (Float32(1.0) / gjk0[3])
            pt0 = gjk0[2]
            pen_depth = max(Float32(0.0), inflate_r - gjk0[3])
        else:
            var m0 = collide_convex_convex(hull_a, pos_a0, rot_a, hull_b, pos_b0, rot_b)
            if m0.has_collision:
                n0 = (-m0.normal).normalized()
                pt0 = m0.p0.point
                pen_depth = m0.p0.depth + inflate_r
            else:
                var diff = pos_a0 - pos_b0
                n0 = diff.normalized() if diff.length_squared() > Float32(1.0e-8) else Vec3(0, 1, 0)
                pt0 = pos_a0 - n0 * inflate_r
                pen_depth = inflate_r
        if pen_depth <= Float32(5.0e-3) and move_len > Float32(1.0e-7) and rel_move.dot(n0) >= Float32(-1.0e-5):
            return CcdHit()
        return CcdHit(True, Float32(0.0), pt0, n0)

    if move_len < Float32(1.0e-7):
        return CcdHit()

    var lam = Float32(0.0)
    var hit_normal = (gjk0[1] - gjk0[2]) * (Float32(1.0) / gjk0[3])
    var hit_point = gjk0[2]
    var hit_tol = max(Float32(1.5e-4), inflate_r * Float32(5.0e-4))

    for _ in range(36):
        var cur_pa = pos_a0 + dpa * lam
        var cur_pb = pos_b0 + dpb * lam
        var gjk = gjk_closest_points(hull_a, cur_pa, rot_a, hull_b, cur_pb, rot_b)
        var overlapping = gjk[0]
        var ca = gjk[1]
        var cb = gjk[2]
        var dist = gjk[3]
        var gap = dist - inflate_r

        if overlapping or gap <= hit_tol:
            if not overlapping and dist > Float32(1.0e-6):
                hit_normal = (ca - cb) * (Float32(1.0) / dist)
                hit_point = cb
            return CcdHit(True, lam, hit_point, hit_normal)

        var n_ab = (cb - ca) * (Float32(1.0) / dist)
        var v_close = rel_move.dot(n_ab)
        if v_close <= Float32(1.0e-7):
            return CcdHit()

        var step = gap / v_close
        lam += step
        if lam > Float32(1.0):
            return CcdHit()

        hit_normal = -n_ab
        hit_point = cb + dpb * step

    return CcdHit()


@fieldwise_init
struct SceneCastHit(Copyable, ImplicitlyCopyable, Movable):
    """Unified result of a world raycast or shapecast query."""
    var hit: Bool
    var fraction: Float32
    var distance: Float32
    var point: Vec3
    var normal: Vec3
    var body_slot: Int
    var body_id: Int
    var sub_index: Int
    var material_id: Int

    def __init__(out self):
        self.hit = False
        self.fraction = Float32(1.0)
        self.distance = Float32(1.0e30)
        self.point = Vec3()
        self.normal = Vec3(0.0, 1.0, 0.0)
        self.body_slot = -1
        self.body_id = -1
        self.sub_index = -1
        self.material_id = 0


@fieldwise_init
struct TriggerEvent(Copyable, ImplicitlyCopyable, Movable):
    var kind: Int
    var trigger_id: Int
    var body_id: Int
    var point: Vec3


struct TriggerVolume(Copyable, ImplicitlyCopyable, Movable):
    """OBB, Sphere, or Capsule non-blocking trigger volume emitting
    `TRIGGER_ENTER`, `TRIGGER_STAY`, and `TRIGGER_EXIT` events."""
    var id: Int
    var shape: Int
    var pos: Vec3
    var rot: Quat
    var half_extents: Vec3
    var radius: Float32
    var half_height: Float32
    var filter: CollisionFilter
    var active: Bool
    var motion_mode: UInt8

    def __init__(
        out self,
        id: Int = 1,
        shape: Int = TRIGGER_SHAPE_BOX,
        pos: Vec3 = Vec3(),
        rot: Quat = Quat(),
        half_extents: Vec3 = Vec3(1, 1, 1),
        radius: Float32 = 1.0,
        half_height: Float32 = 0.5,
        filter: CollisionFilter = CollisionFilter(CAT_SENSOR, CAT_ALL, 0),
        active: Bool = True,
        motion_mode: UInt8 = BODY_MOTION_STATIC,
    ):
        self.id = id
        self.shape = shape
        self.pos = pos
        self.rot = rot.normalized()
        self.half_extents = half_extents
        self.radius = radius
        self.half_height = half_height
        self.filter = filter
        self.active = active
        self.motion_mode = motion_mode

    @staticmethod
    def obb(
        id: Int,
        pos: Vec3,
        half_extents: Vec3,
        rot: Quat = Quat(),
        filter: CollisionFilter = CollisionFilter(CAT_SENSOR, CAT_ALL, 0),
        motion_mode: UInt8 = BODY_MOTION_STATIC,
    ) -> Self:
        return Self(id, TRIGGER_SHAPE_BOX, pos, rot, half_extents, half_extents.length(), 0.0, filter, True, motion_mode)

    @staticmethod
    def sphere(
        id: Int,
        pos: Vec3,
        radius: Float32,
        filter: CollisionFilter = CollisionFilter(CAT_SENSOR, CAT_ALL, 0),
        motion_mode: UInt8 = BODY_MOTION_STATIC,
    ) -> Self:
        return Self(id, TRIGGER_SHAPE_SPHERE, pos, Quat(), Vec3(radius, radius, radius), radius, 0.0, filter, True, motion_mode)

    @staticmethod
    def capsule(
        id: Int,
        pos: Vec3,
        radius: Float32,
        half_height: Float32,
        rot: Quat = Quat(),
        filter: CollisionFilter = CollisionFilter(CAT_SENSOR, CAT_ALL, 0),
        motion_mode: UInt8 = BODY_MOTION_STATIC,
    ) -> Self:
        return Self(
            id, TRIGGER_SHAPE_CAPSULE, pos, rot,
            Vec3(radius, half_height + radius, radius), radius, half_height, filter, True, motion_mode,
        )

    def tight_aabb(self) -> Tuple[Vec3, Vec3]:
        if self.shape == TRIGGER_SHAPE_SPHERE:
            var rv = Vec3(self.radius, self.radius, self.radius)
            return (self.pos - rv, self.pos + rv)
        if self.shape == TRIGGER_SHAPE_CAPSULE:
            var ax = self.rot.rotate(Vec3(0, self.half_height, 0))
            var a = self.pos - ax
            var b = self.pos + ax
            var rv = Vec3(self.radius, self.radius, self.radius)
            return (
                Vec3(min(a.x, b.x), min(a.y, b.y), min(a.z, b.z)) - rv,
                Vec3(max(a.x, b.x), max(a.y, b.y), max(a.z, b.z)) + rv,
            )
        var axes = get_box_axes(self.rot)
        var wx = abs(axes[0].x) * self.half_extents.x + abs(axes[1].x) * self.half_extents.y + abs(axes[2].x) * self.half_extents.z
        var wy = abs(axes[0].y) * self.half_extents.x + abs(axes[1].y) * self.half_extents.y + abs(axes[2].y) * self.half_extents.z
        var wz = abs(axes[0].z) * self.half_extents.x + abs(axes[1].z) * self.half_extents.y + abs(axes[2].z) * self.half_extents.z
        var ext = Vec3(wx, wy, wz)
        return (self.pos - ext, self.pos + ext)


struct KccTriggerProxy(Copyable, ImplicitlyCopyable, Movable):
    """Lightweight capsule proxy allowing `CharacterController`s to fire `TriggerVolume` events
    without polluting `PhysicsWorld.bodies` or rigid-body solver islands."""
    var id: Int
    var pos: Vec3
    var up: Vec3
    var radius: Float32
    var half_height: Float32
    var filter: CollisionFilter
    var active: Bool
    var owner_key: UInt64

    def __init__(
        out self,
        id: Int = 0,
        pos: Vec3 = Vec3(),
        up: Vec3 = Vec3(0.0, 1.0, 0.0),
        radius: Float32 = 0.35,
        half_height: Float32 = 0.55,
        filter: CollisionFilter = CollisionFilter(CAT_DEBRIS, CAT_ALL, 0),
        active: Bool = True,
        owner_key: UInt64 = 0,
    ):
        self.id = id
        self.pos = pos if (isfinite(pos.x) and isfinite(pos.y) and isfinite(pos.z)) else Vec3()
        var up_ok = isfinite(up.x) and isfinite(up.y) and isfinite(up.z)
        var ul2 = up.length_squared() if up_ok else Float32(0.0)
        self.up = (up * (Float32(1.0) / sqrt(ul2))) if ul2 > Float32(1.0e-12) else Vec3(0.0, 1.0, 0.0)
        self.radius = max(Float32(0.01), radius) if isfinite(radius) else Float32(0.35)
        self.half_height = max(Float32(0.0), half_height) if isfinite(half_height) else Float32(0.55)
        self.filter = filter
        self.active = active
        self.owner_key = owner_key

    def tight_aabb(self) -> Tuple[Vec3, Vec3]:
        var ax = self.up * self.half_height
        var a = self.pos - ax
        var b = self.pos + ax
        var rv = Vec3(self.radius, self.radius, self.radius)
        return (
            Vec3(min(a.x, b.x), min(a.y, b.y), min(a.z, b.z)) - rv,
            Vec3(max(a.x, b.x), max(a.y, b.y), max(a.z, b.z)) + rv,
        )


struct RigidBody(Copyable, Movable):
    var id: Int
    var shape: Int
    var shape_index: Int
    var motion_mode: UInt8
    var radius: Float32
    var half_height: Float32
    var half_extents: Vec3
    var pos: Vec3
    var rot: Quat
    var linear_vel: Vec3
    var angular_vel: Vec3
    var mass: Float32
    var inv_mass: Float32
    var local_inertia: Vec3
    var local_com: Vec3
    var inertia_rot: Quat
    var friction: Float32
    var restitution: Float32
    var rolling_resistance: Float32
    var linear_damping: Float32
    var angular_damping: Float32
    var gravity_scale: Float32
    var filter: CollisionFilter
    var is_static: Bool
    var active: Bool
    var awake: Bool
    var can_sleep: Bool
    var sleep_ticks: Int
    var in_water: Bool
    var water_volume_id: Int
    var material: Int
    var enable_ccd: Bool
    var wind_area_over_mass: Float32
    var force_accum: Vec3
    var torque_accum: Vec3
    var ragdoll_slot: Int
    var ragdoll_limb: Int

    def __init__(out self, id: Int = 1):
        self.id = id
        self.shape = BODY_SHAPE_BOX
        self.shape_index = -1
        self.motion_mode = BODY_MOTION_DYNAMIC
        self.radius = 0.5
        self.half_height = 0.5
        self.half_extents = Vec3(0.5, 0.5, 0.5)
        self.pos = Vec3()
        self.rot = Quat()
        self.linear_vel = Vec3()
        self.angular_vel = Vec3()
        self.mass = 1.0
        self.inv_mass = 1.0
        self.local_inertia = Vec3(1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0)
        self.local_com = Vec3()
        self.inertia_rot = Quat()
        self.friction = 0.6
        self.restitution = 0.1
        self.rolling_resistance = 0.0
        self.linear_damping = 0.02
        self.angular_damping = 0.04
        self.gravity_scale = 1.0
        self.filter = CollisionFilter()
        self.is_static = False
        self.active = True
        self.awake = True
        self.can_sleep = True
        self.sleep_ticks = 0
        self.in_water = False
        self.water_volume_id = -1
        self.material = 0
        self.enable_ccd = False
        self.wind_area_over_mass = 0.0
        self.force_accum = Vec3()
        self.torque_accum = Vec3()
        self.ragdoll_slot = -1
        self.ragdoll_limb = -1

    def set_motion_mode(mut self, mode: UInt8, dynamic_mass: Float32 = -1.0):
        self.motion_mode = mode
        if mode == BODY_MOTION_STATIC:
            self.is_static = True
            self.inv_mass = 0.0
            self.local_inertia = Vec3()
            self.linear_vel = Vec3()
            self.angular_vel = Vec3()
            self.awake = False
        elif mode == BODY_MOTION_KINEMATIC:
            self.is_static = True
            self.inv_mass = 0.0
            self.local_inertia = Vec3()
            self.can_sleep = False
            self.awake = True
        else:
            self.is_static = False
            var m = (
                dynamic_mass
                if (isfinite(dynamic_mass) and dynamic_mass > Float32(0.0))
                else (
                    self.mass
                    if (isfinite(self.mass) and self.mass > Float32(0.0))
                    else Float32(1.0)
                )
            )
            self.mass = m
            self.inv_mass = Float32(1.0) / m
            self.local_inertia = compute_shape_inertia(self.shape, m, self.radius, self.half_height, self.half_extents)
            self.awake = True

    @always_inline
    def world_com(self) -> Vec3:
        if self.local_com.length_squared() <= Float32(1.0e-12):
            return self.pos
        return self.pos + self.rot.rotate(self.local_com)

    @always_inline
    def inertia_world_rot(self) -> Quat:
        if abs(self.inertia_rot.x) + abs(self.inertia_rot.y) + abs(self.inertia_rot.z) <= Float32(1.0e-7):
            return self.rot
        return (self.rot * self.inertia_rot).normalized()

    def capsule_endpoints(self) -> Tuple[Vec3, Vec3]:
        var axis = self.rot.rotate(Vec3(0, self.half_height, 0))
        return (self.pos - axis, self.pos + axis)

    def tight_aabb(self, hulls: List[ConvexHull], meshes: List[Bvh8MeshCollider]) -> Tuple[Vec3, Vec3]:
        var empty_hf = List[HeightfieldCollider]()
        var empty_cmp = List[CompoundShape]()
        return self.tight_aabb_full(hulls, meshes, empty_hf, empty_cmp)

    def tight_aabb_full(
        self,
        hulls: List[ConvexHull],
        meshes: List[Bvh8MeshCollider],
        heightfields: List[HeightfieldCollider],
        compounds: List[CompoundShape],
    ) -> Tuple[Vec3, Vec3]:
        if self.shape == BODY_SHAPE_SPHERE:
            var r = Vec3(self.radius, self.radius, self.radius)
            return (self.pos - r, self.pos + r)
        if self.shape == BODY_SHAPE_CAPSULE:
            var ends = self.capsule_endpoints()
            var r = Vec3(self.radius, self.radius, self.radius)
            var lo = Vec3(min(ends[0].x, ends[1].x), min(ends[0].y, ends[1].y), min(ends[0].z, ends[1].z))
            var hi = Vec3(max(ends[0].x, ends[1].x), max(ends[0].y, ends[1].y), max(ends[0].z, ends[1].z))
            return (lo - r, hi + r)
        if self.shape == BODY_SHAPE_CONVEX_HULL and self.shape_index >= 0 and self.shape_index < len(hulls):
            ref h = hulls[self.shape_index]
            if len(h.vertices) > 0:
                var lo = Vec3(1.0e30, 1.0e30, 1.0e30)
                var hi = Vec3(-1.0e30, -1.0e30, -1.0e30)
                for i in range(len(h.vertices)):
                    var wp = self.pos + self.rot.rotate(h.vertices[i])
                    lo.x = min(lo.x, wp.x); lo.y = min(lo.y, wp.y); lo.z = min(lo.z, wp.z)
                    hi.x = max(hi.x, wp.x); hi.y = max(hi.y, wp.y); hi.z = max(hi.z, wp.z)
                return (lo, hi)
        if self.shape == BODY_SHAPE_MESH_BVH8 and self.shape_index >= 0 and self.shape_index < len(meshes):
            ref mesh = meshes[self.shape_index]
            if len(mesh.triangles) > 0:
                var mlo = Vec3(1.0e30, 1.0e30, 1.0e30)
                var mhi = Vec3(-1.0e30, -1.0e30, -1.0e30)
                if mesh.root_node >= 0 and mesh.root_node < len(mesh.nodes):
                    ref rn = mesh.nodes[mesh.root_node]
                    comptime for c in range(8):
                        if rn.child_indices[c] != 0 or rn.child_counts[c] != 0:
                            mlo.x = min(mlo.x, rn.min_x[c]); mlo.y = min(mlo.y, rn.min_y[c]); mlo.z = min(mlo.z, rn.min_z[c])
                            mhi.x = max(mhi.x, rn.max_x[c]); mhi.y = max(mhi.y, rn.max_y[c]); mhi.z = max(mhi.z, rn.max_z[c])
                else:
                    for ti in range(len(mesh.triangles)):
                        var tb = mesh.triangles[ti].bounds()
                        mlo.x = min(mlo.x, tb[0].x); mlo.y = min(mlo.y, tb[0].y); mlo.z = min(mlo.z, tb[0].z)
                        mhi.x = max(mhi.x, tb[1].x); mhi.y = max(mhi.y, tb[1].y); mhi.z = max(mhi.z, tb[1].z)
                var mc = (mlo + mhi) * Float32(0.5)
                var mh = (mhi - mlo) * Float32(0.5)
                var axes = get_box_axes(self.rot)
                var wx = abs(axes[0].x) * mh.x + abs(axes[1].x) * mh.y + abs(axes[2].x) * mh.z
                var wy = abs(axes[0].y) * mh.x + abs(axes[1].y) * mh.y + abs(axes[2].y) * mh.z
                var wz = abs(axes[0].z) * mh.x + abs(axes[1].z) * mh.y + abs(axes[2].z) * mh.z
                var wc = self.pos + self.rot.rotate(mc)
                var wext = Vec3(wx, wy, wz)
                return (wc - wext, wc + wext)
            return (self.pos - Vec3(1, 1, 1), self.pos + Vec3(1, 1, 1))
        if self.shape == BODY_SHAPE_HEIGHTFIELD and self.shape_index >= 0 and self.shape_index < len(heightfields):
            var hb = heightfields[self.shape_index].bounds()
            var mc = (hb[0] + hb[1]) * Float32(0.5)
            var mh = (hb[1] - hb[0]) * Float32(0.5)
            var axes = get_box_axes(self.rot)
            var wx = abs(axes[0].x) * mh.x + abs(axes[1].x) * mh.y + abs(axes[2].x) * mh.z
            var wy = abs(axes[0].y) * mh.x + abs(axes[1].y) * mh.y + abs(axes[2].y) * mh.z
            var wz = abs(axes[0].z) * mh.x + abs(axes[1].z) * mh.y + abs(axes[2].z) * mh.z
            var wc = self.pos + self.rot.rotate(mc)
            var wext = Vec3(wx, wy, wz)
            return (wc - wext, wc + wext)
        if self.shape == BODY_SHAPE_COMPOUND and self.shape_index >= 0 and self.shape_index < len(compounds):
            return compounds[self.shape_index].tight_aabb(self.pos, self.rot)
        var axes = get_box_axes(self.rot)
        var wx = abs(axes[0].x) * self.half_extents.x + abs(axes[1].x) * self.half_extents.y + abs(axes[2].x) * self.half_extents.z
        var wy = abs(axes[0].y) * self.half_extents.x + abs(axes[1].y) * self.half_extents.y + abs(axes[2].y) * self.half_extents.z
        var wz = abs(axes[0].z) * self.half_extents.x + abs(axes[1].z) * self.half_extents.y + abs(axes[2].z) * self.half_extents.z
        var ext = Vec3(wx, wy, wz)
        return (self.pos - ext, self.pos + ext)


def _negate_manifold_normals(mut m: ContactManifold):
    m.normal = -m.normal
    if m.count >= 1:
        m.p0.normal = -m.p0.normal
    if m.count >= 2:
        m.p1.normal = -m.p1.normal
    if m.count >= 3:
        m.p2.normal = -m.p2.normal
    if m.count >= 4:
        m.p3.normal = -m.p3.normal


def _shift_manifold_depth(mut m: ContactManifold, delta: Float32):
    if m.count >= 1:
        m.p0.depth -= delta
    if m.count >= 2:
        m.p1.depth -= delta
    if m.count >= 3:
        m.p2.depth -= delta
    if m.count >= 4:
        m.p3.depth -= delta


def _collide_capsule_box_spec(
    cap_a: Vec3,
    cap_b: Vec3,
    cap_radius: Float32,
    b_pos: Vec3,
    b_rot: Quat,
    b_half: Vec3,
    row_a: Int,
    row_b: Int,
    speculative_dist: Float32,
) -> ContactManifold:
    var m = collide_capsule_box(cap_a, cap_b, cap_radius, b_pos, b_rot, b_half, row_a, row_b)
    if m.has_collision or speculative_dist <= Float32(0.0):
        return m^
    var ms = collide_capsule_box(cap_a, cap_b, cap_radius + speculative_dist, b_pos, b_rot, b_half, row_a, row_b)
    if not ms.has_collision or ms.count == 0:
        return ms^
    var out_m = ContactManifold(row_a, row_b)
    for pi in range(ms.count):
        var cp = ms.get_point(pi)
        var d = cp.depth - speculative_dist
        if d >= -speculative_dist:
            out_m.add_point(cp.point + cp.normal * (Float32(0.5) * speculative_dist), cp.normal, d, cp.id)
    return out_m^


def _collide_box_box_spec(
    pos_a: Vec3,
    rot_a: Quat,
    half_a: Vec3,
    pos_b: Vec3,
    rot_b: Quat,
    half_b: Vec3,
    row_a: Int,
    row_b: Int,
    speculative_dist: Float32,
) -> ContactManifold:
    # The speculative retry only translates A. Both frames stay unchanged.
    var axes_a = get_box_axes(rot_a)
    var axes_b = get_box_axes(rot_b)
    var m = _collide_box_axes(pos_a, axes_a, half_a, pos_b, axes_b, half_b, row_a, row_b)
    if m.has_collision or speculative_dist <= Float32(0.0):
        return m^
    var ha = 0
    var hb = 0
    var gjk = gjk_distance_support(
        SupportShape.box(half_a), pos_a, rot_a,
        SupportShape.box(half_b), pos_b, rot_b,
        ha, hb,
    )
    var dist = Float32(0.0) if gjk.overlapping else gjk.distance
    if dist > speculative_dist:
        return m^
    var n: Vec3
    if not gjk.overlapping and dist > Float32(1.0e-6):
        n = gjk.normal_a_to_b
    else:
        var diff = pos_b - pos_a
        n = diff.normalized() if diff.length_squared() > Float32(1.0e-8) else Vec3(0, 1, 0)
    var shift = dist + Float32(1.0e-4)
    var ms = _collide_box_axes(pos_a + n * shift, axes_a, half_a, pos_b, axes_b, half_b, row_a, row_b)
    if ms.has_collision and ms.count > 0 and ms.normal.dot(n) >= Float32(0.9):
        for pi in range(ms.count):
            var cp = ms.get_point(pi)
            var d = min(Float32(0.0), cp.depth - shift)
            if d >= -speculative_dist:
                m.add_point(cp.point - n * (Float32(0.5) * shift), ms.normal, d, cp.id)
        if m.count > 0:
            return m^
    if not gjk.overlapping and dist > Float32(1.0e-6):
        m.add_point((gjk.point_a + gjk.point_b) * Float32(0.5), n, -dist, 0)
    return m^


def _collide_support_spec_cached(
    sa: SupportShape,
    pos_a: Vec3,
    rot_a: Quat,
    sb: SupportShape,
    pos_b: Vec3,
    rot_b: Quat,
    mut hint_a: Int,
    mut hint_b: Int,
    row_a: Int,
    row_b: Int,
    speculative_dist: Float32,
) -> ContactManifold:
    var m = collide_support_support(sa, pos_a, rot_a, sb, pos_b, rot_b, hint_a, hint_b, row_a, row_b)
    if m.has_collision or speculative_dist <= Float32(0.0):
        return m^
    var gjk = gjk_distance_support(sa, pos_a, rot_a, sb, pos_b, rot_b, hint_a, hint_b)
    var dist = Float32(0.0) if gjk.overlapping else gjk.distance
    if dist > speculative_dist:
        return m^
    var n: Vec3
    if not gjk.overlapping and dist > Float32(1.0e-6):
        n = gjk.normal_a_to_b
    else:
        var diff = pos_b - pos_a
        n = diff.normalized() if diff.length_squared() > Float32(1.0e-8) else Vec3(0, 1, 0)
    var shift = dist + Float32(1.0e-4)
    var ms = collide_support_support(sa, pos_a + n * shift, rot_a, sb, pos_b, rot_b, hint_a, hint_b, row_a, row_b)
    if ms.has_collision and ms.count > 0 and ms.normal.dot(n) >= Float32(0.9):
        for pi in range(ms.count):
            var cp = ms.get_point(pi)
            var d = min(Float32(0.0), cp.depth - shift)
            if d >= -speculative_dist:
                m.add_point(cp.point - n * (Float32(0.5) * shift), ms.normal, d, cp.id)
        if m.count > 0:
            return m^
    if not gjk.overlapping and dist > Float32(1.0e-6):
        m.add_point((gjk.point_a + gjk.point_b) * Float32(0.5), n, -dist, 0)
    return m^


def _collide_support_spec(
    sa: SupportShape,
    pos_a: Vec3,
    rot_a: Quat,
    sb: SupportShape,
    pos_b: Vec3,
    rot_b: Quat,
    row_a: Int,
    row_b: Int,
    speculative_dist: Float32,
) -> ContactManifold:
    var hint_a = 0
    var hint_b = 0
    return _collide_support_spec_cached(sa, pos_a, rot_a, sb, pos_b, rot_b, hint_a, hint_b, row_a, row_b, speculative_dist)


def _collide_convex_convex_spec_cached(
    hull_a: ConvexHull,
    pos_a: Vec3,
    rot_a: Quat,
    hull_b: ConvexHull,
    pos_b: Vec3,
    rot_b: Quat,
    mut hint_a: Int,
    mut hint_b: Int,
    row_a: Int,
    row_b: Int,
    speculative_dist: Float32,
) -> ContactManifold:
    var m = collide_convex_convex_cached(hull_a, pos_a, rot_a, hull_b, pos_b, rot_b, hint_a, hint_b, row_a, row_b)
    if m.has_collision or speculative_dist <= Float32(0.0):
        return m^
    var gjk = gjk_distance_convex_convex_cached(hull_a, pos_a, rot_a, hull_b, pos_b, rot_b, hint_a, hint_b)
    var dist = Float32(0.0) if gjk.overlapping else gjk.distance
    if dist > speculative_dist:
        return m^
    var n: Vec3
    if not gjk.overlapping and dist > Float32(1.0e-6):
        n = gjk.normal_a_to_b
    else:
        var diff = pos_b - pos_a
        n = diff.normalized() if diff.length_squared() > Float32(1.0e-8) else Vec3(0, 1, 0)
    var shift = dist + Float32(1.0e-4)
    var ms = collide_convex_convex_cached(hull_a, pos_a + n * shift, rot_a, hull_b, pos_b, rot_b, hint_a, hint_b, row_a, row_b)
    if ms.has_collision and ms.count > 0 and ms.normal.dot(n) >= Float32(0.9):
        for pi in range(ms.count):
            var cp = ms.get_point(pi)
            var d = min(Float32(0.0), cp.depth - shift)
            if d >= -speculative_dist:
                m.add_point(cp.point - n * (Float32(0.5) * shift), ms.normal, d, cp.id)
        if m.count > 0:
            return m^
    if not gjk.overlapping and dist > Float32(1.0e-6):
        m.add_point((gjk.point_a + gjk.point_b) * Float32(0.5), n, -dist, 0)
    return m^


def _collide_convex_convex_spec(
    hull_a: ConvexHull,
    pos_a: Vec3,
    rot_a: Quat,
    hull_b: ConvexHull,
    pos_b: Vec3,
    rot_b: Quat,
    row_a: Int,
    row_b: Int,
    speculative_dist: Float32,
) -> ContactManifold:
    var hint_a = 0
    var hint_b = 0
    return _collide_convex_convex_spec_cached(
        hull_a, pos_a, rot_a, hull_b, pos_b, rot_b, hint_a, hint_b, row_a, row_b, speculative_dist
    )


struct _WorldNarrowphaseScratch(Copyable, Movable):
    """Per-worker reusable narrowphase scratch buffers (zero per-query heap `List` allocations)."""
    var np: NarrowphaseScratch
    var tris: List[MeshTriangle]
    var cand_slots: List[Int]

    def __init__(out self):
        self.np = NarrowphaseScratch()
        self.tris = List[MeshTriangle](capacity=64)
        self.cand_slots = List[Int](capacity=32)

    def clear(mut self):
        self.np.clear()
        self.tris.clear()
        self.cand_slots.clear()


@always_inline
def _pack_gjk_hint_pair(hint_a: Int, hint_b: Int) -> Int:
    var ha = max(0, min(65535, hint_a))
    var hb = max(0, min(65535, hint_b))
    return (ha << 16) | hb


@always_inline
def _gjk_pair_key(id_a: Int, id_b: Int) -> Int:
    var lo = min(id_a, id_b)
    var hi = max(id_a, id_b)
    return (lo << 32) | (hi & 0xFFFFFFFF)


comptime _NARROWPHASE_PAIRS_PER_JOB: Int = 32
comptime _NARROWPHASE_PARALLEL_MIN: Int = 64


struct _NarrowphaseJobShared(Movable):
    var world_addr: Int
    var pairs_addr: Int
    var out_lists_addr: Int
    var scratches_addr: Int
    var hint_updates_addr: Int
    var n_pairs: Int
    var n_rows: Int
    var speculative_dist: Float32
    var step_dt: Float32

    def __init__(
        out self,
        world_addr: Int,
        pairs_addr: Int,
        out_lists_addr: Int,
        scratches_addr: Int,
        hint_updates_addr: Int,
        n_pairs: Int,
        n_rows: Int,
        speculative_dist: Float32,
        step_dt: Float32,
    ):
        self.world_addr = world_addr
        self.pairs_addr = pairs_addr
        self.out_lists_addr = out_lists_addr
        self.scratches_addr = scratches_addr
        self.hint_updates_addr = hint_updates_addr
        self.n_pairs = n_pairs
        self.n_rows = n_rows
        self.speculative_dist = speculative_dist
        self.step_dt = step_dt


def _run_narrowphase_job(context: Int, chunk: Int):
    ref sh = Pointer[_NarrowphaseJobShared, origin=MutAnyOrigin](unsafe_from_address=context)[unsafe_offset=0]
    ref world = Pointer[PhysicsWorld, origin=MutAnyOrigin](unsafe_from_address=sh.world_addr)[unsafe_offset=0]
    ref pairs = Pointer[List[Int], origin=MutAnyOrigin](unsafe_from_address=sh.pairs_addr)[unsafe_offset=0]
    ref out_lists = Pointer[List[List[ContactManifold]], origin=MutAnyOrigin](unsafe_from_address=sh.out_lists_addr)[unsafe_offset=0]
    ref scratches = Pointer[List[_WorldNarrowphaseScratch], origin=MutAnyOrigin](unsafe_from_address=sh.scratches_addr)[unsafe_offset=0]
    ref hint_updates = Pointer[List[List[Tuple[Int, Int]]], origin=MutAnyOrigin](unsafe_from_address=sh.hint_updates_addr)[unsafe_offset=0]
    ref out_buf = out_lists[chunk]
    ref scratch = scratches[chunk]
    ref h_upd = hint_updates[chunk]
    var first = chunk * _NARROWPHASE_PAIRS_PER_JOB
    var end = min(sh.n_pairs, first + _NARROWPHASE_PAIRS_PER_JOB)
    var n_rows = sh.n_rows
    var spec = sh.speculative_dist
    var dt = sh.step_dt
    for pk in range(first, end):
        var code = pairs[pk]
        var row_a = code // n_rows
        var row_b = code % n_rows
        if world.bodies[row_a].is_static and world.bodies[row_b].is_static:
            continue
        var rel_v = world.bodies[row_a].linear_vel - world.bodies[row_b].linear_vel
        var rel_ang = (
            world.bodies[row_a].angular_vel.length() * world.bodies[row_a].radius
            + world.bodies[row_b].angular_vel.length() * world.bodies[row_b].radius
        )
        var vel_spec = min(Float32(0.25), (rel_v.length() + rel_ang) * dt * Float32(0.5))
        var eff_spec = max(spec, vel_spec)
        var id_a = world.bodies[row_a].id
        var id_b = world.bodies[row_b].id
        var pkey = _gjk_pair_key(id_a, id_b)
        var swapped_ids = id_a > id_b
        var prev_packed = world._lookup_gjk_hint(pkey)
        var ha = (prev_packed & 0xFFFF) if swapped_ids else ((prev_packed >> 16) & 0xFFFF)
        var hb = ((prev_packed >> 16) & 0xFFFF) if swapped_ids else (prev_packed & 0xFFFF)
        scratch.np.hint_a = ha
        scratch.np.hint_b = hb
        world._collide_pair_into_scratch(row_a, row_b, out_buf, scratch, eff_spec)
        var new_packed = _pack_gjk_hint_pair(scratch.np.hint_b, scratch.np.hint_a) if swapped_ids else _pack_gjk_hint_pair(scratch.np.hint_a, scratch.np.hint_b)
        if new_packed != prev_packed and new_packed != 0:
            h_upd.append((pkey, new_packed))


comptime _CCD_SWEEP_PAIRS_PER_JOB: Int = 4
comptime _CCD_SWEEP_PARALLEL_MIN: Int = 8
comptime _CCD_ISLAND_PARALLEL_MIN: Int = 2


@fieldwise_init
struct _CcdDeferredImpulse(Copyable, ImplicitlyCopyable, Movable):
    var mover: Int
    var obstacle: Int
    var point: Vec3
    var normal: Vec3


struct _CcdSweepJobShared(Movable):
    var world_addr: Int
    var cand_a_addr: Int
    var cand_b_addr: Int
    var v_eff_addr: Int
    var w_eff_addr: Int
    var axis_addr: Int
    var angle_addr: Int
    var is_ang_fast_addr: Int
    var has_hit_addr: Int
    var events_addr: Int
    var n_cand: Int
    var dt: Float32
    var inv_dt: Float32

    def __init__(
        out self,
        world_addr: Int,
        cand_a_addr: Int,
        cand_b_addr: Int,
        v_eff_addr: Int,
        w_eff_addr: Int,
        axis_addr: Int,
        angle_addr: Int,
        is_ang_fast_addr: Int,
        has_hit_addr: Int,
        events_addr: Int,
        n_cand: Int,
        dt: Float32,
        inv_dt: Float32,
    ):
        self.world_addr = world_addr
        self.cand_a_addr = cand_a_addr
        self.cand_b_addr = cand_b_addr
        self.v_eff_addr = v_eff_addr
        self.w_eff_addr = w_eff_addr
        self.axis_addr = axis_addr
        self.angle_addr = angle_addr
        self.is_ang_fast_addr = is_ang_fast_addr
        self.has_hit_addr = has_hit_addr
        self.events_addr = events_addr
        self.n_cand = n_cand
        self.dt = dt
        self.inv_dt = inv_dt


def _run_ccd_sweep_job(context: Int, chunk: Int):
    ref sh = Pointer[_CcdSweepJobShared, origin=MutAnyOrigin](unsafe_from_address=context)[unsafe_offset=0]
    ref world = Pointer[PhysicsWorld, origin=ImmAnyOrigin](unsafe_from_address=sh.world_addr)[unsafe_offset=0]
    ref cand_a = Pointer[List[Int], origin=ImmAnyOrigin](unsafe_from_address=sh.cand_a_addr)[unsafe_offset=0]
    ref cand_b = Pointer[List[Int], origin=ImmAnyOrigin](unsafe_from_address=sh.cand_b_addr)[unsafe_offset=0]
    ref v_eff_all = Pointer[List[Vec3], origin=ImmAnyOrigin](unsafe_from_address=sh.v_eff_addr)[unsafe_offset=0]
    ref w_eff_all = Pointer[List[Vec3], origin=ImmAnyOrigin](unsafe_from_address=sh.w_eff_addr)[unsafe_offset=0]
    ref axis_all = Pointer[List[Vec3], origin=ImmAnyOrigin](unsafe_from_address=sh.axis_addr)[unsafe_offset=0]
    ref angle_all = Pointer[List[Float32], origin=ImmAnyOrigin](unsafe_from_address=sh.angle_addr)[unsafe_offset=0]
    ref is_ang_fast = Pointer[List[Bool], origin=ImmAnyOrigin](unsafe_from_address=sh.is_ang_fast_addr)[unsafe_offset=0]
    ref has_hit = Pointer[List[Bool], origin=MutAnyOrigin](unsafe_from_address=sh.has_hit_addr)[unsafe_offset=0]
    ref events = Pointer[List[CcdToiEvent], origin=MutAnyOrigin](unsafe_from_address=sh.events_addr)[unsafe_offset=0]
    var first = chunk * _CCD_SWEEP_PAIRS_PER_JOB
    var end = min(sh.n_cand, first + _CCD_SWEEP_PAIRS_PER_JOB)
    var dt = sh.dt
    var inv_dt = sh.inv_dt
    var np_scratch = NarrowphaseScratch()
    for ck in range(first, end):
        var mover = cand_a[ck]
        var obstacle = cand_b[ck]
        var tgt_kin = world.bodies[obstacle].motion_mode == BODY_MOTION_KINEMATIC and (
            world.bodies[obstacle].linear_vel.length_squared() > Float32(0.0)
            or world.bodies[obstacle].angular_vel.length_squared() > Float32(0.0)
        )
        var tgt_awake = (world.bodies[obstacle].awake and not world.bodies[obstacle].is_static) or tgt_kin
        var vb = v_eff_all[obstacle] if tgt_awake else Vec3()
        var wb = (
            (axis_all[obstacle] * (angle_all[obstacle] * inv_dt))
            if (tgt_awake and is_ang_fast[obstacle])
            else (w_eff_all[obstacle] if tgt_awake else Vec3())
        )
        var wa = (
            (axis_all[mover] * (angle_all[mover] * inv_dt))
            if is_ang_fast[mover]
            else w_eff_all[mover]
        )
        var rca = world._sweep_pair_rca(
            mover, obstacle, v_eff_all[mover], wa, vb, wb, dt, np_scratch, Float32(1.0)
        )
        if not rca.hit:
            continue
        if rca.toi <= Float32(1.0e-6):
            var rel_pt_v = (v_eff_all[mover] + w_eff_all[mover].cross(rca.point - world.bodies[mover].pos)) - (
                vb + wb.cross(rca.point - world.bodies[obstacle].pos) if tgt_awake else Vec3()
            )
            if rca.min_distance <= Float32(1.0e-5) or rel_pt_v.dot(rca.normal) >= Float32(0.0):
                continue
        var tgt_delta = vb * dt
        var obs_rot = tgt_awake and (is_ang_fast[obstacle] or wb.length_squared() > Float32(1.0e-6))
        has_hit[ck] = True
        events[ck] = CcdToiEvent(
            rca.toi,
            mover,
            obstacle,
            rca.point.x, rca.point.y, rca.point.z,
            rca.normal.x, rca.normal.y, rca.normal.z,
            tgt_delta.x, tgt_delta.y, tgt_delta.z,
            is_ang_fast[mover] or obs_rot,
        )


struct _CcdIslandJobShared(Movable):
    var world_addr: Int
    var partition_addr: Int
    var active_islands_addr: Int
    var v_eff_addr: Int
    var w_eff_addr: Int
    var axis_addr: Int
    var angle_addr: Int
    var is_ang_fast_addr: Int
    var r_core_addr: Int
    var resolved_addr: Int
    var pos_scale_addr: Int
    var grav_done_addr: Int
    var wake_lists_addr: Int
    var defer_lists_addr: Int
    var dt: Float32

    def __init__(
        out self,
        world_addr: Int,
        partition_addr: Int,
        active_islands_addr: Int,
        v_eff_addr: Int,
        w_eff_addr: Int,
        axis_addr: Int,
        angle_addr: Int,
        is_ang_fast_addr: Int,
        r_core_addr: Int,
        resolved_addr: Int,
        pos_scale_addr: Int,
        grav_done_addr: Int,
        wake_lists_addr: Int,
        defer_lists_addr: Int,
        dt: Float32,
    ):
        self.world_addr = world_addr
        self.partition_addr = partition_addr
        self.active_islands_addr = active_islands_addr
        self.v_eff_addr = v_eff_addr
        self.w_eff_addr = w_eff_addr
        self.axis_addr = axis_addr
        self.angle_addr = angle_addr
        self.is_ang_fast_addr = is_ang_fast_addr
        self.r_core_addr = r_core_addr
        self.resolved_addr = resolved_addr
        self.pos_scale_addr = pos_scale_addr
        self.grav_done_addr = grav_done_addr
        self.wake_lists_addr = wake_lists_addr
        self.defer_lists_addr = defer_lists_addr
        self.dt = dt


def _run_ccd_island_job(context: Int, job_idx: Int):
    ref sh = Pointer[_CcdIslandJobShared, origin=MutAnyOrigin](unsafe_from_address=context)[unsafe_offset=0]
    ref world = Pointer[PhysicsWorld, origin=MutAnyOrigin](unsafe_from_address=sh.world_addr)[unsafe_offset=0]
    ref partition = Pointer[SolverIslandPartition, origin=MutAnyOrigin](unsafe_from_address=sh.partition_addr)[unsafe_offset=0]
    ref active_islands = Pointer[List[Int], origin=ImmAnyOrigin](unsafe_from_address=sh.active_islands_addr)[unsafe_offset=0]
    ref v_eff_all = Pointer[List[Vec3], origin=ImmAnyOrigin](unsafe_from_address=sh.v_eff_addr)[unsafe_offset=0]
    ref w_eff_all = Pointer[List[Vec3], origin=ImmAnyOrigin](unsafe_from_address=sh.w_eff_addr)[unsafe_offset=0]
    ref axis_all = Pointer[List[Vec3], origin=ImmAnyOrigin](unsafe_from_address=sh.axis_addr)[unsafe_offset=0]
    ref angle_all = Pointer[List[Float32], origin=ImmAnyOrigin](unsafe_from_address=sh.angle_addr)[unsafe_offset=0]
    ref is_ang_fast = Pointer[List[Bool], origin=ImmAnyOrigin](unsafe_from_address=sh.is_ang_fast_addr)[unsafe_offset=0]
    ref r_core_all = Pointer[List[Float32], origin=ImmAnyOrigin](unsafe_from_address=sh.r_core_addr)[unsafe_offset=0]
    ref resolved_body = Pointer[List[Bool], origin=MutAnyOrigin](unsafe_from_address=sh.resolved_addr)[unsafe_offset=0]
    ref ccd_pos_scale = Pointer[List[Float32], origin=MutAnyOrigin](unsafe_from_address=sh.pos_scale_addr)[unsafe_offset=0]
    ref ccd_grav_done = Pointer[List[Bool], origin=MutAnyOrigin](unsafe_from_address=sh.grav_done_addr)[unsafe_offset=0]
    ref wake_lists = Pointer[List[List[Int]], origin=MutAnyOrigin](unsafe_from_address=sh.wake_lists_addr)[unsafe_offset=0]
    ref defer_lists = Pointer[List[List[_CcdDeferredImpulse]], origin=MutAnyOrigin](unsafe_from_address=sh.defer_lists_addr)[unsafe_offset=0]
    var isl_i = active_islands[job_idx]
    world._resolve_ccd_island(
        isl_i,
        partition.islands[isl_i],
        partition.body_to_island,
        sh.dt,
        v_eff_all,
        w_eff_all,
        axis_all,
        angle_all,
        is_ang_fast,
        r_core_all,
        resolved_body,
        ccd_pos_scale,
        ccd_grav_done,
        True,
        wake_lists[job_idx],
        defer_lists[job_idx],
    )


def _shortest_arc_quat(a: Vec3, b: Vec3) -> Quat:
    var na = a.normalized()
    var nb = b.normalized()
    if na.length_squared() < Float32(1.0e-8) or nb.length_squared() < Float32(1.0e-8):
        return Quat()
    var d = na.dot(nb)
    if d > Float32(0.999999):
        return Quat()
    if d < Float32(-0.999999):
        var ortho = Vec3(1, 0, 0).cross(na)
        if ortho.length_squared() < Float32(1.0e-6):
            ortho = Vec3(0, 1, 0).cross(na)
        ortho = ortho.normalized()
        return Quat(ortho.x, ortho.y, ortho.z, Float32(0.0)).normalized()
    var c = na.cross(nb)
    return Quat(c.x, c.y, c.z, Float32(1.0) + d).normalized()


def _quat_to_scaled_angle_w(q_in: Quat) -> Vec3:
    var q = q_in.normalized().shortest()
    var l = sqrt(q.x * q.x + q.y * q.y + q.z * q.z)
    if l < Float32(1.0e-5):
        return Vec3(q.x * Float32(2.0), q.y * Float32(2.0), q.z * Float32(2.0))
    var half = det_acos(max(Float32(-1.0), min(Float32(1.0), q.w)))
    var s = Float32(2.0) * half / l
    return Vec3(q.x * s, q.y * s, q.z * s)


struct WorldVehicle(Copyable, Movable):
    var chassis: VehicleChassis
    var body_id: Int
    var wheel_filter: CollisionFilter
    var active: Bool

    def __init__(
        out self,
        var chassis: VehicleChassis,
        body_id: Int = -1,
        wheel_filter: CollisionFilter = CollisionFilter(CAT_ALL, CAT_ALL, 0),
        active: Bool = True,
    ):
        self.chassis = chassis^
        self.body_id = body_id
        self.wheel_filter = wheel_filter
        self.active = active


struct AeroBodyEntry(Copyable, ImplicitlyCopyable, Movable):
    var body_id: Int
    var state: Aero6DofState
    var config: Aero6DofConfig
    var controls: Aero6DofControls
    var active: Bool

    def __init__(
        out self,
        body_id: Int = -1,
        state: Aero6DofState = Aero6DofState(),
        config: Aero6DofConfig = Aero6DofConfig(),
        controls: Aero6DofControls = Aero6DofControls(),
        active: Bool = True,
    ):
        self.body_id = body_id
        self.state = state
        self.config = config
        self.controls = controls
        self.active = active


struct _HostedRagdoll(Copyable, Movable):
    var rag: ArticulatedRagdoll
    var limb_body_ids: List[Int]
    var limb_align_quats: List[Quat]
    var joint_indices: List[Int]
    var axis_align_quats: List[Quat]
    var filter_group: Int
    var self_pair_n: Int
    var self_pair_bits: List[UInt64]

    def __init__(out self, var rag: ArticulatedRagdoll, filter_group: Int = -10000):
        self.rag = rag^
        self.limb_body_ids = List[Int]()
        self.limb_align_quats = List[Quat]()
        self.joint_indices = List[Int]()
        self.axis_align_quats = List[Quat]()
        self.filter_group = filter_group
        self.self_pair_n = 0
        self.self_pair_bits = List[UInt64]()

    def rebuild_self_pair_bitset(mut self):
        """Builds an explicit per-ragdoll symmetric pair bitset (unlimited limb count,
        zero `i % 16` aliasing and zero global CollisionFilter category pollution)."""
        var n = len(self.rag.limbs)
        self.self_pair_n = n
        var n_words = (n * n + 63) // 64
        self.self_pair_bits = List[UInt64](length=max(1, n_words), fill=UInt64(0))
        if not self.rag.enable_self_collision or n < 2:
            return
        var n_masks = len(self.rag.self_collision_masks)
        for a in range(n):
            var pa = self.rag.limbs[a].parent_limb
            for b in range(a + 1, n):
                var pb = self.rag.limbs[b].parent_limb
                # Never self-collide directly parent-child connected limbs
                if pa == b or pb == a:
                    continue
                var allow: Bool
                if a < n_masks and b < 32:
                    allow = (self.rag.self_collision_masks[a] & (UInt32(1) << UInt32(b))) != 0
                elif b < n_masks and a < 32:
                    allow = (self.rag.self_collision_masks[b] & (UInt32(1) << UInt32(a))) != 0
                else:
                    # For limbs >= 32 (beyond 32-bit mask), exclude immediate siblings as well
                    allow = not (pa >= 0 and pa == pb)
                if allow:
                    var bit_ab = a * n + b
                    var bit_ba = b * n + a
                    self.self_pair_bits[bit_ab >> 6] |= UInt64(1) << UInt64(bit_ab & 63)
                    self.self_pair_bits[bit_ba >> 6] |= UInt64(1) << UInt64(bit_ba & 63)

    @always_inline
    def allows_self_pair(self, la: Int, lb: Int) -> Bool:
        if not self.rag.enable_self_collision or la == lb:
            return False
        if la < 0 or lb < 0 or la >= self.self_pair_n or lb >= self.self_pair_n:
            return False
        var idx = la * self.self_pair_n + lb
        var word = idx >> 6
        if word < 0 or word >= len(self.self_pair_bits):
            return False
        return (self.self_pair_bits[word] & (UInt64(1) << UInt64(idx & 63))) != 0


comptime _HOOK_ITEM_ARTIC: Int = 0
comptime _HOOK_ITEM_CLOTH: Int = 1
comptime _HOOK_ITEM_ROPE: Int = 2
comptime _HOOK_ITEM_TET: Int = 3


@always_inline
def _hook_aabb_overlap(lo_a: Vec3, hi_a: Vec3, lo_b: Vec3, hi_b: Vec3) -> Bool:
    return (
        lo_a.x <= hi_b.x
        and hi_a.x >= lo_b.x
        and lo_a.y <= hi_b.y
        and hi_a.y >= lo_b.y
        and lo_a.z <= hi_b.z
        and hi_a.z >= lo_b.z
    )


def _hook_uf_find(mut parent: List[Int], x: Int) -> Int:
    var r = x
    while parent[r] != r:
        r = parent[r]
    var cur = x
    while parent[cur] != r:
        var nxt = parent[cur]
        parent[cur] = r
        cur = nxt
    return r


def _hook_uf_union(mut parent: List[Int], a: Int, b: Int):
    var ra = _hook_uf_find(parent, a)
    var rb = _hook_uf_find(parent, b)
    if ra != rb:
        if ra < rb:
            parent[rb] = ra
        else:
            parent[ra] = rb


@fieldwise_init
struct _SubstepHookItem(Copyable, ImplicitlyCopyable, Movable):
    var kind: Int
    var index: Int
    var lo: Vec3
    var hi: Vec3


struct _SubstepHookIsland(Copyable, Movable):
    """Disjoint substep-hook island of spatially/body-coupled articulations and XPBD deformables (#037)."""
    var artics: List[Int]
    var cloths: List[Int]
    var ropes: List[Int]
    var tets: List[Int]
    var coupled_slots: List[Int]
    var work_weight: Int

    def __init__(out self):
        self.artics = List[Int]()
        self.cloths = List[Int]()
        self.ropes = List[Int]()
        self.tets = List[Int]()
        self.coupled_slots = List[Int]()
        self.work_weight = 0


@fieldwise_init
struct _HookDeferredWakeImpulse(Copyable, ImplicitlyCopyable, Movable):
    var body_slot: Int
    var impulse: Vec3
    var point: Vec3


struct _SubstepHookIslandState(Movable):
    """Per-island thread-local scratch buffers for lock-free parallel `STAGE_SUBSTEP_HOOK` dispatch (#037)."""
    var np_scratch: _WorldNarrowphaseScratch
    var cand_slots: List[Int]
    var colliders: List[ChainCollider]
    var env_slots: List[Int]
    var pair_ws: ArticPairWorkspace
    var deferred_wakes: List[_HookDeferredWakeImpulse]
    var last_worker_slot: Int

    def __init__(out self):
        self.np_scratch = _WorldNarrowphaseScratch()
        self.cand_slots = List[Int]()
        self.colliders = List[ChainCollider]()
        self.env_slots = List[Int]()
        self.pair_ws = ArticPairWorkspace()
        self.deferred_wakes = List[_HookDeferredWakeImpulse]()
        self.last_worker_slot = -1


def _run_substep_hook_island_block(
    ctx: _XpbdSubstepCtx,
    mut world: PhysicsWorld,
    r2s: List[Int],
    mut sbodies: SolverBodies,
    islands: List[_SubstepHookIsland],
    mut states: List[_SubstepHookIslandState],
    chunk_idx: Int,
    sub_h: Float32,
    sub_t: Float32,
):
    var isl_idx = chunk_idx
    if ctx.order_addr != 0:
        ref order = Pointer[List[Int], origin=MutAnyOrigin](unsafe_from_address=ctx.order_addr)[unsafe_offset=0]
        if chunk_idx >= 0 and chunk_idx < len(order):
            isl_idx = order[chunk_idx]
    if isl_idx < 0 or isl_idx >= len(islands):
        return
    ref isl = islands[isl_idx]
    ref st = states[isl_idx]
    if ctx.pool_address != 0:
        ref pool = Pointer[JobPool, origin=MutAnyOrigin](unsafe_from_address=ctx.pool_address)[unsafe_offset=0]
        st.last_worker_slot = pool.current_thread_index()
    else:
        st.last_worker_slot = 0
    st.deferred_wakes.clear()
    if len(isl.artics) > 0:
        world._step_articulations_substep_island(
            isl.artics,
            isl.coupled_slots,
            sub_h,
            r2s,
            sbodies,
            st.np_scratch,
            st.cand_slots,
            st.pair_ws,
            st.deferred_wakes,
        )
    if len(isl.cloths) > 0 or len(isl.ropes) > 0 or len(isl.tets) > 0:
        world._step_xpbd_substep_island(
            isl.cloths,
            isl.ropes,
            isl.tets,
            isl.coupled_slots,
            sub_h,
            sub_t,
            r2s,
            sbodies,
            st.colliders,
            st.env_slots,
            st.cand_slots,
        )


struct _XpbdSubstepCtx(Movable):
    var world_addr: Int
    var row_to_solver_addr: Int
    var pool_address: Int
    var islands_addr: Int
    var states_addr: Int
    var order_addr: Int
    var has_pair_isl: Bool

    def __init__(
        out self,
        world_addr: Int,
        row_to_solver_addr: Int,
        pool_address: Int = 0,
        islands_addr: Int = 0,
        states_addr: Int = 0,
        order_addr: Int = 0,
    ):
        self.world_addr = world_addr
        self.row_to_solver_addr = row_to_solver_addr
        self.pool_address = pool_address
        self.islands_addr = islands_addr
        self.states_addr = states_addr
        self.order_addr = order_addr
        self.has_pair_isl = False


def _world_xpbd_substep_hook(
    ctx_addr: Int, sbodies_addr: Int, h: Float32, sub_t: Float32, block: Int, n_blocks: Int
):
    """Outer-barrier-native `STAGE_SUBSTEP_HOOK` callback (#037).

    Eliminates nested `JobPool` submission inside the solver barrier:
    - `STAGE_HOOK_PRE` (`block == -1`): leader-only pre-substep setup before barrier release.
    - `block in 0..n_blocks-1`: disjoint LPT-ordered hook islands executed directly by the outer
      solver barrier worker team (`lead` + `help` threads), with zero nested pool starvation.
    - `STAGE_HOOK_POST` (`block == -2`): leader-only deterministic post-join wake & pair-cache drain.
    """
    ref ctx = Pointer[_XpbdSubstepCtx, origin=MutAnyOrigin](unsafe_from_address=ctx_addr)[unsafe_offset=0]
    ref world = Pointer[PhysicsWorld, origin=MutAnyOrigin](unsafe_from_address=ctx.world_addr)[unsafe_offset=0]
    ref r2s = Pointer[List[Int], origin=MutAnyOrigin](unsafe_from_address=ctx.row_to_solver_addr)[unsafe_offset=0]
    ref sbodies = Pointer[SolverBodies, origin=MutAnyOrigin](unsafe_from_address=sbodies_addr)[unsafe_offset=0]
    if ctx.islands_addr == 0 or ctx.states_addr == 0:
        if block != 0:
            return
        if len(world.articulations) > 0:
            world._step_articulations_substep_coupled(h, r2s, sbodies)
        if len(world.tear_cloths) > 0 or len(world.tear_ropes) > 0 or len(world.tet_meshes) > 0:
            world._step_xpbd_substep_coupled_all(h, sub_t, r2s, sbodies)
        return
    ref islands = Pointer[List[_SubstepHookIsland], origin=MutAnyOrigin](unsafe_from_address=ctx.islands_addr)[unsafe_offset=0]
    ref states = Pointer[List[_SubstepHookIslandState], origin=MutAnyOrigin](unsafe_from_address=ctx.states_addr)[unsafe_offset=0]
    var n_isl = len(islands)
    if n_isl == 0:
        return
    if block == STAGE_HOOK_PRE:
        if len(world.articulations) > 0 and h > Float32(1.0e-8):
            world._artic_substep_invocations += 1
            while len(world._artic_workspaces) < len(world.articulations):
                world._artic_workspaces.append(FeatherstoneWorkspace())
        ctx.has_pair_isl = False
        for k in range(n_isl):
            states[k].last_worker_slot = -1
            if len(islands[k].artics) >= 2:
                ctx.has_pair_isl = True
                states[k].pair_ws.warm_prev_keys = world._artic_pair_ws.warm_prev_keys.copy()
                states[k].pair_ws.warm_prev_imp = world._artic_pair_ws.warm_prev_imp.copy()
                states[k].pair_ws.warm_start_scale = world._artic_pair_ws.warm_start_scale
                states[k].pair_ws.warm_start_hits = 0
                states[k].pair_ws.pair_solve_count = 0
                states[k].pair_ws.pair_contacts_solved = 0
                states[k].pair_ws.begin_substep()
        if n_blocks > 1 and ctx.pool_address != 0 and not world.settings.force_serial:
            world._substep_hook_parallel_dispatches += 1
        return
    if block == STAGE_HOOK_POST:
        var seen_mask: UInt64 = 0
        var n_workers_used = 0
        for k in range(n_isl):
            var ws_id = states[k].last_worker_slot
            if ws_id >= 0 and ws_id < 64:
                var bit = UInt64(1) << UInt64(ws_id)
                if (seen_mask & bit) == 0:
                    seen_mask |= bit
                    n_workers_used += 1
        if n_workers_used > world._substep_hook_max_workers:
            world._substep_hook_max_workers = n_workers_used
        # Deterministic post-join drain of deferred sleeping-body impulses & pairwise warm-start cache
        for k in range(n_isl):
            ref dw = states[k].deferred_wakes
            for wi in range(len(dw)):
                world.wake(dw[wi].body_slot)
                world.apply_impulse_at(dw[wi].body_slot, dw[wi].impulse, dw[wi].point)
        if ctx.has_pair_isl:
            world._artic_pair_ws.begin_substep()
            for k in range(n_isl):
                if len(islands[k].artics) >= 2:
                    ref pw = states[k].pair_ws
                    var n_wc = min(len(pw.warm_cur_keys), len(pw.warm_cur_imp))
                    for wi in range(n_wc):
                        world._artic_pair_ws.warm_cur_keys.append(pw.warm_cur_keys[wi])
                        world._artic_pair_ws.warm_cur_imp.append(pw.warm_cur_imp[wi])
                    world._artic_pair_ws.warm_start_hits += pw.warm_start_hits
                    world._artic_pair_ws.pair_solve_count += pw.pair_solve_count
                    world._artic_pair_ws.pair_contacts_solved += pw.pair_contacts_solved
            world._artic_pair_ws.end_substep()
        return
    if n_blocks <= 1:
        if block == 0:
            for k in range(n_isl):
                _run_substep_hook_island_block(ctx, world, r2s, sbodies, islands, states, k, h, sub_t)
        return
    if block >= 0 and block < n_isl:
        _run_substep_hook_island_block(ctx, world, r2s, sbodies, islands, states, block, h, sub_t)


struct PhysicsWorld(Resource, Movable):
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.physics.PhysicsWorld")
    var bodies: List[RigidBody]
    var id_to_slot: List[Int]
    var split_broadphase: SplitBroadphaseBvh8
    var _body_batch_depth: Int
    var _body_batch_dirty: Bool
    var hulls: List[ConvexHull]
    var meshes: List[Bvh8MeshCollider]
    var heightfields: List[HeightfieldCollider]
    var compounds: List[CompoundShape]
    var joints: List[Joint]
    var six_dof_joints: List[SixDofMotorJoint]
    var sensors: List[Sensor]
    var sensor_inside_a: List[Int]
    var sensor_inside_b: List[Int]
    var triggers: List[TriggerVolume]
    var trigger_inside_a: List[Int]
    var trigger_inside_b: List[Int]
    var trigger_events: List[TriggerEvent]
    var kcc_proxies: List[KccTriggerProxy]
    var cache: ContactCache
    var islands: IslandSet
    var graph: ConstraintGraph
    var force_world: ForceWorld
    var events: List[PhysicsEvent]
    var settings: SolverSettings
    var gravity: Float32
    var water_enabled: Bool
    var water_level: Float32
    var water_use_waves: Bool
    var fluid_density: Float32
    var enable_sleeping: Bool
    var sleep_threshold_ticks: Int
    var time_s: Float32
    var tick: Int
    var next_body_id: Int
    var next_joint_id: Int
    var next_trigger_id: Int
    var cpus: List[Bool]
    var vehicles: List[WorldVehicle]
    var aero_bodies: List[AeroBodyEntry]
    var tear_cloths: List[TearableCloth]
    var tear_ropes: List[TearableGrappleRope]
    var tet_meshes: List[TetMesh]
    var articulations: List[FeatherstoneArticulation]
    var _artic_workspaces: List[FeatherstoneWorkspace]
    var _artic_pair_ws: ArticPairWorkspace
    var shallow_water: ShallowWaterGrid
    var shallow_water_enabled: Bool
    var wind_mirror: WindMirrorBuffer
    var aero_substeps: Int
    var speculative_contacts_generated: Int
    var last_solve_result: SolveResult
    var ragdolls: List[_HostedRagdoll]
    # Persisted per-tick solver & broadphase scratch + O(island) wake index
    var solver_bodies: SolverBodies
    var solver_workspace: SolverWorkspace
    var _bp_in: BroadphaseInput
    var _bp_topology_dirty: Bool
    var _bp_refit_ticks: Int
    var _island_head: Dict[Int, Int]
    var _island_next: List[Int]
    var _island_index_dirty: Bool
    var _step_raw_manifolds: List[ContactManifold]
    var _step_solver_manifolds: List[Manifold]
    var _step_row_to_solver: List[Int]
    var _step_awake_slots: List[Int]
    var _step_joint_anchor_needed: List[Bool]
    var _step_graph_keys: List[Int]
    var _step_graph_ra: List[Int]
    var _step_graph_rb: List[Int]
    var _step_j_rows: List[JointRow]
    var _step_s6_indices: List[Int]
    var _step_s6_sa: List[Int]
    var _step_s6_sb: List[Int]
    var _step_broken_s6: List[Int]
    var _step_manifold_touched: List[Bool]
    var _step_body_ids: List[Int]
    var _step_link_a: List[Int]
    var _step_link_b: List[Int]
    var _step_link_ra: List[Int]
    var _step_link_rb: List[Int]
    var _step_sleeping_ids: List[Int]
    var _step_ccd_pos_scale: List[Float32]
    var _step_ccd_grav_done: List[Bool]
    # Persisted zero-alloc narrowphase/broadphase scratch & cross-frame GJK vertex hints (#038)
    var _np_scratch: _WorldNarrowphaseScratch
    var _gjk_hints: Dict[Int, Int]
    var _step_bp_result: PairResult
    var _step_np_chunk_scratches: List[_WorldNarrowphaseScratch]
    var _step_np_chunk_manifolds: List[List[ContactManifold]]
    var _step_np_chunk_hints: List[List[Tuple[Int, Int]]]
    var _artic_substep_invocations: Int
    var last_substep_hook_islands: Int
    var _substep_hook_parallel_dispatches: Int
    var _substep_hook_max_workers: Int
    var last_xpbd_attach_count: Int
    # Cached tight+speculative AABBs for unchanged static/sleeping bodies
    var _bp_cache_lo: List[Vec3]
    var _bp_cache_hi: List[Vec3]
    var _bp_cache_pos: List[Vec3]
    var _bp_cache_rot: List[Quat]
    var _bp_cache_shape: List[Int]
    var _bp_cache_shape_idx: List[Int]
    var _bp_cache_half_extents: List[Vec3]
    var _bp_cache_radius: List[Float32]
    var _bp_cache_half_height: List[Float32]
    var _bp_cache_valid: List[Bool]
    var _bp_cache_hits: Int

    def __init__(out self, gravity: Float32 = 9.81):
        self.bodies = List[RigidBody]()
        self.id_to_slot = List[Int]()
        self.split_broadphase = SplitBroadphaseBvh8()
        self._body_batch_depth = 0
        self._body_batch_dirty = False
        self.hulls = List[ConvexHull]()
        self.meshes = List[Bvh8MeshCollider]()
        self.heightfields = List[HeightfieldCollider]()
        self.compounds = List[CompoundShape]()
        self.joints = List[Joint]()
        self.six_dof_joints = List[SixDofMotorJoint]()
        self.sensors = List[Sensor]()
        self.sensor_inside_a = List[Int]()
        self.sensor_inside_b = List[Int]()
        self.triggers = List[TriggerVolume]()
        self.trigger_inside_a = List[Int]()
        self.trigger_inside_b = List[Int]()
        self.trigger_events = List[TriggerEvent]()
        self.kcc_proxies = List[KccTriggerProxy]()
        self.cache = ContactCache()
        self.islands = IslandSet()
        self.graph = ConstraintGraph()
        self.force_world = ForceWorld()
        self.events = List[PhysicsEvent]()
        self.settings = SolverSettings()
        self.gravity = gravity
        self.water_enabled = False
        self.water_level = NO_WATER
        self.water_use_waves = True
        self.fluid_density = RHO_SEAWATER_SI
        self.enable_sleeping = True
        self.sleep_threshold_ticks = SLEEP_TICKS_DEFAULT
        self.time_s = 0.0
        self.tick = 0
        self.next_body_id = 1
        self.next_joint_id = 1
        self.next_trigger_id = 1
        self.cpus = ccd_cpus()
        self.vehicles = List[WorldVehicle]()
        self.aero_bodies = List[AeroBodyEntry]()
        self.tear_cloths = List[TearableCloth]()
        self.tear_ropes = List[TearableGrappleRope]()
        self.tet_meshes = List[TetMesh]()
        self.articulations = List[FeatherstoneArticulation]()
        self._artic_workspaces = List[FeatherstoneWorkspace]()
        self._artic_pair_ws = ArticPairWorkspace()
        self.shallow_water = ShallowWaterGrid(16, 16, 1.0, -8.0, -8.0, 0.0, 3.0)
        self.shallow_water_enabled = False
        self.wind_mirror = WindMirrorBuffer()
        self.aero_substeps = 4
        self.speculative_contacts_generated = 0
        self.last_solve_result = SolveResult()
        self.ragdolls = List[_HostedRagdoll]()
        self.solver_bodies = SolverBodies()
        self.solver_workspace = SolverWorkspace()
        self._bp_in = BroadphaseInput()
        self._bp_topology_dirty = True
        self._bp_refit_ticks = 0
        self._island_head = Dict[Int, Int]()
        self._island_next = List[Int]()
        self._island_index_dirty = True
        self._step_raw_manifolds = List[ContactManifold]()
        self._step_solver_manifolds = List[Manifold]()
        self._step_row_to_solver = List[Int]()
        self._step_awake_slots = List[Int]()
        self._step_joint_anchor_needed = List[Bool]()
        self._step_graph_keys = List[Int]()
        self._step_graph_ra = List[Int]()
        self._step_graph_rb = List[Int]()
        self._step_j_rows = List[JointRow]()
        self._step_s6_indices = List[Int]()
        self._step_s6_sa = List[Int]()
        self._step_s6_sb = List[Int]()
        self._step_broken_s6 = List[Int]()
        self._step_manifold_touched = List[Bool]()
        self._step_body_ids = List[Int]()
        self._step_link_a = List[Int]()
        self._step_link_b = List[Int]()
        self._step_link_ra = List[Int]()
        self._step_link_rb = List[Int]()
        self._step_sleeping_ids = List[Int]()
        self._step_ccd_pos_scale = List[Float32]()
        self._step_ccd_grav_done = List[Bool]()
        self._np_scratch = _WorldNarrowphaseScratch()
        self._gjk_hints = Dict[Int, Int]()
        self._step_bp_result = PairResult()
        self._step_np_chunk_scratches = List[_WorldNarrowphaseScratch]()
        self._step_np_chunk_manifolds = List[List[ContactManifold]]()
        self._step_np_chunk_hints = List[List[Tuple[Int, Int]]]()
        self._artic_substep_invocations = 0
        self.last_substep_hook_islands = 0
        self._substep_hook_parallel_dispatches = 0
        self._substep_hook_max_workers = 0
        self.last_xpbd_attach_count = 0
        self._bp_cache_lo = List[Vec3]()
        self._bp_cache_hi = List[Vec3]()
        self._bp_cache_pos = List[Vec3]()
        self._bp_cache_rot = List[Quat]()
        self._bp_cache_shape = List[Int]()
        self._bp_cache_shape_idx = List[Int]()
        self._bp_cache_half_extents = List[Vec3]()
        self._bp_cache_radius = List[Float32]()
        self._bp_cache_half_height = List[Float32]()
        self._bp_cache_valid = List[Bool]()
        self._bp_cache_hits = 0

    @always_inline
    def _set_id_slot(mut self, id: Int, slot: Int):
        if id < 0:
            return
        if id >= len(self.id_to_slot):
            self.id_to_slot.resize(max(id + 1, len(self.id_to_slot) * 2 + 16), -1)
        self.id_to_slot[id] = slot

    def _rebuild_id_to_slot(mut self):
        var max_id = self.next_body_id
        for i in range(len(self.bodies)):
            if self.bodies[i].id >= max_id:
                max_id = self.bodies[i].id + 1
        self.id_to_slot = List[Int](length=max(16, max_id + 1), fill=-1)
        for i in range(len(self.bodies)):
            var bid = self.bodies[i].id
            if bid >= 0:
                self.id_to_slot[bid] = i

    def begin_body_batch(mut self):
        """Group body edits before the next query or simulation step. Batches may nest."""
        self._body_batch_depth += 1

    def end_body_batch(mut self):
        """Publish the updated query tree after the outermost group of body edits."""
        if self._body_batch_depth == 0:
            return
        self._body_batch_depth -= 1
        if self._body_batch_depth == 0 and self._body_batch_dirty:
            self._body_batch_dirty = False
            self.rebuild_broadphase()

    def invalidate_bp_cache(mut self, slot: Int = -1):
        """Invalidates cached broadphase AABBs for one body slot or all bodies (`slot < 0`)."""
        if slot < 0:
            self._bp_cache_valid.clear()
        elif slot < len(self._bp_cache_valid):
            self._bp_cache_valid[slot] = False

    def rebuild_broadphase(mut self):
        """Rebuilds sole unified `split_broadphase` static/dynamic 8-wide SAH BVH over all active bodies."""
        self._bp_cache_valid.clear()
        if self._body_batch_depth > 0:
            self._body_batch_dirty = True
            return
        self._bp_topology_dirty = False
        self._bp_refit_ticks = 0
        var n_rows = len(self.bodies)
        for r in range(n_rows):
            ref b = self.bodies[r]
            if not b.active:
                if r < len(self.split_broadphase.live) and self.split_broadphase.live[r]:
                    if self.split_broadphase.is_static[r]:
                        self.split_broadphase.remove_static(r)
                    else:
                        self.split_broadphase.remove_dynamic(r)
                continue
            var tb = b.tight_aabb_full(self.hulls, self.meshes, self.heightfields, self.compounds)
            var is_sta = b.is_static and b.motion_mode != BODY_MOTION_KINEMATIC
            if is_sta:
                self.split_broadphase.insert_static(r, tb[0], tb[1], b.filter)
            else:
                self.split_broadphase.insert_dynamic(r, tb[0], tb[1], b.awake, b.filter)
        for r in range(n_rows, len(self.split_broadphase.live)):
            if self.split_broadphase.live[r]:
                if self.split_broadphase.is_static[r]:
                    self.split_broadphase.remove_static(r)
                else:
                    self.split_broadphase.remove_dynamic(r)
        self.split_broadphase.ensure_built()

    def _refit_broadphase(mut self):
        """Incrementally refits awake dynamic leaves in `split_broadphase` to post-integration tight bounds."""
        for r in range(len(self.bodies)):
            ref b = self.bodies[r]
            if not b.active:
                continue
            if b.is_static and b.motion_mode != BODY_MOTION_KINEMATIC:
                continue
            var tb = b.tight_aabb_full(self.hulls, self.meshes, self.heightfields, self.compounds)
            self.split_broadphase.update_dynamic(r, tb[0], tb[1], b.awake, b.filter)
        self.split_broadphase.ensure_built()

    def _insert_broadphase_leaf_fast(mut self, slot: Int):
        """O(log N) incremental leaf insert into `split_broadphase` (rebuilding only on full node)."""
        ref b = self.bodies[slot]
        if not b.active:
            return
        var tb = b.tight_aabb_full(self.hulls, self.meshes, self.heightfields, self.compounds)
        var is_sta = b.is_static and b.motion_mode != BODY_MOTION_KINEMATIC
        if is_sta:
            self.split_broadphase.insert_static(slot, tb[0], tb[1], b.filter)
        else:
            self.split_broadphase.insert_dynamic(slot, tb[0], tb[1], b.awake, b.filter)
        self.split_broadphase.ensure_built()

    def _register_body(mut self, var body: RigidBody) -> Int:
        var slot = len(self.bodies)
        var bid = body.id
        var is_dyn = (body.motion_mode == BODY_MOTION_DYNAMIC) and (not body.is_static)
        self.bodies.append(body^)
        self._set_id_slot(bid, slot)
        self.islands.ensure_rows(slot + 1)
        if is_dyn:
            self.islands.set_single(slot, bid)
        else:
            self.islands.drop(slot)
        self._island_index_dirty = True
        self._bp_topology_dirty = True
        if self._body_batch_depth > 0:
            self._body_batch_dirty = True
        else:
            self._insert_broadphase_leaf_fast(slot)
        return slot

    def remove_body(mut self, slot: Int):
        """Deactivates `slot` in O(1); `find_slot_by_id` returns `-1` while `find_slot_by_id_any` resolves the resident slot until `swap_remove_body`."""
        if slot < 0 or slot >= len(self.bodies):
            return
        var bid = self.bodies[slot].id
        self.bodies[slot].active = False
        self.bodies[slot].awake = False
        for ji in range(len(self.joints)):
            if self.joints[ji].body_a == bid or self.joints[ji].body_b == bid:
                self.joints[ji].broken = True
        for si in range(len(self.six_dof_joints)):
            if self.six_dof_joints[si].body_a == bid or self.six_dof_joints[si].body_b == bid:
                self.six_dof_joints[si].broken = True
        self.islands.drop(slot)
        self._island_index_dirty = True
        self._bp_topology_dirty = True
        self.rebuild_broadphase()

    def swap_remove_body(mut self, slot: Int):
        """Swap-removes `slot` with the final slot in O(1), maintaining `id_to_slot`."""
        var last = len(self.bodies) - 1
        if slot < 0 or slot > last:
            return
        var removed_id = self.bodies[slot].id
        if removed_id >= 0 and removed_id < len(self.id_to_slot):
            self.id_to_slot[removed_id] = -1
        if slot < last:
            var moved = self.bodies.pop()
            var moved_id = moved.id
            self.bodies[slot] = moved^
            self._set_id_slot(moved_id, slot)
            if last < len(self.islands.label):
                self.islands.label[slot] = self.islands.label[last]
                _ = self.islands.label.pop()
        else:
            _ = self.bodies.pop()
            if last < len(self.islands.label):
                _ = self.islands.label.pop()
        self.invalidate_bp_cache()
        self._island_index_dirty = True
        self._bp_topology_dirty = True
        self.rebuild_broadphase()

    def set_body_motion_mode(mut self, slot: Int, mode: UInt8, dynamic_mass: Float32 = -1.0):
        if slot < 0 or slot >= len(self.bodies):
            return
        self.bodies[slot].set_motion_mode(mode, dynamic_mass)
        if mode == BODY_MOTION_DYNAMIC and self.bodies[slot].active:
            self.islands.set_single(slot, self.bodies[slot].id)
        else:
            self.islands.drop(slot)
        self.invalidate_bp_cache(slot)
        self._island_index_dirty = True
        self._bp_topology_dirty = True
        self.rebuild_broadphase()

    def set_body_half_extents(mut self, slot: Int, half_extents: Vec3):
        """Resizes a box body's half-extents and invalidates its cached broadphase AABB."""
        if slot < 0 or slot >= len(self.bodies):
            return
        var he = Vec3(
            max(Float32(0.01), half_extents.x) if isfinite(half_extents.x) else Float32(0.5),
            max(Float32(0.01), half_extents.y) if isfinite(half_extents.y) else Float32(0.5),
            max(Float32(0.01), half_extents.z) if isfinite(half_extents.z) else Float32(0.5),
        )
        self.bodies[slot].half_extents = he
        var raw_rad = he.length()
        self.bodies[slot].radius = raw_rad if isfinite(raw_rad) else Float32(1.0)
        self.invalidate_bp_cache(slot)
        self._bp_topology_dirty = True
        self.rebuild_broadphase()

    def set_body_radius(mut self, slot: Int, radius: Float32):
        """Resizes a sphere/capsule body's radius and invalidates its cached broadphase AABB."""
        if slot < 0 or slot >= len(self.bodies):
            return
        var safe_r = max(Float32(0.01), radius) if isfinite(radius) else Float32(0.5)
        self.bodies[slot].radius = safe_r
        if self.bodies[slot].shape == BODY_SHAPE_SPHERE:
            self.bodies[slot].half_extents = Vec3(safe_r, safe_r, safe_r)
        elif self.bodies[slot].shape == BODY_SHAPE_CAPSULE:
            self.bodies[slot].half_extents = Vec3(safe_r, self.bodies[slot].half_height + safe_r, safe_r)
        self.invalidate_bp_cache(slot)
        self._bp_topology_dirty = True
        self.rebuild_broadphase()

    def set_body_capsule_size(mut self, slot: Int, radius: Float32, half_height: Float32):
        """Resizes a capsule body's `(radius, half_height)` and invalidates its cached broadphase AABB."""
        if slot < 0 or slot >= len(self.bodies):
            return
        var safe_r = max(Float32(0.01), radius) if isfinite(radius) else Float32(0.5)
        var safe_hh = max(Float32(0.0), half_height) if isfinite(half_height) else Float32(0.5)
        self.bodies[slot].radius = safe_r
        self.bodies[slot].half_height = safe_hh
        self.bodies[slot].half_extents = Vec3(safe_r, safe_hh + safe_r, safe_r)
        self.invalidate_bp_cache(slot)
        self._bp_topology_dirty = True
        self.rebuild_broadphase()

    @staticmethod
    @always_inline
    def _fin_f32(v: Float32, fallback: Float32 = 0.0) -> Float32:
        return v if isfinite(v) else fallback

    @staticmethod
    @always_inline
    def _fin_vec3(v: Vec3, fallback: Vec3 = Vec3()) -> Vec3:
        return Vec3(
            v.x if isfinite(v.x) else fallback.x,
            v.y if isfinite(v.y) else fallback.y,
            v.z if isfinite(v.z) else fallback.z,
        )

    @staticmethod
    @always_inline
    def _fin_quat(q: Quat) -> Quat:
        if not (isfinite(q.x) and isfinite(q.y) and isfinite(q.z) and isfinite(q.w)):
            return Quat()
        var n = q.normalized()
        if not (isfinite(n.x) and isfinite(n.y) and isfinite(n.z) and isfinite(n.w)):
            return Quat()
        return n

    def add_sphere(
        mut self,
        pos: Vec3,
        radius: Float32,
        mass: Float32,
        rot: Quat = Quat(),
        friction: Float32 = 0.6,
        restitution: Float32 = 0.1,
        filter: CollisionFilter = CollisionFilter(),
    ) -> Int:
        var b = RigidBody(self.next_body_id)
        self.next_body_id += 1
        b.shape = BODY_SHAPE_SPHERE
        var safe_r = max(Float32(0.01), radius) if isfinite(radius) else Float32(0.5)
        b.radius = safe_r
        b.half_extents = Vec3(b.radius, b.radius, b.radius)
        b.pos = Self._fin_vec3(pos)
        b.rot = Self._fin_quat(rot)
        b.friction = max(Float32(0.0), Self._fin_f32(friction, Float32(0.6)))
        b.restitution = max(Float32(0.0), min(Float32(1.0), Self._fin_f32(restitution, Float32(0.1))))
        b.filter = filter
        if not isfinite(mass) or mass <= Float32(0.0):
            b.mass = 0.0
            b.inv_mass = 0.0
            b.local_inertia = Vec3()
            b.is_static = True
            b.motion_mode = BODY_MOTION_STATIC
            b.awake = False
            if filter == CollisionFilter():
                b.filter = CollisionFilter(CAT_STATIC, CAT_ALL, 0)
        else:
            b.mass = mass
            b.inv_mass = Float32(1.0) / mass
            b.motion_mode = BODY_MOTION_DYNAMIC
            b.local_inertia = compute_shape_inertia(BODY_SHAPE_SPHERE, mass, b.radius, 0.0, b.half_extents)
            b.wind_area_over_mass = (Float32(3.14159265) * b.radius * b.radius) / mass
        return self._register_body(b^)

    def add_capsule(
        mut self,
        pos: Vec3,
        radius: Float32,
        half_height: Float32,
        mass: Float32,
        rot: Quat = Quat(),
        friction: Float32 = 0.6,
        restitution: Float32 = 0.1,
        filter: CollisionFilter = CollisionFilter(),
    ) -> Int:
        var b = RigidBody(self.next_body_id)
        self.next_body_id += 1
        b.shape = BODY_SHAPE_CAPSULE
        b.radius = max(Float32(0.01), radius) if isfinite(radius) else Float32(0.5)
        b.half_height = max(Float32(0.0), half_height) if isfinite(half_height) else Float32(0.5)
        b.half_extents = Vec3(b.radius, b.half_height + b.radius, b.radius)
        b.pos = Self._fin_vec3(pos)
        b.rot = Self._fin_quat(rot)
        b.friction = max(Float32(0.0), Self._fin_f32(friction, Float32(0.6)))
        b.restitution = max(Float32(0.0), min(Float32(1.0), Self._fin_f32(restitution, Float32(0.1))))
        b.filter = filter
        if not isfinite(mass) or mass <= Float32(0.0):
            b.mass = 0.0
            b.inv_mass = 0.0
            b.local_inertia = Vec3()
            b.is_static = True
            b.motion_mode = BODY_MOTION_STATIC
            b.awake = False
            if filter == CollisionFilter():
                b.filter = CollisionFilter(CAT_STATIC, CAT_ALL, 0)
        else:
            b.mass = mass
            b.inv_mass = Float32(1.0) / mass
            b.motion_mode = BODY_MOTION_DYNAMIC
            b.local_inertia = compute_shape_inertia(BODY_SHAPE_CAPSULE, mass, b.radius, b.half_height, b.half_extents)
            b.wind_area_over_mass = (Float32(2.0) * b.radius * (Float32(2.0) * b.half_height + Float32(2.0) * b.radius)) / mass
        return self._register_body(b^)

    def add_box(
        mut self,
        pos: Vec3,
        half_extents: Vec3,
        mass: Float32,
        rot: Quat = Quat(),
        friction: Float32 = 0.6,
        restitution: Float32 = 0.1,
        filter: CollisionFilter = CollisionFilter(),
    ) -> Int:
        var b = RigidBody(self.next_body_id)
        self.next_body_id += 1
        b.shape = BODY_SHAPE_BOX
        b.half_extents = Vec3(
            max(Float32(0.01), half_extents.x) if isfinite(half_extents.x) else Float32(0.5),
            max(Float32(0.01), half_extents.y) if isfinite(half_extents.y) else Float32(0.5),
            max(Float32(0.01), half_extents.z) if isfinite(half_extents.z) else Float32(0.5),
        )
        var raw_rad = b.half_extents.length()
        b.radius = raw_rad if isfinite(raw_rad) else Float32(1.0)
        b.pos = Self._fin_vec3(pos)
        b.rot = Self._fin_quat(rot)
        b.friction = max(Float32(0.0), Self._fin_f32(friction, Float32(0.6)))
        b.restitution = max(Float32(0.0), min(Float32(1.0), Self._fin_f32(restitution, Float32(0.1))))
        b.filter = filter
        if not isfinite(mass) or mass <= Float32(0.0):
            b.mass = 0.0
            b.inv_mass = 0.0
            b.local_inertia = Vec3()
            b.is_static = True
            b.motion_mode = BODY_MOTION_STATIC
            b.awake = False
            if filter == CollisionFilter():
                b.filter = CollisionFilter(CAT_STATIC, CAT_ALL, 0)
        else:
            b.mass = mass
            b.inv_mass = Float32(1.0) / mass
            b.motion_mode = BODY_MOTION_DYNAMIC
            b.local_inertia = compute_shape_inertia(BODY_SHAPE_BOX, mass, 0.0, 0.0, b.half_extents)
            var area = Float32(4.0) * (
                b.half_extents.x * b.half_extents.y
                + b.half_extents.y * b.half_extents.z
                + b.half_extents.z * b.half_extents.x
            ) * Float32(1.0 / 3.0)
            b.wind_area_over_mass = area / mass
        return self._register_body(b^)

    def add_kinematic_box(
        mut self,
        pos: Vec3,
        half_extents: Vec3,
        rot: Quat = Quat(),
        linear_vel: Vec3 = Vec3(),
        angular_vel: Vec3 = Vec3(),
        friction: Float32 = 0.8,
        restitution: Float32 = 0.0,
        filter: CollisionFilter = CollisionFilter(CAT_STATIC, CAT_ALL, 0),
    ) -> Int:
        var slot = self.add_box(pos, half_extents, 0.0, rot, friction, restitution, filter)
        self.bodies[slot].set_motion_mode(BODY_MOTION_KINEMATIC)
        self.bodies[slot].linear_vel = Self._fin_vec3(linear_vel)
        self.bodies[slot].angular_vel = Self._fin_vec3(angular_vel)
        return slot

    def add_convex_hull(
        mut self,
        pos: Vec3,
        hull: ConvexHull,
        mass: Float32,
        rot: Quat = Quat(),
        friction: Float32 = 0.6,
        restitution: Float32 = 0.1,
        filter: CollisionFilter = CollisionFilter(),
    ) -> Int:
        var h_idx = len(self.hulls)
        self.hulls.append(hull.copy())
        var he = Self._fin_vec3(_hull_half_extents(hull), Vec3(0.5, 0.5, 0.5))
        var b = RigidBody(self.next_body_id)
        self.next_body_id += 1
        b.shape = BODY_SHAPE_CONVEX_HULL
        b.shape_index = h_idx
        b.half_extents = he
        var raw_rad = he.length()
        b.radius = raw_rad if isfinite(raw_rad) else Float32(1.0)
        b.pos = Self._fin_vec3(pos)
        b.rot = Self._fin_quat(rot)
        b.friction = max(Float32(0.0), Self._fin_f32(friction, Float32(0.6)))
        b.restitution = max(Float32(0.0), min(Float32(1.0), Self._fin_f32(restitution, Float32(0.1))))
        b.filter = filter
        if not isfinite(mass) or mass <= Float32(0.0):
            b.mass = 0.0
            b.inv_mass = 0.0
            b.local_inertia = Vec3()
            b.is_static = True
            b.motion_mode = BODY_MOTION_STATIC
            b.awake = False
            if filter == CollisionFilter():
                b.filter = CollisionFilter(CAT_STATIC, CAT_ALL, 0)
        else:
            b.mass = mass
            b.inv_mass = Float32(1.0) / mass
            b.motion_mode = BODY_MOTION_DYNAMIC
            var pi = _hull_poly_inertia(hull, mass)
            if pi[0]:
                b.local_com = pi[1]
                b.local_inertia = pi[2]
                b.inertia_rot = pi[3]
            else:
                b.local_inertia = compute_shape_inertia(BODY_SHAPE_BOX, mass, 0.0, 0.0, he)
            b.wind_area_over_mass = (Float32(4.0) * he.x * he.y) / mass
        return self._register_body(b^)

    @staticmethod
    def _set_mesh_bounds(mut b: RigidBody, bvh: Bvh8MeshCollider):
        if len(bvh.triangles) > 0:
            var mlo = Vec3(1.0e30, 1.0e30, 1.0e30)
            var mhi = Vec3(-1.0e30, -1.0e30, -1.0e30)
            if bvh.root_node >= 0 and bvh.root_node < len(bvh.nodes):
                ref rn = bvh.nodes[bvh.root_node]
                comptime for c in range(8):
                    if rn.child_indices[c] != 0 or rn.child_counts[c] != 0:
                        mlo.x = min(mlo.x, rn.min_x[c]); mlo.y = min(mlo.y, rn.min_y[c]); mlo.z = min(mlo.z, rn.min_z[c])
                        mhi.x = max(mhi.x, rn.max_x[c]); mhi.y = max(mhi.y, rn.max_y[c]); mhi.z = max(mhi.z, rn.max_z[c])
            else:
                for ti in range(len(bvh.triangles)):
                    var tb = bvh.triangles[ti].bounds()
                    mlo.x = min(mlo.x, tb[0].x); mlo.y = min(mlo.y, tb[0].y); mlo.z = min(mlo.z, tb[0].z)
                    mhi.x = max(mhi.x, tb[1].x); mhi.y = max(mhi.y, tb[1].y); mhi.z = max(mhi.z, tb[1].z)
            b.half_extents = Vec3(
                max(Float32(1.0e-3), (mhi.x - mlo.x) * Float32(0.5)),
                max(Float32(1.0e-3), (mhi.y - mlo.y) * Float32(0.5)),
                max(Float32(1.0e-3), (mhi.z - mlo.z) * Float32(0.5)),
            )
            b.radius = Vec3(
                max(abs(mlo.x), abs(mhi.x)),
                max(abs(mlo.y), abs(mhi.y)),
                max(abs(mlo.z), abs(mhi.z)),
            ).length()

    @staticmethod
    def _set_heightfield_bounds(mut b: RigidBody, hf: HeightfieldCollider):
        var hb = hf.bounds()
        b.half_extents = Vec3(
            max(Float32(1.0e-3), (hb[1].x - hb[0].x) * Float32(0.5)),
            max(Float32(1.0e-3), (hb[1].y - hb[0].y) * Float32(0.5)),
            max(Float32(1.0e-3), (hb[1].z - hb[0].z) * Float32(0.5)),
        )
        b.radius = Vec3(
            max(abs(hb[0].x), abs(hb[1].x)),
            max(abs(hb[0].y), abs(hb[1].y)),
            max(abs(hb[0].z), abs(hb[1].z)),
        ).length()

    def add_static_mesh(
        mut self,
        bvh: Bvh8MeshCollider,
        pos: Vec3 = Vec3(),
        rot: Quat = Quat(),
        friction: Float32 = 0.8,
        restitution: Float32 = 0.0,
        filter: CollisionFilter = CollisionFilter(CAT_TERRAIN, CAT_ALL, 0),
    ) -> Int:
        var m_idx = len(self.meshes)
        self.meshes.append(bvh.copy())
        var b = RigidBody(self.next_body_id)
        self.next_body_id += 1
        b.shape = BODY_SHAPE_MESH_BVH8
        b.shape_index = m_idx
        b.pos = Self._fin_vec3(pos)
        b.rot = Self._fin_quat(rot)
        b.mass = 0.0
        b.inv_mass = 0.0
        b.local_inertia = Vec3()
        b.friction = max(Float32(0.0), Self._fin_f32(friction, Float32(0.8)))
        b.restitution = max(Float32(0.0), min(Float32(1.0), Self._fin_f32(restitution, Float32(0.0))))
        b.filter = filter
        b.is_static = True
        b.motion_mode = BODY_MOTION_STATIC
        b.awake = False
        Self._set_mesh_bounds(b, bvh)
        return self._register_body(b^)

    def add_heightfield(
        mut self,
        hf: HeightfieldCollider,
        pos: Vec3 = Vec3(),
        rot: Quat = Quat(),
        friction: Float32 = 0.85,
        restitution: Float32 = 0.05,
        filter: CollisionFilter = CollisionFilter(CAT_TERRAIN, CAT_ALL, 0),
    ) -> Int:
        var hf_idx = len(self.heightfields)
        self.heightfields.append(hf.copy())
        var b = RigidBody(self.next_body_id)
        self.next_body_id += 1
        b.shape = BODY_SHAPE_HEIGHTFIELD
        b.shape_index = hf_idx
        b.pos = Self._fin_vec3(pos)
        b.rot = Self._fin_quat(rot)
        b.mass = 0.0
        b.inv_mass = 0.0
        b.local_inertia = Vec3()
        b.friction = max(Float32(0.0), Self._fin_f32(friction, Float32(0.85)))
        b.restitution = max(Float32(0.0), min(Float32(1.0), Self._fin_f32(restitution, Float32(0.05))))
        b.filter = filter
        b.is_static = True
        b.motion_mode = BODY_MOTION_STATIC
        b.awake = False
        Self._set_heightfield_bounds(b, hf)
        return self._register_body(b^)

    def add_compound(
        mut self,
        pos: Vec3,
        compound: CompoundShape,
        mass: Float32,
        rot: Quat = Quat(),
        friction: Float32 = 0.6,
        restitution: Float32 = 0.1,
        filter: CollisionFilter = CollisionFilter(),
    ) -> Int:
        var c_idx = len(self.compounds)
        self.compounds.append(compound.copy())
        var aabb0 = compound.tight_aabb(Vec3(), Quat())
        var he = Self._fin_vec3((aabb0[1] - aabb0[0]) * Float32(0.5), Vec3(0.5, 0.5, 0.5))
        var b = RigidBody(self.next_body_id)
        self.next_body_id += 1
        b.shape = BODY_SHAPE_COMPOUND
        b.shape_index = c_idx
        b.half_extents = Vec3(max(Float32(0.02), he.x), max(Float32(0.02), he.y), max(Float32(0.02), he.z))
        var raw_rad = b.half_extents.length()
        b.radius = raw_rad if isfinite(raw_rad) else Float32(1.0)
        b.pos = Self._fin_vec3(pos)
        b.rot = Self._fin_quat(rot)
        b.friction = max(Float32(0.0), Self._fin_f32(friction, Float32(0.6)))
        b.restitution = max(Float32(0.0), min(Float32(1.0), Self._fin_f32(restitution, Float32(0.1))))
        b.filter = filter
        if not isfinite(mass) or mass <= Float32(0.0):
            b.mass = 0.0
            b.inv_mass = 0.0
            b.local_inertia = Vec3()
            b.is_static = True
            b.motion_mode = BODY_MOTION_STATIC
            b.awake = False
            if filter == CollisionFilter():
                b.filter = CollisionFilter(CAT_STATIC, CAT_ALL, 0)
        else:
            b.mass = mass
            b.inv_mass = Float32(1.0) / mass
            b.motion_mode = BODY_MOTION_DYNAMIC
            var mp = compound.compute_mass_properties(Float32(1.0))
            if mp[0] > Float32(1.0e-6):
                var scale_m = Float64(mass) / Float64(mp[0])
                var diag = _diagonalize_inertia(
                    Float64(mp[2].xx) * scale_m,
                    Float64(mp[2].yy) * scale_m,
                    Float64(mp[2].zz) * scale_m,
                    Float64(mp[2].xy) * scale_m,
                    Float64(mp[2].xz) * scale_m,
                    Float64(mp[2].yz) * scale_m,
                )
                b.local_com = mp[1]
                b.local_inertia = diag[0]
                b.inertia_rot = diag[1]
            else:
                b.local_inertia = compute_shape_inertia(BODY_SHAPE_BOX, mass, 0.0, 0.0, b.half_extents)
            b.wind_area_over_mass = (Float32(4.0) * b.half_extents.x * b.half_extents.y) / mass
        return self._register_body(b^)

    def add_six_dof_joint(mut self, var j: SixDofMotorJoint) -> Int:
        var idx = len(self.six_dof_joints)
        if j.id <= 0:
            j.id = self.next_joint_id
            self.next_joint_id += 1
        var sa = self.find_slot_by_id(j.body_a) if j.body_a != JOINT_WORLD else -1
        var sb = self.find_slot_by_id(j.body_b)
        if sa >= 0:
            ref ba = self.bodies[sa]
            if ba.local_com.length_squared() > Float32(1.0e-12) or (
                abs(ba.inertia_rot.x) + abs(ba.inertia_rot.y) + abs(ba.inertia_rot.z) > Float32(1.0e-7)
            ):
                var inv_ir = ba.inertia_rot.conjugate()
                j.local_anchor_a = inv_ir.rotate(j.local_anchor_a - ba.local_com)
                j.local_frame_a = quat_product(inv_ir, j.local_frame_a).normalized()
            self.wake(sa)
        if sb >= 0:
            ref bb = self.bodies[sb]
            if bb.local_com.length_squared() > Float32(1.0e-12) or (
                abs(bb.inertia_rot.x) + abs(bb.inertia_rot.y) + abs(bb.inertia_rot.z) > Float32(1.0e-7)
            ):
                var inv_ir = bb.inertia_rot.conjugate()
                j.local_anchor_b = inv_ir.rotate(j.local_anchor_b - bb.local_com)
                j.local_frame_b = quat_product(inv_ir, j.local_frame_b).normalized()
            self.wake(sb)
        self.six_dof_joints.append(j^)
        return idx

    def add_sensor(mut self, sensor: Sensor):
        self.sensors.append(sensor)

    def add_trigger(mut self, var trigger: TriggerVolume) -> Int:
        if trigger.id <= 0:
            trigger.id = self.next_trigger_id
            self.next_trigger_id += 1
        elif trigger.id >= self.next_trigger_id:
            self.next_trigger_id = trigger.id + 1
        var idx = len(self.triggers)
        self.triggers.append(trigger^)
        return idx

    def register_kcc_proxy(
        mut self,
        pos: Vec3,
        radius: Float32,
        half_height: Float32,
        up: Vec3 = Vec3(0.0, 1.0, 0.0),
        filter: CollisionFilter = CollisionFilter(CAT_DEBRIS, CAT_ALL, 0),
        active: Bool = True,
        owner_key: UInt64 = 0,
    ) -> Int:
        var pid = self.next_body_id
        self.next_body_id += 1
        self.kcc_proxies.append(KccTriggerProxy(pid, pos, up, radius, half_height, filter, active, owner_key))
        return pid

    def find_kcc_proxy_slot(self, id: Int) -> Int:
        for i in range(len(self.kcc_proxies)):
            if self.kcc_proxies[i].id == id:
                return i
        return -1

    def find_kcc_proxy_by_owner(self, owner_key: UInt64) -> Int:
        if owner_key == 0:
            return -1
        for i in range(len(self.kcc_proxies)):
            if self.kcc_proxies[i].owner_key == owner_key:
                return self.kcc_proxies[i].id
        return -1

    def update_kcc_proxy(mut self, id: Int, pos: Vec3, active: Bool = True) -> Bool:
        var slot = self.find_kcc_proxy_slot(id)
        if slot < 0:
            return False
        if isfinite(pos.x) and isfinite(pos.y) and isfinite(pos.z):
            self.kcc_proxies[slot].pos = pos
        self.kcc_proxies[slot].active = active
        return True

    def sync_kcc_proxy(
        mut self,
        id: Int,
        pos: Vec3,
        radius: Float32,
        half_height: Float32,
        up: Vec3,
        filter: CollisionFilter,
        active: Bool,
    ) -> Bool:
        var slot = self.find_kcc_proxy_slot(id)
        if slot < 0:
            return False
        ref kp = self.kcc_proxies[slot]
        if isfinite(pos.x) and isfinite(pos.y) and isfinite(pos.z):
            kp.pos = pos
        var up_ok = isfinite(up.x) and isfinite(up.y) and isfinite(up.z)
        var ul2 = up.length_squared() if up_ok else Float32(0.0)
        kp.up = (up * (Float32(1.0) / sqrt(ul2))) if ul2 > Float32(1.0e-12) else Vec3(0.0, 1.0, 0.0)
        kp.radius = max(Float32(0.01), radius) if isfinite(radius) else Float32(0.35)
        kp.half_height = max(Float32(0.0), half_height) if isfinite(half_height) else Float32(0.55)
        kp.filter = filter
        kp.active = active
        return True

    def unregister_kcc_proxy(mut self, id: Int):
        var slot = self.find_kcc_proxy_slot(id)
        if slot < 0:
            return
        var last = len(self.kcc_proxies) - 1
        if slot < last:
            self.kcc_proxies[slot] = self.kcc_proxies[last]
        _ = self.kcc_proxies.pop()

    def set_water(mut self, level: Float32, use_waves: Bool = True, fluid_density: Float32 = RHO_SEAWATER_SI):
        self.water_enabled = level > NO_WATER + Float32(1.0)
        self.water_level = level
        self.water_use_waves = use_waves
        self.fluid_density = fluid_density

    # =========================================================================
    # F10: Two-Way VehicleChassis Integration
    # =========================================================================

    def add_vehicle(
        mut self,
        var chassis: VehicleChassis,
        chassis_half_extents: Vec3 = Vec3(),
        wheel_filter: CollisionFilter = CollisionFilter(CAT_ALL, CAT_ALL, 0),
        body_filter: CollisionFilter = CollisionFilter(),
        friction: Float32 = 0.4,
        restitution: Float32 = 0.1,
    ) -> Int:
        var he = chassis_half_extents
        if he.length_squared() <= Float32(1.0e-8):
            if len(chassis.wheels) > 0:
                var max_x = Float32(0.5)
                var max_z = Float32(1.0)
                var min_hub_y = Float32(0.0)
                for wi in range(len(chassis.wheels)):
                    ref w = chassis.wheels[wi]
                    max_x = max(max_x, abs(w.offset.x) + w.width * Float32(0.5))
                    max_z = max(max_z, abs(w.offset.z) + w.radius)
                    if wi == 0 or w.offset.y < min_hub_y:
                        min_hub_y = w.offset.y
                he = Vec3(
                    max(Float32(0.5), max_x),
                    max(Float32(0.25), min(Float32(0.45), abs(min_hub_y) * Float32(0.75))),
                    max(Float32(1.0), max_z + Float32(0.05)),
                )
            else:
                he = Vec3(0.92, 0.34, 1.73)

        var b = RigidBody(self.next_body_id)
        self.next_body_id += 1
        b.shape = BODY_SHAPE_BOX
        b.half_extents = Vec3(
            max(Float32(0.05), he.x),
            max(Float32(0.05), he.y),
            max(Float32(0.05), he.z),
        )
        b.radius = b.half_extents.length()
        b.pos = chassis.pos
        b.rot = chassis.rot.normalized()
        b.linear_vel = chassis.linear_vel
        b.angular_vel = chassis.angular_vel
        b.mass = max(Float32(1.0), chassis.mass)
        b.inv_mass = Float32(1.0) / b.mass
        b.local_inertia = Vec3(
            max(Float32(1.0), chassis.inertia.x),
            max(Float32(1.0), chassis.inertia.y),
            max(Float32(1.0), chassis.inertia.z),
        )
        b.motion_mode = BODY_MOTION_DYNAMIC
        b.is_static = False
        b.friction = friction
        b.restitution = restitution
        b.linear_damping = Float32(0.0)
        b.angular_damping = Float32(0.0)
        b.gravity_scale = Float32(1.0)
        b.wind_area_over_mass = Float32(0.0)
        b.filter = body_filter
        b.can_sleep = False
        b.awake = True
        var body_slot = self._register_body(b^)
        var bid = self.bodies[body_slot].id
        var v_slot = len(self.vehicles)
        self.vehicles.append(WorldVehicle(chassis^, bid, wheel_filter, True))
        return v_slot

    def vehicle_state(self, vehicle_slot: Int) -> VehicleChassis:
        if vehicle_slot < 0 or vehicle_slot >= len(self.vehicles):
            return VehicleChassis()
        return self.vehicles[vehicle_slot].chassis.copy()

    def set_vehicle_controls(mut self, vehicle_slot: Int, throttle: Float32, brake: Float32, steer: Float32):
        if vehicle_slot < 0 or vehicle_slot >= len(self.vehicles):
            return
        self.vehicles[vehicle_slot].chassis.set_controls(throttle, brake, steer)
        if throttle != Float32(0.0) or brake != Float32(0.0) or steer != Float32(0.0):
            var slot = self.find_slot_by_id(self.vehicles[vehicle_slot].body_id)
            if slot >= 0:
                self.wake(slot)

    def vehicle_body_slot(self, vehicle_slot: Int) -> Int:
        if vehicle_slot < 0 or vehicle_slot >= len(self.vehicles):
            return -1
        return self.find_slot_by_id(self.vehicles[vehicle_slot].body_id)

    def vehicle_body_id(self, vehicle_slot: Int) -> Int:
        if vehicle_slot < 0 or vehicle_slot >= len(self.vehicles):
            return -1
        return self.vehicles[vehicle_slot].body_id

    def remove_vehicle(mut self, vehicle_slot: Int, remove_body: Bool = True):
        if vehicle_slot < 0 or vehicle_slot >= len(self.vehicles):
            return
        self.vehicles[vehicle_slot].active = False
        if remove_body:
            var slot = self.find_slot_by_id(self.vehicles[vehicle_slot].body_id)
            if slot >= 0:
                self.remove_body(slot)

    def _step_vehicles_pre_solve(
        mut self,
        dt: Float32,
        mut is_veh: List[Bool],
        mut veh_dv: List[Vec3],
        mut veh_dw: List[Vec3],
    ):
        if not isfinite(dt) or dt <= Float32(1.0e-7):
            return
        var safe_dt = min(dt, Float32(1.0))
        var sub_hz = Float32(240.0)
        var target_sub_dt = Float32(1.0) / sub_hz
        var steps = min(2400, max(1, Int(safe_dt / target_sub_dt + Float32(0.5))))
        var sub_dt = safe_dt / Float32(steps)

        for vi in range(len(self.vehicles)):
            if not self.vehicles[vi].active:
                continue
            var bid = self.vehicles[vi].body_id
            var slot = self.find_slot_by_id(bid)
            if slot < 0 or slot >= len(self.bodies):
                self.vehicles[vi].active = False
                continue
            var v0 = self.bodies[slot].linear_vel
            var w0 = self.bodies[slot].angular_vel
            var grav_y = self.gravity * self.bodies[slot].gravity_scale
            var body_awake = self.bodies[slot].awake
            if not self.bodies[slot].active or self.bodies[slot].is_static or self.bodies[slot].motion_mode != BODY_MOTION_DYNAMIC:
                continue

            self.vehicles[vi].chassis.pos = self.bodies[slot].pos
            self.vehicles[vi].chassis.rot = self.bodies[slot].rot
            self.vehicles[vi].chassis.linear_vel = v0
            self.vehicles[vi].chassis.angular_vel = w0

            var has_input = (
                self.vehicles[vi].chassis.throttle_input != Float32(0.0)
                or self.vehicles[vi].chassis.brake_input != Float32(0.0)
                or self.vehicles[vi].chassis.steer_input != Float32(0.0)
            )
            if not body_awake and has_input:
                self.wake(slot)

            var num_wheels = len(self.vehicles[vi].chassis.wheels)
            if num_wheels < 2:
                continue
            var hit_slots = List[Int](length=num_wheels, fill=-1)
            var ground_vels = List[Vec3](length=num_wheels, fill=Vec3())
            var surface_grip = List[Float32](length=num_wheels, fill=1.0)
            var wheel_forces = List[Vec3]()

            for _ in range(steps):
                var up = self.vehicles[vi].chassis.rot.rotate(Vec3(0, 1, 0)).normalized()
                var right = self.vehicles[vi].chassis.rot.rotate(Vec3(1, 0, 0)).normalized()
                var fwd = self.vehicles[vi].chassis.rot.rotate(Vec3(0, 0, 1)).normalized()
                var down = -up
                for wi in range(num_wheels):
                    var cfg = self.vehicles[vi].chassis.wheels[wi]
                    var hub_r = self.vehicles[vi].chassis.rot.rotate(cfg.offset)
                    var world_hub = self.vehicles[vi].chassis.pos + hub_r
                    var sweep_start = world_hub + up * cfg.max_travel
                    var sweep_len = cfg.max_travel + cfg.suspension_rest_len
                    # 3-probe width-aware sphere cast aligned with steered wheel orientation (`steer_angle + static_toe_rad`)
                    var sh = self.shapecast_sphere(
                        sweep_start,
                        cfg.radius,
                        down * sweep_len,
                        self.vehicles[vi].wheel_filter,
                        ignore_body_id=bid,
                    )
                    if cfg.width > Float32(0.05):
                        var sa = self.vehicles[vi].chassis.wheel_states[wi].steer_angle + cfg.static_toe_rad
                        var steer_right = right * det_cos(sa) - fwd * det_sin(sa)
                        var lat_off = steer_right * (cfg.width * Float32(0.35))
                        var sh_l = self.shapecast_sphere(
                            sweep_start - lat_off,
                            cfg.radius,
                            down * sweep_len,
                            self.vehicles[vi].wheel_filter,
                            ignore_body_id=bid,
                        )
                        if sh_l.hit and (not sh.hit or sh_l.fraction < sh.fraction):
                            sh = sh_l
                        var sh_r = self.shapecast_sphere(
                            sweep_start + lat_off,
                            cfg.radius,
                            down * sweep_len,
                            self.vehicles[vi].wheel_filter,
                            ignore_body_id=bid,
                        )
                        if sh_r.hit and (not sh.hit or sh_r.fraction < sh.fraction):
                            sh = sh_r
                    if sh.hit and sh.fraction < Float32(1.0):
                        var n = sh.normal
                        if n.dot(up) < Float32(0.0):
                            n = -n
                        var was_grounded = self.vehicles[vi].chassis.wheel_states[wi].grounded
                        var old_comp = self.vehicles[vi].chassis.wheel_states[wi].compression
                        var raw_comp = (Float32(1.0) - sh.fraction) * sweep_len
                        var new_comp = min(cfg.max_travel, max(Float32(0.0), raw_comp))

                        var gv = Vec3()
                        surface_grip[wi] = 1.0
                        if sh.body_slot >= 0 and sh.body_slot < len(self.bodies):
                            ref hb = self.bodies[sh.body_slot]
                            surface_grip[wi] = max(Float32(0), Self._fin_f32(hb.friction, Float32(1)))
                            if not hb.is_static or hb.motion_mode == BODY_MOTION_KINEMATIC:
                                gv = hb.linear_vel + hb.angular_vel.cross(sh.point - hb.pos)

                        if was_grounded:
                            self.vehicles[vi].chassis.wheel_states[wi].compression_rate = (new_comp - old_comp) / sub_dt
                        else:
                            var hub_vel = (
                                self.vehicles[vi].chassis.linear_vel + self.vehicles[vi].chassis.angular_vel.cross(hub_r)
                            ) - gv
                            self.vehicles[vi].chassis.wheel_states[wi].compression_rate = -hub_vel.dot(n)

                        self.vehicles[vi].chassis.wheel_states[wi].grounded = True
                        self.vehicles[vi].chassis.wheel_states[wi].compression = new_comp
                        self.vehicles[vi].chassis.wheel_states[wi].contact_point = sh.point
                        self.vehicles[vi].chassis.wheel_states[wi].contact_normal = n
                        hit_slots[wi] = sh.body_slot
                        ground_vels[wi] = gv
                    else:
                        self.vehicles[vi].chassis.wheel_states[wi].grounded = False
                        self.vehicles[vi].chassis.wheel_states[wi].compression = Float32(0.0)
                        self.vehicles[vi].chassis.wheel_states[wi].compression_rate = Float32(0.0)
                        self.vehicles[vi].chassis.wheel_states[wi].bristle_x = Float32(0.0)
                        self.vehicles[vi].chassis.wheel_states[wi].bristle_y = Float32(0.0)
                        hit_slots[wi] = -1
                        ground_vels[wi] = Vec3()

                var th = self.vehicles[vi].chassis.throttle_input
                var br = self.vehicles[vi].chassis.brake_input
                var st = self.vehicles[vi].chassis.steer_input
                self.vehicles[vi].chassis.step_world_substep(
                    sub_dt, th, br, st, grav_y, ground_vels, wheel_forces, apply_gyro=False, surface_grip=surface_grip
                )

                for wi in range(num_wheels):
                    var hs = hit_slots[wi]
                    if hs >= 0 and hs < len(self.bodies) and wi < len(wheel_forces):
                        if self.bodies[hs].active and not self.bodies[hs].is_static and self.bodies[hs].motion_mode == BODY_MOTION_DYNAMIC:
                            var f_w = wheel_forces[wi]
                            if f_w.length_squared() > Float32(1.0e-8):
                                var cp_w = self.vehicles[vi].chassis.wheel_states[wi].contact_point
                                self.apply_impulse_at(hs, -f_w * sub_dt, cp_w)

            if not self.bodies[slot].awake:
                self.wake(slot)
            is_veh[slot] = True
            veh_dv[slot] = self.vehicles[vi].chassis.linear_vel - v0
            veh_dw[slot] = self.vehicles[vi].chassis.angular_vel - w0

    # =========================================================================
    # F11: Two-Way Aero6DofState Integration
    # =========================================================================

    def add_aero_body(
        mut self,
        state: Aero6DofState,
        cfg: Aero6DofConfig = Aero6DofConfig(),
        ctrl: Aero6DofControls = Aero6DofControls(),
        half_extents: Vec3 = Vec3(-1.0, -1.0, -1.0),
        friction: Float32 = 0.3,
        restitution: Float32 = 0.15,
        filter: CollisionFilter = CollisionFilter(),
        enable_ccd: Bool = True,
    ) -> Int:
        var he = half_extents
        if he.x <= Float32(0.0) or he.y <= Float32(0.0) or he.z <= Float32(0.0):
            he = Vec3(
                max(Float32(0.8), cfg.wingspan_0 * Float32(0.15)),
                Float32(0.75),
                max(Float32(2.0), abs(cfg.tvc_arm_z) * Float32(0.55)),
            )

        var u = max(Float32(0.0), min(Float32(1.0), state.morph_u))
        var om_u = Float32(1.0) - u
        var init_mass = max(
            Float32(10.0),
            om_u * cfg.mass_0 + u * cfg.mass_1 + max(Float32(0.0), state.fuel_mass),
        )
        var init_i = Vec3(
            max(Float32(1.0), om_u * cfg.inertia_0.x + u * cfg.inertia_1.x),
            max(Float32(1.0), om_u * cfg.inertia_0.y + u * cfg.inertia_1.y),
            max(Float32(1.0), om_u * cfg.inertia_0.z + u * cfg.inertia_1.z),
        )

        var st = state
        st.current_mass = init_mass
        st.current_inertia = init_i

        var b = RigidBody(self.next_body_id)
        self.next_body_id += 1
        b.shape = BODY_SHAPE_BOX
        b.half_extents = he
        b.radius = he.length()
        b.pos = st.pos
        b.rot = st.rot.normalized()
        b.linear_vel = st.linear_vel
        b.angular_vel = st.angular_vel
        b.mass = init_mass
        b.inv_mass = Float32(1.0) / init_mass
        b.local_inertia = init_i
        b.motion_mode = BODY_MOTION_DYNAMIC
        b.is_static = False
        b.friction = friction
        b.restitution = restitution
        b.linear_damping = Float32(0.0)
        b.angular_damping = Float32(0.0)
        b.gravity_scale = Float32(0.0)
        b.wind_area_over_mass = Float32(0.0)
        b.filter = filter
        b.can_sleep = False
        b.awake = True
        b.enable_ccd = enable_ccd

        var body_slot = self._register_body(b^)
        var bid = self.bodies[body_slot].id
        var aero_slot = len(self.aero_bodies)
        self.aero_bodies.append(AeroBodyEntry(bid, st, cfg, ctrl, True))
        return aero_slot

    def aero_state(self, aero_slot: Int) -> Aero6DofState:
        if aero_slot < 0 or aero_slot >= len(self.aero_bodies):
            return Aero6DofState()
        return self.aero_bodies[aero_slot].state

    def aero_config(self, aero_slot: Int) -> Aero6DofConfig:
        if aero_slot < 0 or aero_slot >= len(self.aero_bodies):
            return Aero6DofConfig()
        return self.aero_bodies[aero_slot].config

    def aero_controls(self, aero_slot: Int) -> Aero6DofControls:
        if aero_slot < 0 or aero_slot >= len(self.aero_bodies):
            return Aero6DofControls()
        return self.aero_bodies[aero_slot].controls

    def set_aero_controls(mut self, aero_slot: Int, ctrl: Aero6DofControls):
        if aero_slot < 0 or aero_slot >= len(self.aero_bodies):
            return
        self.aero_bodies[aero_slot].controls = ctrl
        var slot = self.find_slot_by_id(self.aero_bodies[aero_slot].body_id)
        if slot >= 0:
            self.wake(slot)

    def set_aero_config(mut self, aero_slot: Int, cfg: Aero6DofConfig):
        if aero_slot < 0 or aero_slot >= len(self.aero_bodies):
            return
        self.aero_bodies[aero_slot].config = cfg

    def set_aero_state(mut self, aero_slot: Int, state: Aero6DofState):
        if aero_slot < 0 or aero_slot >= len(self.aero_bodies):
            return
        self.aero_bodies[aero_slot].state = state
        var slot = self.find_slot_by_id(self.aero_bodies[aero_slot].body_id)
        if slot >= 0:
            ref b = self.bodies[slot]
            b.pos = state.pos
            b.rot = state.rot.normalized()
            b.linear_vel = state.linear_vel
            b.angular_vel = state.angular_vel
            if state.current_mass > Float32(0.0):
                b.mass = state.current_mass
                b.inv_mass = Float32(1.0) / state.current_mass
            if state.current_inertia.x > Float32(0.0) and state.current_inertia.y > Float32(0.0) and state.current_inertia.z > Float32(0.0):
                b.local_inertia = state.current_inertia
            self.wake(slot)

    def aero_body_slot(self, aero_slot: Int) -> Int:
        if aero_slot < 0 or aero_slot >= len(self.aero_bodies):
            return -1
        return self.find_slot_by_id(self.aero_bodies[aero_slot].body_id)

    def remove_aero_body(mut self, aero_slot: Int, remove_body: Bool = True):
        if aero_slot < 0 or aero_slot >= len(self.aero_bodies):
            return
        self.aero_bodies[aero_slot].active = False
        if remove_body:
            var slot = self.find_slot_by_id(self.aero_bodies[aero_slot].body_id)
            if slot >= 0:
                self.remove_body(slot)

    def _step_aero_bodies_pre_solve(mut self, dt: Float32):
        var has_wind = len(self.force_world.wind.sources) > 0 or len(self.force_world.wind.vorticles) > 0
        for ai in range(len(self.aero_bodies)):
            if not self.aero_bodies[ai].active:
                continue
            var bid = self.aero_bodies[ai].body_id
            var slot = self.find_slot_by_id(bid)
            if slot < 0 or not self.bodies[slot].active:
                self.aero_bodies[ai].active = False
                continue

            ref b = self.bodies[slot]
            if b.is_static or b.motion_mode != BODY_MOTION_DYNAMIC:
                continue

            ref entry = self.aero_bodies[ai]
            entry.state.pos = b.pos
            entry.state.rot = b.rot
            entry.state.linear_vel = b.linear_vel
            entry.state.angular_vel = b.angular_vel

            var eff_ctrl = entry.controls
            var u = entry.state.morph_u
            var span = (Float32(1.0) - u) * entry.config.wingspan_0 + u * entry.config.wingspan_1
            var ray_dist = max(Float32(50.0), span * Float32(2.0))
            var ghit = self.raycast(
                b.pos,
                Vec3(0.0, -1.0, 0.0),
                ray_dist,
                CollisionFilter(CAT_ALL, CAT_TERRAIN | CAT_STATIC, 0),
                ignore_body_id=bid,
            )
            if ghit.hit:
                eff_ctrl.ground_y = ghit.point.y

            if has_wind:
                eff_ctrl.wind_vel = eff_ctrl.wind_vel + self.force_world.wind_at(b.pos)

            # Substepped 6DOF aerodynamic force/torque + implicit gyroscopic integration (`aero_substeps`, default 4)
            var n_aero_sub = max(1, min(16, self.aero_substeps))
            var sub_dt = dt / Float32(n_aero_sub)
            var sim_st = entry.state
            var v0_aero = b.linear_vel
            var w0_aero = b.angular_vel
            for _ in range(n_aero_sub):
                _ = step_aero6dof_substep(sim_st, entry.config, eff_ctrl, sub_dt)
            entry.state.current_mass = sim_st.current_mass
            entry.state.current_inertia = sim_st.current_inertia
            entry.state.morph_u = sim_st.morph_u
            entry.state.fuel_mass = sim_st.fuel_mass
            entry.state.mach = sim_st.mach
            entry.state.alpha_rad = sim_st.alpha_rad
            entry.state.beta_rad = sim_st.beta_rad
            entry.state.dynamic_pressure = sim_st.dynamic_pressure
            entry.state.cl = sim_st.cl
            entry.state.cd = sim_st.cd
            entry.state.cd_wave = sim_st.cd_wave
            entry.state.ge_lift_factor = sim_st.ge_lift_factor
            entry.state.g_load = sim_st.g_load
            var m = max(Float32(10.0), entry.state.current_mass)
            b.mass = m
            b.inv_mass = Float32(1.0) / m
            b.local_inertia = Vec3(
                max(Float32(1.0), entry.state.current_inertia.x),
                max(Float32(1.0), entry.state.current_inertia.y),
                max(Float32(1.0), entry.state.current_inertia.z),
            )
            # Hand off `step_aero6dof_substep`'s exact substepped linear + implicit-gyro delta-velocity directly
            var dv_aero = sim_st.linear_vel - v0_aero
            var dw_aero = sim_st.angular_vel - w0_aero
            if isfinite(dv_aero.x) and isfinite(dv_aero.y) and isfinite(dv_aero.z):
                b.linear_vel = b.linear_vel + dv_aero
            if isfinite(dw_aero.x) and isfinite(dw_aero.y) and isfinite(dw_aero.z):
                b.angular_vel = b.angular_vel + dw_aero
            if not b.awake:
                self.wake(slot)

    # =========================================================================
    # Flint v6: Featherstone Articulations, Tearable Deformables, Shallow Water & Wind Mirror
    # =========================================================================

    def add_articulation(mut self, var art: FeatherstoneArticulation) -> Int:
        var idx = len(self.articulations)
        self.articulations.append(art^)
        while len(self._artic_workspaces) < len(self.articulations):
            self._artic_workspaces.append(FeatherstoneWorkspace())
        return idx

    def add_articulation_with_workspace(
        mut self, var art: FeatherstoneArticulation, var ws: FeatherstoneWorkspace
    ) -> Int:
        var idx = len(self.articulations)
        while len(self._artic_workspaces) < idx:
            self._artic_workspaces.append(FeatherstoneWorkspace())
        self.articulations.append(art^)
        self._artic_workspaces.append(ws^)
        return idx

    def set_articulation_ctrl(mut self, artic_idx: Int, act_idx: Int, ctrl: Float64):
        if artic_idx >= 0 and artic_idx < len(self._artic_workspaces):
            self._artic_workspaces[artic_idx].set_actuator_ctrl(act_idx, ctrl)

    def set_articulation_spherical_limit(
        mut self,
        artic_idx: Int,
        link_idx: Int,
        swing_limit_rad: Float64,
        twist_min_rad: Float64 = -3.141592653589793,
        twist_max_rad: Float64 = 3.141592653589793,
        twist_axis: Vec3d = Vec3d(0.0, 1.0, 0.0),
        has_swing_limit: Bool = True,
        has_twist_limit: Bool = True,
    ):
        """Registers cone + axial-twist Delassus limits on an `ARTIC_JOINT_SPHERICAL` link (#040)."""
        if artic_idx >= 0 and artic_idx < len(self.articulations):
            while len(self._artic_workspaces) <= artic_idx:
                self._artic_workspaces.append(FeatherstoneWorkspace())
            self._artic_workspaces[artic_idx].set_spherical_limit(
                link_idx, swing_limit_rad, twist_min_rad, twist_max_rad,
                twist_axis, has_swing_limit, has_twist_limit,
            )

    def add_tearable_cloth(mut self, var cloth: TearableCloth) -> Int:
        cloth.rigid_attachments = self._normalize_xpbd_attachments(cloth.rigid_attachments)
        var idx = len(self.tear_cloths)
        self.tear_cloths.append(cloth^)
        return idx

    def add_tearable_rope(mut self, var rope: TearableGrappleRope) -> Int:
        rope.rigid_attachments = self._normalize_xpbd_attachments(rope.rigid_attachments)
        var idx = len(self.tear_ropes)
        self.tear_ropes.append(rope^)
        return idx

    def add_tet_mesh(mut self, var mesh: TetMesh) -> Int:
        mesh.attachments = self._normalize_xpbd_attachments(mesh.attachments)
        var idx = len(self.tet_meshes)
        self.tet_meshes.append(mesh^)
        return idx

    def enable_shallow_water(mut self, var grid: ShallowWaterGrid):
        self.shallow_water = grid^
        self.shallow_water_enabled = True
        self.water_enabled = True
        self.water_level = self.shallow_water.base_level

    def bake_wind_mirror(mut self, origin: Vec3 = Vec3()):
        """Bakes `self.force_world.wind` into the 16x8x16 GPU staging buffer (`wind_mirror`)."""
        self.wind_mirror.bake_from_wind_field(self.force_world.wind, origin, self.tick)

    # =========================================================================
    # F12: Unified Two-Way XPBD Tearable Cloth / Rope / TetMesh Integration
    # =========================================================================

    def _normalize_xpbd_attachments(self, attachments: List[RigidAttachment]) -> List[RigidAttachment]:
        var out = List[RigidAttachment](capacity=len(attachments))
        for i in range(len(attachments)):
            var att = attachments[i]
            if att.body_id < 0 and att.solver_body >= 0 and att.solver_body < len(self.bodies):
                att.body_id = self.bodies[att.solver_body].id
            out.append(att)
        return out^

    @always_inline
    @staticmethod
    def _live_body_frame(cb: RigidBody, s_idx: Int, sbodies: SolverBodies) -> Tuple[Vec3, Quat]:
        """Converts live solver COM / principal-inertia frame `(sbodies.center, sbodies.orientation)`
        back to exact collider origin frame `(live_pos, live_rot)` for off-COM / rotated-inertia bodies (#037)."""
        if s_idx < 0 or s_idx >= sbodies.count:
            return (cb.pos, cb.rot)
        var q_in = sbodies.orientation(s_idx)
        var has_irot = (
            abs(cb.inertia_rot.x) + abs(cb.inertia_rot.y) + abs(cb.inertia_rot.z)
        ) > Float32(1.0e-7)
        var live_rot = (q_in * cb.inertia_rot.conjugate()).normalized() if has_irot else q_in
        var com_w = sbodies.center(s_idx)
        var live_pos = (
            com_w - live_rot.rotate(cb.local_com)
        ) if cb.local_com.length_squared() > Float32(1.0e-12) else com_w
        return (live_pos, live_rot)

    @always_inline
    def _body_local_to_solver_com(self, slot: Int, local_pt: Vec3) -> Vec3:
        """Converts a body collider-origin local point into the solver's live COM +
        principal-inertia frame: `inertia_rot.conjugate().rotate(local_pt - local_com)` (#037)."""
        ref cb = self.bodies[slot]
        var off = local_pt - cb.local_com
        var has_irot = (
            abs(cb.inertia_rot.x) + abs(cb.inertia_rot.y) + abs(cb.inertia_rot.z)
        ) > Float32(1.0e-7)
        return cb.inertia_rot.conjugate().rotate(off) if has_irot else off

    def _gather_xpbd_colliders(
        self,
        positions: List[Vec3],
        velocities: List[Vec3],
        dt: Float32,
        filter: CollisionFilter,
        row_to_solver: List[Int],
        sbodies: SolverBodies,
        mut out_colliders: List[ChainCollider],
        mut out_env_slots: List[Int],
        mut cands_scratch: List[Int],
        coupled_slots: List[Int],
    ):
        out_colliders.clear()
        out_env_slots.clear()
        if len(positions) == 0:
            return
        var lo = positions[0]
        var hi = positions[0]
        for i in range(len(positions)):
            var p = positions[i]
            lo = Vec3(min(lo.x, p.x), min(lo.y, p.y), min(lo.z, p.z))
            hi = Vec3(max(hi.x, p.x), max(hi.y, p.y), max(hi.z, p.z))
            if i < len(velocities):
                var p_pred = p + velocities[i] * dt + Vec3(0.0, -Float32(0.5) * self.gravity * dt * dt, 0.0)
                lo = Vec3(min(lo.x, p_pred.x), min(lo.y, p_pred.y), min(lo.z, p_pred.z))
                hi = Vec3(max(hi.x, p_pred.x), max(hi.y, p_pred.y), max(hi.z, p_pred.z))
        var pad = Vec3(0.75, 0.75, 0.75)
        cands_scratch.clear()
        self._query_bvh8_aabb_candidates(lo - pad, hi + pad, filter, -1, cands_scratch)
        for ci_c in range(len(coupled_slots)):
            var cs_c = coupled_slots[ci_c]
            var seen = False
            for ci_e in range(len(cands_scratch)):
                if cands_scratch[ci_e] == cs_c:
                    seen = True
                    break
            if not seen:
                cands_scratch.append(cs_c)
        for ci in range(len(cands_scratch)):
            var cs = cands_scratch[ci]
            if cs < 0 or cs >= len(self.bodies):
                continue
            ref cb = self.bodies[cs]
            if not cb.active:
                continue
            var s_idx = row_to_solver[cs] if cs < len(row_to_solver) else -1
            var live_fr = Self._live_body_frame(self.bodies[cs], s_idx, sbodies)
            var live_pos = live_fr[0]
            var live_rot = live_fr[1]
            if cb.shape == BODY_SHAPE_SPHERE:
                out_colliders.append(ChainCollider.sphere(live_pos, cb.radius, s_idx, cb.id))
            elif cb.shape == BODY_SHAPE_CAPSULE:
                var cap_ax = live_rot.rotate(Vec3(0.0, cb.half_height, 0.0))
                out_colliders.append(ChainCollider.capsule(live_pos - cap_ax, live_pos + cap_ax, cb.radius, s_idx, cb.id))
            elif cb.shape == BODY_SHAPE_BOX or cb.shape == BODY_SHAPE_CONVEX_HULL:
                out_colliders.append(ChainCollider.box(live_pos, live_rot, cb.half_extents, s_idx, cb.id))
            elif cb.shape == BODY_SHAPE_COMPOUND and cb.shape_index >= 0 and cb.shape_index < len(self.compounds):
                ref cmp = self.compounds[cb.shape_index]
                for k in range(len(cmp.children)):
                    ref ch = cmp.children[k]
                    var wp_wr = ch.world_pose(live_pos, live_rot)
                    if ch.shape == COMPOUND_CHILD_SPHERE:
                        out_colliders.append(ChainCollider.sphere(wp_wr[0], ch.radius, s_idx, cb.id))
                    elif ch.shape == COMPOUND_CHILD_CAPSULE:
                        var ax = wp_wr[1].rotate(Vec3(0, ch.half_height, 0))
                        out_colliders.append(ChainCollider.capsule(wp_wr[0] - ax, wp_wr[0] + ax, ch.radius, s_idx, cb.id))
                    else:
                        out_colliders.append(ChainCollider.box(wp_wr[0], wp_wr[1], ch.half_extents, s_idx, cb.id))
            elif cb.shape == BODY_SHAPE_MESH_BVH8 or cb.shape == BODY_SHAPE_HEIGHTFIELD:
                out_env_slots.append(cs)

    @staticmethod
    def _resolve_xpbd_env_contacts_particles(
        bodies: List[RigidBody],
        meshes: List[Bvh8MeshCollider],
        heightfields: List[HeightfieldCollider],
        mut position: List[Vec3],
        previous: List[Vec3],
        mut velocity: List[Vec3],
        inv_mass: List[Float32],
        particle_radius: Float32,
        dt: Float32,
        env_slots: List[Int],
        row_to_solver: List[Int],
        sbodies: SolverBodies,
    ):
        """Resolves particle vs `BODY_SHAPE_MESH_BVH8` / `BODY_SHAPE_HEIGHTFIELD` contacts
        for canonical tearable cloth, ropes, and tetrahedral soft bodies using exact live poses."""
        if len(env_slots) == 0 or dt <= Float32(1.0e-7):
            return
        var pr = max(Float32(0.01), particle_radius)
        var pr2 = pr * pr
        var n_p = min(len(position), min(len(previous), min(len(velocity), len(inv_mass))))
        var np_scratch = NarrowphaseScratch()
        for si in range(len(env_slots)):
            var cs = env_slots[si]
            if cs < 0 or cs >= len(bodies) or not bodies[cs].active:
                continue
            var s_idx = row_to_solver[cs] if cs < len(row_to_solver) else -1
            var eb_fr = Self._live_body_frame(bodies[cs], s_idx, sbodies)
            var eb_pos = eb_fr[0]
            var eb_rot = eb_fr[1]
            var eb_shape = bodies[cs].shape
            var eb_si = bodies[cs].shape_index
            var inv_r = eb_rot.conjugate()
            for pi in range(n_p):
                if inv_mass[pi] <= Float32(0.0):
                    continue
                var p0 = previous[pi]
                var p1 = position[pi]
                var lp0 = inv_r.rotate(p0 - eb_pos)
                var lp1 = inv_r.rotate(p1 - eb_pos)
                var ldisp = lp1 - lp0
                var vel = velocity[pi]
                var moved = False

                if ldisp.length_squared() > Float32(1.0e-10):
                    var sh = SweepHit()
                    if eb_shape == BODY_SHAPE_MESH_BVH8 and eb_si >= 0 and eb_si < len(meshes):
                        sh = meshes[eb_si].sweep_sphere(lp0, ldisp, pr, Float32(1.0))
                    elif eb_shape == BODY_SHAPE_HEIGHTFIELD and eb_si >= 0 and eb_si < len(heightfields):
                        sh = heightfields[eb_si].sweep_sphere(lp0, ldisp, pr, Float32(1.0))
                    if sh.hit:
                        var n_hit = sh.normal.normalized()
                        if (
                            eb_shape == BODY_SHAPE_MESH_BVH8
                            and eb_si >= 0
                            and eb_si < len(meshes)
                            and sh.triangle_index >= 0
                            and sh.triangle_index < len(meshes[eb_si].triangles)
                        ):
                            ref tri_s = meshes[eb_si].triangles[sh.triangle_index]
                            if (lp0 - tri_s.v0).dot(tri_s.normal) >= -Float32(1.0e-3) and n_hit.dot(tri_s.normal) < Float32(0.0):
                                n_hit = -n_hit
                        var pen_sw = (
                            pr - (lp1 - sh.point).dot(n_hit)
                        ) if sh.toi <= Float32(1.0e-5) else ((lp0 + ldisp * sh.toi) - lp1).dot(n_hit)
                        if pen_sw > Float32(0.0):
                            lp1 = lp1 + n_hit * pen_sw
                            moved = True
                        var wn_sw = eb_rot.rotate(n_hit).normalized()
                        var vn_sw = vel.dot(wn_sw)
                        if vn_sw < Float32(0.0):
                            vel = vel - wn_sw * vn_sw
                            moved = True

                var m = ContactManifold()
                if eb_shape == BODY_SHAPE_MESH_BVH8 and eb_si >= 0 and eb_si < len(meshes):
                    m = meshes[eb_si].collide_sphere_into(lp1, pr, np_scratch)
                elif eb_shape == BODY_SHAPE_HEIGHTFIELD and eb_si >= 0 and eb_si < len(heightfields):
                    m = heightfields[eb_si].collide_sphere_into(lp1, pr, np_scratch)
                if m.has_collision and m.count > 0:
                    for k in range(m.count):
                        var cp = m.get_point(k)
                        var ln = cp.normal.normalized()
                        var flipped = False
                        if eb_shape == BODY_SHAPE_MESH_BVH8 and eb_si >= 0 and eb_si < len(meshes):
                            var tidx = Int(cp.id)
                            if tidx >= 0 and tidx < len(meshes[eb_si].triangles):
                                ref tri_d = meshes[eb_si].triangles[tidx]
                                if (lp0 - tri_d.v0).dot(tri_d.normal) >= -Float32(1.0e-3) and ln.dot(tri_d.normal) < Float32(0.0):
                                    ln = tri_d.normal
                                    flipped = True
                        var depth = Float32(0.0)
                        if flipped:
                            depth = pr - (lp1 - cp.point).dot(ln)
                        elif (lp1 - cp.point).length_squared() < pr2:
                            depth = pr - (lp1 - cp.point).dot(ln)
                        if depth > Float32(0.0):
                            lp1 = lp1 + ln * depth
                            moved = True
                            var wn = eb_rot.rotate(ln).normalized()
                            var vn = vel.dot(wn)
                            if vn < Float32(0.0):
                                vel = vel - wn * vn

                if eb_shape == BODY_SHAPE_HEIGHTFIELD and eb_si >= 0 and eb_si < len(heightfields):
                    ref hf = heightfields[eb_si]
                    var hf_b = hf.bounds()
                    if lp1.x >= hf_b[0].x and lp1.x <= hf_b[1].x and lp1.z >= hf_b[0].z and lp1.z <= hf_b[1].z:
                        var h0_n0 = hf.sample_height_and_normal(lp0.x, lp0.z)
                        if lp0.y >= h0_n0[0] - pr:
                            var h1_n1 = hf.sample_height_and_normal(lp1.x, lp1.z)
                            var pen_hf = pr - (lp1.y - h1_n1[0]) * h1_n1[1].y
                            if pen_hf > Float32(0.0):
                                lp1 = lp1 + h1_n1[1] * pen_hf
                                moved = True
                                var wn_hf = eb_rot.rotate(h1_n1[1]).normalized()
                                var vn_hf = vel.dot(wn_hf)
                                if vn_hf < Float32(0.0):
                                    vel = vel - wn_hf * vn_hf

                if moved:
                    position[pi] = eb_pos + eb_rot.rotate(lp1)
                    velocity[pi] = vel

    @staticmethod
    def _collide_artic_colliders(
        col_a: ArticulationCollider,
        pa_w: Vec3,
        ra_w: Quat,
        la: Int,
        col_b: ArticulationCollider,
        pb_w: Vec3,
        rb_w: Quat,
        lb: Int,
    ) -> ContactManifold:
        """Exact 9-way `SPHERE`/`CAPSULE`/`BOX` narrowphase between two `ArticulationCollider`s."""
        var scm: ContactManifold
        if col_a.shape_kind == ARTIC_COLLIDER_SPHERE and col_b.shape_kind == ARTIC_COLLIDER_SPHERE:
            scm = collide_sphere_sphere(pa_w, Float32(col_a.radius), pb_w, Float32(col_b.radius), la, lb, Float32(0.0))
        elif col_a.shape_kind == ARTIC_COLLIDER_BOX and col_b.shape_kind == ARTIC_COLLIDER_BOX:
            scm = collide_box_box(pa_w, ra_w, col_a.half_extents.to_vec3(), pb_w, rb_w, col_b.half_extents.to_vec3(), la, lb)
        elif col_a.shape_kind == ARTIC_COLLIDER_CAPSULE and col_b.shape_kind == ARTIC_COLLIDER_CAPSULE:
            var ax_a = ra_w.rotate(Vec3(0.0, Float32(col_a.half_extents.y), 0.0))
            var ax_b = rb_w.rotate(Vec3(0.0, Float32(col_b.half_extents.y), 0.0))
            scm = collide_capsule_capsule(
                pa_w - ax_a, pa_w + ax_a, Float32(col_a.radius),
                pb_w - ax_b, pb_w + ax_b, Float32(col_b.radius),
                la, lb, Float32(0.0),
            )
        elif col_a.shape_kind == ARTIC_COLLIDER_SPHERE and col_b.shape_kind == ARTIC_COLLIDER_BOX:
            scm = collide_sphere_box(pa_w, Float32(col_a.radius), pb_w, rb_w, col_b.half_extents.to_vec3(), la, lb, Float32(0.0))
        elif col_a.shape_kind == ARTIC_COLLIDER_BOX and col_b.shape_kind == ARTIC_COLLIDER_SPHERE:
            scm = collide_sphere_box(pb_w, Float32(col_b.radius), pa_w, ra_w, col_a.half_extents.to_vec3(), lb, la, Float32(0.0))
            if scm.has_collision:
                _negate_manifold_normals(scm)
        elif col_a.shape_kind == ARTIC_COLLIDER_SPHERE and col_b.shape_kind == ARTIC_COLLIDER_CAPSULE:
            var ax_b = rb_w.rotate(Vec3(0.0, Float32(col_b.half_extents.y), 0.0))
            scm = collide_sphere_capsule(pa_w, Float32(col_a.radius), pb_w - ax_b, pb_w + ax_b, Float32(col_b.radius), la, lb, Float32(0.0))
        elif col_a.shape_kind == ARTIC_COLLIDER_CAPSULE and col_b.shape_kind == ARTIC_COLLIDER_SPHERE:
            var ax_a = ra_w.rotate(Vec3(0.0, Float32(col_a.half_extents.y), 0.0))
            scm = collide_sphere_capsule(pb_w, Float32(col_b.radius), pa_w - ax_a, pa_w + ax_a, Float32(col_a.radius), lb, la, Float32(0.0))
            if scm.has_collision:
                _negate_manifold_normals(scm)
        elif col_a.shape_kind == ARTIC_COLLIDER_CAPSULE and col_b.shape_kind == ARTIC_COLLIDER_BOX:
            var ax_a = ra_w.rotate(Vec3(0.0, Float32(col_a.half_extents.y), 0.0))
            scm = collide_capsule_box(pa_w - ax_a, pa_w + ax_a, Float32(col_a.radius), pb_w, rb_w, col_b.half_extents.to_vec3(), la, lb)
        else:
            var ax_b = rb_w.rotate(Vec3(0.0, Float32(col_b.half_extents.y), 0.0))
            scm = collide_capsule_box(pb_w - ax_b, pb_w + ax_b, Float32(col_b.radius), pa_w, ra_w, col_a.half_extents.to_vec3(), lb, la)
            if scm.has_collision:
                _negate_manifold_normals(scm)
        return scm

    def _step_articulations_substep_coupled(
        mut self,
        sub_h: Float32,
        row_to_solver: List[Int],
        mut sbodies: SolverBodies,
    ):
        """Runs ONE substep of all active `FeatherstoneArticulation`s directly inside
        `STAGE_SUBSTEP_HOOK` (`_solve_impl`) against live sub-stepped `SolverBodies` poses,
        orientations, velocities, and inertias, including pairwise articulation-vs-articulation
        bilateral Delassus (`G = J_A M_A^{-1} J_A^T + J_B M_B^{-1} J_B^T`) (#040)."""
        var n_art = len(self.articulations)
        if n_art == 0 or sub_h <= Float32(1.0e-8):
            return
        self._artic_substep_invocations += 1
        while len(self._artic_workspaces) < n_art:
            self._artic_workspaces.append(FeatherstoneWorkspace())
        var all_artics = List[Int](capacity=n_art)
        for ai in range(n_art):
            all_artics.append(ai)
        var empty_coupled = List[Int]()
        var cand_slots = List[Int]()
        swap(cand_slots, self._np_scratch.cand_slots)
        var scratch = _WorldNarrowphaseScratch()
        swap(scratch, self._np_scratch)
        var pair_ws = ArticPairWorkspace()
        swap(pair_ws, self._artic_pair_ws)
        if n_art >= 2:
            pair_ws.begin_substep()
        var deferred_wakes = List[_HookDeferredWakeImpulse]()
        self._step_articulations_substep_island(
            all_artics,
            empty_coupled,
            sub_h,
            row_to_solver,
            sbodies,
            scratch,
            cand_slots,
            pair_ws,
            deferred_wakes,
        )
        if n_art >= 2:
            pair_ws.end_substep()
        swap(pair_ws, self._artic_pair_ws)
        self._np_scratch = scratch^
        self._np_scratch.cand_slots = cand_slots^
        for wi in range(len(deferred_wakes)):
            self.wake(deferred_wakes[wi].body_slot)
            self.apply_impulse_at(deferred_wakes[wi].body_slot, deferred_wakes[wi].impulse, deferred_wakes[wi].point)

    def _step_articulations_substep_island(
        mut self,
        artic_indices: List[Int],
        coupled_slots: List[Int],
        sub_h: Float32,
        row_to_solver: List[Int],
        mut sbodies: SolverBodies,
        mut scratch: _WorldNarrowphaseScratch,
        mut cand_slots: List[Int],
        mut pair_ws: ArticPairWorkspace,
        mut deferred_wakes: List[_HookDeferredWakeImpulse],
    ):
        """Thread-safe per-island substep for a disjoint subset `artic_indices` of `self.articulations`
        using caller-owned thread-local scratch (`scratch`, `cand_slots`, `pair_ws`, `deferred_wakes`) (#037/#040)."""
        var n_isl_art = len(artic_indices)
        if n_isl_art == 0 or sub_h <= Float32(1.0e-8):
            return
        var grav_d = Vec3d(0.0, -Float64(self.gravity), 0.0)
        var sub_h_d = Float64(sub_h)
        var default_filt = CollisionFilter(CAT_ALL, CAT_ALL, 0)

        # Phase 1: Per-articulation kinematics + world-body, self-collision & joint-limit Delassus
        for idx_a in range(n_isl_art):
            var ai = artic_indices[idx_a]
            var n_links = len(self.articulations[ai].links)
            if len(self.articulations[ai].colliders) == 0:
                var has_any_limit = len(self._artic_workspaces[ai].spherical_limits) > 0
                if not has_any_limit:
                    for li_lim in range(n_links):
                        ref lk_lim = self.articulations[ai].links[li_lim]
                        if lk_lim.has_limits and (lk_lim.dof == 1 or lk_lim.dof == 3):
                            has_any_limit = True
                            break
                if not has_any_limit:
                    for ti_lim in range(len(self._artic_workspaces[ai].tendons)):
                        if self._artic_workspaces[ai].tendons[ti_lim].limited:
                            has_any_limit = True
                            break
                if has_any_limit and self.articulations[ai].total_dof > 0:
                    self._artic_workspaces[ai].ensure_links_and_dofs(n_links, self.articulations[ai].total_dof)
                    self._artic_workspaces[ai].contacts.clear()
                    _ = self._artic_workspaces[ai].solve_contacts_delassus(self.articulations[ai], sub_h_d, 8)
                continue

            self._artic_workspaces[ai].prepare_kinematics(self.articulations[ai])
            var n_cols = len(self.articulations[ai].colliders)
            for ci in range(n_cols):
                var col = self.articulations[ai].colliders[ci]
                var li = col.link_idx
                if li < 0 or li >= n_links:
                    continue
                var c_w = self._artic_workspaces[ai].fk[li].r + self._artic_workspaces[ai].fk[li].E.mul_transpose_vec(col.local_offset)
                var c_pos = c_w.to_vec3()
                var link_rot = self._artic_workspaces[ai].fk[li].E.transpose().to_quat()
                var c_rot = (link_rot * col.local_rot).normalized()
                var c_rad = Float32(col.radius)
                var c_hh = Float32(col.half_extents.y)
                var c_he = col.half_extents.to_vec3()
                var pad_v = Vec3(c_rad, c_rad, c_rad)
                var cap_a = c_pos
                var cap_b = c_pos
                if col.shape_kind == ARTIC_COLLIDER_CAPSULE:
                    var cap_ax = c_rot.rotate(Vec3(0.0, c_hh, 0.0))
                    cap_a = c_pos - cap_ax
                    cap_b = c_pos + cap_ax
                    pad_v = Vec3(abs(cap_ax.x) + c_rad, abs(cap_ax.y) + c_rad, abs(cap_ax.z) + c_rad)
                elif col.shape_kind == ARTIC_COLLIDER_BOX:
                    var ax = get_box_axes(c_rot)
                    pad_v = Vec3(
                        abs(ax[0].x) * c_he.x + abs(ax[1].x) * c_he.y + abs(ax[2].x) * c_he.z,
                        abs(ax[0].y) * c_he.x + abs(ax[1].y) * c_he.y + abs(ax[2].y) * c_he.z,
                        abs(ax[0].z) * c_he.x + abs(ax[1].z) * c_he.y + abs(ax[2].z) * c_he.z,
                    )
                cand_slots.clear()
                self._query_bvh8_aabb_candidates(c_pos - pad_v, c_pos + pad_v, default_filt, -1, cand_slots)
                if len(cand_slots) == 0 and len(self.split_broadphase.static_nodes8) == 0 and len(self.split_broadphase.dynamic_nodes8) == 0:
                    for bs in range(len(self.bodies)):
                        if self.bodies[bs].active:
                            cand_slots.append(bs)
                for ci_c in range(len(coupled_slots)):
                    var cs_c = coupled_slots[ci_c]
                    var seen = False
                    for ci_e in range(len(cand_slots)):
                        if cand_slots[ci_e] == cs_c:
                            seen = True
                            break
                    if not seen:
                        cand_slots.append(cs_c)
                for si in range(len(cand_slots)):
                    var bs = cand_slots[si]
                    if bs < 0 or bs >= len(self.bodies) or not self.bodies[bs].active:
                        continue
                    var b_id = self.bodies[bs].id
                    if col.proxy_body_id >= 0 and b_id == col.proxy_body_id:
                        continue
                    var b_shape = self.bodies[bs].shape
                    var b_rad = self.bodies[bs].radius
                    var b_hh = self.bodies[bs].half_height
                    var b_he = self.bodies[bs].half_extents
                    var b_sidx = self.bodies[bs].shape_index
                    var sbi_r = row_to_solver[bs] if bs < len(row_to_solver) else -1
                    var has_live = sbi_r >= 0 and sbi_r < sbodies.count
                    var b_rot: Quat
                    var b_com: Vec3
                    var b_pos: Vec3
                    var b_lin_vel: Vec3
                    var b_ang_vel: Vec3
                    if has_live:
                        var q_in = sbodies.orientation(sbi_r)
                        var has_irot = (
                            abs(self.bodies[bs].inertia_rot.x)
                            + abs(self.bodies[bs].inertia_rot.y)
                            + abs(self.bodies[bs].inertia_rot.z)
                        ) > Float32(1.0e-7)
                        b_rot = (q_in * self.bodies[bs].inertia_rot.conjugate()).normalized() if has_irot else q_in
                        b_com = sbodies.center(sbi_r)
                        b_pos = (
                            b_com - b_rot.rotate(self.bodies[bs].local_com)
                        ) if self.bodies[bs].local_com.length_squared() > Float32(1.0e-12) else b_com
                        b_lin_vel = Vec3(sbodies.vx[sbi_r], sbodies.vy[sbi_r], sbodies.vz[sbi_r])
                        b_ang_vel = Vec3(sbodies.wx[sbi_r], sbodies.wy[sbi_r], sbodies.wz[sbi_r])
                    else:
                        b_pos = self.bodies[bs].pos
                        b_rot = self.bodies[bs].rot
                        b_com = self.bodies[bs].world_com()
                        b_lin_vel = self.bodies[bs].linear_vel
                        b_ang_vel = self.bodies[bs].angular_vel
                    var b_is_static = self.bodies[bs].is_static
                    var b_inv_mass = self.bodies[bs].inv_mass
                    var cm = ContactManifold()
                    if col.shape_kind == ARTIC_COLLIDER_CAPSULE:
                        if b_shape == BODY_SHAPE_SPHERE:
                            cm = collide_sphere_capsule(b_pos, b_rad, cap_a, cap_b, c_rad, bs, 0, Float32(0.0))
                            if cm.has_collision:
                                _negate_manifold_normals(cm)
                        elif b_shape == BODY_SHAPE_BOX:
                            cm = collide_capsule_box(cap_a, cap_b, c_rad, b_pos, b_rot, b_he, 0, bs)
                        elif b_shape == BODY_SHAPE_CAPSULE:
                            var b_ax = b_rot.rotate(Vec3(0.0, b_hh, 0.0))
                            cm = collide_capsule_capsule(cap_a, cap_b, c_rad, b_pos - b_ax, b_pos + b_ax, b_rad, 0, bs, Float32(0.0))
                        elif b_shape == BODY_SHAPE_CONVEX_HULL and b_sidx >= 0 and b_sidx < len(self.hulls):
                            var ha = 0
                            var hb = 0
                            cm = collide_convex_capsule_cached(self.hulls[b_sidx], b_pos, b_rot, cap_a, cap_b, c_rad, ha, hb, 0, bs, Float32(0.0))
                            if cm.has_collision:
                                _negate_manifold_normals(cm)
                        elif b_shape == BODY_SHAPE_MESH_BVH8 and b_sidx >= 0 and b_sidx < len(self.meshes):
                            var inv_q = b_rot.conjugate()
                            var lm = Self._collide_bvh8_capsule_scratch(
                                self.meshes[b_sidx], inv_q.rotate(cap_a - b_pos), inv_q.rotate(cap_b - b_pos), c_rad, scratch
                            )
                            for pi in range(lm.count):
                                var p = lm.get_point(pi)
                                cm.add_point(b_pos + b_rot.rotate(p.point), -b_rot.rotate(p.normal).normalized(), p.depth, p.id)
                        elif b_shape == BODY_SHAPE_HEIGHTFIELD and b_sidx >= 0 and b_sidx < len(self.heightfields):
                            var inv_q = b_rot.conjugate()
                            var lm = Self._collide_hf_capsule_scratch(
                                self.heightfields[b_sidx], inv_q.rotate(cap_a - b_pos), inv_q.rotate(cap_b - b_pos), c_rad, scratch
                            )
                            for pi in range(lm.count):
                                var p = lm.get_point(pi)
                                cm.add_point(b_pos + b_rot.rotate(p.point), -b_rot.rotate(p.normal).normalized(), p.depth, p.id)
                    elif col.shape_kind == ARTIC_COLLIDER_BOX:
                        if b_shape == BODY_SHAPE_SPHERE:
                            cm = collide_sphere_box(b_pos, b_rad, c_pos, c_rot, c_he, bs, 0, Float32(0.0))
                            if cm.has_collision:
                                _negate_manifold_normals(cm)
                        elif b_shape == BODY_SHAPE_BOX:
                            cm = collide_box_box(c_pos, c_rot, c_he, b_pos, b_rot, b_he, 0, bs)
                        elif b_shape == BODY_SHAPE_CAPSULE:
                            var b_ax = b_rot.rotate(Vec3(0.0, b_hh, 0.0))
                            cm = collide_capsule_box(b_pos - b_ax, b_pos + b_ax, b_rad, c_pos, c_rot, c_he, bs, 0)
                            if cm.has_collision:
                                _negate_manifold_normals(cm)
                        elif b_shape == BODY_SHAPE_CONVEX_HULL and b_sidx >= 0 and b_sidx < len(self.hulls):
                            var ha = 0
                            var hb = 0
                            cm = collide_convex_box_cached(self.hulls[b_sidx], b_pos, b_rot, c_pos, c_rot, c_he, ha, hb, bs, 0, Float32(0.0))
                            if cm.has_collision:
                                _negate_manifold_normals(cm)
                        elif b_shape == BODY_SHAPE_MESH_BVH8 and b_sidx >= 0 and b_sidx < len(self.meshes):
                            var inv_q = b_rot.conjugate()
                            var lm = Self._collide_bvh8_box_scratch(
                                self.meshes[b_sidx], inv_q.rotate(c_pos - b_pos), (inv_q * c_rot).normalized(), c_he, scratch
                            )
                            for pi in range(lm.count):
                                var p = lm.get_point(pi)
                                cm.add_point(b_pos + b_rot.rotate(p.point), -b_rot.rotate(p.normal).normalized(), p.depth, p.id)
                        elif b_shape == BODY_SHAPE_HEIGHTFIELD and b_sidx >= 0 and b_sidx < len(self.heightfields):
                            var inv_q = b_rot.conjugate()
                            var lm = Self._collide_hf_box_scratch(
                                self.heightfields[b_sidx], inv_q.rotate(c_pos - b_pos), (inv_q * c_rot).normalized(), c_he, scratch
                            )
                            for pi in range(lm.count):
                                var p = lm.get_point(pi)
                                cm.add_point(b_pos + b_rot.rotate(p.point), -b_rot.rotate(p.normal).normalized(), p.depth, p.id)
                    else:
                        if b_shape == BODY_SHAPE_SPHERE:
                            cm = collide_sphere_sphere(c_pos, c_rad, b_pos, b_rad, 0, bs, Float32(0.0))
                        elif b_shape == BODY_SHAPE_BOX:
                            cm = collide_sphere_box(c_pos, c_rad, b_pos, b_rot, b_he, 0, bs, Float32(0.0))
                        elif b_shape == BODY_SHAPE_CAPSULE:
                            var b_ax = b_rot.rotate(Vec3(0.0, b_hh, 0.0))
                            cm = collide_sphere_capsule(c_pos, c_rad, b_pos - b_ax, b_pos + b_ax, b_rad, 0, bs, Float32(0.0))
                        elif b_shape == BODY_SHAPE_CONVEX_HULL and b_sidx >= 0 and b_sidx < len(self.hulls):
                            var ha = 0
                            cm = collide_convex_sphere_cached(self.hulls[b_sidx], b_pos, b_rot, c_pos, c_rad, ha, 0, bs, Float32(0.0))
                            if cm.has_collision:
                                _negate_manifold_normals(cm)
                        elif b_shape == BODY_SHAPE_MESH_BVH8 and b_sidx >= 0 and b_sidx < len(self.meshes):
                            var lp = b_rot.conjugate().rotate(c_pos - b_pos)
                            var lm = Self._collide_bvh8_sphere_scratch(self.meshes[b_sidx], lp, c_rad, scratch)
                            for pi in range(lm.count):
                                var p = lm.get_point(pi)
                                cm.add_point(b_pos + b_rot.rotate(p.point), -b_rot.rotate(p.normal).normalized(), p.depth, p.id)
                        elif b_shape == BODY_SHAPE_HEIGHTFIELD and b_sidx >= 0 and b_sidx < len(self.heightfields):
                            var lp = b_rot.conjugate().rotate(c_pos - b_pos)
                            var lm = Self._collide_hf_sphere_scratch(self.heightfields[b_sidx], lp, c_rad, scratch)
                            for pi in range(lm.count):
                                var p = lm.get_point(pi)
                                cm.add_point(b_pos + b_rot.rotate(p.point), -b_rot.rotate(p.normal).normalized(), p.depth, p.id)
                    if not cm.has_collision or cm.count == 0:
                        continue
                    var inv_pts = 1.0 / Float64(cm.count)
                    for cpi in range(cm.count):
                        var cp = cm.get_point(cpi)
                        if cp.depth <= Float32(0.0):
                            continue
                        var n_out = Vec3d.from_vec3(-cp.normal).normalized()
                        var cp_w = Vec3d.from_vec3(cp.point)
                        var b_arm = cp.point - b_com
                        var v_body = Vec3d.from_vec3(b_lin_vel + b_ang_vel.cross(b_arm))
                        var basis = _orthonormal_basis_d(n_out)
                        var b_inv_n = Float64(0.0)
                        var b_inv_t1 = Float64(0.0)
                        var b_inv_t2 = Float64(0.0)
                        if not b_is_static:
                            if has_live:
                                var inv_i_w = sbodies.inertia(sbi_r)
                                var r_n = b_arm.cross(n_out.to_vec3())
                                var r_t1 = b_arm.cross(basis[0].to_vec3())
                                var r_t2 = b_arm.cross(basis[1].to_vec3())
                                b_inv_n = Float64(b_inv_mass) + Float64(r_n.dot(inv_i_w.apply(r_n)))
                                b_inv_t1 = Float64(b_inv_mass) + Float64(r_t1.dot(inv_i_w.apply(r_t1)))
                                b_inv_t2 = Float64(b_inv_mass) + Float64(r_t2.dot(inv_i_w.apply(r_t2)))
                            else:
                                b_inv_n = Float64(b_inv_mass) + Float64(Self._angular_inv_eff_mass(self.bodies[bs], b_arm, n_out.to_vec3()))
                                b_inv_t1 = Float64(b_inv_mass) + Float64(Self._angular_inv_eff_mass(self.bodies[bs], b_arm, basis[0].to_vec3()))
                                b_inv_t2 = Float64(b_inv_mass) + Float64(Self._angular_inv_eff_mass(self.bodies[bs], b_arm, basis[1].to_vec3()))
                        self._artic_workspaces[ai].add_contact(
                            li, bs, b_is_static, Float64(b_inv_mass), cp_w, n_out,
                            Float64(cp.depth), col.friction, col.restitution,
                            b_arm, v_body, b_inv_n, b_inv_t1, b_inv_t2, inv_pts,
                        )
            # Collect articulation self-collision contacts honoring MJCF `<exclude>` & `<pair>` rules
            # into the SAME Delassus matrix (`link_idx_b >= 0`, bilateral `J_a - J_b`) (#040)
            if (
                self.articulations[ai].enable_self_collision
                or len(self.articulations[ai].pair_collider_a) > 0
            ) and n_cols >= 2:
                for ca in range(n_cols):
                    for cb in range(ca + 1, n_cols):
                        if not self.articulations[ai].allows_self_collision_pair(ca, cb):
                            continue
                        var col_a = self.articulations[ai].colliders[ca]
                        var col_b = self.articulations[ai].colliders[cb]
                        var la = col_a.link_idx
                        var lb = col_b.link_idx
                        var pa_w = (
                            self._artic_workspaces[ai].fk[la].r
                            + self._artic_workspaces[ai].fk[la].E.mul_transpose_vec(col_a.local_offset)
                        ).to_vec3()
                        var pb_w = (
                            self._artic_workspaces[ai].fk[lb].r
                            + self._artic_workspaces[ai].fk[lb].E.mul_transpose_vec(col_b.local_offset)
                        ).to_vec3()
                        var ra_w = (self._artic_workspaces[ai].fk[la].E.transpose().to_quat() * col_a.local_rot).normalized()
                        var rb_w = (self._artic_workspaces[ai].fk[lb].E.transpose().to_quat() * col_b.local_rot).normalized()
                        var scm = Self._collide_artic_colliders(col_a, pa_w, ra_w, la, col_b, pb_w, rb_w, lb)
                        if not scm.has_collision or scm.count == 0:
                            continue
                        var fric_ov = self.articulations[ai].pair_friction_override(ca, cb)
                        var mu_pair = fric_ov if fric_ov >= 0.0 else sqrt(max(0.0, col_a.friction * col_b.friction))
                        var rest_pair = max(col_a.restitution, col_b.restitution)
                        var inv_pts_sc = 1.0 / Float64(scm.count)
                        for cpi in range(scm.count):
                            var cp = scm.get_point(cpi)
                            if cp.depth <= Float32(0.0):
                                continue
                            var n_a = Vec3d.from_vec3(-cp.normal).normalized()
                            var cp_w = Vec3d.from_vec3(cp.point)
                            self._artic_workspaces[ai].add_self_contact(
                                la, lb, cp_w, n_a, Float64(cp.depth), mu_pair, rest_pair, inv_pts_sc
                            )

            # Assemble articulated Delassus matrix ONCE (zero-alloc ABA, world + bilateral self-collision)
            # and iteratively solve multi-contact impulses + friction with warm-start cache (#040)
            var n_solved = self._artic_workspaces[ai].solve_contacts_delassus(self.articulations[ai], sub_h_d, 8)
            for ci_s in range(n_solved):
                var c_sol = self._artic_workspaces[ai].contacts[ci_s]
                if c_sol.link_idx_b < 0 and not c_sol.b_is_static and (c_sol.lambda_n > 1.0e-8 or abs(c_sol.lambda_t1) > 1.0e-8 or abs(c_sol.lambda_t2) > 1.0e-8):
                    var j_body = (-c_sol.net_world_impulse()).to_vec3()
                    var bs_s = c_sol.body_slot
                    if bs_s >= 0 and bs_s < len(row_to_solver) and row_to_solver[bs_s] >= 0 and row_to_solver[bs_s] < sbodies.count:
                        var sbi = row_to_solver[bs_s]
                        var imp_b = j_body * Float32(c_sol.b_inv_mass)
                        var dw_b = sbodies.inertia(sbi).apply(c_sol.b_arm.cross(j_body))
                        sbodies.vx[sbi] += imp_b.x
                        sbodies.vy[sbi] += imp_b.y
                        sbodies.vz[sbi] += imp_b.z
                        sbodies.wx[sbi] += dw_b.x
                        sbodies.wy[sbi] += dw_b.y
                        sbodies.wz[sbi] += dw_b.z
                    elif bs_s >= 0 and bs_s < len(self.bodies):
                        deferred_wakes.append(_HookDeferredWakeImpulse(bs_s, j_body, c_sol.point_w.to_vec3()))

        # Phase 2: Pairwise Articulation-vs-Articulation Bilateral Delassus with Cross-Substep Warm-Start
        # `G = J_A M_A^{-1} J_A^T + J_B M_B^{-1} J_B^T` (#040)
        if n_isl_art >= 2:
            for idx_a in range(n_isl_art):
                var ai = artic_indices[idx_a]
                var n_cols_a = len(self.articulations[ai].colliders)
                var n_links_a = len(self.articulations[ai].links)
                if n_cols_a == 0 or n_links_a == 0:
                    continue
                for idx_b in range(idx_a + 1, n_isl_art):
                    var bi = artic_indices[idx_b]
                    var n_cols_b = len(self.articulations[bi].colliders)
                    var n_links_b = len(self.articulations[bi].links)
                    if n_cols_b == 0 or n_links_b == 0:
                        continue
                    if self.articulations[ai].total_dof == 0 and self.articulations[bi].total_dof == 0:
                        continue
                    pair_ws.clear_contacts()
                    for ca in range(n_cols_a):
                        var col_a = self.articulations[ai].colliders[ca]
                        var la = col_a.link_idx
                        if la < 0 or la >= n_links_a:
                            continue
                        var pa_w = (
                            self._artic_workspaces[ai].fk[la].r
                            + self._artic_workspaces[ai].fk[la].E.mul_transpose_vec(col_a.local_offset)
                        ).to_vec3()
                        var ra_w = (self._artic_workspaces[ai].fk[la].E.transpose().to_quat() * col_a.local_rot).normalized()
                        var rad_a = Float32(col_a.radius) + (
                            Float32(col_a.half_extents.y) if col_a.shape_kind == ARTIC_COLLIDER_CAPSULE else Float32(0.0)
                        )
                        for cb in range(n_cols_b):
                            var col_b = self.articulations[bi].colliders[cb]
                            var lb = col_b.link_idx
                            if lb < 0 or lb >= n_links_b:
                                continue
                            var pb_w = (
                                self._artic_workspaces[bi].fk[lb].r
                                + self._artic_workspaces[bi].fk[lb].E.mul_transpose_vec(col_b.local_offset)
                            ).to_vec3()
                            var rad_b = Float32(col_b.radius) + (
                                Float32(col_b.half_extents.y) if col_b.shape_kind == ARTIC_COLLIDER_CAPSULE else Float32(0.0)
                            )
                            var r_sum = rad_a + rad_b
                            if (pa_w - pb_w).length_squared() > r_sum * r_sum + Float32(1.0e-4):
                                continue
                            var rb_w = (self._artic_workspaces[bi].fk[lb].E.transpose().to_quat() * col_b.local_rot).normalized()
                            var pcm = Self._collide_artic_colliders(col_a, pa_w, ra_w, la, col_b, pb_w, rb_w, lb)
                            if not pcm.has_collision or pcm.count == 0:
                                continue
                            var mu_ab = sqrt(max(0.0, col_a.friction * col_b.friction))
                            var rest_ab = max(col_a.restitution, col_b.restitution)
                            var inv_pts_ab = 1.0 / Float64(pcm.count)
                            for cpi in range(pcm.count):
                                var cp = pcm.get_point(cpi)
                                if cp.depth <= Float32(0.0):
                                    continue
                                var n_a = Vec3d.from_vec3(-cp.normal).normalized()
                                var cp_w = Vec3d.from_vec3(cp.point)
                                pair_ws.add_pair_contact(
                                    la, lb, cp_w, n_a, Float64(cp.depth), mu_ab, rest_ab,
                                    self._artic_workspaces[ai].fk, self._artic_workspaces[bi].fk, inv_pts_ab,
                                    ai, bi,
                                )
                    if len(pair_ws.contacts) > 0:
                        var art_a = FeatherstoneArticulation("")
                        var ws_a = FeatherstoneWorkspace()
                        swap(art_a, self.articulations[ai])
                        swap(ws_a, self._artic_workspaces[ai])
                        _ = pair_ws.solve_pair_delassus(
                            art_a, ws_a, self.articulations[bi], self._artic_workspaces[bi], sub_h_d, 8
                        )
                        swap(art_a, self.articulations[ai])
                        swap(ws_a, self._artic_workspaces[ai])

        # Phase 3: Integrate island articulations via zero-alloc workspace ABA & record realized drive torques
        for idx_a in range(n_isl_art):
            var ai = artic_indices[idx_a]
            var has_cols = len(self.articulations[ai].colliders) > 0
            self._artic_workspaces[ai].save_prev_state(self.articulations[ai])
            self._artic_workspaces[ai].step_articulation_ws(
                self.articulations[ai], sub_h_d, grav_d, use_step_ext=has_cols, substeps=1
            )
            self.articulations[ai].record_drive_torques(
                self._artic_workspaces[ai].q_prev, self._artic_workspaces[ai].qd_prev, sub_h_d
            )

    def _step_xpbd_substep_coupled_all(
        mut self,
        sub_h: Float32,
        sub_t: Float32,
        row_to_solver: List[Int],
        mut sbodies: SolverBodies,
    ):
        """Runs ONE coupled substep of all active canonical tearable cloth, ropes, and
        Neo-Hookean TetMeshes directly inside `_solve_impl` against live sub-stepped
        `SolverBodies` with real broadphase `ChainCollider`s, `env_slots` terrain/mesh
        contacts, live `sub_t`, and per-deformable wind sampling."""
        if sub_h <= Float32(1.0e-8):
            return
        var cloth_indices = List[Int](capacity=len(self.tear_cloths))
        for ci in range(len(self.tear_cloths)):
            if self.tear_cloths[ci].active:
                cloth_indices.append(ci)
        var rope_indices = List[Int](capacity=len(self.tear_ropes))
        for ri in range(len(self.tear_ropes)):
            if self.tear_ropes[ri].active:
                rope_indices.append(ri)
        var tet_indices = List[Int](capacity=len(self.tet_meshes))
        for ti in range(len(self.tet_meshes)):
            if self.tet_meshes[ti].active:
                tet_indices.append(ti)
        var empty_coupled = List[Int]()
        var colliders = List[ChainCollider]()
        var env_slots = List[Int]()
        var cand_slots = List[Int]()
        self._step_xpbd_substep_island(
            cloth_indices,
            rope_indices,
            tet_indices,
            empty_coupled,
            sub_h,
            sub_t,
            row_to_solver,
            sbodies,
            colliders,
            env_slots,
            cand_slots,
        )

    def _step_xpbd_substep_island(
        mut self,
        cloth_indices: List[Int],
        rope_indices: List[Int],
        tet_indices: List[Int],
        coupled_slots: List[Int],
        sub_h: Float32,
        sub_t: Float32,
        row_to_solver: List[Int],
        mut sbodies: SolverBodies,
        mut colliders: List[ChainCollider],
        mut env_slots: List[Int],
        mut cand_slots: List[Int],
    ):
        """Thread-safe per-island substep for disjoint subsets of tearable cloth, ropes,
        and Neo-Hookean TetMeshes using caller-owned thread-local scratch (#037)."""
        if sub_h <= Float32(1.0e-8):
            return
        var has_wind = len(self.force_world.wind.sources) > 0 or len(self.force_world.wind.vorticles) > 0
        var default_filt = CollisionFilter(CAT_ALL, CAT_ALL, 0)

        for idx_c in range(len(cloth_indices)):
            var ci = cloth_indices[idx_c]
            if not self.tear_cloths[ci].active:
                continue
            var attached_sb = List[Int]()
            # Sync body-pinned ClothAnchors against live sub-stepped collider-origin frames (#037)
            for ai in range(len(self.tear_cloths[ci].anchors)):
                var bid = self.tear_cloths[ci].anchors[ai].body_id
                if bid >= 0:
                    var slot = self.find_slot_by_id(bid)
                    if slot >= 0 and slot < len(self.bodies) and self.bodies[slot].active:
                        var sbi = row_to_solver[slot] if slot < len(row_to_solver) else -1
                        var a_fr = Self._live_body_frame(self.bodies[slot], sbi, sbodies)
                        self.tear_cloths[ci].anchors[ai].world_pos = a_fr[0] + a_fr[1].rotate(self.tear_cloths[ci].anchors[ai].local_offset)
                        if sbi >= 0:
                            attached_sb.append(sbi)
            # Prepare live attachments in solver COM + principal-inertia frame (preserving persistent local_anchor, #037)
            var orig_atts = self.tear_cloths[ci].rigid_attachments.copy()
            for ri in range(len(self.tear_cloths[ci].rigid_attachments)):
                var bid = self.tear_cloths[ci].rigid_attachments[ri].body_id
                if bid >= 0:
                    var slot = self.find_slot_by_id(bid)
                    if slot >= 0 and slot < len(self.bodies) and self.bodies[slot].active:
                        var sbi = row_to_solver[slot] if slot < len(row_to_solver) else -1
                        if sbi >= 0 and sbi < sbodies.count:
                            self.tear_cloths[ci].rigid_attachments[ri].solver_body = sbi
                            var local_anchor = self._body_local_to_solver_com(slot, orig_atts[ri].local_anchor)
                            self.tear_cloths[ci].rigid_attachments[ri].local_anchor = local_anchor
                            attached_sb.append(sbi)
                        else:
                            self.tear_cloths[ci].rigid_attachments[ri].local_anchor = (
                                self.bodies[slot].pos + rotate_vec(self.bodies[slot].rot, orig_atts[ri].local_anchor)
                            )
                            self.tear_cloths[ci].rigid_attachments[ri].solver_body = -1
            self._gather_xpbd_colliders(
                self.tear_cloths[ci].position,
                self.tear_cloths[ci].velocity,
                sub_h,
                default_filt,
                row_to_solver,
                sbodies,
                colliders,
                env_slots,
                cand_slots,
                coupled_slots,
            )
            var cloth_cols = List[ChainCollider](capacity=len(colliders))
            for ki in range(len(colliders)):
                var skip_col = False
                for ai in range(len(attached_sb)):
                    if colliders[ki].solver_body == attached_sb[ai]:
                        skip_col = True
                        break
                if not skip_col:
                    cloth_cols.append(colliders[ki])
            var pp_wind_c = List[Vec3]()
            if has_wind and len(self.tear_cloths[ci].position) > 0:
                pp_wind_c = List[Vec3](capacity=len(self.tear_cloths[ci].position))
                for pi in range(len(self.tear_cloths[ci].position)):
                    pp_wind_c.append(self.force_world.wind_at(self.tear_cloths[ci].position[pi]))
            _ = self.tear_cloths[ci].step_coupled_substep(
                sub_h, sub_t, Vec3(), cloth_cols, sbodies, 3, pp_wind_c, bodies_live=True
            )
            # Restore static-body local_anchors while keeping updated lambdas
            for ri in range(len(orig_atts)):
                self.tear_cloths[ci].rigid_attachments[ri].local_anchor = orig_atts[ri].local_anchor
            Self._resolve_xpbd_env_contacts_particles(
                self.bodies, self.meshes, self.heightfields,
                self.tear_cloths[ci].position,
                self.tear_cloths[ci].previous,
                self.tear_cloths[ci].velocity,
                self.tear_cloths[ci].inv_mass,
                Float32(0.02),
                sub_h,
                env_slots,
                row_to_solver,
                sbodies,
            )

        for idx_r in range(len(rope_indices)):
            var ri = rope_indices[idx_r]
            if not self.tear_ropes[ri].active:
                continue
            var attached_sb_r = List[Int]()
            for ai in range(len(self.tear_ropes[ri].anchors)):
                var bid = self.tear_ropes[ri].anchors[ai].body_id
                if bid >= 0:
                    var slot = self.find_slot_by_id(bid)
                    if slot >= 0 and slot < len(self.bodies) and self.bodies[slot].active:
                        var sbi = row_to_solver[slot] if slot < len(row_to_solver) else -1
                        var a_fr = Self._live_body_frame(self.bodies[slot], sbi, sbodies)
                        self.tear_ropes[ri].anchors[ai].world_pos = a_fr[0] + a_fr[1].rotate(self.tear_ropes[ri].anchors[ai].local_offset)
                        if sbi >= 0:
                            attached_sb_r.append(sbi)
            var rope_atts = self.tear_ropes[ri].rigid_attachments.copy()
            for ai in range(len(rope_atts)):
                var bid = rope_atts[ai].body_id
                if bid >= 0:
                    var slot = self.find_slot_by_id(bid)
                    if slot >= 0 and slot < len(self.bodies) and self.bodies[slot].active:
                        var sbi = row_to_solver[slot] if slot < len(row_to_solver) else -1
                        if sbi >= 0 and sbi < sbodies.count:
                            rope_atts[ai].solver_body = sbi
                            rope_atts[ai].local_anchor = self._body_local_to_solver_com(slot, rope_atts[ai].local_anchor)
                            attached_sb_r.append(sbi)
                        else:
                            rope_atts[ai].local_anchor = (
                                self.bodies[slot].pos + rotate_vec(self.bodies[slot].rot, rope_atts[ai].local_anchor)
                            )
                            rope_atts[ai].solver_body = -1
            self._gather_xpbd_colliders(
                self.tear_ropes[ri].position,
                self.tear_ropes[ri].velocity,
                sub_h,
                default_filt,
                row_to_solver,
                sbodies,
                colliders,
                env_slots,
                cand_slots,
                coupled_slots,
            )
            var rope_cols = List[ChainCollider](capacity=len(colliders))
            for ki in range(len(colliders)):
                var skip_col = False
                for ai in range(len(attached_sb_r)):
                    if colliders[ki].solver_body == attached_sb_r[ai]:
                        skip_col = True
                        break
                if not skip_col:
                    rope_cols.append(colliders[ki])
            var pp_wind_r = List[Vec3]()
            if has_wind and len(self.tear_ropes[ri].position) > 0:
                pp_wind_r = List[Vec3](capacity=len(self.tear_ropes[ri].position))
                for pi in range(len(self.tear_ropes[ri].position)):
                    pp_wind_r.append(self.force_world.wind_at(self.tear_ropes[ri].position[pi]))
            _ = self.tear_ropes[ri].step_coupled_substep(
                sub_h, sub_t, Vec3(), rope_cols, rope_atts, sbodies, 3, pp_wind_r, bodies_live=True
            )
            for ai in range(len(rope_atts)):
                self.tear_ropes[ri].rigid_attachments[ai].lam = rope_atts[ai].lam
                self.tear_ropes[ri].rigid_attachments[ai].solver_body = rope_atts[ai].solver_body
            Self._resolve_xpbd_env_contacts_particles(
                self.bodies, self.meshes, self.heightfields,
                self.tear_ropes[ri].position,
                self.tear_ropes[ri].previous,
                self.tear_ropes[ri].velocity,
                self.tear_ropes[ri].inv_mass,
                self.tear_ropes[ri].radius,
                sub_h,
                env_slots,
                row_to_solver,
                sbodies,
            )

        for idx_t in range(len(tet_indices)):
            var ti = tet_indices[idx_t]
            if not self.tet_meshes[ti].active:
                continue
            var attached_sb = List[Int]()
            var orig_tet_atts = self.tet_meshes[ti].attachments.copy()
            for ai in range(len(self.tet_meshes[ti].attachments)):
                var bid = self.tet_meshes[ti].attachments[ai].body_id
                if bid >= 0:
                    var slot = self.find_slot_by_id(bid)
                    if slot >= 0 and slot < len(self.bodies) and self.bodies[slot].active:
                        var sbi = row_to_solver[slot] if slot < len(row_to_solver) else -1
                        if sbi >= 0 and sbi < sbodies.count:
                            self.tet_meshes[ti].attachments[ai].solver_body = sbi
                            var local_anchor = self._body_local_to_solver_com(slot, orig_tet_atts[ai].local_anchor)
                            self.tet_meshes[ti].attachments[ai].local_anchor = local_anchor
                            attached_sb.append(sbi)
                        else:
                            self.tet_meshes[ti].attachments[ai].local_anchor = (
                                self.bodies[slot].pos + rotate_vec(self.bodies[slot].rot, orig_tet_atts[ai].local_anchor)
                            )
                            self.tet_meshes[ti].attachments[ai].solver_body = -1
            self._gather_xpbd_colliders(
                self.tet_meshes[ti].position,
                self.tet_meshes[ti].velocity,
                sub_h,
                default_filt,
                row_to_solver,
                sbodies,
                colliders,
                env_slots,
                cand_slots,
                coupled_slots,
            )
            var tet_cols = List[ChainCollider](capacity=len(colliders))
            for ki in range(len(colliders)):
                var skip_col = False
                for ai in range(len(attached_sb)):
                    if colliders[ki].solver_body == attached_sb[ai]:
                        skip_col = True
                        break
                if not skip_col:
                    tet_cols.append(colliders[ki])
            self.tet_meshes[ti].step_substep(sub_h, sub_t, tet_cols, sbodies, 3, bodies_live=True)
            for ai in range(len(orig_tet_atts)):
                self.tet_meshes[ti].attachments[ai].local_anchor = orig_tet_atts[ai].local_anchor
            Self._resolve_xpbd_env_contacts_particles(
                self.bodies, self.meshes, self.heightfields,
                self.tet_meshes[ti].position,
                self.tet_meshes[ti].previous,
                self.tet_meshes[ti].velocity,
                self.tet_meshes[ti].inv_mass,
                Float32(0.02),
                sub_h,
                env_slots,
                row_to_solver,
                sbodies,
            )

    # =========================================================================
    # F13: Two-Way ArticulatedRagdoll Hosting
    # =========================================================================

    @always_inline
    def _ragdoll_pair_allowed(self, row_a: Int, row_b: Int) -> Bool:
        var ra = self.bodies[row_a].ragdoll_slot
        if ra < 0 or ra != self.bodies[row_b].ragdoll_slot:
            return True
        if ra >= len(self.ragdolls):
            return True
        return self.ragdolls[ra].allows_self_pair(
            self.bodies[row_a].ragdoll_limb, self.bodies[row_b].ragdoll_limb
        )

    def _sync_ragdoll_joint_params(mut self, r_slot: Int):
        ref hr = self.ragdolls[r_slot]
        var n = len(hr.rag.limbs)
        for i in range(n):
            var ji = hr.joint_indices[i]
            if ji < 0 or ji >= len(self.six_dof_joints):
                continue
            ref def_i = hr.rag.limbs[i]
            var p = def_i.parent_limb
            if p < 0 or p >= n:
                continue
            ref st_i = hr.rag.states[i]
            ref st_p = hr.rag.states[p]
            var q_ax = hr.axis_align_quats[i]
            ref j6 = self.six_dof_joints[ji]
            var lm = hr.rag.limb_motor[i] if i < len(hr.rag.limb_motor) else Float32(1.0)
            var eff_motor = hr.rag.motor_scale * max(Float32(0.0), lm)
            var i_eff = Float32(1.0) / max(Float32(1.0e-5), st_i.inv_inertia_trans + st_p.inv_inertia_trans)
            var kp = def_i.active_stiffness * eff_motor
            var kd = def_i.active_damping * eff_motor
            var omega = sqrt(max(Float32(0.0), kp / i_eff))
            var hz = omega / (Float32(2.0) * PI)
            var zeta = kd / (Float32(2.0) * max(Float32(1.0e-4), i_eff * omega)) if omega > Float32(1.0e-4) else Float32(1.0)
            j6.enable_angular_drive = (not hr.rag.is_limp) and (eff_motor > Float32(1.0e-5)) and (hz > Float32(1.0e-5))
            j6.angular_hertz = hz
            j6.angular_damping = max(Float32(0.1), min(Float32(4.0), zeta))
            j6.max_angular_torque = def_i.max_torque * eff_motor
            j6.angular_target = ((def_i.rest_local_rot * q_ax).conjugate() * st_i.target_local_rot * q_ax).normalized()

    def add_ragdoll(mut self, var rag: ArticulatedRagdoll) -> Int:
        var r_slot = len(self.ragdolls)
        var group = -(10000 + r_slot)
        rag.is_active = True
        var hr = _HostedRagdoll(rag^, group)
        hr.rebuild_self_pair_bitset()
        var n = len(hr.rag.limbs)
        var filt = CollisionFilter(CAT_PROP_PIECE, CAT_ALL, 0 if hr.rag.enable_self_collision else group)
        var g_scale = Float32(1.0) if hr.rag.gravity.length_squared() > Float32(1.0e-6) else Float32(0.0)

        for i in range(n):
            ref def_i = hr.rag.limbs[i]
            ref st_i = hr.rag.states[i]
            var q_align = _shortest_arc_quat(Vec3(0.0, 1.0, 0.0), def_i.local_axis)
            var b_slot = self.add_capsule(
                st_i.com_pos,
                def_i.radius * hr.rag.scale,
                Float32(0.5) * def_i.length * hr.rag.scale,
                def_i.mass,
                rot=(st_i.rotation * q_align).normalized(),
                friction=hr.rag.floor_friction,
                restitution=Float32(0.05),
                filter=filt,
            )
            ref b = self.bodies[b_slot]
            b.ragdoll_slot = r_slot
            b.ragdoll_limb = i
            var i_trans = Float32(1.0) / max(Float32(1.0e-6), st_i.inv_inertia_trans)
            var i_axial = Float32(1.0) / max(Float32(1.0e-6), st_i.inv_inertia_axial)
            b.local_inertia = Vec3(i_trans, i_axial, i_trans)
            b.linear_vel = st_i.linear_vel
            b.angular_vel = st_i.angular_vel
            b.linear_damping = hr.rag.linear_damping
            b.angular_damping = hr.rag.angular_damping
            b.gravity_scale = g_scale
            b.can_sleep = False
            b.active = True
            b.awake = True
            hr.limb_body_ids.append(b.id)
            hr.limb_align_quats.append(q_align)
            var ax_src = def_i.hinge_axis_local if def_i.is_hinge else def_i.local_axis
            hr.axis_align_quats.append(_shortest_arc_quat(Vec3(1.0, 0.0, 0.0), ax_src))
            hr.joint_indices.append(-1)

        for i in range(n):
            ref def_i = hr.rag.limbs[i]
            var p = def_i.parent_limb
            if p < 0 or p >= n:
                continue
            ref def_p = hr.rag.limbs[p]
            var q_align_p = hr.limb_align_quats[p]
            var q_align_i = hr.limb_align_quats[i]
            var q_ax = hr.axis_align_quats[i]

            var j6 = SixDofMotorJoint()
            j6.body_a = hr.limb_body_ids[p]
            j6.body_b = hr.limb_body_ids[i]
            j6.local_anchor_a = q_align_p.conjugate().rotate((def_i.parent_anchor_local - def_p.local_com_offset) * hr.rag.scale)
            j6.local_anchor_b = q_align_i.conjugate().rotate((-def_i.local_com_offset) * hr.rag.scale)
            j6.enable_linear_limit = True
            j6.linear_lower = Vec3()
            j6.linear_upper = Vec3()
            j6.linear_hertz = Float32(30.0)
            j6.linear_damping = Float32(1.0)
            j6.local_frame_a = (q_align_p.conjugate() * def_i.rest_local_rot * q_ax).normalized()
            j6.local_frame_b = (q_align_i.conjugate() * q_ax).normalized()
            j6.enable_angular_limit = True
            if def_i.is_hinge:
                j6.twist_lower = def_i.hinge_min_rad
                j6.twist_upper = def_i.hinge_max_rad
                var lat = min(def_i.swing_cone_rad, Float32(0.02))
                j6.swing_y_limit = lat
                j6.swing_z_limit = lat
            else:
                j6.twist_lower = def_i.twist_min_rad
                j6.twist_upper = def_i.twist_max_rad
                j6.swing_y_limit = def_i.swing_cone_rad
                j6.swing_z_limit = def_i.swing_cone_rad
            hr.joint_indices[i] = self.add_six_dof_joint(j6^)

        self.ragdolls.append(hr^)
        self._sync_ragdoll_joint_params(r_slot)
        return r_slot

    def ragdoll_state(self, slot: Int) -> ArticulatedRagdoll:
        if slot < 0 or slot >= len(self.ragdolls):
            return ArticulatedRagdoll()
        return self.ragdolls[slot].rag.copy()

    def sync_ragdoll_states_into(self, slot: Int, mut dst: ArticulatedRagdoll):
        """Copies only live per-limb poses/velocities & timers from hosted ragdoll `slot`
        into `dst` in place (zero `ArticulatedRagdoll` deep copies)."""
        if slot < 0 or slot >= len(self.ragdolls):
            return
        ref src = self.ragdolls[slot].rag
        dst.is_active = src.is_active
        dst.is_limp = src.is_limp
        dst.motor_scale = src.motor_scale
        dst.still_seconds = src.still_seconds
        dst.target_root_world_rot = src.target_root_world_rot
        dst.enable_self_collision = src.enable_self_collision
        dst.self_collision_masks = src.self_collision_masks.copy()
        dst.enable_gravity_comp = src.enable_gravity_comp
        dst.use_physical_balance = src.use_physical_balance
        var n_st = len(src.states)
        if len(dst.states) != n_st:
            dst.states = src.states.copy()
        else:
            for i in range(n_st):
                dst.states[i] = src.states[i]

    def set_ragdoll_active(mut self, slot: Int, active: Bool):
        if slot < 0 or slot >= len(self.ragdolls):
            return
        if self.ragdolls[slot].rag.is_active == active:
            return
        self.ragdolls[slot].rag.is_active = active
        for i in range(len(self.ragdolls[slot].limb_body_ids)):
            var bid = self.ragdolls[slot].limb_body_ids[i]
            var b_slot = -1
            if bid >= 0 and bid < len(self.id_to_slot):
                b_slot = self.id_to_slot[bid]
            if b_slot < 0 or b_slot >= len(self.bodies) or self.bodies[b_slot].id != bid:
                for k in range(len(self.bodies)):
                    if self.bodies[k].id == bid:
                        b_slot = k
                        break
            if b_slot >= 0 and b_slot < len(self.bodies):
                self.bodies[b_slot].active = active
                self.bodies[b_slot].awake = active
                self.bodies[b_slot].sleep_ticks = 0
                self._set_id_slot(bid, b_slot)
                if active:
                    self.islands.set_single(b_slot, bid)
                else:
                    self.islands.drop(b_slot)
        for i in range(len(self.ragdolls[slot].joint_indices)):
            var ji = self.ragdolls[slot].joint_indices[i]
            if ji >= 0 and ji < len(self.six_dof_joints):
                if active:
                    self.six_dof_joints[ji].broken = False
                    self.six_dof_joints[ji].reset_warm_impulses()
                else:
                    self.six_dof_joints[ji].broken = True
        self._island_index_dirty = True
        self._bp_topology_dirty = True
        self.rebuild_broadphase()

    def remove_ragdoll(mut self, slot: Int, remove_bodies: Bool = True):
        if slot < 0 or slot >= len(self.ragdolls):
            return
        self.ragdolls[slot].rag.is_active = False
        for i in range(len(self.ragdolls[slot].joint_indices)):
            var ji = self.ragdolls[slot].joint_indices[i]
            if ji >= 0 and ji < len(self.six_dof_joints):
                self.six_dof_joints[ji].broken = True
        if remove_bodies:
            for i in range(len(self.ragdolls[slot].limb_body_ids)):
                var bid = self.ragdolls[slot].limb_body_ids[i]
                var b_slot = self.find_slot_by_id(bid)
                if b_slot >= 0:
                    self.bodies[b_slot].active = False
                    self.bodies[b_slot].awake = False
                    self.islands.drop(b_slot)
            self._island_index_dirty = True
            self._bp_topology_dirty = True
            self.rebuild_broadphase()

    def sync_ragdoll_from_state(mut self, slot: Int, rag: ArticulatedRagdoll):
        if slot < 0 or slot >= len(self.ragdolls):
            return
        var was_active = self.ragdolls[slot].rag.is_active
        if len(self.ragdolls[slot].rag.limbs) == len(rag.limbs) and len(self.ragdolls[slot].rag.states) == len(rag.states):
            ref dst = self.ragdolls[slot].rag
            dst.is_active = rag.is_active
            dst.is_limp = rag.is_limp
            dst.motor_scale = rag.motor_scale
            dst.still_seconds = rag.still_seconds
            dst.gravity = rag.gravity
            dst.target_root_world_rot = rag.target_root_world_rot
            dst.has_floor = rag.has_floor
            dst.floor_normal = rag.floor_normal
            dst.floor_offset = rag.floor_offset
            dst.floor_friction = rag.floor_friction
            dst.enable_self_collision = rag.enable_self_collision
            dst.self_collision_masks = rag.self_collision_masks.copy()
            dst.enable_gravity_comp = rag.enable_gravity_comp
            dst.use_physical_balance = rag.use_physical_balance
            dst.drive_on = rag.drive_on
            dst.drive_from_pos = rag.drive_from_pos.copy()
            dst.drive_to_pos = rag.drive_to_pos.copy()
            dst.drive_from_rot = rag.drive_from_rot.copy()
            dst.drive_to_rot = rag.drive_to_rot.copy()
            dst.drive_vel = rag.drive_vel.copy()
            dst.drive_omega = rag.drive_omega.copy()
            dst.drive_strength = rag.drive_strength.copy()
            dst.limb_motor = rag.limb_motor.copy()
            for i in range(len(rag.states)):
                dst.states[i] = rag.states[i]
        else:
            self.ragdolls[slot].rag = rag.copy()
        self.ragdolls[slot].rebuild_self_pair_bitset()
        var g_scale = Float32(1.0) if rag.gravity.length_squared() > Float32(1.0e-6) else Float32(0.0)
        var n_limbs = len(self.ragdolls[slot].limb_body_ids)
        var n_states = len(rag.states)
        var any_bp_changed = (was_active != rag.is_active) or (n_states > 0)
        for i in range(n_limbs):
            var bid = self.ragdolls[slot].limb_body_ids[i]
            var b_slot = -1
            if bid >= 0 and bid < len(self.id_to_slot):
                b_slot = self.id_to_slot[bid]
            if b_slot < 0 or b_slot >= len(self.bodies) or self.bodies[b_slot].id != bid:
                for k in range(len(self.bodies)):
                    if self.bodies[k].id == bid:
                        b_slot = k
                        break
            if b_slot >= 0 and b_slot < len(self.bodies):
                ref b = self.bodies[b_slot]
                if b.active != rag.is_active:
                    any_bp_changed = True
                if i < n_states:
                    var q_align = self.ragdolls[slot].limb_align_quats[i]
                    ref st_i = rag.states[i]
                    b.pos = st_i.com_pos
                    b.rot = (st_i.rotation * q_align).normalized()
                    b.linear_vel = st_i.linear_vel
                    b.angular_vel = st_i.angular_vel
                b.gravity_scale = g_scale
                b.active = rag.is_active
                b.awake = rag.is_active
                b.sleep_ticks = 0
                self._set_id_slot(bid, b_slot)
                if rag.is_active:
                    if (not was_active) or b_slot >= len(self.islands.label) or self.islands.label[b_slot] == NO_ISLAND:
                        self.islands.set_single(b_slot, bid)
                        self._island_index_dirty = True
                else:
                    self.islands.drop(b_slot)
                    self._island_index_dirty = True
        for i in range(len(self.ragdolls[slot].joint_indices)):
            var ji = self.ragdolls[slot].joint_indices[i]
            if ji >= 0 and ji < len(self.six_dof_joints):
                if rag.is_active:
                    self.six_dof_joints[ji].broken = False
                    self.six_dof_joints[ji].reset_warm_impulses()
                else:
                    self.six_dof_joints[ji].broken = True
        self._sync_ragdoll_joint_params(slot)
        if any_bp_changed:
            self.rebuild_broadphase()

    def set_ragdoll_targets(
        mut self,
        slot: Int,
        target_local_rots: List[Quat],
        target_root_rot: Quat,
        motor_scale: Float32,
        is_limp: Bool,
        limb_motor: List[Float32] = List[Float32](),
    ):
        if slot < 0 or slot >= len(self.ragdolls):
            return
        ref hr = self.ragdolls[slot]
        hr.rag.target_root_world_rot = target_root_rot
        hr.rag.motor_scale = motor_scale
        hr.rag.is_limp = is_limp
        for i in range(min(len(hr.rag.states), len(target_local_rots))):
            hr.rag.states[i].target_local_rot = target_local_rots[i]
        if len(limb_motor) > 0:
            hr.rag.limb_motor = limb_motor.copy()
        self._sync_ragdoll_joint_params(slot)

    def set_ragdoll_world_targets(
        mut self,
        slot: Int,
        targets_pos: List[Vec3],
        targets_rot: List[Quat],
        drive_strength: List[Float32],
        limb_motor: List[Float32],
        dt: Float32,
        snap: Bool = False,
    ):
        """Updates per-limb world-space PD targets, `drive_strength`, and `limb_motor` on a hosted ragdoll."""
        if slot < 0 or slot >= len(self.ragdolls):
            return
        ref hr = self.ragdolls[slot]
        hr.rag.set_world_targets(targets_pos, targets_rot, dt, snap)
        if len(drive_strength) > 0:
            hr.rag.drive_strength = drive_strength.copy()
        if len(limb_motor) > 0:
            hr.rag.limb_motor = limb_motor.copy()
        self._sync_ragdoll_joint_params(slot)

    def clear_ragdoll_world_targets(mut self, slot: Int):
        if slot >= 0 and slot < len(self.ragdolls):
            self.ragdolls[slot].rag.clear_world_targets()

    def apply_ragdoll_impulse(
        mut self,
        slot: Int,
        limb_idx: Int,
        world_impulse: Vec3,
        world_point: Vec3,
    ):
        if slot < 0 or slot >= len(self.ragdolls):
            return
        if limb_idx < 0 or limb_idx >= len(self.ragdolls[slot].limb_body_ids):
            return
        self.ragdolls[slot].rag.still_seconds = Float32(0.0)
        var b_slot = self.find_slot_by_id(self.ragdolls[slot].limb_body_ids[limb_idx])
        if b_slot >= 0:
            self.apply_impulse_at(b_slot, world_impulse, world_point)

    def _prepare_xpbd_and_ragdolls_pre_solve(mut self):
        var pad = Vec3(0.5, 0.5, 0.5)
        var default_filt = CollisionFilter(CAT_ALL, CAT_ALL, 0)
        for ci in range(len(self.tear_cloths)):
            if not self.tear_cloths[ci].active:
                continue
            for ai in range(len(self.tear_cloths[ci].rigid_attachments)):
                var bid = self.tear_cloths[ci].rigid_attachments[ai].body_id
                if bid >= 0:
                    var slot = self.find_slot_by_id(bid)
                    if slot >= 0:
                        self.wake(slot)
            if len(self.tear_cloths[ci].position) > 0:
                var lo = self.tear_cloths[ci].position[0]
                var hi = self.tear_cloths[ci].position[0]
                for pi in range(1, len(self.tear_cloths[ci].position)):
                    var p = self.tear_cloths[ci].position[pi]
                    lo = Vec3(min(lo.x, p.x), min(lo.y, p.y), min(lo.z, p.z))
                    hi = Vec3(max(hi.x, p.x), max(hi.y, p.y), max(hi.z, p.z))
                var cands = List[Int]()
                self._query_bvh8_aabb_candidates(lo - pad, hi + pad, default_filt, -1, cands)
                for k in range(len(cands)):
                    var cs = cands[k]
                    if cs >= 0 and not self.bodies[cs].is_static and not self.bodies[cs].awake:
                        self.wake(cs)
        for ri in range(len(self.tear_ropes)):
            if not self.tear_ropes[ri].active:
                continue
            for ai in range(len(self.tear_ropes[ri].rigid_attachments)):
                var bid = self.tear_ropes[ri].rigid_attachments[ai].body_id
                if bid >= 0:
                    var slot = self.find_slot_by_id(bid)
                    if slot >= 0:
                        self.wake(slot)
            if len(self.tear_ropes[ri].position) > 0:
                var lo = self.tear_ropes[ri].position[0]
                var hi = self.tear_ropes[ri].position[0]
                for pi in range(1, len(self.tear_ropes[ri].position)):
                    var p = self.tear_ropes[ri].position[pi]
                    lo = Vec3(min(lo.x, p.x), min(lo.y, p.y), min(lo.z, p.z))
                    hi = Vec3(max(hi.x, p.x), max(hi.y, p.y), max(hi.z, p.z))
                var cands = List[Int]()
                self._query_bvh8_aabb_candidates(lo - pad, hi + pad, default_filt, -1, cands)
                for k in range(len(cands)):
                    var cs = cands[k]
                    if cs >= 0 and not self.bodies[cs].is_static and not self.bodies[cs].awake:
                        self.wake(cs)
        for ti in range(len(self.tet_meshes)):
            if not self.tet_meshes[ti].active:
                continue
            for ai in range(len(self.tet_meshes[ti].attachments)):
                var bid = self.tet_meshes[ti].attachments[ai].body_id
                if bid >= 0:
                    var slot = self.find_slot_by_id(bid)
                    if slot >= 0:
                        self.wake(slot)
            if len(self.tet_meshes[ti].position) > 0:
                var lo = self.tet_meshes[ti].position[0]
                var hi = self.tet_meshes[ti].position[0]
                for pi in range(1, len(self.tet_meshes[ti].position)):
                    var p = self.tet_meshes[ti].position[pi]
                    lo = Vec3(min(lo.x, p.x), min(lo.y, p.y), min(lo.z, p.z))
                    hi = Vec3(max(hi.x, p.x), max(hi.y, p.y), max(hi.z, p.z))
                var cands = List[Int]()
                self._query_bvh8_aabb_candidates(lo - pad, hi + pad, default_filt, -1, cands)
                for k in range(len(cands)):
                    var cs = cands[k]
                    if cs >= 0 and not self.bodies[cs].is_static and not self.bodies[cs].awake:
                        self.wake(cs)

        for ri in range(len(self.ragdolls)):
            if not self.ragdolls[ri].rag.is_active:
                continue
            self._sync_ragdoll_joint_params(ri)
            ref hr = self.ragdolls[ri]
            var n_l = len(hr.limb_body_ids)
            if (not hr.rag.is_limp) and hr.rag.motor_scale > Float32(1.0e-5) and n_l > 0:
                # 1. RNEA subtree gravity-compensation torque feedforward across articulated limbs
                if hr.rag.enable_gravity_comp and hr.rag.gravity.length_squared() > Float32(1.0e-6):
                    var g_vec = hr.rag.gravity
                    var sub_mass = List[Float32](length=n_l, fill=Float32(0.0))
                    var sub_com_sum = List[Vec3](length=n_l, fill=Vec3())
                    var limb_slots = List[Int](length=n_l, fill=-1)
                    for li in range(n_l):
                        var ls = self.find_slot_by_id(hr.limb_body_ids[li])
                        limb_slots[li] = ls
                        if ls >= 0 and self.bodies[ls].active:
                            var m = self.bodies[ls].mass
                            sub_mass[li] = m
                            sub_com_sum[li] = self.bodies[ls].pos * m
                    # Reverse-order accumulation from distal limbs to root
                    for li in range(n_l - 1, 0, -1):
                        var p = hr.rag.limbs[li].parent_limb
                        if p >= 0 and p < n_l:
                            sub_mass[p] += sub_mass[li]
                            sub_com_sum[p] = sub_com_sum[p] + sub_com_sum[li]
                    for li in range(1, n_l):
                        var ls = limb_slots[li]
                        var p = hr.rag.limbs[li].parent_limb
                        if ls < 0 or p < 0 or p >= n_l or limb_slots[p] < 0 or sub_mass[li] <= Float32(1.0e-5):
                            continue
                        var ps = limb_slots[p]
                        var j_anchor = self.bodies[ls].pos - self.bodies[ls].rot.rotate(
                            hr.limb_align_quats[li].conjugate().rotate(hr.rag.limbs[li].local_com_offset * hr.rag.scale)
                        )
                        var sub_com = sub_com_sum[li] * (Float32(1.0) / sub_mass[li])
                        var r_arm = sub_com - j_anchor
                        var tau_grav = r_arm.cross(g_vec * sub_mass[li]) * Float32(-1.0) * hr.rag.motor_scale
                        var cap = hr.rag.limbs[li].max_torque * hr.rag.motor_scale
                        var tl = tau_grav.length()
                        if cap > Float32(0.0) and tl > cap:
                            tau_grav = tau_grav * (cap / tl)
                        self.bodies[ls].torque_accum = self.bodies[ls].torque_accum + tau_grav
                        self.bodies[ps].torque_accum = self.bodies[ps].torque_accum - tau_grav

                # 2. Root attitude PD + grounded Capture-Point support-reaction lean correction
                if hr.rag.root_attitude_stiffness > Float32(0.0):
                    var s0 = self.find_slot_by_id(hr.limb_body_ids[0])
                    if s0 >= 0 and not self.bodies[s0].is_static:
                        var target_rot = hr.rag.target_root_world_rot
                        var support_slot = -1
                        if hr.rag.use_physical_balance:
                            # Compute whole-body CoM, CoM velocity & lowest grounded support limb
                            var tot_m = Float32(0.0)
                            var com = Vec3()
                            var com_v = Vec3()
                            var min_y = Float32(1.0e9)
                            var sup_pos = self.bodies[s0].pos
                            for li in range(n_l):
                                var ls = self.find_slot_by_id(hr.limb_body_ids[li])
                                if ls >= 0 and self.bodies[ls].active:
                                    var m = self.bodies[ls].mass
                                    tot_m += m
                                    com = com + self.bodies[ls].pos * m
                                    com_v = com_v + self.bodies[ls].linear_vel * m
                                    var foot_y = self.bodies[ls].pos.y - self.bodies[ls].half_height - self.bodies[ls].radius
                                    if foot_y < min_y:
                                        min_y = foot_y
                                        sup_pos = self.bodies[ls].pos
                                        support_slot = ls
                            if tot_m > Float32(1.0e-5):
                                com = com * (Float32(1.0) / tot_m)
                                com_v = com_v * (Float32(1.0) / tot_m)
                                var h_com = max(Float32(0.25), com.y - min_y)
                                var omega0 = sqrt(max(Float32(0.1), self.gravity) / h_com)
                                var cp_x = com.x + com_v.x / omega0
                                var cp_z = com.z + com_v.z / omega0
                                var ex = max(Float32(-0.35), min(Float32(0.35), (sup_pos.x - cp_x) * Float32(0.45)))
                                var ez = max(Float32(-0.35), min(Float32(0.35), (sup_pos.z - cp_z) * Float32(0.45)))
                                var cp_lean = Quat.from_axis_angle(Vec3(0.0, 0.0, 1.0), -ex) * Quat.from_axis_angle(Vec3(1.0, 0.0, 0.0), ez)
                                target_rot = (cp_lean * target_rot).normalized()
                        ref b0 = self.bodies[s0]
                        var q_limb0 = (b0.rot * hr.limb_align_quats[0].conjugate()).normalized()
                        var err_r = _quat_to_scaled_angle_w(target_rot * q_limb0.conjugate())
                        var kp_r = hr.rag.root_attitude_stiffness * hr.rag.motor_scale
                        var kd_r = hr.rag.root_attitude_damping * hr.rag.motor_scale
                        var max_tau_r = hr.rag.root_attitude_max_torque * hr.rag.motor_scale
                        var tau_r = err_r * kp_r - b0.angular_vel * kd_r
                        var tlen = tau_r.length()
                        if tlen > max_tau_r and tlen > Float32(1.0e-6):
                            tau_r = tau_r * (max_tau_r / tlen)
                        b0.torque_accum = b0.torque_accum + tau_r
                        if hr.rag.use_physical_balance and support_slot >= 0 and support_slot != s0 and not self.bodies[support_slot].is_static:
                            # Equal-and-opposite reaction torque into grounded support limb
                            self.bodies[support_slot].torque_accum = self.bodies[support_slot].torque_accum - tau_r * Float32(0.5)
                        self.wake(s0)

                # 3. Per-limb world-space PD drives (PhysicalAnimator PA_BLEND hosted two-way in PhysicsWorld!)
                if self.ragdolls[ri].rag.drive_on and len(self.ragdolls[ri].rag.drive_to_pos) == n_l and len(self.ragdolls[ri].rag.drive_to_rot) == n_l:
                    comptime TAU_DRIVE: Float32 = 6.28318530717958647692
                    var wl = TAU_DRIVE * self.ragdolls[ri].rag.drive_linear_hz
                    var wa = TAU_DRIVE * self.ragdolls[ri].rag.drive_angular_hz
                    var dr_damp = self.ragdolls[ri].rag.drive_damping_ratio
                    var dr_max_a = self.ragdolls[ri].rag.drive_max_accel
                    var dr_max_aa = self.ragdolls[ri].rag.drive_max_ang_accel
                    for li in range(n_l):
                        var st_d = self.ragdolls[ri].rag.drive_strength[li] if li < len(self.ragdolls[ri].rag.drive_strength) else Float32(1.0)
                        if st_d <= Float32(1.0e-4):
                            continue
                        var ls = self.find_slot_by_id(self.ragdolls[ri].limb_body_ids[li])
                        if ls < 0 or not self.bodies[ls].active or self.bodies[ls].is_static:
                            continue
                        var tgt_p = self.ragdolls[ri].rag.drive_to_pos[li]
                        var tgt_r = self.ragdolls[ri].rag.drive_to_rot[li]
                        var dvel = self.ragdolls[ri].rag.drive_vel[li] if li < len(self.ragdolls[ri].rag.drive_vel) else Vec3()
                        var dom = self.ragdolls[ri].rag.drive_omega[li] if li < len(self.ragdolls[ri].rag.drive_omega) else Vec3()
                        var align_q = self.ragdolls[ri].limb_align_quats[li]
                        var kl = wl * wl * st_d
                        var dl = Float32(2.0) * dr_damp * wl * st_d
                        var ka = wa * wa * st_d
                        var da = Float32(2.0) * dr_damp * wa * st_d
                        var e_pos = tgt_p - self.bodies[ls].pos
                        var acc = e_pos * kl + (dvel - self.bodies[ls].linear_vel) * dl
                        var acc_l = acc.length()
                        if acc_l > dr_max_a and acc_l > Float32(1.0e-6):
                            acc = acc * (dr_max_a / acc_l)
                        self.bodies[ls].force_accum = self.bodies[ls].force_accum + acc * self.bodies[ls].mass

                        var q_limb = (self.bodies[ls].rot * align_q.conjugate()).normalized()
                        var e_rot = _quat_to_scaled_angle_w(tgt_r * q_limb.conjugate())
                        var alpha_acc = e_rot * ka + (dom - self.bodies[ls].angular_vel) * da
                        var aa_l = alpha_acc.length()
                        if aa_l > dr_max_aa and aa_l > Float32(1.0e-6):
                            alpha_acc = alpha_acc * (dr_max_aa / aa_l)
                        var i_avg = (self.bodies[ls].local_inertia.x + self.bodies[ls].local_inertia.y + self.bodies[ls].local_inertia.z) * Float32(1.0 / 3.0)
                        self.bodies[ls].torque_accum = self.bodies[ls].torque_accum + alpha_acc * i_avg
                        self.wake(ls)

    def _sync_m2_post_solve(mut self, dt: Float32):
        for vi in range(len(self.vehicles)):
            if not self.vehicles[vi].active:
                continue
            var slot = self.find_slot_by_id(self.vehicles[vi].body_id)
            if slot >= 0:
                ref b = self.bodies[slot]
                self.vehicles[vi].chassis.pos = b.pos
                self.vehicles[vi].chassis.rot = b.rot
                self.vehicles[vi].chassis.linear_vel = b.linear_vel
                self.vehicles[vi].chassis.angular_vel = b.angular_vel

        for ai in range(len(self.aero_bodies)):
            if not self.aero_bodies[ai].active:
                continue
            var slot = self.find_slot_by_id(self.aero_bodies[ai].body_id)
            if slot >= 0:
                ref b = self.bodies[slot]
                self.aero_bodies[ai].state.pos = b.pos
                self.aero_bodies[ai].state.rot = b.rot
                self.aero_bodies[ai].state.linear_vel = b.linear_vel
                self.aero_bodies[ai].state.angular_vel = b.angular_vel

        for ri in range(len(self.ragdolls)):
            if not self.ragdolls[ri].rag.is_active:
                continue
            ref hr = self.ragdolls[ri]
            var n = min(len(hr.limb_body_ids), len(hr.rag.states))
            for i in range(n):
                var b_slot = self.find_slot_by_id(hr.limb_body_ids[i])
                if b_slot >= 0:
                    ref b = self.bodies[b_slot]
                    hr.rag.states[i].com_pos = b.pos
                    hr.rag.states[i].rotation = (b.rot * hr.limb_align_quats[i].conjugate()).normalized()
                    hr.rag.states[i].linear_vel = b.linear_vel
                    hr.rag.states[i].angular_vel = b.angular_vel
            hr.rag.steps_taken += 1
            if hr.rag.mean_speed() < SETTLE_SPEED * hr.rag.scale:
                hr.rag.still_seconds += dt
            else:
                hr.rag.still_seconds = Float32(0.0)

    def body_id(self, slot: Int) -> Int:
        if slot < 0 or slot >= len(self.bodies):
            return -1
        return self.bodies[slot].id

    @always_inline
    def find_slot_by_id(self, id: Int) -> Int:
        """O(1) direct table lookup from `body.id` to active `bodies` slot."""
        if id < 0 or id >= len(self.id_to_slot):
            return -1
        var slot = self.id_to_slot[id]
        if slot >= 0 and slot < len(self.bodies) and self.bodies[slot].active and self.bodies[slot].id == id:
            return slot
        return -1

    @always_inline
    def find_slot_by_id_any(self, id: Int) -> Int:
        """O(1) direct table lookup from `body.id` to any (active or inactive) `bodies` slot."""
        if id < 0 or id >= len(self.id_to_slot):
            return -1
        var slot = self.id_to_slot[id]
        if slot >= 0 and slot < len(self.bodies) and self.bodies[slot].id == id:
            return slot
        return -1

    def _rebuild_island_member_index(mut self):
        """Builds an O(N) intrusive per-island linked list in ascending slot order so `wake()`
        runs in O(|island|) instead of scanning all N bodies."""
        self._island_head.clear()
        var n = len(self.bodies)
        if len(self._island_next) < n:
            self._island_next.resize(n, -1)
        var lbl_n = len(self.islands.label)
        for r in range(n - 1, -1, -1):
            self._island_next[r] = -1
            if not self.bodies[r].active or self.bodies[r].is_static:
                continue
            if r >= lbl_n:
                continue
            var lbl = self.islands.label[r]
            if lbl == NO_ISLAND:
                continue
            var prev = self._island_head.get(lbl)
            self._island_next[r] = prev.value() if prev else -1
            self._island_head[lbl] = r
        self._island_index_dirty = False

    def wake(mut self, slot: Int):
        if slot < 0 or slot >= len(self.bodies):
            return
        if self.bodies[slot].motion_mode != BODY_MOTION_DYNAMIC or self.bodies[slot].is_static or not self.bodies[slot].active:
            return
        var lbl = self.islands.label[slot] if slot < len(self.islands.label) else NO_ISLAND
        if lbl == NO_ISLAND:
            if not self.bodies[slot].awake:
                self.bodies[slot].awake = True
                self.bodies[slot].sleep_ticks = 0
                self.events.append(PhysicsEvent(EVENT_WAKE, self.bodies[slot].id, 0))
            return
        if self._island_index_dirty:
            self._rebuild_island_member_index()
        var head_opt = self._island_head.get(lbl)
        if not head_opt:
            if not self.bodies[slot].awake:
                self.bodies[slot].awake = True
                self.events.append(PhysicsEvent(EVENT_WAKE, self.bodies[slot].id, 0))
            self.bodies[slot].sleep_ticks = 0
            return
        var r = head_opt.value()
        while r >= 0:
            if r < len(self.bodies) and self.bodies[r].active and not self.bodies[r].is_static:
                if not self.bodies[r].awake:
                    self.bodies[r].awake = True
                    self.events.append(PhysicsEvent(EVENT_WAKE, self.bodies[r].id, 0))
                self.bodies[r].sleep_ticks = 0
            r = self._island_next[r]

    def set_velocity(mut self, slot: Int, linear: Vec3, angular: Vec3 = Vec3()):
        if slot < 0 or slot >= len(self.bodies):
            return
        if self.bodies[slot].motion_mode == BODY_MOTION_STATIC:
            return
        self.bodies[slot].linear_vel = linear
        self.bodies[slot].angular_vel = angular
        if self.bodies[slot].motion_mode == BODY_MOTION_KINEMATIC:
            self.bodies[slot].awake = True
        else:
            self.wake(slot)

    def apply_force(mut self, slot: Int, force: Vec3):
        if slot < 0 or slot >= len(self.bodies) or self.bodies[slot].is_static:
            return
        self.bodies[slot].force_accum = self.bodies[slot].force_accum + force
        self.wake(slot)

    def apply_impulse(mut self, slot: Int, impulse: Vec3):
        if slot < 0 or slot >= len(self.bodies) or self.bodies[slot].is_static:
            return
        self.bodies[slot].linear_vel = self.bodies[slot].linear_vel + impulse * self.bodies[slot].inv_mass
        self.wake(slot)

    def apply_impulse_at(mut self, slot: Int, impulse: Vec3, world_point: Vec3):
        if slot < 0 or slot >= len(self.bodies) or self.bodies[slot].is_static:
            return
        ref b = self.bodies[slot]
        b.linear_vel = b.linear_vel + impulse * b.inv_mass
        var r = world_point - b.world_com()
        var q_in = b.inertia_world_rot()
        var tau_local = q_in.conjugate().rotate(r.cross(impulse))
        var dw_local = Vec3(
            tau_local.x / max(Float32(1.0e-8), b.local_inertia.x),
            tau_local.y / max(Float32(1.0e-8), b.local_inertia.y),
            tau_local.z / max(Float32(1.0e-8), b.local_inertia.z),
        )
        b.angular_vel = b.angular_vel + q_in.rotate(dw_local)
        self.wake(slot)

    def add_joint(mut self, jdef: JointDef) -> Int:
        """Creates and registers a `Joint` from `JointDef`, returning its index in `self.joints`."""
        var slot_a = jdef.slot_a
        var slot_b = jdef.slot_b
        if slot_b < 0 or slot_b >= len(self.bodies):
            return -1

        var j = Joint()
        j.id = self.next_joint_id
        self.next_joint_id += 1
        j.kind = jdef.kind
        var ax_w = jdef.axis.normalized()
        if ax_w.length_squared() < Float32(0.25):
            ax_w = Vec3(0, 1, 0)

        var has_body_a = (
            slot_a >= 0
            and slot_a < len(self.bodies)
            and (not self.bodies[slot_a].is_static or self.bodies[slot_a].motion_mode == BODY_MOTION_KINEMATIC)
        )
        var qa = Quat()
        if has_body_a:
            j.body_a = self.bodies[slot_a].id
            var pa = self.bodies[slot_a].world_com()
            qa = self.bodies[slot_a].inertia_world_rot()
            j.local_a = qa.conjugate().rotate(jdef.anchor - pa)
            j.axis_a = qa.conjugate().rotate(ax_w)
            self.wake(slot_a)
        else:
            j.body_a = JOINT_WORLD
            j.local_a = jdef.anchor
            j.axis_a = ax_w

        var pb = self.bodies[slot_b].world_com()
        var qb = self.bodies[slot_b].inertia_world_rot()
        var anchor_b = jdef.anchor_b if jdef.has_anchor_b else jdef.anchor
        j.body_b = self.bodies[slot_b].id
        j.local_b = qb.conjugate().rotate(anchor_b - pb)
        j.axis_b = qb.conjugate().rotate(ax_w)
        j.reference = qb if not has_body_a else quat_product(quat_conj(qa), qb)
        j.lower = jdef.lower
        j.upper = jdef.upper
        j.cone = jdef.cone
        j.enable_limit = jdef.enable_limit
        j.enable_motor = jdef.enable_motor
        j.enable_spring = jdef.enable_spring
        j.motor_speed = jdef.motor_speed
        j.max_motor = jdef.max_motor
        j.spring_hertz = jdef.spring_hertz
        j.spring_damping = jdef.spring_damping
        j.break_force = jdef.break_force
        j.break_torque = jdef.break_torque
        j.linear_hertz = jdef.hertz
        j.angular_hertz = jdef.hertz
        j.damping = jdef.damping
        j.max_force = jdef.max_motor
        j.max_torque = jdef.max_motor

        if j.kind == JOINT_DISTANCE:
            if jdef.length >= Float32(0.0):
                j.rest = jdef.length
            elif jdef.enable_spring and jdef.rest > Float32(0.0):
                j.rest = jdef.rest
            else:
                j.rest = (anchor_b - jdef.anchor).length()
        else:
            j.rest = jdef.rest

        self.wake(slot_b)
        var j_idx = len(self.joints)
        self.joints.append(j)
        return j_idx

    def add_weld_joint(
        mut self,
        slot_a: Int,
        slot_b: Int,
        anchor: Vec3,
        break_force: Float32 = 0.0,
        break_torque: Float32 = 0.0,
        hertz: Float32 = 0.0,
        damping: Float32 = 0.0,
    ) -> Int:
        var jd = JointDef(JOINT_WELD, slot_a, slot_b, anchor)
        jd.break_force = break_force
        jd.break_torque = break_torque
        jd.hertz = hertz
        jd.damping = damping
        return self.add_joint(jd)

    def reset_body(
        mut self,
        slot: Int,
        pos: Vec3,
        rot: Quat = Quat(),
        linear_vel: Vec3 = Vec3(),
        angular_vel: Vec3 = Vec3(),
        active: Bool = True,
    ):
        """Resets a pooled rigid body's pose, velocities, accumulators, and island state in place."""
        if slot < 0 or slot >= len(self.bodies):
            return
        ref b = self.bodies[slot]
        b.pos = pos
        b.rot = rot.normalized()
        b.linear_vel = linear_vel
        b.angular_vel = angular_vel
        b.force_accum = Vec3()
        b.torque_accum = Vec3()
        b.active = active
        b.awake = active and (b.motion_mode != BODY_MOTION_STATIC)
        b.sleep_ticks = 0
        b.in_water = False
        b.water_volume_id = -1
        var bid = b.id
        self._set_id_slot(bid, slot)
        self.islands.ensure_rows(len(self.bodies))
        if active and (not self.bodies[slot].is_static):
            self.islands.set_single(slot, bid)
        else:
            self.islands.drop(slot)
        self._island_index_dirty = True
        self._bp_topology_dirty = True
        self.rebuild_broadphase()

    def rearm_joint(
        mut self,
        joint_idx: Int,
        break_force: Float32 = -1.0,
        break_torque: Float32 = -1.0,
    ):
        """Re-arms a pooled joint, clearing fracture state and warm-start impulses."""
        if joint_idx < 0 or joint_idx >= len(self.joints):
            return
        ref j = self.joints[joint_idx]
        j.broken = False
        j.linear_impulse = Vec3()
        j.angular_impulse = Vec3()
        j.force_impulse = Vec3()
        j.torque_impulse = Vec3()
        j.axial_impulse = 0.0
        j.motor_impulse = 0.0
        j.lower_impulse = 0.0
        j.upper_impulse = 0.0
        j.swing_impulse = 0.0
        if break_force >= Float32(0.0):
            j.break_force = break_force
        if break_torque >= Float32(0.0):
            j.break_torque = break_torque
        var sa = self.find_slot_by_id(j.body_a) if j.body_a != JOINT_WORLD else -1
        var sb = self.find_slot_by_id(j.body_b)
        if sa >= 0:
            self.wake(sa)
        if sb >= 0:
            self.wake(sb)

    def rebuild_islands_from_joints(mut self):
        """Reconstructs `IslandSet` deterministically from active dynamic bodies and unbroken joints."""
        var n_rows = len(self.bodies)
        self.islands.clear()
        self.islands.ensure_rows(n_rows)
        var body_ids = List[Int](capacity=n_rows)
        for i in range(n_rows):
            if self.bodies[i].active and (not self.bodies[i].is_static):
                self.islands.set_single(i, self.bodies[i].id)
                body_ids.append(self.bodies[i].id)
            else:
                self.islands.drop(i)
                body_ids.append(NO_ISLAND)
        var link_a = List[Int]()
        var link_b = List[Int]()
        var link_ra = List[Int]()
        var link_rb = List[Int]()
        for ji in range(len(self.joints)):
            if self.joints[ji].broken or self.joints[ji].body_a == JOINT_WORLD:
                continue
            var sa = self.find_slot_by_id(self.joints[ji].body_a)
            var sb = self.find_slot_by_id(self.joints[ji].body_b)
            if sa >= 0 and sb >= 0 and self.bodies[sa].active and self.bodies[sb].active and (not self.bodies[sa].is_static) and (not self.bodies[sb].is_static):
                var id0 = self.bodies[sa].id
                var id1 = self.bodies[sb].id
                if id0 < id1:
                    link_a.append(id0); link_b.append(id1); link_ra.append(sa); link_rb.append(sb)
                else:
                    link_a.append(id1); link_b.append(id0); link_ra.append(sb); link_rb.append(sa)
        self.islands.update_links(link_a, link_b, link_ra, link_rb, body_ids)
        self._island_index_dirty = True

    # =========================================================================
    # Unified O(log N) SIMD8 Scene Query APIs
    # =========================================================================

    def _query_bvh8_aabb_candidates(
        self,
        qlo: Vec3,
        qhi: Vec3,
        filter: CollisionFilter,
        ignore_body_id: Int,
        mut out_slots: List[Int],
    ):
        """Traverses sole unified `split_broadphase` (`static_nodes8` + `dynamic_nodes8`) in 8-wide `F8` SIMD."""
        if len(self.split_broadphase.static_nodes8) == 0 and len(self.split_broadphase.dynamic_nodes8) == 0:
            for r in range(len(self.bodies)):
                ref b = self.bodies[r]
                if not b.active or b.id == ignore_body_id or not filter.touches(b.filter):
                    continue
                var tb = b.tight_aabb_full(self.hulls, self.meshes, self.heightfields, self.compounds)
                if boxes_overlap(qlo, qhi, tb[0], tb[1]):
                    out_slots.append(r)
            return

        var raw_slots = List[Int]()
        self.split_broadphase.query_aabb_into(qlo, qhi, raw_slots)
        for i in range(len(raw_slots)):
            var slot = raw_slots[i]
            if slot >= 0 and slot < len(self.bodies):
                ref b = self.bodies[slot]
                if b.active and b.id != ignore_body_id and filter.touches(b.filter):
                    out_slots.append(slot)

    def _raycast_single_body(
        self,
        slot: Int,
        origin: Vec3,
        ndir: Vec3,
        max_dist: Float32,
    ) -> SceneCastHit:
        var out = SceneCastHit()
        out.distance = max_dist
        ref b = self.bodies[slot]
        var end = origin + ndir * max_dist

        if b.shape == BODY_SHAPE_SPHERE:
            var sh = swept_sphere_moving_sphere(origin, end, Float32(0.0), b.pos, b.pos, b.radius)
            if sh.hit and sh.toi * max_dist <= max_dist:
                out.hit = True
                out.fraction = sh.toi
                out.distance = sh.toi * max_dist
                out.point = sh.point
                out.normal = sh.normal
                out.body_slot = slot
                out.body_id = b.id
                out.material_id = b.material
            return out^

        if b.shape == BODY_SHAPE_CAPSULE:
            var ends = b.capsule_endpoints()
            var seg = Bvh8MeshCollider._sweep_sphere_segment(origin, ndir, max_dist, b.radius, ends[0], ends[1])
            if seg[0] and seg[1] <= max_dist:
                out.hit = True
                out.distance = seg[1]
                out.fraction = seg[1] / max(Float32(1.0e-7), max_dist)
                out.point = origin + ndir * seg[1]
                out.normal = seg[3]
                out.body_slot = slot
                out.body_id = b.id
                out.material_id = b.material
            return out^

        if b.shape == BODY_SHAPE_BOX:
            var sh = swept_sphere_obb(origin, end, Float32(0.0), b.pos, b.rot, b.half_extents)
            if sh.hit:
                out.hit = True
                out.fraction = sh.toi
                out.distance = sh.toi * max_dist
                out.point = origin + ndir * out.distance
                out.normal = sh.normal
                out.body_slot = slot
                out.body_id = b.id
                out.material_id = b.material
            return out^

        if b.shape == BODY_SHAPE_CONVEX_HULL and b.shape_index >= 0 and b.shape_index < len(self.hulls):
            var pt_hull = _make_point_hull()
            var sh = _swept_inflated_hull_cast(
                pt_hull, Float32(0.0), origin, end, Quat(),
                self.hulls[b.shape_index], b.pos, b.pos, b.rot,
            )
            if sh.hit:
                out.hit = True
                out.fraction = sh.toi
                out.distance = sh.toi * max_dist
                out.point = origin + ndir * out.distance
                out.normal = sh.normal
                out.body_slot = slot
                out.body_id = b.id
                out.material_id = b.material
            return out^

        if b.shape == BODY_SHAPE_MESH_BVH8 and b.shape_index >= 0 and b.shape_index < len(self.meshes):
            var inv_r = b.rot.conjugate()
            var l_orig = inv_r.rotate(origin - b.pos)
            var l_dir = inv_r.rotate(ndir)
            var rh = self.meshes[b.shape_index].raycast(l_orig, l_dir, max_dist)
            if rh.hit and rh.t <= max_dist:
                out.hit = True
                out.distance = rh.t
                out.fraction = rh.t / max(Float32(1.0e-7), max_dist)
                out.point = b.pos + b.rot.rotate(rh.point)
                var wn = b.rot.rotate(rh.normal).normalized()
                if wn.dot(ndir) > Float32(0.0):
                    wn = -wn
                out.normal = wn
                out.body_slot = slot
                out.body_id = b.id
                out.sub_index = rh.triangle_index
                out.material_id = Int(rh.material_id) if rh.material_id != 0 else b.material
            return out^

        if b.shape == BODY_SHAPE_HEIGHTFIELD and b.shape_index >= 0 and b.shape_index < len(self.heightfields):
            var inv_r = b.rot.conjugate()
            var l_orig = inv_r.rotate(origin - b.pos)
            var l_dir = inv_r.rotate(ndir)
            var rh = self.heightfields[b.shape_index].raycast_dda(l_orig, l_dir, max_dist)
            if rh.hit and rh.t <= max_dist:
                out.hit = True
                out.distance = rh.t
                out.fraction = rh.t / max(Float32(1.0e-7), max_dist)
                out.point = b.pos + b.rot.rotate(rh.point)
                var wn = b.rot.rotate(rh.normal).normalized()
                if wn.dot(ndir) > Float32(0.0):
                    wn = -wn
                out.normal = wn
                out.body_slot = slot
                out.body_id = b.id
                out.sub_index = rh.triangle_index
                out.material_id = Int(rh.material_id) if rh.material_id != 0 else b.material
            return out^

        if b.shape == BODY_SHAPE_COMPOUND and b.shape_index >= 0 and b.shape_index < len(self.compounds):
            ref cmp = self.compounds[b.shape_index]
            var best_d = max_dist
            for ci in range(len(cmp.children)):
                ref ch = cmp.children[ci]
                var wp_wr = ch.world_pose(b.pos, b.rot)
                var wp = wp_wr[0]
                var wr = wp_wr[1]
                var ch_end = origin + ndir * best_d
                var c_hit = CcdHit()
                if ch.shape == COMPOUND_CHILD_SPHERE:
                    c_hit = swept_sphere_moving_sphere(origin, ch_end, Float32(0.0), wp, wp, ch.radius)
                elif ch.shape == COMPOUND_CHILD_CAPSULE:
                    var ax = wr.rotate(Vec3(0, ch.half_height, 0))
                    var seg = Bvh8MeshCollider._sweep_sphere_segment(origin, ndir, best_d, ch.radius, wp - ax, wp + ax)
                    if seg[0]:
                        c_hit = CcdHit(True, seg[1] / max(Float32(1.0e-7), best_d), origin + ndir * seg[1], seg[3])
                elif ch.shape == COMPOUND_CHILD_BOX:
                    c_hit = swept_sphere_obb(origin, ch_end, Float32(0.0), wp, wr, ch.half_extents)
                elif ch.shape == COMPOUND_CHILD_CONVEX:
                    c_hit = _swept_inflated_hull_cast(
                        _make_point_hull(), Float32(0.0), origin, ch_end, Quat(),
                        ch.hull, wp, wp, wr,
                    )
                if c_hit.hit:
                    var d_hit = c_hit.toi * best_d
                    if d_hit <= best_d:
                        best_d = d_hit
                        out.hit = True
                        out.distance = d_hit
                        out.fraction = d_hit / max(Float32(1.0e-7), max_dist)
                        out.point = origin + ndir * d_hit
                        out.normal = c_hit.normal
                        out.body_slot = slot
                        out.body_id = b.id
                        out.sub_index = ci
                        out.material_id = b.material
            return out^

        return out^

    def raycast(
        self,
        origin: Vec3,
        dir: Vec3,
        max_dist: Float32 = 1.0e6,
        filter: CollisionFilter = CollisionFilter(CAT_ALL, CAT_ALL, 0),
        ignore_body_id: Int = -1,
        static_only: Bool = False,
    ) -> SceneCastHit:
        """O(log N) SIMD8 near-t ordered raycast across active world colliders (or static-only when `static_only=True`)."""
        var best = SceneCastHit()
        if (
            not isfinite(max_dist)
            or max_dist <= Float32(0.0)
            or not (isfinite(origin.x) and isfinite(origin.y) and isfinite(origin.z))
            or not (isfinite(dir.x) and isfinite(dir.y) and isfinite(dir.z))
        ):
            best.distance = Float32(0.0)
            return best^
        var d_len = dir.length()
        if not isfinite(d_len) or d_len <= Float32(1.0e-8):
            best.distance = Float32(0.0)
            return best^
        best.distance = max_dist
        var ndir = dir * (Float32(1.0) / d_len)

        if len(self.split_broadphase.static_nodes8) == 0 and len(self.split_broadphase.dynamic_nodes8) == 0:
            for r in range(len(self.bodies)):
                ref b = self.bodies[r]
                if not b.active or b.id == ignore_body_id or not filter.touches(b.filter):
                    continue
                if static_only and not (b.is_static and b.motion_mode == BODY_MOTION_STATIC):
                    continue
                var h = self._raycast_single_body(r, origin, ndir, best.distance)
                if h.hit and (h.distance < best.distance or (h.distance == best.distance and h.body_id < best.body_id)):
                    best = h
                    best.fraction = h.distance / max_dist
            return best^

        var ox = F8(origin.x)
        var oy = F8(origin.y)
        var oz = F8(origin.z)
        var idx = F8(_safe_inv(ndir.x))
        var idy = F8(_safe_inv(ndir.y))
        var idz = F8(_safe_inv(ndir.z))

        var stack_node = Array[Int32, 96](fill=0)
        var stack_t = Array[Float32, 96](fill=0.0)
        var child_idx = Array[Int32, LANES](fill=0)
        var child_t = Array[Float32, LANES](fill=0.0)

        var max_layers = 1 if static_only else 2
        for layer in range(max_layers):
            ref layer_nodes = self.split_broadphase.static_nodes8 if layer == 0 else self.split_broadphase.dynamic_nodes8
            if len(layer_nodes) == 0:
                continue
            var sp = 1
            stack_node[0] = 0
            stack_t[0] = 0.0

            while sp > 0:
                sp -= 1
                if stack_t[sp] > best.distance:
                    continue
                ref node = layer_nodes[Int(stack_node[sp])]
                if filter.group == 0 and ((filter.category & node.mask_or) == 0 or (node.cat_or & filter.mask) == 0):
                    continue

                var tx1 = (node.min_x - ox) * idx
                var tx2 = (node.max_x - ox) * idx
                var tmin = min(tx1, tx2)
                var tmax = max(tx1, tx2)

                var ty1 = (node.min_y - oy) * idy
                var ty2 = (node.max_y - oy) * idy
                tmin = max(tmin, min(ty1, ty2))
                tmax = min(tmax, max(ty1, ty2))

                var tz1 = (node.min_z - oz) * idz
                var tz2 = (node.max_z - oz) * idz
                tmin = max(tmin, min(tz1, tz2))
                tmax = min(tmax, max(tz1, tz2))

                var t_enter = max(F8(0.0), tmin)
                var mask = tmax.ge(t_enter) & t_enter.le(F8(best.distance))
                if not mask.reduce_or():
                    continue

                var internal_cnt = 0
                comptime for c in range(LANES):
                    if mask[c]:
                        var ch = Int(node.child[c])
                        if ch < 0:
                            var slot = -ch - 1
                            if slot >= 0 and slot < len(self.bodies):
                                ref b = self.bodies[slot]
                                if (
                                    b.active
                                    and b.id != ignore_body_id
                                    and filter.touches(b.filter)
                                    and (not static_only or (b.is_static and b.motion_mode == BODY_MOTION_STATIC))
                                ):
                                    var h = self._raycast_single_body(slot, origin, ndir, best.distance)
                                    if h.hit and (
                                        h.distance < best.distance
                                        or (h.distance == best.distance and h.body_id < best.body_id)
                                    ):
                                        best = h
                                        best.fraction = h.distance / max_dist
                        elif ch > 0:
                            var te = t_enter[c]
                            if te <= best.distance:
                                child_idx[internal_cnt] = Int32(ch)
                                child_t[internal_cnt] = te
                                internal_cnt += 1

                for i in range(1, internal_cnt):
                    var ki = child_idx[i]
                    var kt = child_t[i]
                    var j = i - 1
                    while j >= 0 and child_t[j] < kt:
                        child_idx[j + 1] = child_idx[j]
                        child_t[j + 1] = child_t[j]
                        j -= 1
                    child_idx[j + 1] = ki
                    child_t[j + 1] = kt

                for i in range(internal_cnt):
                    if child_t[i] <= best.distance and sp < 96:
                        stack_node[sp] = child_idx[i]
                        stack_t[sp] = child_t[i]
                        sp += 1

        return best^

    def raycast_all(
        self,
        origin: Vec3,
        dir: Vec3,
        max_dist: Float32 = 1.0e6,
        filter: CollisionFilter = CollisionFilter(CAT_ALL, CAT_ALL, 0),
        ignore_body_id: Int = -1,
    ) -> List[SceneCastHit]:
        """Returns all raycast hits along `[0, max_dist]` sorted ascending by `(distance, body_id)`."""
        var hits = List[SceneCastHit]()
        if (
            not isfinite(max_dist)
            or max_dist <= Float32(0.0)
            or not (isfinite(origin.x) and isfinite(origin.y) and isfinite(origin.z))
            or not (isfinite(dir.x) and isfinite(dir.y) and isfinite(dir.z))
        ):
            return hits^
        var d_len = dir.length()
        if not isfinite(d_len) or d_len <= Float32(1.0e-8):
            return hits^
        var ndir = dir * (Float32(1.0) / d_len)
        var end = origin + ndir * max_dist
        var rlo = Vec3(min(origin.x, end.x), min(origin.y, end.y), min(origin.z, end.z))
        var rhi = Vec3(max(origin.x, end.x), max(origin.y, end.y), max(origin.z, end.z))

        var cands = List[Int]()
        self._query_bvh8_aabb_candidates(rlo, rhi, filter, ignore_body_id, cands)
        for i in range(len(cands)):
            var h = self._raycast_single_body(cands[i], origin, ndir, max_dist)
            if h.hit:
                h.fraction = h.distance / max_dist
                hits.append(h)

        # Deterministic insertion sort by (distance, body_id)
        for i in range(1, len(hits)):
            var key = hits[i]
            var j = i - 1
            while j >= 0 and (
                hits[j].distance > key.distance
                or (hits[j].distance == key.distance and hits[j].body_id > key.body_id)
            ):
                hits[j + 1] = hits[j]
                j -= 1
            hits[j + 1] = key
        return hits^

    def _query_terrain_triangles(
        self, terrain_slot: Int, lo: Vec3, hi: Vec3, mut triangles: List[MeshTriangle], mut ids: List[Int],
    ):
        """Collect overlapping terrain-local triangles and their persistent feature indices."""
        ref terrain = self.bodies[terrain_slot]
        if terrain.shape == BODY_SHAPE_MESH_BVH8:
            ref bvh = self.meshes[terrain.shape_index]
            bvh._query_aabb_triangles(lo, hi, ids)
            for i in range(len(ids)):
                triangles.append(bvh.triangles[ids[i]])
        else:
            self.heightfields[terrain.shape_index]._query_aabb_triangles(lo, hi, triangles, ids)

    def _shapecast_hull_vs_body(
        self,
        query_hull: ConvexHull,
        inflate_r: Float32,
        center: Vec3,
        rot: Quat,
        delta: Vec3,
        slot: Int,
        max_frac: Float32,
    ) -> SceneCastHit:
        """Exact swept `query_hull` (inflated by `inflate_r`) against body `slot` on `[0, max_frac]`."""
        var out = SceneCastHit()
        out.fraction = max_frac
        var total_dist = delta.length()
        var sub_delta = delta * max_frac
        var p1 = center + sub_delta
        ref b = self.bodies[slot]

        var is_pure_sphere = len(query_hull.vertices) == 1
        if is_pure_sphere and b.shape == BODY_SHAPE_SPHERE:
            var sh = swept_sphere_moving_sphere(center, p1, inflate_r, b.pos, b.pos, b.radius)
            if sh.hit:
                out.hit = True
                out.fraction = sh.toi * max_frac
                out.distance = out.fraction * total_dist
                out.point = sh.point
                out.normal = sh.normal
                out.body_slot = slot
                out.body_id = b.id
                out.material_id = b.material
            return out^

        if is_pure_sphere and b.shape == BODY_SHAPE_BOX:
            var sh = swept_sphere_obb(center, p1, inflate_r, b.pos, b.rot, b.half_extents)
            if sh.hit:
                out.hit = True
                out.fraction = sh.toi * max_frac
                out.distance = out.fraction * total_dist
                out.point = sh.point
                out.normal = sh.normal
                out.body_slot = slot
                out.body_id = b.id
                out.material_id = b.material
            return out^

        if is_pure_sphere and b.shape == BODY_SHAPE_MESH_BVH8 and b.shape_index >= 0 and b.shape_index < len(self.meshes):
            var inv_r = b.rot.conjugate()
            var l_start = inv_r.rotate(center - b.pos)
            var l_delta = inv_r.rotate(delta)
            var sh = self.meshes[b.shape_index].sweep_sphere(l_start, l_delta, inflate_r, max_frac)
            if sh.hit and sh.toi <= max_frac:
                out.hit = True
                out.fraction = sh.toi
                out.distance = sh.toi * total_dist
                out.point = b.pos + b.rot.rotate(sh.point)
                out.normal = b.rot.rotate(sh.normal).normalized()
                out.body_slot = slot
                out.body_id = b.id
                out.sub_index = sh.triangle_index
                out.material_id = b.material
            return out^

        if is_pure_sphere and b.shape == BODY_SHAPE_HEIGHTFIELD and b.shape_index >= 0 and b.shape_index < len(self.heightfields):
            var inv_r = b.rot.conjugate()
            var l_start = inv_r.rotate(center - b.pos)
            var l_delta = inv_r.rotate(delta)
            var sh = self.heightfields[b.shape_index].sweep_sphere(l_start, l_delta, inflate_r, max_frac)
            if sh.hit and sh.toi <= max_frac:
                out.hit = True
                out.fraction = sh.toi
                out.distance = sh.toi * total_dist
                out.point = b.pos + b.rot.rotate(sh.point)
                out.normal = b.rot.rotate(sh.normal).normalized()
                out.body_slot = slot
                out.body_id = b.id
                out.sub_index = sh.triangle_index
                out.material_id = b.material
            return out^

        if b.shape == BODY_SHAPE_SPHERE:
            var sh = _swept_inflated_hull_cast(
                query_hull, inflate_r + b.radius, center, p1, rot,
                _make_point_hull(), b.pos, b.pos, Quat(),
            )
            if sh.hit:
                out.hit = True
                out.fraction = sh.toi * max_frac
                out.distance = out.fraction * total_dist
                out.point = b.pos + sh.normal * b.radius
                out.normal = sh.normal
                out.body_slot = slot
                out.body_id = b.id
                out.material_id = b.material
            return out^

        if b.shape == BODY_SHAPE_CAPSULE:
            var sh = _swept_inflated_hull_cast(
                query_hull, inflate_r + b.radius, center, p1, rot,
                _make_segment_hull(b.half_height), b.pos, b.pos, b.rot,
            )
            if sh.hit:
                out.hit = True
                out.fraction = sh.toi * max_frac
                out.distance = out.fraction * total_dist
                out.point = sh.point + sh.normal * b.radius
                out.normal = sh.normal
                out.body_slot = slot
                out.body_id = b.id
                out.material_id = b.material
            return out^

        if b.shape == BODY_SHAPE_BOX:
            var sh = _swept_inflated_hull_cast(
                query_hull, inflate_r, center, p1, rot,
                _make_box_hull(b.half_extents), b.pos, b.pos, b.rot,
            )
            if sh.hit:
                out.hit = True
                out.fraction = sh.toi * max_frac
                out.distance = out.fraction * total_dist
                out.point = sh.point
                out.normal = sh.normal
                out.body_slot = slot
                out.body_id = b.id
                out.material_id = b.material
            return out^

        if b.shape == BODY_SHAPE_CONVEX_HULL and b.shape_index >= 0 and b.shape_index < len(self.hulls):
            var sh = _swept_inflated_hull_cast(
                query_hull, inflate_r, center, p1, rot,
                self.hulls[b.shape_index], b.pos, b.pos, b.rot,
            )
            if sh.hit:
                out.hit = True
                out.fraction = sh.toi * max_frac
                out.distance = out.fraction * total_dist
                out.point = sh.point
                out.normal = sh.normal
                out.body_slot = slot
                out.body_id = b.id
                out.material_id = b.material
            return out^

        if (b.shape == BODY_SHAPE_MESH_BVH8 and b.shape_index >= 0 and b.shape_index < len(self.meshes)) or (
            b.shape == BODY_SHAPE_HEIGHTFIELD and b.shape_index >= 0 and b.shape_index < len(self.heightfields)
        ):
            var inv_r = b.rot.conjugate()
            var l_p0 = inv_r.rotate(center - b.pos)
            var l_p1 = inv_r.rotate(p1 - b.pos)
            var l_rot = inv_r * rot
            var q_he = _hull_half_extents(query_hull) + Vec3(inflate_r, inflate_r, inflate_r)
            var q_ax = get_box_axes(l_rot)
            var wx = abs(q_ax[0].x) * q_he.x + abs(q_ax[1].x) * q_he.y + abs(q_ax[2].x) * q_he.z
            var wy = abs(q_ax[0].y) * q_he.x + abs(q_ax[1].y) * q_he.y + abs(q_ax[2].y) * q_he.z
            var wz = abs(q_ax[0].z) * q_he.x + abs(q_ax[1].z) * q_he.y + abs(q_ax[2].z) * q_he.z
            var wext = Vec3(wx, wy, wz)
            var s_lo = Vec3(min(l_p0.x, l_p1.x), min(l_p0.y, l_p1.y), min(l_p0.z, l_p1.z)) - wext
            var s_hi = Vec3(max(l_p0.x, l_p1.x), max(l_p0.y, l_p1.y), max(l_p0.z, l_p1.z)) + wext

            var tris = List[MeshTriangle]()
            var tids = List[Int]()
            self._query_terrain_triangles(slot, s_lo, s_hi, tris, tids)

            var best_sub_toi = Float32(1.0)
            for k in range(len(tris)):
                ref tri = tris[k]
                var tv = List[Vec3](capacity=3)
                tv.append(tri.v0); tv.append(tri.v1); tv.append(tri.v2)
                var thull = ConvexHull(tv)
                var l_sub_p1 = l_p0 + (l_p1 - l_p0) * best_sub_toi
                var sh = _swept_inflated_hull_cast(
                    query_hull, inflate_r, l_p0, l_sub_p1, l_rot,
                    thull, Vec3(), Vec3(), Quat(),
                )
                if sh.hit:
                    var t_cand = sh.toi * best_sub_toi
                    if t_cand <= best_sub_toi:
                        best_sub_toi = t_cand
                        var l_n = sh.normal
                        # Smooth inactive triangle edges so swept capsules/boxes never snag internal seams
                        if tri.active_edges != EDGE_ACTIVE_ALL:
                            var cp_tri = tri.closest_point(sh.point + l_n * max(Float32(0.01), inflate_r))
                            l_n = cp_tri[1]
                        out.hit = True
                        out.fraction = t_cand * max_frac
                        out.distance = out.fraction * total_dist
                        out.point = b.pos + b.rot.rotate(sh.point)
                        out.normal = b.rot.rotate(l_n).normalized()
                        out.body_slot = slot
                        out.body_id = b.id
                        out.sub_index = tids[k]
                        out.material_id = Int(tri.material_id) if tri.material_id != 0 else b.material
            return out^

        if b.shape == BODY_SHAPE_COMPOUND and b.shape_index >= 0 and b.shape_index < len(self.compounds):
            ref cmp = self.compounds[b.shape_index]
            var best_sub = Float32(1.0)
            for ci in range(len(cmp.children)):
                ref ch = cmp.children[ci]
                var wp_wr = ch.world_pose(b.pos, b.rot)
                var wp = wp_wr[0]
                var wr = wp_wr[1]
                var c_p1 = center + sub_delta * best_sub
                var c_hit = CcdHit()
                if ch.shape == COMPOUND_CHILD_SPHERE:
                    c_hit = _swept_inflated_hull_cast(
                        query_hull, inflate_r + ch.radius, center, c_p1, rot,
                        _make_point_hull(), wp, wp, Quat(),
                    )
                elif ch.shape == COMPOUND_CHILD_CAPSULE:
                    c_hit = _swept_inflated_hull_cast(
                        query_hull, inflate_r + ch.radius, center, c_p1, rot,
                        _make_segment_hull(ch.half_height), wp, wp, wr,
                    )
                elif ch.shape == COMPOUND_CHILD_BOX:
                    c_hit = _swept_inflated_hull_cast(
                        query_hull, inflate_r, center, c_p1, rot,
                        _make_box_hull(ch.half_extents), wp, wp, wr,
                    )
                elif ch.shape == COMPOUND_CHILD_CONVEX:
                    c_hit = _swept_inflated_hull_cast(
                        query_hull, inflate_r, center, c_p1, rot,
                        ch.hull, wp, wp, wr,
                    )
                if c_hit.hit:
                    var t_cand = c_hit.toi * best_sub
                    if t_cand <= best_sub:
                        best_sub = t_cand
                        out.hit = True
                        out.fraction = t_cand * max_frac
                        out.distance = out.fraction * total_dist
                        out.point = c_hit.point
                        out.normal = c_hit.normal
                        out.body_slot = slot
                        out.body_id = b.id
                        out.sub_index = ci
                        out.material_id = b.material
            return out^

        return out^

    def _shapecast_hull_world(
        self,
        query_hull: ConvexHull,
        inflate_r: Float32,
        q_ext: Vec3,
        center: Vec3,
        rot: Quat,
        delta: Vec3,
        filter: CollisionFilter,
        ignore_body_id: Int,
    ) -> SceneCastHit:
        var best = SceneCastHit()
        if (
            not isfinite(inflate_r)
            or not (isfinite(q_ext.x) and isfinite(q_ext.y) and isfinite(q_ext.z))
            or not (isfinite(center.x) and isfinite(center.y) and isfinite(center.z))
            or not (isfinite(delta.x) and isfinite(delta.y) and isfinite(delta.z))
            or not (isfinite(rot.x) and isfinite(rot.y) and isfinite(rot.z) and isfinite(rot.w))
        ):
            best.distance = Float32(0.0)
            return best^
        var end = center + delta
        var qlo = Vec3(min(center.x, end.x), min(center.y, end.y), min(center.z, end.z)) - q_ext
        var qhi = Vec3(max(center.x, end.x), max(center.y, end.y), max(center.z, end.z)) + q_ext

        var cands = List[Int]()
        self._query_bvh8_aabb_candidates(qlo, qhi, filter, ignore_body_id, cands)
        for i in range(len(cands)):
            var h = self._shapecast_hull_vs_body(
                query_hull, inflate_r, center, rot, delta, cands[i], best.fraction,
            )
            if h.hit and (
                h.fraction < best.fraction
                or (h.fraction == best.fraction and h.body_id < best.body_id)
            ):
                best = h
        return best^

    def shapecast_sphere(
        self,
        center: Vec3,
        radius: Float32,
        delta: Vec3,
        filter: CollisionFilter = CollisionFilter(CAT_ALL, CAT_ALL, 0),
        ignore_body_id: Int = -1,
    ) -> SceneCastHit:
        if not isfinite(radius):
            var miss = SceneCastHit()
            miss.distance = Float32(0.0)
            return miss^
        var r = max(Float32(0.0), radius)
        return self._shapecast_hull_world(
            _make_point_hull(), r, Vec3(r, r, r), center, Quat(), delta, filter, ignore_body_id,
        )

    def shapecast_capsule(
        self,
        center: Vec3,
        radius: Float32,
        half_height: Float32,
        rot: Quat,
        delta: Vec3,
        filter: CollisionFilter = CollisionFilter(CAT_ALL, CAT_ALL, 0),
        ignore_body_id: Int = -1,
    ) -> SceneCastHit:
        if not isfinite(radius) or not isfinite(half_height):
            var miss = SceneCastHit()
            miss.distance = Float32(0.0)
            return miss^
        var r = max(Float32(0.0), radius)
        var hh = max(Float32(0.0), half_height)
        var ax = rot.rotate(Vec3(0, hh, 0))
        var ext = Vec3(abs(ax.x) + r, abs(ax.y) + r, abs(ax.z) + r)
        return self._shapecast_hull_world(
            _make_segment_hull(hh), r, ext, center, rot, delta, filter, ignore_body_id,
        )

    def shapecast_capsule(
        self,
        center: Vec3,
        radius: Float32,
        half_height: Float32,
        delta: Vec3,
        filter: CollisionFilter = CollisionFilter(CAT_ALL, CAT_ALL, 0),
        ignore_body_id: Int = -1,
    ) -> SceneCastHit:
        return self.shapecast_capsule(center, radius, half_height, Quat(), delta, filter, ignore_body_id)

    def shapecast_box(
        self,
        center: Vec3,
        half_extents: Vec3,
        rot: Quat,
        delta: Vec3,
        filter: CollisionFilter = CollisionFilter(CAT_ALL, CAT_ALL, 0),
        ignore_body_id: Int = -1,
    ) -> SceneCastHit:
        if not (isfinite(half_extents.x) and isfinite(half_extents.y) and isfinite(half_extents.z)):
            var miss = SceneCastHit()
            miss.distance = Float32(0.0)
            return miss^
        var axes = get_box_axes(rot)
        var wx = abs(axes[0].x) * half_extents.x + abs(axes[1].x) * half_extents.y + abs(axes[2].x) * half_extents.z
        var wy = abs(axes[0].y) * half_extents.x + abs(axes[1].y) * half_extents.y + abs(axes[2].y) * half_extents.z
        var wz = abs(axes[0].z) * half_extents.x + abs(axes[1].z) * half_extents.y + abs(axes[2].z) * half_extents.z
        return self._shapecast_hull_world(
            _make_box_hull(half_extents), Float32(0.0), Vec3(wx, wy, wz),
            center, rot, delta, filter, ignore_body_id,
        )

    def _sphere_overlaps_body(self, center: Vec3, radius: Float32, slot: Int) -> Bool:
        ref b = self.bodies[slot]
        if b.shape == BODY_SHAPE_SPHERE:
            return collide_sphere_sphere(center, radius, b.pos, b.radius).has_collision
        if b.shape == BODY_SHAPE_CAPSULE:
            var ends = b.capsule_endpoints()
            return collide_sphere_capsule(center, radius, ends[0], ends[1], b.radius).has_collision
        if b.shape == BODY_SHAPE_BOX:
            return collide_sphere_box(center, radius, b.pos, b.rot, b.half_extents).has_collision
        if b.shape == BODY_SHAPE_CONVEX_HULL and b.shape_index >= 0 and b.shape_index < len(self.hulls):
            return self._collide_sphere_hull(center, radius, self.hulls[b.shape_index], b.pos, b.rot, 0, 1).has_collision
        if b.shape == BODY_SHAPE_MESH_BVH8 and b.shape_index >= 0 and b.shape_index < len(self.meshes):
            var l_pos = b.rot.conjugate().rotate(center - b.pos)
            return self.meshes[b.shape_index].collide_sphere(l_pos, radius).has_collision
        if b.shape == BODY_SHAPE_HEIGHTFIELD and b.shape_index >= 0 and b.shape_index < len(self.heightfields):
            var l_pos = b.rot.conjugate().rotate(center - b.pos)
            return self.heightfields[b.shape_index].collide_sphere(l_pos, radius).has_collision
        if b.shape == BODY_SHAPE_COMPOUND and b.shape_index >= 0 and b.shape_index < len(self.compounds):
            ref cmp = self.compounds[b.shape_index]
            for ci in range(len(cmp.children)):
                ref ch = cmp.children[ci]
                var wp_wr = ch.world_pose(b.pos, b.rot)
                if ch.shape == COMPOUND_CHILD_SPHERE and collide_sphere_sphere(center, radius, wp_wr[0], ch.radius).has_collision:
                    return True
                elif ch.shape == COMPOUND_CHILD_CAPSULE:
                    var ax = wp_wr[1].rotate(Vec3(0, ch.half_height, 0))
                    if collide_sphere_capsule(center, radius, wp_wr[0] - ax, wp_wr[0] + ax, ch.radius).has_collision:
                        return True
                elif ch.shape == COMPOUND_CHILD_BOX and collide_sphere_box(center, radius, wp_wr[0], wp_wr[1], ch.half_extents).has_collision:
                    return True
                elif ch.shape == COMPOUND_CHILD_CONVEX and self._collide_sphere_hull(center, radius, ch.hull, wp_wr[0], wp_wr[1], 0, 1).has_collision:
                    return True
        return False

    def overlap_sphere(
        self,
        center: Vec3,
        radius: Float32,
        filter: CollisionFilter = CollisionFilter(CAT_ALL, CAT_ALL, 0),
        ignore_body_id: Int = -1,
    ) -> List[Int]:
        """Returns sorted body slots whose geometry overlaps `Sphere(center, radius)`."""
        if (
            not isfinite(radius)
            or radius < Float32(0.0)
            or not (isfinite(center.x) and isfinite(center.y) and isfinite(center.z))
        ):
            return List[Int]()
        var rv = Vec3(radius, radius, radius)
        var cands = List[Int]()
        self._query_bvh8_aabb_candidates(center - rv, center + rv, filter, ignore_body_id, cands)
        var out = List[Int]()
        for i in range(len(cands)):
            if self._sphere_overlaps_body(center, radius, cands[i]):
                out.append(cands[i])
        for i in range(1, len(out)):
            var key = out[i]
            var j = i - 1
            while j >= 0 and out[j] > key:
                out[j + 1] = out[j]
                j -= 1
            out[j + 1] = key
        return out^

    def overlap_aabb(
        self,
        lo: Vec3,
        hi: Vec3,
        filter: CollisionFilter = CollisionFilter(CAT_ALL, CAT_ALL, 0),
        ignore_body_id: Int = -1,
    ) -> List[Int]:
        """Returns sorted body slots overlapping `[lo, hi]`."""
        var out = List[Int]()
        if not (
            isfinite(lo.x) and isfinite(lo.y) and isfinite(lo.z)
            and isfinite(hi.x) and isfinite(hi.y) and isfinite(hi.z)
        ):
            return out^
        self._query_bvh8_aabb_candidates(lo, hi, filter, ignore_body_id, out)
        for i in range(1, len(out)):
            var key = out[i]
            var j = i - 1
            while j >= 0 and out[j] > key:
                out[j + 1] = out[j]
                j -= 1
            out[j + 1] = key
        return out^

    # =========================================================================
    # Narrowphase & Solver Stepping
    # =========================================================================

    def _body_as_hull(self, slot: Int) -> ConvexHull:
        ref b = self.bodies[slot]
        if b.shape == BODY_SHAPE_CONVEX_HULL and b.shape_index >= 0 and b.shape_index < len(self.hulls):
            return self.hulls[b.shape_index].copy()
        if b.shape == BODY_SHAPE_BOX:
            return _make_box_hull(b.half_extents)
        if b.shape == BODY_SHAPE_CAPSULE:
            return _make_capsule_hull(b.radius, b.half_height)
        return _make_capsule_hull(b.radius, Float32(0.0))

    def _body_as_support(self, slot: Int) -> SupportShape:
        """Zero-allocation stack `SupportShape` proxy for a rigid body."""
        ref b = self.bodies[slot]
        if b.shape == BODY_SHAPE_CONVEX_HULL and b.shape_index >= 0 and b.shape_index < len(self.hulls):
            return SupportShape.hull(self.hulls[b.shape_index])
        if b.shape == BODY_SHAPE_BOX:
            return SupportShape.box(b.half_extents)
        if b.shape == BODY_SHAPE_CAPSULE:
            return SupportShape.capsule(b.half_height, b.radius)
        return SupportShape.sphere(b.radius)

    def _child_as_support(self, ch: CompoundChild) -> SupportShape:
        """Zero-allocation stack `SupportShape` proxy for a compound child."""
        if ch.shape == COMPOUND_CHILD_CONVEX:
            return SupportShape.hull(ch.hull)
        if ch.shape == COMPOUND_CHILD_BOX:
            return SupportShape.box(ch.half_extents)
        if ch.shape == COMPOUND_CHILD_CAPSULE:
            return SupportShape.capsule(ch.half_height, ch.radius)
        return SupportShape.sphere(ch.radius)

    def _collide_sphere_hull(
        self,
        s_pos: Vec3,
        s_rad: Float32,
        hull: ConvexHull,
        h_pos: Vec3,
        h_rot: Quat,
        row_a: Int,
        row_b: Int,
        speculative_dist: Float32 = 0.0,
    ) -> ContactManifold:
        """Zero-alloc GJK closest-point sphere vs convex hull (normal points Sphere -> Hull)."""
        var m = collide_convex_sphere(hull, h_pos, h_rot, s_pos, s_rad, row_a, row_b, speculative_dist)
        if m.has_collision:
            _negate_manifold_normals(m)
        return m^

    @always_inline
    def _lookup_gjk_hint(self, pair_key: Int) -> Int:
        var found = self._gjk_hints.get(pair_key)
        return found.value() if found else 0

    def gjk_hint_count(self) -> Int:
        """Returns the number of persisted cross-frame GJK hill-climbing hint pairs."""
        return len(self._gjk_hints)

    @staticmethod
    def _collide_bvh8_sphere_scratch(
        bvh: Bvh8MeshCollider,
        center: Vec3,
        radius: Float32,
        mut scratch: _WorldNarrowphaseScratch,
    ) -> ContactManifold:
        """Delegates directly to zero-alloc `Bvh8MeshCollider.collide_sphere_into` (#038)."""
        return bvh.collide_sphere_into(center, radius, scratch.np)

    @staticmethod
    def _collide_bvh8_capsule_scratch(
        bvh: Bvh8MeshCollider,
        p0: Vec3,
        p1: Vec3,
        radius: Float32,
        mut scratch: _WorldNarrowphaseScratch,
    ) -> ContactManifold:
        """Delegates directly to zero-alloc `Bvh8MeshCollider.collide_capsule_into` (#038)."""
        return bvh.collide_capsule_into(p0, p1, radius, scratch.np)

    @staticmethod
    def _collide_bvh8_box_scratch(
        bvh: Bvh8MeshCollider,
        center: Vec3,
        rot: Quat,
        half_extents: Vec3,
        mut scratch: _WorldNarrowphaseScratch,
    ) -> ContactManifold:
        """Delegates directly to zero-alloc `Bvh8MeshCollider.collide_box_into` (#038)."""
        return bvh.collide_box_into(center, rot, half_extents, scratch.np)

    @staticmethod
    def _collide_bvh8_convex_scratch(
        bvh: Bvh8MeshCollider,
        hull: ConvexHull,
        center: Vec3,
        rot: Quat,
        speculative_dist: Float32,
        mut hint_a: Int,
        mut scratch: _WorldNarrowphaseScratch,
    ) -> ContactManifold:
        """Delegates directly to zero-alloc `Bvh8MeshCollider.collide_convex_into`, syncing `hint_a` (#038)."""
        scratch.np.hint_a = hint_a
        var m = bvh.collide_convex_into(hull, center, rot, scratch.np, speculative_dist)
        hint_a = scratch.np.hint_a
        return m^

    @staticmethod
    def _collide_hf_sphere_scratch(
        hf: HeightfieldCollider,
        s_pos: Vec3,
        s_radius: Float32,
        mut scratch: _WorldNarrowphaseScratch,
    ) -> ContactManifold:
        """Delegates directly to zero-alloc `HeightfieldCollider.collide_sphere_into` (#038)."""
        return hf.collide_sphere_into(s_pos, s_radius, scratch.np)

    @staticmethod
    def _collide_hf_capsule_scratch(
        hf: HeightfieldCollider,
        cap_a: Vec3,
        cap_b: Vec3,
        cap_radius: Float32,
        mut scratch: _WorldNarrowphaseScratch,
    ) -> ContactManifold:
        """Delegates directly to zero-alloc `HeightfieldCollider.collide_capsule_into` (#038)."""
        return hf.collide_capsule_into(cap_a, cap_b, cap_radius, scratch.np)

    @staticmethod
    def _collide_hf_box_scratch(
        hf: HeightfieldCollider,
        b_pos: Vec3,
        b_rot: Quat,
        b_half: Vec3,
        mut scratch: _WorldNarrowphaseScratch,
    ) -> ContactManifold:
        """Delegates directly to zero-alloc `HeightfieldCollider.collide_box_into` (#038)."""
        return hf.collide_box_into(b_pos, b_rot, b_half, scratch.np)

    @staticmethod
    def _collide_hf_convex_scratch(
        hf: HeightfieldCollider,
        hull: ConvexHull,
        h_pos: Vec3,
        h_rot: Quat,
        speculative_dist: Float32,
        mut hint_a: Int,
        mut scratch: _WorldNarrowphaseScratch,
    ) -> ContactManifold:
        """Delegates directly to zero-alloc `HeightfieldCollider.collide_convex_into`, syncing `hint_a` (#038)."""
        scratch.np.hint_a = hint_a
        var m = hf.collide_convex_into(hull, h_pos, h_rot, scratch.np, speculative_dist)
        hint_a = scratch.np.hint_a
        return m^

    def _support_terrain_contacts_scratch(
        self,
        shape: SupportShape,
        he: Vec3,
        l_pos: Vec3,
        l_rot: Quat,
        terrain_slot: Int,
        mut hint_a: Int,
        mut scratch: _WorldNarrowphaseScratch,
        speculative_dist: Float32 = 0.0,
    ) -> ContactManifold:
        """Zero-alloc SupportShape vs terrain-local triangles reusing `scratch` and persisting `hint_a`."""
        var lm = ContactManifold()
        var axes = get_box_axes(l_rot)
        var wx = abs(axes[0].x) * he.x + abs(axes[1].x) * he.y + abs(axes[2].x) * he.z
        var wy = abs(axes[0].y) * he.x + abs(axes[1].y) * he.y + abs(axes[2].y) * he.z
        var wz = abs(axes[0].z) * he.x + abs(axes[1].z) * he.y + abs(axes[2].z) * he.z
        var pad = max(Float32(0.0), speculative_dist) + shape.radius
        var wext = Vec3(wx + pad, wy + pad, wz + pad)
        scratch.tris.clear()
        scratch.np.tri_ids.clear()
        self._query_terrain_triangles(terrain_slot, l_pos - wext, l_pos + wext, scratch.tris, scratch.np.tri_ids)
        scratch.np.cands.clear()
        for k in range(len(scratch.tris)):
            var ti = scratch.np.tri_ids[k]
            ref tri = scratch.tris[k]
            var tri_shape = SupportShape.triangle(tri.v0, tri.v1, tri.v2)
            var hint_b = 0
            var contacts = collide_support_support(
                shape, l_pos, l_rot, tri_shape, Vec3(), Quat(),
                hint_a, hint_b, 0, 1, max(Float32(0.0), speculative_dist),
            )
            for j in range(contacts.count):
                var cp = contacts.get_point(j)
                var normal = -cp.normal
                if tri.active_edges == 0 and abs(normal.dot(tri.normal)) > Float32(0.5):
                    normal = tri.normal if normal.dot(tri.normal) >= Float32(0) else -tri.normal
                scratch.np.cands.append(NarrowContactPoint(cp.point, normal, cp.depth, UInt32(ti * 8 + j)))
        reduce_manifold_candidates(lm, scratch.np.cands)
        return lm^

    def _support_terrain_contacts(
        self,
        shape: SupportShape,
        he: Vec3,
        l_pos: Vec3,
        l_rot: Quat,
        terrain_slot: Int,
        speculative_dist: Float32 = 0.0,
    ) -> ContactManifold:
        """Zero-alloc SupportShape vs terrain-local triangles, retaining terrain feature IDs."""
        var scratch = _WorldNarrowphaseScratch()
        var hint_a = 0
        return self._support_terrain_contacts_scratch(
            shape, he, l_pos, l_rot, terrain_slot, hint_a, scratch, speculative_dist
        )

    def _convex_terrain_contacts_scratch(
        self,
        hull: ConvexHull,
        l_pos: Vec3,
        l_rot: Quat,
        terrain_slot: Int,
        mut hint_a: Int,
        mut scratch: _WorldNarrowphaseScratch,
        speculative_dist: Float32 = 0.0,
    ) -> ContactManifold:
        var m = self._support_terrain_contacts_scratch(
            SupportShape.hull(hull), _hull_half_extents(hull), l_pos, l_rot, terrain_slot, hint_a, scratch, speculative_dist
        )
        _ = len(hull.vertices)
        return m^

    def _convex_terrain_contacts(
        self, hull: ConvexHull, l_pos: Vec3, l_rot: Quat, terrain_slot: Int,
        speculative_dist: Float32 = 0.0,
    ) -> ContactManifold:
        """Zero-alloc hull vs terrain-local triangles, retaining terrain feature IDs."""
        var scratch = _WorldNarrowphaseScratch()
        var hint_a = 0
        return self._convex_terrain_contacts_scratch(hull, l_pos, l_rot, terrain_slot, hint_a, scratch, speculative_dist)

    def _collide_local_shape_vs_mesh_scratch(
        self,
        shape_kind: Int,
        l_pos: Vec3,
        l_rot: Quat,
        radius: Float32,
        half_height: Float32,
        half_extents: Vec3,
        hull_idx: Int,
        mesh_slot: Int,
        speculative_dist: Float32,
        mut scratch: _WorldNarrowphaseScratch,
    ) -> ContactManifold:
        ref bvh = self.meshes[self.bodies[mesh_slot].shape_index]
        var lm = ContactManifold()
        if shape_kind == BODY_SHAPE_SPHERE:
            lm = Self._collide_bvh8_sphere_scratch(bvh, l_pos, radius, scratch)
            if not lm.has_collision and speculative_dist > Float32(0.0):
                lm = Self._collide_bvh8_sphere_scratch(bvh, l_pos, radius + speculative_dist, scratch)
                if lm.has_collision:
                    _shift_manifold_depth(lm, speculative_dist)
        elif shape_kind == BODY_SHAPE_CAPSULE:
            var l_axis = l_rot.rotate(Vec3(0, half_height, 0))
            lm = Self._collide_bvh8_capsule_scratch(bvh, l_pos - l_axis, l_pos + l_axis, radius, scratch)
            if not lm.has_collision and speculative_dist > Float32(0.0):
                lm = Self._collide_bvh8_capsule_scratch(bvh, l_pos - l_axis, l_pos + l_axis, radius + speculative_dist, scratch)
                if lm.has_collision:
                    _shift_manifold_depth(lm, speculative_dist)
        elif shape_kind == BODY_SHAPE_BOX:
            lm = Self._collide_bvh8_box_scratch(bvh, l_pos, l_rot, half_extents, scratch)
            if not lm.has_collision and speculative_dist > Float32(0.0):
                var ha = scratch.np.hint_a
                lm = self._support_terrain_contacts_scratch(
                    SupportShape.box(half_extents), half_extents, l_pos, l_rot, mesh_slot, ha, scratch, speculative_dist
                )
                scratch.np.hint_a = ha
        elif shape_kind == BODY_SHAPE_CONVEX_HULL and hull_idx >= 0 and hull_idx < len(self.hulls):
            var ha = scratch.np.hint_a
            lm = Self._collide_bvh8_convex_scratch(
                bvh, self.hulls[hull_idx], l_pos, l_rot, speculative_dist, ha, scratch
            )
            scratch.np.hint_a = ha
        return lm^

    def _collide_local_shape_vs_mesh(
        self,
        shape_kind: Int,
        l_pos: Vec3,
        l_rot: Quat,
        radius: Float32,
        half_height: Float32,
        half_extents: Vec3,
        hull_idx: Int,
        mesh_slot: Int,
        speculative_dist: Float32,
    ) -> ContactManifold:
        var scratch = _WorldNarrowphaseScratch()
        return self._collide_local_shape_vs_mesh_scratch(
            shape_kind, l_pos, l_rot, radius, half_height, half_extents, hull_idx, mesh_slot, speculative_dist, scratch
        )

    def _collide_local_shape_vs_heightfield_scratch(
        self,
        shape_kind: Int,
        l_pos: Vec3,
        l_rot: Quat,
        radius: Float32,
        half_height: Float32,
        half_extents: Vec3,
        hull_idx: Int,
        hf_slot: Int,
        speculative_dist: Float32,
        mut scratch: _WorldNarrowphaseScratch,
    ) -> ContactManifold:
        ref hf = self.heightfields[self.bodies[hf_slot].shape_index]
        var lm = ContactManifold()
        if shape_kind == BODY_SHAPE_SPHERE:
            lm = Self._collide_hf_sphere_scratch(hf, l_pos, radius, scratch)
            if not lm.has_collision and speculative_dist > Float32(0.0):
                lm = Self._collide_hf_sphere_scratch(hf, l_pos, radius + speculative_dist, scratch)
                if lm.has_collision:
                    _shift_manifold_depth(lm, speculative_dist)
        elif shape_kind == BODY_SHAPE_CAPSULE:
            var l_axis = l_rot.rotate(Vec3(0, half_height, 0))
            lm = Self._collide_hf_capsule_scratch(hf, l_pos - l_axis, l_pos + l_axis, radius, scratch)
            if not lm.has_collision and speculative_dist > Float32(0.0):
                lm = Self._collide_hf_capsule_scratch(hf, l_pos - l_axis, l_pos + l_axis, radius + speculative_dist, scratch)
                if lm.has_collision:
                    _shift_manifold_depth(lm, speculative_dist)
        elif shape_kind == BODY_SHAPE_BOX:
            lm = Self._collide_hf_box_scratch(hf, l_pos, l_rot, half_extents, scratch)
            if not lm.has_collision and speculative_dist > Float32(0.0):
                var ha = scratch.np.hint_a
                lm = self._support_terrain_contacts_scratch(
                    SupportShape.box(half_extents), half_extents, l_pos, l_rot, hf_slot, ha, scratch, speculative_dist
                )
                scratch.np.hint_a = ha
        elif shape_kind == BODY_SHAPE_CONVEX_HULL and hull_idx >= 0 and hull_idx < len(self.hulls):
            var ha = scratch.np.hint_a
            lm = Self._collide_hf_convex_scratch(
                hf, self.hulls[hull_idx], l_pos, l_rot, speculative_dist, ha, scratch
            )
            scratch.np.hint_a = ha
        return lm^

    def _collide_local_shape_vs_heightfield(
        self,
        shape_kind: Int,
        l_pos: Vec3,
        l_rot: Quat,
        radius: Float32,
        half_height: Float32,
        half_extents: Vec3,
        hull_idx: Int,
        hf_slot: Int,
        speculative_dist: Float32,
    ) -> ContactManifold:
        var scratch = _WorldNarrowphaseScratch()
        return self._collide_local_shape_vs_heightfield_scratch(
            shape_kind, l_pos, l_rot, radius, half_height, half_extents, hull_idx, hf_slot, speculative_dist, scratch
        )

    def _collide_compound_child_vs_terrain_scratch(
        self,
        ch: CompoundChild,
        ch_p: Vec3,
        ch_r: Quat,
        terrain_slot: Int,
        is_mesh: Bool,
        speculative_dist: Float32,
        mut scratch: _WorldNarrowphaseScratch,
    ) -> ContactManifold:
        var cm: ContactManifold
        if is_mesh:
            ref bvh = self.meshes[self.bodies[terrain_slot].shape_index]
            if ch.shape == COMPOUND_CHILD_SPHERE:
                cm = Self._collide_bvh8_sphere_scratch(bvh, ch_p, ch.radius, scratch)
                if not cm.has_collision and speculative_dist > Float32(0.0):
                    cm = Self._collide_bvh8_sphere_scratch(bvh, ch_p, ch.radius + speculative_dist, scratch)
                    if cm.has_collision:
                        _shift_manifold_depth(cm, speculative_dist)
            elif ch.shape == COMPOUND_CHILD_CAPSULE:
                var ax = ch_r.rotate(Vec3(0, ch.half_height, 0))
                cm = Self._collide_bvh8_capsule_scratch(bvh, ch_p - ax, ch_p + ax, ch.radius, scratch)
                if not cm.has_collision and speculative_dist > Float32(0.0):
                    cm = Self._collide_bvh8_capsule_scratch(bvh, ch_p - ax, ch_p + ax, ch.radius + speculative_dist, scratch)
                    if cm.has_collision:
                        _shift_manifold_depth(cm, speculative_dist)
            elif ch.shape == COMPOUND_CHILD_CONVEX:
                var ha = scratch.np.hint_a
                cm = self._convex_terrain_contacts_scratch(ch.hull, ch_p, ch_r, terrain_slot, ha, scratch, speculative_dist)
                scratch.np.hint_a = ha
            else:
                cm = Self._collide_bvh8_box_scratch(bvh, ch_p, ch_r, ch.half_extents, scratch)
                if not cm.has_collision and speculative_dist > Float32(0.0):
                    var ha = scratch.np.hint_a
                    cm = self._support_terrain_contacts_scratch(
                        SupportShape.box(ch.half_extents), ch.half_extents, ch_p, ch_r, terrain_slot, ha, scratch, speculative_dist
                    )
                    scratch.np.hint_a = ha
        else:
            ref hf = self.heightfields[self.bodies[terrain_slot].shape_index]
            if ch.shape == COMPOUND_CHILD_SPHERE:
                cm = Self._collide_hf_sphere_scratch(hf, ch_p, ch.radius, scratch)
                if not cm.has_collision and speculative_dist > Float32(0.0):
                    cm = Self._collide_hf_sphere_scratch(hf, ch_p, ch.radius + speculative_dist, scratch)
                    if cm.has_collision:
                        _shift_manifold_depth(cm, speculative_dist)
            elif ch.shape == COMPOUND_CHILD_CAPSULE:
                var ax = ch_r.rotate(Vec3(0, ch.half_height, 0))
                cm = Self._collide_hf_capsule_scratch(hf, ch_p - ax, ch_p + ax, ch.radius, scratch)
                if not cm.has_collision and speculative_dist > Float32(0.0):
                    cm = Self._collide_hf_capsule_scratch(hf, ch_p - ax, ch_p + ax, ch.radius + speculative_dist, scratch)
                    if cm.has_collision:
                        _shift_manifold_depth(cm, speculative_dist)
            elif ch.shape == COMPOUND_CHILD_CONVEX:
                var ha = scratch.np.hint_a
                cm = self._convex_terrain_contacts_scratch(ch.hull, ch_p, ch_r, terrain_slot, ha, scratch, speculative_dist)
                scratch.np.hint_a = ha
            else:
                cm = Self._collide_hf_box_scratch(hf, ch_p, ch_r, ch.half_extents, scratch)
                if not cm.has_collision and speculative_dist > Float32(0.0):
                    var ha = scratch.np.hint_a
                    cm = self._support_terrain_contacts_scratch(
                        SupportShape.box(ch.half_extents), ch.half_extents, ch_p, ch_r, terrain_slot, ha, scratch, speculative_dist
                    )
                    scratch.np.hint_a = ha
        return cm^

    def _collide_compound_child_vs_terrain(
        self,
        ch: CompoundChild,
        ch_p: Vec3,
        ch_r: Quat,
        terrain_slot: Int,
        is_mesh: Bool,
        speculative_dist: Float32,
    ) -> ContactManifold:
        var scratch = _WorldNarrowphaseScratch()
        return self._collide_compound_child_vs_terrain_scratch(
            ch, ch_p, ch_r, terrain_slot, is_mesh, speculative_dist, scratch
        )

    def _collide_compound_vs_terrain_into_scratch(
        self,
        cmp_slot: Int,
        terrain_slot: Int,
        row_a: Int,
        row_b: Int,
        negate_normals: Bool,
        mut out_manifolds: List[ContactManifold],
        mut scratch: _WorldNarrowphaseScratch,
        speculative_dist: Float32 = 0.0,
    ):
        """Emits independent per-child manifolds for a `CompoundShape` against a
        `Bvh8MeshCollider` or `HeightfieldCollider` reusing `scratch`."""
        ref cb = self.bodies[cmp_slot]
        ref tb = self.bodies[terrain_slot]
        if cb.shape_index < 0 or cb.shape_index >= len(self.compounds):
            return
        var is_mesh = tb.shape == BODY_SHAPE_MESH_BVH8
        if is_mesh:
            if tb.shape_index < 0 or tb.shape_index >= len(self.meshes):
                return
        elif tb.shape == BODY_SHAPE_HEIGHTFIELD:
            if tb.shape_index < 0 or tb.shape_index >= len(self.heightfields):
                return
        else:
            return

        var inv_tr = tb.rot.conjugate()
        var l_pos = inv_tr.rotate(cb.pos - tb.pos)
        var l_rot = inv_tr * cb.rot
        ref cmp = self.compounds[cb.shape_index]
        for ci in range(len(cmp.children)):
            ref ch = cmp.children[ci]
            var ch_p = l_pos + l_rot.rotate(ch.local_pos)
            var ch_r = (l_rot * ch.local_rot).normalized()
            var cm = self._collide_compound_child_vs_terrain_scratch(
                ch, ch_p, ch_r, terrain_slot, is_mesh, speculative_dist, scratch
            )
            if not cm.has_collision or cm.count == 0:
                continue
            var out_m = ContactManifold(row_a, row_b)
            for pi in range(cm.count):
                var cp = cm.get_point(pi)
                var wp = tb.pos + tb.rot.rotate(cp.point)
                var wn = tb.rot.rotate(cp.normal).normalized()
                if negate_normals:
                    wn = -wn
                out_m.add_point(wp, wn, cp.depth, UInt32(ci * 256 + Int(cp.id)))
            if out_m.has_collision and out_m.count > 0:
                out_manifolds.append(out_m^)

    def _collide_compound_vs_terrain_into(
        self,
        cmp_slot: Int,
        terrain_slot: Int,
        row_a: Int,
        row_b: Int,
        negate_normals: Bool,
        mut out_manifolds: List[ContactManifold],
        speculative_dist: Float32 = 0.0,
    ):
        var scratch = _WorldNarrowphaseScratch()
        self._collide_compound_vs_terrain_into_scratch(
            cmp_slot, terrain_slot, row_a, row_b, negate_normals, out_manifolds, scratch, speculative_dist
        )

    def _collide_dynamic_vs_mesh_scratch(
        self,
        dyn_slot: Int,
        mesh_slot: Int,
        mut scratch: _WorldNarrowphaseScratch,
        speculative_dist: Float32 = 0.0,
    ) -> ContactManifold:
        """Zero-alloc collision of `dyn_slot` against static BVH8 mesh `mesh_slot`."""
        ref db = self.bodies[dyn_slot]
        ref mb = self.bodies[mesh_slot]
        if mb.shape_index < 0 or mb.shape_index >= len(self.meshes):
            return ContactManifold(dyn_slot, mesh_slot)
        var inv_mr = mb.rot.conjugate()
        var l_pos = inv_mr.rotate(db.pos - mb.pos)
        var l_rot = inv_mr * db.rot

        var lm = ContactManifold()
        if db.shape == BODY_SHAPE_COMPOUND and db.shape_index >= 0 and db.shape_index < len(self.compounds):
            ref cmp = self.compounds[db.shape_index]
            scratch.np.tmp_cands.clear()
            for ci in range(len(cmp.children)):
                ref ch = cmp.children[ci]
                var ch_p = l_pos + l_rot.rotate(ch.local_pos)
                var ch_r = (l_rot * ch.local_rot).normalized()
                var cm = self._collide_compound_child_vs_terrain_scratch(
                    ch, ch_p, ch_r, mesh_slot, True, speculative_dist, scratch
                )
                for pi in range(cm.count):
                    var cp = cm.get_point(pi)
                    scratch.np.tmp_cands.append(NarrowContactPoint(cp.point, cp.normal, cp.depth, UInt32(ci * 256 + Int(cp.id))))
            reduce_manifold_candidates(lm, scratch.np.tmp_cands)
        else:
            lm = self._collide_local_shape_vs_mesh_scratch(
                db.shape, l_pos, l_rot, db.radius, db.half_height, db.half_extents, db.shape_index, mesh_slot, speculative_dist, scratch
            )

        var out_m = ContactManifold(dyn_slot, mesh_slot)
        if not lm.has_collision or lm.count == 0:
            return out_m^

        for pi in range(lm.count):
            var cp = lm.get_point(pi)
            var wp = mb.pos + mb.rot.rotate(cp.point)
            var wn = mb.rot.rotate(cp.normal).normalized()
            out_m.add_point(wp, wn, cp.depth, cp.id)
        return out_m^

    def _collide_dynamic_vs_mesh(
        self,
        dyn_slot: Int,
        mesh_slot: Int,
        speculative_dist: Float32 = 0.0,
    ) -> ContactManifold:
        """Collides body `dyn_slot` against static BVH8 mesh `mesh_slot`.
        Returns manifold with normal pointing `Mesh -> Dynamic`."""
        var scratch = _WorldNarrowphaseScratch()
        return self._collide_dynamic_vs_mesh_scratch(dyn_slot, mesh_slot, scratch, speculative_dist)

    def _collide_dynamic_vs_heightfield_scratch(
        self,
        dyn_slot: Int,
        hf_slot: Int,
        mut scratch: _WorldNarrowphaseScratch,
        speculative_dist: Float32 = 0.0,
    ) -> ContactManifold:
        """Zero-alloc collision of `dyn_slot` against `HeightfieldCollider` `hf_slot`."""
        ref db = self.bodies[dyn_slot]
        ref hb = self.bodies[hf_slot]
        if hb.shape_index < 0 or hb.shape_index >= len(self.heightfields):
            return ContactManifold(dyn_slot, hf_slot)
        var inv_hr = hb.rot.conjugate()
        var l_pos = inv_hr.rotate(db.pos - hb.pos)
        var l_rot = inv_hr * db.rot

        var lm = ContactManifold()
        if db.shape == BODY_SHAPE_COMPOUND and db.shape_index >= 0 and db.shape_index < len(self.compounds):
            ref cmp = self.compounds[db.shape_index]
            scratch.np.tmp_cands.clear()
            for ci in range(len(cmp.children)):
                ref ch = cmp.children[ci]
                var ch_p = l_pos + l_rot.rotate(ch.local_pos)
                var ch_r = (l_rot * ch.local_rot).normalized()
                var cm = self._collide_compound_child_vs_terrain_scratch(
                    ch, ch_p, ch_r, hf_slot, False, speculative_dist, scratch
                )
                for pi in range(cm.count):
                    var cp = cm.get_point(pi)
                    scratch.np.tmp_cands.append(NarrowContactPoint(cp.point, cp.normal, cp.depth, UInt32(ci * 256 + Int(cp.id))))
            reduce_manifold_candidates(lm, scratch.np.tmp_cands)
        else:
            lm = self._collide_local_shape_vs_heightfield_scratch(
                db.shape, l_pos, l_rot, db.radius, db.half_height, db.half_extents, db.shape_index, hf_slot, speculative_dist, scratch
            )

        var out_m = ContactManifold(dyn_slot, hf_slot)
        if not lm.has_collision or lm.count == 0:
            return out_m^
        for pi in range(lm.count):
            var cp = lm.get_point(pi)
            var wp = hb.pos + hb.rot.rotate(cp.point)
            var wn = hb.rot.rotate(cp.normal).normalized()
            out_m.add_point(wp, wn, cp.depth, cp.id)
        return out_m^

    def _collide_dynamic_vs_heightfield(
        self,
        dyn_slot: Int,
        hf_slot: Int,
        speculative_dist: Float32 = 0.0,
    ) -> ContactManifold:
        """Collides `dyn_slot` against `HeightfieldCollider` `hf_slot`.
        Returns manifold with normal pointing `Heightfield -> Dynamic`."""
        var scratch = _WorldNarrowphaseScratch()
        return self._collide_dynamic_vs_heightfield_scratch(dyn_slot, hf_slot, scratch, speculative_dist)

    def _child_as_hull(self, ch: CompoundChild) -> ConvexHull:
        if ch.shape == COMPOUND_CHILD_CONVEX:
            return ch.hull.copy()
        if ch.shape == COMPOUND_CHILD_BOX:
            return _make_box_hull(ch.half_extents)
        if ch.shape == COMPOUND_CHILD_CAPSULE:
            return _make_capsule_hull(ch.radius, ch.half_height)
        return _make_capsule_hull(ch.radius, Float32(0.0))

    def _stamp_manifold_feature_prefix(self, mut m: ContactManifold, prefix: UInt32):
        if m.count >= 1:
            m.p0.id = prefix | (m.p0.id & UInt32(15))
        if m.count >= 2:
            m.p1.id = prefix | (m.p1.id & UInt32(15))
        if m.count >= 3:
            m.p2.id = prefix | (m.p2.id & UInt32(15))
        if m.count >= 4:
            m.p3.id = prefix | (m.p3.id & UInt32(15))

    def _collide_pair_into_scratch(
        self,
        row_a: Int,
        row_b: Int,
        mut out_manifolds: List[ContactManifold],
        mut scratch: _WorldNarrowphaseScratch,
        speculative_dist: Float32 = 0.0,
    ):
        """Zero-alloc narrowphase generating one or more contact manifolds for `(row_a, row_b)`
        reusing `scratch` buffers and persisting GJK hints in `scratch.np.hint_a`/`hint_b`."""
        if not self._ragdoll_pair_allowed(row_a, row_b):
            return
        ref a = self.bodies[row_a]
        ref b = self.bodies[row_b]
        var sa = a.shape
        var sb = b.shape

        if sa == BODY_SHAPE_COMPOUND or sb == BODY_SHAPE_COMPOUND:
            if sb == BODY_SHAPE_MESH_BVH8 or sb == BODY_SHAPE_HEIGHTFIELD:
                self._collide_compound_vs_terrain_into_scratch(
                    row_a, row_b, row_a, row_b, True, out_manifolds, scratch, speculative_dist
                )
                return
            if sa == BODY_SHAPE_MESH_BVH8 or sa == BODY_SHAPE_HEIGHTFIELD:
                var saved_ha = scratch.np.hint_a
                scratch.np.hint_a = scratch.np.hint_b
                self._collide_compound_vs_terrain_into_scratch(
                    row_b, row_a, row_a, row_b, False, out_manifolds, scratch, speculative_dist
                )
                scratch.np.hint_b = scratch.np.hint_a
                scratch.np.hint_a = saved_ha
                return

            var pad = Vec3(speculative_dist + Float32(1.0e-3), speculative_dist + Float32(1.0e-3), speculative_dist + Float32(1.0e-3))
            if sa == BODY_SHAPE_COMPOUND and sb == BODY_SHAPE_COMPOUND:
                ref ca_cmp = self.compounds[a.shape_index]
                ref cb_cmp = self.compounds[b.shape_index]
                var nb = len(cb_cmp.children)
                scratch.np.b_lo.clear()
                scratch.np.b_hi.clear()
                for ib in range(nb):
                    var bb = cb_cmp.children[ib].tight_aabb(b.pos, b.rot)
                    scratch.np.b_lo.append(bb[0] - pad)
                    scratch.np.b_hi.append(bb[1] + pad)
                for ia in range(len(ca_cmp.children)):
                    var ab = ca_cmp.children[ia].tight_aabb(a.pos, a.rot)
                    var alo = ab[0] - pad
                    var ahi = ab[1] + pad
                    var has_sa = False
                    var wa = (Vec3(), Quat())
                    var sa_sup = SupportShape.point()
                    for ib in range(nb):
                        if not boxes_overlap(alo, ahi, scratch.np.b_lo[ib], scratch.np.b_hi[ib]):
                            continue
                        if not has_sa:
                            wa = ca_cmp.children[ia].world_pose(a.pos, a.rot)
                            sa_sup = self._child_as_support(ca_cmp.children[ia])
                            has_sa = True
                        var wb = cb_cmp.children[ib].world_pose(b.pos, b.rot)
                        var sb_sup = self._child_as_support(cb_cmp.children[ib])
                        var ha = scratch.np.hint_a
                        var hb = scratch.np.hint_b
                        var cm = _collide_support_spec_cached(
                            sa_sup, wa[0], wa[1], sb_sup, wb[0], wb[1], ha, hb, row_a, row_b, speculative_dist
                        )
                        scratch.np.hint_a = ha
                        scratch.np.hint_b = hb
                        if cm.has_collision and cm.count > 0:
                            self._stamp_manifold_feature_prefix(cm, UInt32((ia * 32 + ib) << 4))
                            out_manifolds.append(cm^)
                return
            elif sa == BODY_SHAPE_COMPOUND:
                ref ca_cmp = self.compounds[a.shape_index]
                var bb = b.tight_aabb_full(self.hulls, self.meshes, self.heightfields, self.compounds)
                var blo = bb[0] - pad
                var bhi = bb[1] + pad
                var sb_sup = self._body_as_support(row_b)
                for ia in range(len(ca_cmp.children)):
                    var ab = ca_cmp.children[ia].tight_aabb(a.pos, a.rot)
                    if not boxes_overlap(ab[0] - pad, ab[1] + pad, blo, bhi):
                        continue
                    var wa = ca_cmp.children[ia].world_pose(a.pos, a.rot)
                    var sa_sup = self._child_as_support(ca_cmp.children[ia])
                    var ha = scratch.np.hint_a
                    var hb = scratch.np.hint_b
                    var cm = _collide_support_spec_cached(
                        sa_sup, wa[0], wa[1], sb_sup, b.pos, b.rot, ha, hb, row_a, row_b, speculative_dist
                    )
                    scratch.np.hint_a = ha
                    scratch.np.hint_b = hb
                    if cm.has_collision and cm.count > 0:
                        self._stamp_manifold_feature_prefix(cm, UInt32(ia << 4))
                        out_manifolds.append(cm^)
                return
            else:
                ref cb_cmp = self.compounds[b.shape_index]
                var ab = a.tight_aabb_full(self.hulls, self.meshes, self.heightfields, self.compounds)
                var alo = ab[0] - pad
                var ahi = ab[1] + pad
                var sa_sup = self._body_as_support(row_a)
                for ib in range(len(cb_cmp.children)):
                    var bb = cb_cmp.children[ib].tight_aabb(b.pos, b.rot)
                    if not boxes_overlap(alo, ahi, bb[0] - pad, bb[1] + pad):
                        continue
                    var wb = cb_cmp.children[ib].world_pose(b.pos, b.rot)
                    var sb_sup = self._child_as_support(cb_cmp.children[ib])
                    var ha = scratch.np.hint_a
                    var hb = scratch.np.hint_b
                    var cm = _collide_support_spec_cached(
                        sa_sup, a.pos, a.rot, sb_sup, wb[0], wb[1], ha, hb, row_a, row_b, speculative_dist
                    )
                    scratch.np.hint_a = ha
                    scratch.np.hint_b = hb
                    if cm.has_collision and cm.count > 0:
                        self._stamp_manifold_feature_prefix(cm, UInt32(ib << 4))
                        out_manifolds.append(cm^)
                return

        var m = self._collide_pair_scratch(row_a, row_b, scratch, speculative_dist)
        if m.has_collision and m.count > 0:
            out_manifolds.append(m^)

    def _collide_pair_into(
        self,
        row_a: Int,
        row_b: Int,
        mut out_manifolds: List[ContactManifold],
        speculative_dist: Float32 = 0.0,
    ):
        """Generates one or more narrowphase contact manifolds for `(row_a, row_b)`."""
        var scratch = _WorldNarrowphaseScratch()
        self._collide_pair_into_scratch(row_a, row_b, out_manifolds, scratch, speculative_dist)

    def _collide_pair_scratch(
        self,
        row_a: Int,
        row_b: Int,
        mut scratch: _WorldNarrowphaseScratch,
        speculative_dist: Float32 = 0.0,
    ) -> ContactManifold:
        """Zero-alloc discrete narrowphase between `row_a` and `row_b` persisting GJK hints
        in `scratch.np.hint_a`/`hint_b`. Returned `normal` ALWAYS points `A -> B`."""
        ref a = self.bodies[row_a]
        ref b = self.bodies[row_b]
        var sa = a.shape
        var sb = b.shape

        if (sa == BODY_SHAPE_MESH_BVH8 or sa == BODY_SHAPE_HEIGHTFIELD) and (
            sb == BODY_SHAPE_MESH_BVH8 or sb == BODY_SHAPE_HEIGHTFIELD
        ):
            return ContactManifold(row_a, row_b)

        if sb == BODY_SHAPE_MESH_BVH8:
            var m = self._collide_dynamic_vs_mesh_scratch(row_a, row_b, scratch, speculative_dist)
            if m.has_collision:
                _negate_manifold_normals(m)
            return m^
        if sa == BODY_SHAPE_MESH_BVH8:
            var saved_ha = scratch.np.hint_a
            scratch.np.hint_a = scratch.np.hint_b
            var m = self._collide_dynamic_vs_mesh_scratch(row_b, row_a, scratch, speculative_dist)
            scratch.np.hint_b = scratch.np.hint_a
            scratch.np.hint_a = saved_ha
            m.body_a = row_a
            m.body_b = row_b
            return m^

        if sb == BODY_SHAPE_HEIGHTFIELD:
            var m = self._collide_dynamic_vs_heightfield_scratch(row_a, row_b, scratch, speculative_dist)
            if m.has_collision:
                _negate_manifold_normals(m)
            return m^
        if sa == BODY_SHAPE_HEIGHTFIELD:
            var saved_ha = scratch.np.hint_a
            scratch.np.hint_a = scratch.np.hint_b
            var m = self._collide_dynamic_vs_heightfield_scratch(row_b, row_a, scratch, speculative_dist)
            scratch.np.hint_b = scratch.np.hint_a
            scratch.np.hint_a = saved_ha
            m.body_a = row_a
            m.body_b = row_b
            return m^

        if sa == BODY_SHAPE_COMPOUND or sb == BODY_SHAPE_COMPOUND:
            var ms = List[ContactManifold]()
            self._collide_pair_into_scratch(row_a, row_b, ms, scratch, speculative_dist)
            if len(ms) > 0:
                return ms[0].copy()
            return ContactManifold(row_a, row_b)

        if sa == BODY_SHAPE_SPHERE and sb == BODY_SHAPE_SPHERE:
            return collide_sphere_sphere(a.pos, a.radius, b.pos, b.radius, row_a, row_b, speculative_dist)

        if sa == BODY_SHAPE_SPHERE and sb == BODY_SHAPE_CAPSULE:
            var eb = b.capsule_endpoints()
            return collide_sphere_capsule(a.pos, a.radius, eb[0], eb[1], b.radius, row_a, row_b, speculative_dist)
        if sa == BODY_SHAPE_CAPSULE and sb == BODY_SHAPE_SPHERE:
            var ea = a.capsule_endpoints()
            var m = collide_sphere_capsule(b.pos, b.radius, ea[0], ea[1], a.radius, row_a, row_b, speculative_dist)
            if m.has_collision:
                _negate_manifold_normals(m)
            return m^

        if sa == BODY_SHAPE_SPHERE and sb == BODY_SHAPE_BOX:
            return collide_sphere_box(a.pos, a.radius, b.pos, b.rot, b.half_extents, row_a, row_b, speculative_dist)
        if sa == BODY_SHAPE_BOX and sb == BODY_SHAPE_SPHERE:
            var m = collide_sphere_box(b.pos, b.radius, a.pos, a.rot, a.half_extents, row_a, row_b, speculative_dist)
            if m.has_collision:
                _negate_manifold_normals(m)
            return m^

        if sa == BODY_SHAPE_CAPSULE and sb == BODY_SHAPE_CAPSULE:
            var ea = a.capsule_endpoints()
            var eb = b.capsule_endpoints()
            return collide_capsule_capsule(ea[0], ea[1], a.radius, eb[0], eb[1], b.radius, row_a, row_b, speculative_dist)

        if sa == BODY_SHAPE_CAPSULE and sb == BODY_SHAPE_BOX:
            var ea = a.capsule_endpoints()
            return _collide_capsule_box_spec(ea[0], ea[1], a.radius, b.pos, b.rot, b.half_extents, row_a, row_b, speculative_dist)
        if sa == BODY_SHAPE_BOX and sb == BODY_SHAPE_CAPSULE:
            var eb = b.capsule_endpoints()
            var m = _collide_capsule_box_spec(eb[0], eb[1], b.radius, a.pos, a.rot, a.half_extents, row_a, row_b, speculative_dist)
            if m.has_collision:
                _negate_manifold_normals(m)
            return m^

        if sa == BODY_SHAPE_BOX and sb == BODY_SHAPE_BOX:
            return _collide_box_box_spec(a.pos, a.rot, a.half_extents, b.pos, b.rot, b.half_extents, row_a, row_b, speculative_dist)

        if sa == BODY_SHAPE_CONVEX_HULL and sb == BODY_SHAPE_SPHERE:
            var ha = scratch.np.hint_a
            var m = collide_convex_sphere_cached(
                self.hulls[a.shape_index], a.pos, a.rot, b.pos, b.radius, ha, row_a, row_b, speculative_dist
            )
            scratch.np.hint_a = ha
            return m^
        if sa == BODY_SHAPE_SPHERE and sb == BODY_SHAPE_CONVEX_HULL:
            var hb = scratch.np.hint_b
            var m = collide_convex_sphere_cached(
                self.hulls[b.shape_index], b.pos, b.rot, a.pos, a.radius, hb, row_a, row_b, speculative_dist
            )
            scratch.np.hint_b = hb
            if m.has_collision:
                _negate_manifold_normals(m)
            return m^

        if sa == BODY_SHAPE_CONVEX_HULL and sb == BODY_SHAPE_CAPSULE:
            var eb = b.capsule_endpoints()
            var ha = scratch.np.hint_a
            var hb = scratch.np.hint_b
            var m = collide_convex_capsule_cached(
                self.hulls[a.shape_index], a.pos, a.rot, eb[0], eb[1], b.radius, ha, hb, row_a, row_b, speculative_dist
            )
            scratch.np.hint_a = ha
            scratch.np.hint_b = hb
            return m^
        if sa == BODY_SHAPE_CAPSULE and sb == BODY_SHAPE_CONVEX_HULL:
            var ea = a.capsule_endpoints()
            var ha = scratch.np.hint_a
            var hb = scratch.np.hint_b
            var m = collide_convex_capsule_cached(
                self.hulls[b.shape_index], b.pos, b.rot, ea[0], ea[1], a.radius, hb, ha, row_a, row_b, speculative_dist
            )
            scratch.np.hint_a = ha
            scratch.np.hint_b = hb
            if m.has_collision:
                _negate_manifold_normals(m)
            return m^

        if sa == BODY_SHAPE_CONVEX_HULL and sb == BODY_SHAPE_BOX:
            var ha = scratch.np.hint_a
            var hb = scratch.np.hint_b
            var m = collide_convex_box_cached(
                self.hulls[a.shape_index], a.pos, a.rot, b.pos, b.rot, b.half_extents, ha, hb, row_a, row_b, speculative_dist
            )
            scratch.np.hint_a = ha
            scratch.np.hint_b = hb
            return m^
        if sa == BODY_SHAPE_BOX and sb == BODY_SHAPE_CONVEX_HULL:
            var ha = scratch.np.hint_a
            var hb = scratch.np.hint_b
            var m = collide_convex_box_cached(
                self.hulls[b.shape_index], b.pos, b.rot, a.pos, a.rot, a.half_extents, hb, ha, row_a, row_b, speculative_dist
            )
            scratch.np.hint_a = ha
            scratch.np.hint_b = hb
            if m.has_collision:
                _negate_manifold_normals(m)
            return m^

        if sa == BODY_SHAPE_CONVEX_HULL and sb == BODY_SHAPE_CONVEX_HULL:
            var ha = scratch.np.hint_a
            var hb = scratch.np.hint_b
            var m = _collide_convex_convex_spec_cached(
                self.hulls[a.shape_index], a.pos, a.rot, self.hulls[b.shape_index], b.pos, b.rot,
                ha, hb, row_a, row_b, speculative_dist,
            )
            scratch.np.hint_a = ha
            scratch.np.hint_b = hb
            return m^

        var sa_sup = self._body_as_support(row_a)
        var sb_sup = self._body_as_support(row_b)
        var ha = scratch.np.hint_a
        var hb = scratch.np.hint_b
        var m = _collide_support_spec_cached(
            sa_sup, a.pos, a.rot, sb_sup, b.pos, b.rot, ha, hb, row_a, row_b, speculative_dist
        )
        scratch.np.hint_a = ha
        scratch.np.hint_b = hb
        return m^

    def _collide_pair(self, row_a: Int, row_b: Int, speculative_dist: Float32 = 0.0) -> ContactManifold:
        """Discrete narrowphase between `row_a` and `row_b`.
        Invariant: returned `normal` ALWAYS points from `row_a` toward `row_b` (`A -> B`)."""
        var scratch = _WorldNarrowphaseScratch()
        return self._collide_pair_scratch(row_a, row_b, scratch, speculative_dist)

    def _sync_motion_modes(mut self):
        for i in range(len(self.bodies)):
            ref b = self.bodies[i]
            if b.motion_mode == BODY_MOTION_KINEMATIC:
                b.is_static = True
                b.inv_mass = 0.0
                b.local_inertia = Vec3()
                b.can_sleep = False
                if b.linear_vel.length_squared() > Float32(0.0) or b.angular_vel.length_squared() > Float32(0.0):
                    b.awake = True
            elif b.motion_mode == BODY_MOTION_DYNAMIC and b.is_static:
                b.motion_mode = BODY_MOTION_STATIC
                b.inv_mass = 0.0
                b.local_inertia = Vec3()
            elif b.motion_mode == BODY_MOTION_STATIC and (not b.is_static) and b.inv_mass > Float32(0.0):
                b.motion_mode = BODY_MOTION_DYNAMIC

    def _sweep_support_vs_body_rca_at(
        self,
        shape_a: SupportShape,
        pos_a0: Vec3,
        rot_a0: Quat,
        vel_a: Vec3,
        ang_vel_a: Vec3,
        obstacle_slot: Int,
        pos_b0: Vec3,
        rot_b0: Quat,
        vel_b: Vec3,
        ang_vel_b: Vec3,
        dt: Float32,
        mut scratch: NarrowphaseScratch,
        max_toi: Float32,
    ) -> RcaHit:
        """Zero-alloc RCA sweep routing a single stack `SupportShape` against any obstacle shape
        (convex core, compound children, BVH8 mesh leaves, or heightfield leaves) with explicit
        obstacle starting pose `(pos_b0, rot_b0)` and full `ang_vel_b` rotational advancement (#039)."""
        ref ob = self.bodies[obstacle_slot]
        var wb_len = ang_vel_b.length()
        var has_rot = ang_vel_a.length_squared() > Float32(1.0e-6) or wb_len > Float32(1.0e-3)
        var rca_iters = 160 if has_rot else 64
        if ob.shape == BODY_SHAPE_MESH_BVH8:
            if ob.shape_index < 0 or ob.shape_index >= len(self.meshes):
                return RcaHit.miss()
            var sh = self.meshes[ob.shape_index].sweep_support(
                shape_a, pos_a0, rot_a0, vel_a, ang_vel_a, scratch, dt, max_toi,
                pos_b0, rot_b0, vel_b, ang_vel_b,
            )
            if not sh.hit:
                return RcaHit.miss()
            return RcaHit(True, sh.toi, 1, sh.point, sh.normal.normalized(), Float32(0.0))
        if ob.shape == BODY_SHAPE_HEIGHTFIELD:
            if ob.shape_index < 0 or ob.shape_index >= len(self.heightfields):
                return RcaHit.miss()
            var sh = self.heightfields[ob.shape_index].sweep_support(
                shape_a, pos_a0, rot_a0, vel_a, ang_vel_a, scratch, dt, max_toi,
                pos_b0, rot_b0, vel_b, ang_vel_b,
            )
            if not sh.hit:
                return RcaHit.miss()
            return RcaHit(True, sh.toi, 1, sh.point, sh.normal.normalized(), Float32(0.0))
        if ob.shape == BODY_SHAPE_COMPOUND:
            if ob.shape_index < 0 or ob.shape_index >= len(self.compounds):
                return RcaHit.miss()
            ref cmp = self.compounds[ob.shape_index]
            var best = RcaHit.miss()
            var cur_max = max_toi
            for ci in range(len(cmp.children)):
                ref ch = cmp.children[ci]
                var wp_wr = ch.world_pose(pos_b0, rot_b0)
                var ch_vel = vel_b + ang_vel_b.cross(wp_wr[0] - pos_b0)
                var sb = self._child_as_support(ch)
                var h = swept_support_rca(
                    shape_a, pos_a0, rot_a0, vel_a, ang_vel_a,
                    sb, wp_wr[0], wp_wr[1], ch_vel, ang_vel_b,
                    dt, Float32(1.5e-3), rca_iters, cur_max,
                )
                if h.hit and h.toi < cur_max:
                    best = h
                    cur_max = h.toi
            return best
        var sb = self._body_as_support(obstacle_slot)
        return swept_support_rca(
            shape_a, pos_a0, rot_a0, vel_a, ang_vel_a,
            sb, pos_b0, rot_b0, vel_b, ang_vel_b,
            dt, Float32(1.5e-3), rca_iters, max_toi,
        )

    def _sweep_support_vs_body_rca(
        self,
        shape_a: SupportShape,
        pos_a0: Vec3,
        rot_a0: Quat,
        vel_a: Vec3,
        ang_vel_a: Vec3,
        obstacle_slot: Int,
        vel_b: Vec3,
        ang_vel_b: Vec3,
        dt: Float32,
        mut scratch: NarrowphaseScratch,
        max_toi: Float32,
    ) -> RcaHit:
        """Zero-alloc RCA sweep routing a single stack `SupportShape` against any obstacle shape
        (convex core, compound children, BVH8 mesh leaves, or heightfield leaves) reusing `scratch`."""
        ref ob = self.bodies[obstacle_slot]
        return self._sweep_support_vs_body_rca_at(
            shape_a, pos_a0, rot_a0, vel_a, ang_vel_a,
            obstacle_slot, ob.pos, ob.rot, vel_b, ang_vel_b,
            dt, scratch, max_toi,
        )

    def _sweep_support_vs_body_rca(
        self,
        shape_a: SupportShape,
        pos_a0: Vec3,
        rot_a0: Quat,
        vel_a: Vec3,
        ang_vel_a: Vec3,
        obstacle_slot: Int,
        vel_b: Vec3,
        ang_vel_b: Vec3,
        dt: Float32,
        max_toi: Float32,
    ) -> RcaHit:
        var scratch = NarrowphaseScratch()
        return self._sweep_support_vs_body_rca(
            shape_a, pos_a0, rot_a0, vel_a, ang_vel_a,
            obstacle_slot, vel_b, ang_vel_b, dt, scratch, max_toi,
        )

    def _sweep_pair_rca_at_b(
        self,
        mover_slot: Int,
        obstacle_slot: Int,
        vel_a: Vec3,
        ang_vel_a: Vec3,
        pos_b0: Vec3,
        rot_b0: Quat,
        vel_b: Vec3,
        ang_vel_b: Vec3,
        dt: Float32,
        mut scratch: NarrowphaseScratch,
        max_toi: Float32 = Float32(1.0),
    ) -> RcaHit:
        """Zero-alloc unified bilateral RCA sweep with explicit obstacle pose `(pos_b0, rot_b0)` (#039)."""
        ref a = self.bodies[mover_slot]
        if a.shape == BODY_SHAPE_COMPOUND:
            if a.shape_index < 0 or a.shape_index >= len(self.compounds):
                return RcaHit.miss()
            ref cmp = self.compounds[a.shape_index]
            var best = RcaHit.miss()
            var cur_max = max_toi
            for ci in range(len(cmp.children)):
                ref ch = cmp.children[ci]
                var wp_wr = ch.world_pose(a.pos, a.rot)
                var ch_vel = vel_a + ang_vel_a.cross(wp_wr[0] - a.pos)
                var sa = self._child_as_support(ch)
                var h = self._sweep_support_vs_body_rca_at(
                    sa, wp_wr[0], wp_wr[1], ch_vel, ang_vel_a,
                    obstacle_slot, pos_b0, rot_b0, vel_b, ang_vel_b, dt, scratch, cur_max,
                )
                if h.hit and h.toi < cur_max:
                    best = h
                    cur_max = h.toi
            return best
        var sa = self._body_as_support(mover_slot)
        return self._sweep_support_vs_body_rca_at(
            sa, a.pos, a.rot, vel_a, ang_vel_a,
            obstacle_slot, pos_b0, rot_b0, vel_b, ang_vel_b, dt, scratch, max_toi,
        )

    def _sweep_pair_rca(
        self,
        mover_slot: Int,
        obstacle_slot: Int,
        vel_a: Vec3,
        ang_vel_a: Vec3,
        vel_b: Vec3,
        ang_vel_b: Vec3,
        dt: Float32,
        mut scratch: NarrowphaseScratch,
        max_toi: Float32 = Float32(1.0),
    ) -> RcaHit:
        """Zero-alloc unified bilateral RCA sweep for ALL shape combinations reusing `scratch`."""
        ref ob = self.bodies[obstacle_slot]
        return self._sweep_pair_rca_at_b(
            mover_slot, obstacle_slot, vel_a, ang_vel_a,
            ob.pos, ob.rot, vel_b, ang_vel_b, dt, scratch, max_toi,
        )

    def _sweep_pair_rca(
        self,
        mover_slot: Int,
        obstacle_slot: Int,
        vel_a: Vec3,
        ang_vel_a: Vec3,
        vel_b: Vec3,
        ang_vel_b: Vec3,
        dt: Float32,
        max_toi: Float32 = Float32(1.0),
    ) -> RcaHit:
        """Unified bilateral RCA sweep for ALL shape combinations (convex cores, compound
        children, BVH8 mesh leaves, and heightfield leaves) via `swept_support_rca`."""
        var scratch = NarrowphaseScratch()
        return self._sweep_pair_rca(
            mover_slot, obstacle_slot, vel_a, ang_vel_a, vel_b, ang_vel_b, dt, scratch, max_toi
        )

    @staticmethod
    @always_inline
    def _angular_inv_eff_mass(body: RigidBody, arm: Vec3, dir: Vec3) -> Float32:
        if body.is_static or body.inv_mass <= Float32(0.0):
            return Float32(0.0)
        var lever = body.inertia_world_rot().conjugate().rotate(arm.cross(dir))
        var ix = body.local_inertia.x
        var iy = body.local_inertia.y
        var iz = body.local_inertia.z
        var term = Float32(0.0)
        if ix > Float32(1.0e-8):
            term += lever.x * lever.x / ix
        if iy > Float32(1.0e-8):
            term += lever.y * lever.y / iy
        if iz > Float32(1.0e-8):
            term += lever.z * lever.z / iz
        return term

    def _apply_ccd_impulse_impl(
        mut self,
        slot: Int,
        obstacle: Int,
        point: Vec3,
        normal: Vec3,
        defer_wake: Bool,
        mut wake_slots: List[Int],
    ):
        """Bilateral angular-coupled normal + Coulomb friction impulse at `point` via `apply_impulse_at`.
        When `defer_wake` is True (parallel CCD island solve), queues sleeping dynamic partners in
        `wake_slots` instead of mutating shared `self.events`."""
        var n = normal.normalized()
        var other_dyn = obstacle >= 0 and not self.bodies[obstacle].is_static and self.bodies[obstacle].inv_mass > Float32(0.0)
        var arm_a = point - self.bodies[slot].world_com()
        var arm_b = (point - self.bodies[obstacle].world_com()) if obstacle >= 0 else Vec3()
        var v_a_pt = self.bodies[slot].linear_vel + self.bodies[slot].angular_vel.cross(arm_a)
        var v_b_pt = (
            self.bodies[obstacle].linear_vel + self.bodies[obstacle].angular_vel.cross(arm_b)
        ) if obstacle >= 0 else Vec3()
        var v_rel = v_a_pt - v_b_pt
        var vn = v_rel.dot(n)
        if vn >= Float32(0.0):
            return

        var inv_m_a = self.bodies[slot].inv_mass
        var inv_m_b = self.bodies[obstacle].inv_mass if other_dyn else Float32(0.0)
        var inv_eff_n = (
            inv_m_a
            + inv_m_b
            + Self._angular_inv_eff_mass(self.bodies[slot], arm_a, n)
            + (Self._angular_inv_eff_mass(self.bodies[obstacle], arm_b, n) if other_dyn else Float32(0.0))
        )
        if inv_eff_n <= Float32(1.0e-10):
            return

        var restitution = max(self.bodies[slot].restitution, self.bodies[obstacle].restitution) if obstacle >= 0 else self.bodies[slot].restitution
        var j_n = -(Float32(1.0) + restitution) * vn / inv_eff_n
        if j_n <= Float32(0.0):
            return

        if other_dyn and not self.bodies[obstacle].awake:
            if defer_wake:
                wake_slots.append(obstacle)
            else:
                self.wake(obstacle)
        self.apply_impulse_at(slot, n * j_n, point)
        if other_dyn:
            self.apply_impulse_at(obstacle, -n * j_n, point)

        # Coulomb friction impulse at the contact point
        var mu = sqrt(max(Float32(0.0), self.bodies[slot].friction * self.bodies[obstacle].friction)) if obstacle >= 0 else self.bodies[slot].friction
        if mu > Float32(1.0e-6):
            var v_t = v_rel - n * vn
            var vt_len = v_t.length()
            if vt_len > Float32(1.0e-6):
                var t = v_t * (Float32(1.0) / vt_len)
                var inv_eff_t = (
                    inv_m_a
                    + inv_m_b
                    + Self._angular_inv_eff_mass(self.bodies[slot], arm_a, t)
                    + (Self._angular_inv_eff_mass(self.bodies[obstacle], arm_b, t) if other_dyn else Float32(0.0))
                )
                if inv_eff_t > Float32(1.0e-10):
                    var j_t = max(-mu * j_n, min(mu * j_n, -vt_len / inv_eff_t))
                    self.apply_impulse_at(slot, t * j_t, point)
                    if other_dyn:
                        self.apply_impulse_at(obstacle, -t * j_t, point)

    def _apply_ccd_impulse(mut self, slot: Int, obstacle: Int, point: Vec3, normal: Vec3):
        """Bilateral angular-coupled normal + Coulomb friction impulse at `point` via `apply_impulse_at`."""
        var dummy_wake = List[Int]()
        self._apply_ccd_impulse_impl(slot, obstacle, point, normal, False, dummy_wake)

    def _apply_angular_ccd_impulse(mut self, slot: Int, obstacle: Int, point: Vec3, normal: Vec3):
        self._apply_ccd_impulse(slot, obstacle, point, normal)

    def _cast_ccd_body(
        self, mover_slot: Int, target_slot: Int, relative_delta: Vec3, max_fraction: Float32,
    ) -> SceneCastHit:
        """Linear CCD cast delegating straight to unified `_sweep_pair_rca` (`swept_support_rca`)."""
        var rca = self._sweep_pair_rca(
            mover_slot, target_slot, relative_delta, Vec3(), Vec3(), Vec3(), Float32(1.0), max_fraction
        )
        var hit = SceneCastHit()
        hit.fraction = max_fraction
        if rca.hit and rca.toi < max_fraction:
            hit.hit = True
            hit.fraction = rca.toi
            hit.distance = rca.toi * relative_delta.length()
            hit.point = rca.point
            hit.normal = rca.normal
            hit.body_slot = target_slot
            hit.body_id = self.bodies[target_slot].id
        return hit^

    def _continue_ccd_body_bounce(
        mut self,
        body_slot: Int,
        first_hit_slot: Int,
        first_sep_normal: Vec3,
        initial_rem_frac: Float32,
        r_core: Float32,
        include_angular: Bool,
        isl_i: Int,
        body_to_island: List[Int],
        dt: Float32,
        parallel_mode: Bool,
        mut cands_scratch: List[Int],
        mut ccd_pos_scale: List[Float32],
        mut wake_slots: List[Int],
        mut defer_impulses: List[_CcdDeferredImpulse],
    ):
        """Symmetric `1 - best_toi` post-impact bounce/slide continuation for either CCD mover or
        dynamic partner (both linear and `ev.angular`), preventing post-impulse tunneling."""
        var rem_frac = max(Float32(0.0), min(Float32(1.0), initial_rem_frac))
        var last_hit_slot = first_hit_slot
        var last_n = first_sep_normal.normalized()
        var np_scratch = NarrowphaseScratch()
        for _bounce in range(2):
            if rem_frac <= Float32(0.05):
                break
            var v_next = self.bodies[body_slot].linear_vel
            var w_next = self.bodies[body_slot].angular_vel if include_angular else Vec3()
            var dt_rem = dt * rem_frac
            var t_elapsed = max(Float32(0.0), Float32(1.0) - rem_frac) * dt
            var step_rem = v_next * dt_rem
            var w_len = w_next.length()
            var rot_r = (
                self.bodies[body_slot].radius + self.bodies[body_slot].half_height
            ) if self.bodies[body_slot].shape == BODY_SHAPE_CAPSULE else self.bodies[body_slot].radius
            var ang_travel = w_len * dt_rem * rot_r
            if v_next.dot(last_n) < Float32(-1.0e-4) and ang_travel <= r_core * Float32(0.25):
                break
            if step_rem.length_squared() <= r_core * r_core * Float32(0.25) and ang_travel <= r_core * Float32(0.5):
                break
            var p_cur = self.bodies[body_slot].pos
            var b2 = self.bodies[body_slot].tight_aabb_full(self.hulls, self.meshes, self.heightfields, self.compounds)
            var rot_pad = Vec3(ang_travel, ang_travel, ang_travel)
            var lo2 = b2[0] + Vec3(min(Float32(0), step_rem.x), min(Float32(0), step_rem.y), min(Float32(0), step_rem.z)) - rot_pad
            var hi2 = b2[1] + Vec3(max(Float32(0), step_rem.x), max(Float32(0), step_rem.y), max(Float32(0), step_rem.z)) + rot_pad
            cands_scratch.clear()
            self._query_bvh8_aabb_candidates(lo2, hi2, self.bodies[body_slot].filter, self.bodies[body_slot].id, cands_scratch)
            var toi2 = Float32(1.0)
            var n2 = Vec3(0.0, 1.0, 0.0)
            var pt2 = p_cur
            var slot2 = -1
            var hit_vb2 = Vec3()
            var hit_wb2 = Vec3()
            var hit_s2_pos0 = Vec3()
            var hit_s2_rot0 = Quat()
            var hit_s2_moves = False
            for ck2 in range(len(cands_scratch)):
                var s2 = cands_scratch[ck2]
                if s2 == body_slot or s2 == last_hit_slot or not self.bodies[s2].active:
                    continue
                if parallel_mode and not self.bodies[s2].is_static:
                    var s2_isl = body_to_island[s2] if s2 < len(body_to_island) else -1
                    if s2_isl >= 0 and s2_isl != isl_i:
                        continue
                var s2_kin = self.bodies[s2].motion_mode == BODY_MOTION_KINEMATIC and (
                    self.bodies[s2].linear_vel.length_squared() > Float32(0.0)
                    or self.bodies[s2].angular_vel.length_squared() > Float32(0.0)
                )
                var s2_moves = (self.bodies[s2].awake and not self.bodies[s2].is_static) or s2_kin
                var vb2 = self.bodies[s2].linear_vel if s2_moves else Vec3()
                var wb2 = self.bodies[s2].angular_vel if s2_moves else Vec3()
                var pos_b0 = self.bodies[s2].pos
                var rot_b0 = self.bodies[s2].rot
                var s2_at_t0 = s2_kin or (s2 >= len(ccd_pos_scale)) or (ccd_pos_scale[s2] >= Float32(0.9999))
                if s2_moves and s2_at_t0 and t_elapsed > Float32(1.0e-7):
                    pos_b0 = pos_b0 + vb2 * t_elapsed
                    var wb2_len = wb2.length()
                    if wb2_len > Float32(1.0e-6):
                        rot_b0 = (angle_axis(wb2_len * t_elapsed, wb2 * (Float32(1.0) / wb2_len)) * rot_b0).normalized()
                var rca2 = self._sweep_pair_rca_at_b(
                    body_slot, s2, v_next, w_next, pos_b0, rot_b0, vb2, wb2, dt_rem, np_scratch, toi2
                )
                if not rca2.hit:
                    continue
                if rca2.toi <= Float32(1.0e-6):
                    var rel_pt_v2 = (v_next + w_next.cross(rca2.point - p_cur)) - (
                        vb2 + wb2.cross(rca2.point - pos_b0) if s2_moves else Vec3()
                    )
                    if rel_pt_v2.dot(rca2.normal) >= Float32(0.0):
                        continue
                if rca2.toi < toi2:
                    toi2 = rca2.toi
                    n2 = rca2.normal
                    pt2 = rca2.point
                    slot2 = s2
                    hit_vb2 = vb2
                    hit_wb2 = wb2
                    hit_s2_pos0 = pos_b0
                    hit_s2_rot0 = rot_b0
                    hit_s2_moves = s2_moves
            if slot2 < 0 or toi2 >= Float32(1.0):
                self.bodies[body_slot].pos = p_cur + step_rem
                if include_angular and w_len > Float32(1.0e-6):
                    self.bodies[body_slot].rot = (
                        angle_axis(w_len * dt_rem, w_next * (Float32(1.0) / w_len)) * self.bodies[body_slot].rot
                    ).normalized()
                rem_frac = Float32(0.0)
                break
            var nn2 = n2.normalized()
            var imp2 = p_cur + step_rem * toi2
            self.bodies[body_slot].pos = imp2 + nn2 * Float32(0.001)
            if include_angular and w_len > Float32(1.0e-6):
                self.bodies[body_slot].rot = (
                    angle_axis(w_len * dt_rem * toi2, w_next * (Float32(1.0) / w_len)) * self.bodies[body_slot].rot
                ).normalized()
            var s2_dyn_outside = (
                parallel_mode
                and not self.bodies[slot2].is_static
                and (slot2 >= len(body_to_island) or body_to_island[slot2] != isl_i)
            )
            if s2_dyn_outside:
                defer_impulses.append(_CcdDeferredImpulse(body_slot, slot2, pt2, nn2))
                rem_frac = rem_frac * (Float32(1.0) - toi2)
                break
            if hit_s2_moves and not self.bodies[slot2].is_static:
                var dt_s2_hit = dt_rem * toi2
                self.bodies[slot2].pos = hit_s2_pos0 + hit_vb2 * dt_s2_hit
                var hit_wb2_len = hit_wb2.length()
                if hit_wb2_len > Float32(1.0e-6):
                    self.bodies[slot2].rot = (
                        angle_axis(hit_wb2_len * dt_s2_hit, hit_wb2 * (Float32(1.0) / hit_wb2_len)) * hit_s2_rot0
                    ).normalized()
                else:
                    self.bodies[slot2].rot = hit_s2_rot0
                if slot2 < len(ccd_pos_scale):
                    var s2_rem = max(Float32(0.0), rem_frac * (Float32(1.0) - toi2))
                    if s2_rem < ccd_pos_scale[slot2]:
                        ccd_pos_scale[slot2] = s2_rem
            self._apply_ccd_impulse_impl(body_slot, slot2, pt2, nn2, parallel_mode, wake_slots)
            last_hit_slot = slot2
            last_n = nn2
            rem_frac = rem_frac * (Float32(1.0) - toi2)

        if rem_frac > Float32(0.0):
            var v_post_len = self.bodies[body_slot].linear_vel.length()
            var w_post_len = self.bodies[body_slot].angular_vel.length()
            var post_travel = (v_post_len + w_post_len * self.bodies[body_slot].radius) * dt
            var safe_travel = max(Float32(0.005), r_core * Float32(0.5))
            var scale = rem_frac
            if post_travel * scale > safe_travel:
                scale = min(scale, safe_travel / max(Float32(1.0e-6), post_travel))
            ccd_pos_scale[body_slot] = max(Float32(0.0), min(Float32(1.0), scale))
        else:
            ccd_pos_scale[body_slot] = Float32(0.0)

    def _resolve_ccd_island(
        mut self,
        isl_i: Int,
        mut isl: SolverIslandSlice,
        body_to_island: List[Int],
        dt: Float32,
        v_eff_all: List[Vec3],
        w_eff_all: List[Vec3],
        axis_all: List[Vec3],
        angle_all: List[Float32],
        is_ang_fast: List[Bool],
        r_core_all: List[Float32],
        mut resolved_body: List[Bool],
        mut ccd_pos_scale: List[Float32],
        mut ccd_grav_done: List[Bool],
        parallel_mode: Bool,
        mut wake_slots: List[Int],
        mut defer_impulses: List[_CcdDeferredImpulse],
    ):
        """Resolves a single disjoint CCD island's TOI min-heap in strict earliest-TOI order.
        Symmetrically advances both mover and dynamic partner (including angular spin and
        `1 - best_toi` bounce/slide continuation) across both linear and `ev.angular` events."""
        var cands2 = List[Int](capacity=16)
        while len(isl.ccd_toi_events) > 0:
            var ev = isl.pop_min_ccd_event()
            var i = ev.mover_slot
            var best_slot = ev.obstacle_slot
            var best_is_dyn = not self.bodies[best_slot].is_static
            if resolved_body[i] or (best_is_dyn and resolved_body[best_slot]):
                continue
            resolved_body[i] = True

            var best_toi = ev.toi
            var best_normal = Vec3(ev.normal_x, ev.normal_y, ev.normal_z).normalized()
            var best_point = Vec3(ev.point_x, ev.point_y, ev.point_z)
            var best_target_delta = Vec3(ev.target_dx, ev.target_dy, ev.target_dz)
            var v_eff = v_eff_all[i]
            var w_eff = w_eff_all[i]
            var step_vec = v_eff * dt
            var p0 = self.bodies[i].pos
            var r_core = r_core_all[i]

            self.bodies[i].linear_vel = v_eff
            self.bodies[i].angular_vel = w_eff
            self.bodies[i].force_accum = Vec3()
            self.bodies[i].torque_accum = Vec3()
            ccd_grav_done[i] = True

            if best_is_dyn:
                # Synchronize dynamic partner to earliest TOI so its resolved state cannot be overwritten
                resolved_body[best_slot] = True
                self.bodies[best_slot].linear_vel = v_eff_all[best_slot]
                self.bodies[best_slot].angular_vel = w_eff_all[best_slot]
                self.bodies[best_slot].force_accum = Vec3()
                self.bodies[best_slot].torque_accum = Vec3()
                ccd_grav_done[best_slot] = True

            var rem_frac = max(Float32(0.0), Float32(1.0) - best_toi)
            var rot_b_angle = angle_all[best_slot] if best_is_dyn else Float32(0.0)
            var rot_b_axis = axis_all[best_slot] if best_is_dyn else Vec3(0.0, 1.0, 0.0)
            if best_is_dyn and rot_b_angle <= Float32(1.0e-6):
                var wb_len = w_eff_all[best_slot].length()
                if wb_len > Float32(1.0e-6):
                    rot_b_angle = wb_len * dt
                    rot_b_axis = w_eff_all[best_slot] * (Float32(1.0) / wb_len)

            if ev.angular:
                self.bodies[i].pos = p0 + step_vec * best_toi
                if angle_all[i] > Float32(1.0e-6):
                    self.bodies[i].rot = (angle_axis(angle_all[i] * best_toi, axis_all[i]) * self.bodies[i].rot).normalized()
                if best_is_dyn:
                    self.bodies[best_slot].pos = self.bodies[best_slot].pos + best_target_delta * best_toi
                    if rot_b_angle > Float32(1.0e-6):
                        self.bodies[best_slot].rot = (
                            angle_axis(rot_b_angle * best_toi, rot_b_axis) * self.bodies[best_slot].rot
                        ).normalized()
                self._apply_ccd_impulse_impl(i, best_slot, best_point, best_normal, parallel_mode, wake_slots)
                # Full angular `1 - best_toi` bounce/slide continuation on BOTH static and dynamic hits (#039)
                self._continue_ccd_body_bounce(
                    i, best_slot, best_normal, rem_frac, r_core, True,
                    isl_i, body_to_island, dt, parallel_mode,
                    cands2, ccd_pos_scale, wake_slots, defer_impulses,
                )
                if best_is_dyn:
                    self._continue_ccd_body_bounce(
                        best_slot, i, -best_normal, rem_frac, r_core_all[best_slot], True,
                        isl_i, body_to_island, dt, parallel_mode,
                        cands2, ccd_pos_scale, wake_slots, defer_impulses,
                    )
            else:
                var impact_pos = p0 + step_vec * best_toi
                var tgt_p0 = self.bodies[best_slot].pos
                var tgt_disp = best_target_delta * best_toi
                if angle_all[i] > Float32(1.0e-6):
                    self.bodies[i].rot = (angle_axis(angle_all[i] * best_toi, axis_all[i]) * self.bodies[i].rot).normalized()
                if best_is_dyn:
                    self.bodies[best_slot].pos = tgt_p0 + tgt_disp
                    if rot_b_angle > Float32(1.0e-6):
                        self.bodies[best_slot].rot = (
                            angle_axis(rot_b_angle * best_toi, rot_b_axis) * self.bodies[best_slot].rot
                        ).normalized()
                self.bodies[i].pos = impact_pos - best_normal * Float32(0.002)
                var m_hit = self._collide_pair(i, best_slot)
                var contact_pt = best_point
                if m_hit.has_collision and m_hit.count > 0:
                    var pt_sum = Vec3()
                    for pi in range(m_hit.count):
                        pt_sum = pt_sum + m_hit.get_point(pi).point
                    contact_pt = pt_sum * (Float32(1.0) / Float32(m_hit.count))
                self.bodies[i].pos = impact_pos + best_normal * Float32(0.001)
                self._apply_ccd_impulse_impl(i, best_slot, contact_pt, best_normal, parallel_mode, wake_slots)

                # Symmetric multi-hit bounce/slide continuation for mover AND dynamic partner (#039)
                self._continue_ccd_body_bounce(
                    i, best_slot, best_normal, rem_frac, r_core, is_ang_fast[i],
                    isl_i, body_to_island, dt, parallel_mode,
                    cands2, ccd_pos_scale, wake_slots, defer_impulses,
                )
                if best_is_dyn:
                    self._continue_ccd_body_bounce(
                        best_slot, i, -best_normal, rem_frac, r_core_all[best_slot], is_ang_fast[best_slot],
                        isl_i, body_to_island, dt, parallel_mode,
                        cands2, ccd_pos_scale, wake_slots, defer_impulses,
                    )

    def _run_ccd_clamp(
        mut self,
        dt: Float32,
        bp_pairs: List[Int],
        is_veh: List[Bool],
        veh_dv: List[Vec3],
        veh_dw: List[Vec3],
        mut ccd_pos_scale: List[Float32],
        mut ccd_grav_done: List[Bool],
        pool_address: Int = 0,
    ):
        """Island-partitioned TOI-sorted swept RCA CCD running AFTER `split_broadphase.query_pairs`.
        Routes ALL convex cores, compound children, and BVH8/heightfield leaf proxies through
        `swept_support_rca`, dispatches Step 3 pair sweeps and Step 4 disjoint `SolverIslandPartition`
        TOI loops across `JobPool` via `run_parallel_ctx` (falling back sequentially when
        `pool_address == 0` or small workload), and preserves deterministic earliest-TOI resolution."""
        var n_bodies = len(self.bodies)
        if n_bodies < 2 or dt <= Float32(0.0):
            return

        # 1. Identify CCD-fast dynamic bodies (and fast moving/spinning kinematic obstacles, #039)
        var is_fast = List[Bool](length=n_bodies, fill=False)
        var is_ang_fast = List[Bool](length=n_bodies, fill=False)
        var kin_fast = List[Bool](length=n_bodies, fill=False)
        var v_eff_all = List[Vec3](length=n_bodies, fill=Vec3())
        var w_eff_all = List[Vec3](length=n_bodies, fill=Vec3())
        var axis_all = List[Vec3](length=n_bodies, fill=Vec3(0, 1, 0))
        var angle_all = List[Float32](length=n_bodies, fill=Float32(0.0))
        var r_core_all = List[Float32](length=n_bodies, fill=Float32(0.05))
        var any_fast = False

        for i in range(n_bodies):
            if not self.bodies[i].active:
                continue
            var is_kin_mov = self.bodies[i].motion_mode == BODY_MOTION_KINEMATIC and (
                self.bodies[i].linear_vel.length_squared() > Float32(0.0)
                or self.bodies[i].angular_vel.length_squared() > Float32(0.0)
            )
            if is_kin_mov:
                v_eff_all[i] = self.bodies[i].linear_vel
                w_eff_all[i] = self.bodies[i].angular_vel
                var kr_core = self.bodies[i].radius if (
                    self.bodies[i].shape == BODY_SHAPE_SPHERE or self.bodies[i].shape == BODY_SHAPE_CAPSULE
                ) else min(
                    self.bodies[i].half_extents.x, min(self.bodies[i].half_extents.y, self.bodies[i].half_extents.z)
                )
                r_core_all[i] = max(Float32(1.0e-3), kr_core)
                var k_lin_fast = (v_eff_all[i] * dt).length_squared() > kr_core * kr_core
                var k_w_spd = w_eff_all[i].length()
                var k_rot_rad = (
                    (self.bodies[i].radius + self.bodies[i].half_height)
                    if self.bodies[i].shape == BODY_SHAPE_CAPSULE
                    else self.bodies[i].radius
                )
                var k_ang_fast = (k_w_spd * dt * k_rot_rad) > max(Float32(0.0015), kr_core * Float32(0.25))
                if k_lin_fast or k_ang_fast:
                    kin_fast[i] = True
                    any_fast = True
                continue
            if self.bodies[i].is_static or not self.bodies[i].awake:
                continue
            var g_y = Float32(0.0) if (i < len(is_veh) and is_veh[i]) else -(self.gravity * self.bodies[i].gravity_scale)
            var dv_ext = Vec3(Float32(0.0), g_y, Float32(0.0)) * dt + self.bodies[i].force_accum * (self.bodies[i].inv_mass * dt)
            if i < len(veh_dv):
                dv_ext = dv_ext + veh_dv[i]
            var dw_ext = Vec3()
            if self.bodies[i].torque_accum.length_squared() > Float32(0.0):
                var q_in = self.bodies[i].inertia_world_rot()
                var tau_loc = q_in.conjugate().rotate(self.bodies[i].torque_accum)
                var li = self.bodies[i].local_inertia
                var dw_loc = Vec3(
                    tau_loc.x / li.x if li.x > Float32(1.0e-8) else Float32(0.0),
                    tau_loc.y / li.y if li.y > Float32(1.0e-8) else Float32(0.0),
                    tau_loc.z / li.z if li.z > Float32(1.0e-8) else Float32(0.0),
                )
                dw_ext = q_in.rotate(dw_loc) * dt
            if i < len(veh_dw):
                dw_ext = dw_ext + veh_dw[i]
            v_eff_all[i] = self.bodies[i].linear_vel + dv_ext
            w_eff_all[i] = self.bodies[i].angular_vel + dw_ext
            if not self.bodies[i].enable_ccd:
                continue

            var step_vec = v_eff_all[i] * dt
            var r_core = self.bodies[i].radius if (
                self.bodies[i].shape == BODY_SHAPE_SPHERE or self.bodies[i].shape == BODY_SHAPE_CAPSULE
            ) else min(
                self.bodies[i].half_extents.x, min(self.bodies[i].half_extents.y, self.bodies[i].half_extents.z)
            )
            r_core_all[i] = max(Float32(1.0e-3), r_core)
            var linear_fast = step_vec.length_squared() > r_core * r_core
            var axis = Vec3(0, 1, 0)
            var angle = Float32(0.0)
            var angular_travel = Float32(0.0)
            if (
                (self.bodies[i].shape >= BODY_SHAPE_CAPSULE and self.bodies[i].shape <= BODY_SHAPE_CONVEX_HULL)
                or self.bodies[i].shape == BODY_SHAPE_COMPOUND
            ):
                var speed = w_eff_all[i].length()
                if speed > Float32(1.0e-6):
                    var steps = Float32(max(1, min(64, self.settings.substeps)))
                    var turn = min(speed * dt / steps, MAX_TURN_PER_SUBSTEP)
                    angle = steps * Float32(2) * det_atan(turn * Float32(0.5))
                    axis = w_eff_all[i] * (Float32(1) / speed)
                    var radius = self.bodies[i].radius
                    if self.bodies[i].shape == BODY_SHAPE_CAPSULE:
                        radius = self.bodies[i].half_height * axis.cross(self.bodies[i].rot.rotate(Vec3(0, 1, 0))).length()
                    angular_travel = angle * radius
            var angular_fast = angular_travel > max(Float32(0.0015), r_core * Float32(0.25))
            if linear_fast or angular_fast:
                is_fast[i] = True
                is_ang_fast[i] = angular_fast
                axis_all[i] = axis
                angle_all[i] = angle
                any_fast = True

        if not any_fast:
            return

        # 2. Collect deduplicated canonical `(min(ra, rb), max(ra, rb))` CCD pairs from `bp_pairs`
        var cand_a = List[Int]()
        var cand_b = List[Int]()
        var seen_pairs = Dict[Int, Bool]()
        var body_moves = List[Bool](length=n_bodies, fill=False)
        for i in range(n_bodies):
            if self.bodies[i].active and not self.bodies[i].is_static and self.bodies[i].awake:
                body_moves[i] = True

        for pk in range(len(bp_pairs)):
            var code = bp_pairs[pk]
            var ra = code // n_bodies
            var rb = code % n_bodies
            if ra < 0 or ra >= n_bodies or rb < 0 or rb >= n_bodies or ra == rb:
                continue
            if not self.bodies[ra].active or not self.bodies[rb].active:
                continue
            var dyn_vs_kin_fast = (
                (kin_fast[ra] and not self.bodies[rb].is_static)
                or (kin_fast[rb] and not self.bodies[ra].is_static)
            )
            if not is_fast[ra] and not is_fast[rb] and not dyn_vs_kin_fast:
                continue
            var lo = min(ra, rb)
            var hi = max(ra, rb)
            var canon_key = lo * n_bodies + hi
            if canon_key in seen_pairs:
                continue
            seen_pairs[canon_key] = True
            # Ensure sleeping dynamic partners are also unioned into disjoint islands
            if not self.bodies[lo].is_static:
                body_moves[lo] = True
            if not self.bodies[hi].is_static:
                body_moves[hi] = True
            # Canonical dynamic-dynamic pair `(lo, hi)` emitted once; single-fast pair puts dynamic mover first
            if is_fast[lo]:
                cand_a.append(lo)
                cand_b.append(hi)
            elif is_fast[hi]:
                cand_a.append(hi)
                cand_b.append(lo)
            elif not self.bodies[lo].is_static:
                cand_a.append(lo)
                cand_b.append(hi)
            else:
                cand_a.append(hi)
                cand_b.append(lo)

        var n_cand = len(cand_a)
        if n_cand == 0:
            return

        var empty_int = List[Int]()
        var ccd_partition = partition_solver_islands(
            n_bodies, body_moves, cand_a, cand_b, empty_int, empty_int, empty_int, empty_int
        )

        # 3. Sweep all candidate pairs via unified `_sweep_pair_rca` (parallel over JobPool when enabled)
        var inv_dt = Float32(1.0) / dt
        if pool_address != 0 and n_cand >= _CCD_SWEEP_PARALLEL_MIN:
            var pair_has_hit = List[Bool](length=n_cand, fill=False)
            var pair_events = List[CcdToiEvent](
                length=n_cand,
                fill=CcdToiEvent(Float32(1.0), 0, 0, Float32(0), Float32(0), Float32(0), Float32(0), Float32(1), Float32(0), Float32(0), Float32(0), Float32(0), False),
            )
            var sweep_jobs = (n_cand + _CCD_SWEEP_PAIRS_PER_JOB - 1) // _CCD_SWEEP_PAIRS_PER_JOB
            var sweep_shared = _CcdSweepJobShared(
                Int(Pointer(to=self)),
                Int(Pointer(to=cand_a)),
                Int(Pointer(to=cand_b)),
                Int(Pointer(to=v_eff_all)),
                Int(Pointer(to=w_eff_all)),
                Int(Pointer(to=axis_all)),
                Int(Pointer(to=angle_all)),
                Int(Pointer(to=is_ang_fast)),
                Int(Pointer(to=pair_has_hit)),
                Int(Pointer(to=pair_events)),
                n_cand,
                dt,
                inv_dt,
            )
            ref pool = Pointer[JobPool, origin=MutAnyOrigin](unsafe_from_address=pool_address)[unsafe_offset=0]
            run_parallel_ctx(pool, sweep_jobs, sweep_shared, _run_ccd_sweep_job)
            # Keep backing buffers alive across parallel sweep dispatch
            _ = sweep_shared.n_cand
            _ = len(cand_a)
            _ = len(cand_b)
            _ = len(v_eff_all)
            _ = len(w_eff_all)
            _ = len(axis_all)
            _ = len(angle_all)
            _ = len(is_ang_fast)
            for ck in range(n_cand):
                if pair_has_hit[ck]:
                    ccd_partition.push_ccd_event(pair_events[ck])
            _ = len(pair_has_hit)
            _ = len(pair_events)
        else:
            var np_scratch = NarrowphaseScratch()
            for ck in range(n_cand):
                var mover = cand_a[ck]
                var obstacle = cand_b[ck]
                var tgt_kin = self.bodies[obstacle].motion_mode == BODY_MOTION_KINEMATIC and (
                    self.bodies[obstacle].linear_vel.length_squared() > Float32(0.0)
                    or self.bodies[obstacle].angular_vel.length_squared() > Float32(0.0)
                )
                var tgt_awake = (self.bodies[obstacle].awake and not self.bodies[obstacle].is_static) or tgt_kin
                var vb = v_eff_all[obstacle] if tgt_awake else Vec3()
                var wb = (
                    (axis_all[obstacle] * (angle_all[obstacle] * inv_dt))
                    if (tgt_awake and is_ang_fast[obstacle])
                    else (w_eff_all[obstacle] if tgt_awake else Vec3())
                )
                var wa = (
                    (axis_all[mover] * (angle_all[mover] * inv_dt))
                    if is_ang_fast[mover]
                    else w_eff_all[mover]
                )
                var rca = self._sweep_pair_rca(
                    mover, obstacle, v_eff_all[mover], wa, vb, wb, dt, np_scratch, Float32(1.0)
                )
                if not rca.hit:
                    continue
                if rca.toi <= Float32(1.0e-6):
                    # Existing overlap at t=0 belongs to discrete narrowphase unless approaching strictly
                    var rel_pt_v = (v_eff_all[mover] + w_eff_all[mover].cross(rca.point - self.bodies[mover].pos)) - (
                        vb + wb.cross(rca.point - self.bodies[obstacle].pos) if tgt_awake else Vec3()
                    )
                    if rca.min_distance <= Float32(1.0e-5) or rel_pt_v.dot(rca.normal) >= Float32(0.0):
                        continue
                var tgt_delta = vb * dt
                var obs_rot = tgt_awake and (is_ang_fast[obstacle] or wb.length_squared() > Float32(1.0e-6))
                ccd_partition.push_ccd_event(
                    CcdToiEvent(
                        rca.toi,
                        mover,
                        obstacle,
                        rca.point.x, rca.point.y, rca.point.z,
                        rca.normal.x, rca.normal.y, rca.normal.z,
                        tgt_delta.x, tgt_delta.y, tgt_delta.z,
                        is_ang_fast[mover] or obs_rot,
                    )
                )

        # 4. Resolve each disjoint island's TOI min-heap (parallel over JobPool when >= 2 active islands)
        var resolved_body = List[Bool](length=n_bodies, fill=False)
        var active_islands = List[Int]()
        for isl_i in range(len(ccd_partition.islands)):
            if len(ccd_partition.islands[isl_i].ccd_toi_events) > 0:
                active_islands.append(isl_i)

        var n_active_isl = len(active_islands)
        if pool_address != 0 and n_active_isl >= _CCD_ISLAND_PARALLEL_MIN:
            var wake_lists = List[List[Int]](capacity=n_active_isl)
            var defer_lists = List[List[_CcdDeferredImpulse]](capacity=n_active_isl)
            for _ in range(n_active_isl):
                wake_lists.append(List[Int]())
                defer_lists.append(List[_CcdDeferredImpulse]())
            var isl_shared = _CcdIslandJobShared(
                Int(Pointer(to=self)),
                Int(Pointer(to=ccd_partition)),
                Int(Pointer(to=active_islands)),
                Int(Pointer(to=v_eff_all)),
                Int(Pointer(to=w_eff_all)),
                Int(Pointer(to=axis_all)),
                Int(Pointer(to=angle_all)),
                Int(Pointer(to=is_ang_fast)),
                Int(Pointer(to=r_core_all)),
                Int(Pointer(to=resolved_body)),
                Int(Pointer(to=ccd_pos_scale)),
                Int(Pointer(to=ccd_grav_done)),
                Int(Pointer(to=wake_lists)),
                Int(Pointer(to=defer_lists)),
                dt,
            )
            ref pool = Pointer[JobPool, origin=MutAnyOrigin](unsafe_from_address=pool_address)[unsafe_offset=0]
            run_parallel_ctx(pool, n_active_isl, isl_shared, _run_ccd_island_job)
            # Keep all backing buffers alive across parallel island dispatch
            _ = isl_shared.dt
            _ = len(ccd_partition.islands)
            _ = len(active_islands)
            _ = len(v_eff_all)
            _ = len(w_eff_all)
            _ = len(axis_all)
            _ = len(angle_all)
            _ = len(is_ang_fast)
            _ = len(r_core_all)
            _ = len(resolved_body)
            # Deterministic post-join drain of deferred wakes and cross-island secondary bounce impulses
            for j in range(n_active_isl):
                for wk in range(len(wake_lists[j])):
                    self.wake(wake_lists[j][wk])
                for dk in range(len(defer_lists[j])):
                    var di = defer_lists[j][dk]
                    self._apply_ccd_impulse(di.mover, di.obstacle, di.point, di.normal)
            _ = len(wake_lists)
            _ = len(defer_lists)
        else:
            var wake_seq = List[Int]()
            var defer_seq = List[_CcdDeferredImpulse]()
            for ai in range(n_active_isl):
                var isl_i = active_islands[ai]
                self._resolve_ccd_island(
                    isl_i,
                    ccd_partition.islands[isl_i],
                    ccd_partition.body_to_island,
                    dt,
                    v_eff_all,
                    w_eff_all,
                    axis_all,
                    angle_all,
                    is_ang_fast,
                    r_core_all,
                    resolved_body,
                    ccd_pos_scale,
                    ccd_grav_done,
                    False,
                    wake_seq,
                    defer_seq,
                )

    def sweep_multi_hit(
        self,
        body_slot: Int,
        delta: Vec3,
        max_hits: Int = 4,
    ) -> List[SceneCastHit]:
        """Sweeps body `body_slot` along `delta` collecting up to `max_hits` sequential slide impacts."""
        var hits = List[SceneCastHit]()
        if body_slot < 0 or body_slot >= len(self.bodies) or not self.bodies[body_slot].active:
            return hits^
        var n_lim = max(1, min(8, max_hits))
        var rem_delta = delta
        var offset = Vec3()
        var ignored = List[Int]()
        ignored.append(body_slot)
        for _ in range(n_lim):
            if rem_delta.length_squared() <= Float32(1.0e-8):
                break
            var best_f = Float32(1.0)
            var best_h = SceneCastHit()
            var best_s = -1
            for s in range(len(self.bodies)):
                if not self.bodies[s].active:
                    continue
                var skip = False
                for ig in range(len(ignored)):
                    if ignored[ig] == s:
                        skip = True
                        break
                if skip:
                    continue
                var h = self._cast_ccd_body(body_slot, s, rem_delta, best_f)
                if h.hit and h.fraction < best_f:
                    best_f = h.fraction
                    best_h = h
                    best_s = s
            if best_s < 0 or not best_h.hit:
                break
            best_h.point = best_h.point + offset
            hits.append(best_h)
            ignored.append(best_s)
            offset = offset + rem_delta * best_f
            var rem = rem_delta * (Float32(1.0) - best_f)
            var n = best_h.normal.normalized()
            var vn = rem.dot(n)
            if vn < Float32(0.0):
                rem = rem - n * vn
            rem_delta = rem
        return hits^

    def _update_sensors(mut self):
        if len(self.sensors) == 0:
            return
        var cur_a = List[Int]()
        var cur_b = List[Int]()
        var keys = List[Int]()
        for si in range(len(self.sensors)):
            ref s = self.sensors[si]
            for bi in range(len(self.bodies)):
                if not self.bodies[bi].active or self.bodies[bi].is_static:
                    continue
                if not s.filter.touches(self.bodies[bi].filter):
                    continue
                var tb = self.bodies[bi].tight_aabb_full(self.hulls, self.meshes, self.heightfields, self.compounds)
                if s.overlaps_box(tb[0], tb[1]):
                    cur_a.append(s.id)
                    cur_b.append(self.bodies[bi].id)
                    keys.append(pair_key(s.id, self.bodies[bi].id))

        var order = stable_order(keys)
        var sa = List[Int](capacity=len(order))
        var sb = List[Int](capacity=len(order))
        for idx in order:
            sa.append(cur_a[idx])
            sb.append(cur_b[idx])

        var old = 0
        for k in range(len(sa)):
            var a = sa[k]
            var b = sb[k]
            while old < len(self.sensor_inside_a) and (
                self.sensor_inside_a[old] < a or (self.sensor_inside_a[old] == a and self.sensor_inside_b[old] < b)
            ):
                self.events.append(PhysicsEvent(EVENT_SENSOR_END, self.sensor_inside_a[old], self.sensor_inside_b[old]))
                old += 1
            if old < len(self.sensor_inside_a) and self.sensor_inside_a[old] == a and self.sensor_inside_b[old] == b:
                old += 1
            else:
                self.events.append(PhysicsEvent(EVENT_SENSOR_BEGIN, a, b))
        while old < len(self.sensor_inside_a):
            self.events.append(PhysicsEvent(EVENT_SENSOR_END, self.sensor_inside_a[old], self.sensor_inside_b[old]))
            old += 1

        self.sensor_inside_a = sa^
        self.sensor_inside_b = sb^

    def _trigger_overlaps_body(self, tv: TriggerVolume, slot: Int) -> Tuple[Bool, Vec3]:
        ref b = self.bodies[slot]
        if tv.shape == TRIGGER_SHAPE_SPHERE:
            return (self._sphere_overlaps_body(tv.pos, tv.radius, slot), b.pos)
        if tv.shape == TRIGGER_SHAPE_CAPSULE:
            var ta = tv.pos - tv.rot.rotate(Vec3(0, tv.half_height, 0))
            var tb = tv.pos + tv.rot.rotate(Vec3(0, tv.half_height, 0))
            if b.shape == BODY_SHAPE_SPHERE:
                var m = collide_sphere_capsule(b.pos, b.radius, ta, tb, tv.radius)
                return (m.has_collision, m.p0.point if m.has_collision else b.pos)
            if b.shape == BODY_SHAPE_CAPSULE:
                var eb = b.capsule_endpoints()
                var m = collide_capsule_capsule(ta, tb, tv.radius, eb[0], eb[1], b.radius)
                return (m.has_collision, m.p0.point if m.has_collision else b.pos)
            if b.shape == BODY_SHAPE_BOX:
                var m = collide_capsule_box(ta, tb, tv.radius, b.pos, b.rot, b.half_extents)
                return (m.has_collision, m.p0.point if m.has_collision else b.pos)
            if b.shape == BODY_SHAPE_MESH_BVH8 and b.shape_index >= 0 and b.shape_index < len(self.meshes):
                var inv_q = b.rot.conjugate()
                var lm = self.meshes[b.shape_index].collide_capsule(
                    inv_q.rotate(ta - b.pos), inv_q.rotate(tb - b.pos), tv.radius
                )
                if lm.has_collision:
                    return (True, b.pos + b.rot.rotate(lm.p0.point))
                return (False, b.pos)
            if b.shape == BODY_SHAPE_HEIGHTFIELD and b.shape_index >= 0 and b.shape_index < len(self.heightfields):
                var inv_q = b.rot.conjugate()
                var sc = _WorldNarrowphaseScratch()
                var lm = Self._collide_hf_capsule_scratch(
                    self.heightfields[b.shape_index],
                    inv_q.rotate(ta - b.pos),
                    inv_q.rotate(tb - b.pos),
                    tv.radius,
                    sc,
                )
                if lm.has_collision:
                    return (True, b.pos + b.rot.rotate(lm.p0.point))
                return (False, b.pos)
            var th = SupportShape.capsule(tv.half_height, tv.radius)
            if b.shape == BODY_SHAPE_COMPOUND and b.shape_index >= 0 and b.shape_index < len(self.compounds):
                ref cmp = self.compounds[b.shape_index]
                for ci in range(len(cmp.children)):
                    var wp_wr = cmp.children[ci].world_pose(b.pos, b.rot)
                    var ch_s = self._child_as_support(cmp.children[ci])
                    var ha = 0
                    var hb = 0
                    var cm = collide_support_support(th, tv.pos, tv.rot, ch_s, wp_wr[0], wp_wr[1], ha, hb)
                    if cm.has_collision:
                        return (True, cm.p0.point)
                return (False, b.pos)
            var bh = self._body_as_support(slot)
            var ha = 0
            var hb = 0
            var m = collide_support_support(th, tv.pos, tv.rot, bh, b.pos, b.rot, ha, hb)
            return (m.has_collision, m.p0.point if m.has_collision else b.pos)

        # TRIGGER_SHAPE_BOX (OBB)
        if b.shape == BODY_SHAPE_SPHERE:
            var m = collide_sphere_box(b.pos, b.radius, tv.pos, tv.rot, tv.half_extents)
            return (m.has_collision, m.p0.point if m.has_collision else b.pos)
        if b.shape == BODY_SHAPE_CAPSULE:
            var eb = b.capsule_endpoints()
            var m = collide_capsule_box(eb[0], eb[1], b.radius, tv.pos, tv.rot, tv.half_extents)
            return (m.has_collision, m.p0.point if m.has_collision else b.pos)
        if b.shape == BODY_SHAPE_BOX:
            var m = collide_box_box(tv.pos, tv.rot, tv.half_extents, b.pos, b.rot, b.half_extents)
            return (m.has_collision, m.p0.point if m.has_collision else b.pos)
        if b.shape == BODY_SHAPE_MESH_BVH8 and b.shape_index >= 0 and b.shape_index < len(self.meshes):
            var inv_q = b.rot.conjugate()
            var lm = self.meshes[b.shape_index].collide_box(
                inv_q.rotate(tv.pos - b.pos), (inv_q * tv.rot).normalized(), tv.half_extents
            )
            if lm.has_collision:
                return (True, b.pos + b.rot.rotate(lm.p0.point))
            return (False, b.pos)
        if b.shape == BODY_SHAPE_HEIGHTFIELD and b.shape_index >= 0 and b.shape_index < len(self.heightfields):
            var inv_q = b.rot.conjugate()
            var sc = _WorldNarrowphaseScratch()
            var lm = Self._collide_hf_box_scratch(
                self.heightfields[b.shape_index],
                inv_q.rotate(tv.pos - b.pos),
                (inv_q * tv.rot).normalized(),
                tv.half_extents,
                sc,
            )
            if lm.has_collision:
                return (True, b.pos + b.rot.rotate(lm.p0.point))
            return (False, b.pos)
        var box_s = SupportShape.box(tv.half_extents)
        if b.shape == BODY_SHAPE_COMPOUND and b.shape_index >= 0 and b.shape_index < len(self.compounds):
            ref cmp = self.compounds[b.shape_index]
            for ci in range(len(cmp.children)):
                var wp_wr = cmp.children[ci].world_pose(b.pos, b.rot)
                var ch_s = self._child_as_support(cmp.children[ci])
                var ha = 0
                var hb = 0
                var cm = collide_support_support(box_s, tv.pos, tv.rot, ch_s, wp_wr[0], wp_wr[1], ha, hb)
                if cm.has_collision:
                    return (True, cm.p0.point)
            return (False, b.pos)
        var bh = self._body_as_support(slot)
        var ha = 0
        var hb = 0
        var m = collide_support_support(box_s, tv.pos, tv.rot, bh, b.pos, b.rot, ha, hb)
        return (m.has_collision, m.p0.point if m.has_collision else b.pos)

    def _trigger_overlaps_kcc(self, tv: TriggerVolume, p: KccTriggerProxy) -> Tuple[Bool, Vec3]:
        var pa = p.pos - p.up * p.half_height
        var pb = p.pos + p.up * p.half_height
        if tv.shape == TRIGGER_SHAPE_SPHERE:
            var m = collide_sphere_capsule(tv.pos, tv.radius, pa, pb, p.radius)
            return (m.has_collision, m.p0.point if m.has_collision else p.pos)
        if tv.shape == TRIGGER_SHAPE_CAPSULE:
            var ta = tv.pos - tv.rot.rotate(Vec3(0, tv.half_height, 0))
            var tb = tv.pos + tv.rot.rotate(Vec3(0, tv.half_height, 0))
            var m = collide_capsule_capsule(ta, tb, tv.radius, pa, pb, p.radius)
            return (m.has_collision, m.p0.point if m.has_collision else p.pos)
        # TRIGGER_SHAPE_BOX (OBB)
        var m = collide_capsule_box(pa, pb, p.radius, tv.pos, tv.rot, tv.half_extents)
        return (m.has_collision, m.p0.point if m.has_collision else p.pos)

    def _update_triggers(mut self):
        self.trigger_events.clear()
        if len(self.triggers) == 0 and len(self.trigger_inside_a) == 0:
            return

        var cur_a = List[Int]()
        var cur_b = List[Int]()
        var cur_pt = List[Vec3]()
        var keys = List[Int]()

        for ti in range(len(self.triggers)):
            ref tv = self.triggers[ti]
            if not tv.active:
                continue
            var tb = tv.tight_aabb()
            var cands = List[Int]()
            self._query_bvh8_aabb_candidates(tb[0], tb[1], tv.filter, -1, cands)
            for ci in range(len(cands)):
                var slot = cands[ci]
                ref b = self.bodies[slot]
                if not b.active or (
                    b.motion_mode == BODY_MOTION_STATIC
                    and tv.motion_mode == BODY_MOTION_STATIC
                ):
                    continue
                var ov = self._trigger_overlaps_body(tv, slot)
                if ov[0]:
                    cur_a.append(tv.id)
                    cur_b.append(b.id)
                    cur_pt.append(ov[1])
                    keys.append(pair_key(tv.id, b.id))
            for ki in range(len(self.kcc_proxies)):
                ref kp = self.kcc_proxies[ki]
                if not kp.active or not tv.filter.touches(kp.filter):
                    continue
                var kbb = kp.tight_aabb()
                if not boxes_overlap(tb[0], tb[1], kbb[0], kbb[1]):
                    continue
                var ov = self._trigger_overlaps_kcc(tv, kp)
                if ov[0]:
                    cur_a.append(tv.id)
                    cur_b.append(kp.id)
                    cur_pt.append(ov[1])
                    keys.append(pair_key(tv.id, kp.id))

        var order = stable_order(keys)
        var ta = List[Int](capacity=len(order))
        var tb_ids = List[Int](capacity=len(order))
        var tpts = List[Vec3](capacity=len(order))
        var prev_k = -1
        for idx in order:
            if len(ta) > 0 and keys[idx] == prev_k:
                continue
            prev_k = keys[idx]
            ta.append(cur_a[idx])
            tb_ids.append(cur_b[idx])
            tpts.append(cur_pt[idx])

        var old = 0
        for k in range(len(ta)):
            var a = ta[k]
            var b_id = tb_ids[k]
            var pt = tpts[k]
            while old < len(self.trigger_inside_a) and (
                self.trigger_inside_a[old] < a or (self.trigger_inside_a[old] == a and self.trigger_inside_b[old] < b_id)
            ):
                var oa = self.trigger_inside_a[old]
                var ob = self.trigger_inside_b[old]
                self.trigger_events.append(TriggerEvent(TRIGGER_EXIT, oa, ob, Vec3()))
                self.events.append(PhysicsEvent(TRIGGER_EXIT, oa, ob))
                old += 1
            if old < len(self.trigger_inside_a) and self.trigger_inside_a[old] == a and self.trigger_inside_b[old] == b_id:
                self.trigger_events.append(TriggerEvent(TRIGGER_STAY, a, b_id, pt))
                self.events.append(PhysicsEvent(TRIGGER_STAY, a, b_id, pt))
                old += 1
            else:
                self.trigger_events.append(TriggerEvent(TRIGGER_ENTER, a, b_id, pt))
                self.events.append(PhysicsEvent(TRIGGER_ENTER, a, b_id, pt))
        while old < len(self.trigger_inside_a):
            var oa = self.trigger_inside_a[old]
            var ob = self.trigger_inside_b[old]
            self.trigger_events.append(TriggerEvent(TRIGGER_EXIT, oa, ob, Vec3()))
            self.events.append(PhysicsEvent(TRIGGER_EXIT, oa, ob))
            old += 1

        self.trigger_inside_a = ta^
        self.trigger_inside_b = tb_ids^

    def step(mut self, dt: Float32, pool_address: Int = 0):
        """Executes one complete rigid-body simulation tick of duration `dt`."""
        set_sim_float_mode()
        self.events.clear()
        if not isfinite(dt) or dt <= Float32(1.0e-7):
            return
        if not isfinite(self.gravity):
            self.gravity = Float32(0.0)
        var step_dt = min(dt, Float32(1.0))

        self._sync_motion_modes()
        self.time_s += step_dt
        self.tick += 1
        self.force_world.tick = self.tick
        self.force_world.wind.age()
        self.cache.begin_tick()

        # 1. Sensors, Triggers & Kill volumes
        self._update_sensors()
        self._update_triggers()
        var killed_any = False
        for i in range(len(self.bodies)):
            if not self.bodies[i].active or self.bodies[i].is_static:
                continue
            var p = self.bodies[i].pos
            var killed = False
            for vi in range(len(self.force_world.volumes)):
                ref vol = self.force_world.volumes[vi]
                if vol.target == TARGET_KILL and (vol.mask & self.bodies[i].filter.category) != 0 and vol.inside(p):
                    killed = True
                    break
            if killed:
                killed_any = True
                var ev = PhysicsEvent(EVENT_KILL, self.bodies[i].id, 0, p)
                ev.material = self.bodies[i].material
                self.events.append(ev)
                self.bodies[i].active = False
                self.islands.drop(i)
                self._island_index_dirty = True
                self._bp_topology_dirty = True

        # 1b. M2a pre-solve hooks (VehicleChassis 240 Hz, Aero6DofState, XPBD wakes, Ragdoll root PD)
        var n_rows = len(self.bodies)
        var is_veh = List[Bool](length=n_rows, fill=False)
        var veh_dv = List[Vec3](length=n_rows, fill=Vec3())
        var veh_dw = List[Vec3](length=n_rows, fill=Vec3())
        if len(self.vehicles) > 0:
            self._step_vehicles_pre_solve(step_dt, is_veh, veh_dv, veh_dw)
        if len(self.aero_bodies) > 0:
            self._step_aero_bodies_pre_solve(step_dt)
        if len(self.tear_cloths) > 0 or len(self.tear_ropes) > 0 or len(self.tet_meshes) > 0 or len(self.ragdolls) > 0:
            self._prepare_xpbd_and_ragdolls_pre_solve()

        # 2. Broadphase over all active bodies (with swept post-force CCD bounds so CCD shares bp_res.pairs;
        #    unchanged static/sleeping bodies reuse cached tight+speculative AABBs without rebuilding)
        if len(self._bp_cache_valid) < n_rows:
            self._bp_cache_lo.resize(n_rows, Vec3())
            self._bp_cache_hi.resize(n_rows, Vec3())
            self._bp_cache_pos.resize(n_rows, Vec3())
            self._bp_cache_rot.resize(n_rows, Quat())
            self._bp_cache_shape.resize(n_rows, -1)
            self._bp_cache_shape_idx.resize(n_rows, -1)
            self._bp_cache_half_extents.resize(n_rows, Vec3())
            self._bp_cache_radius.resize(n_rows, Float32(0.0))
            self._bp_cache_half_height.resize(n_rows, Float32(0.0))
            self._bp_cache_valid.resize(n_rows, False)
        var bp_in = BroadphaseInput()
        swap(bp_in, self._bp_in)
        bp_in.clear()
        var spec = Vec3(SPECULATIVE_DISTANCE, SPECULATIVE_DISTANCE, SPECULATIVE_DISTANCE)
        var static_flags = List[Bool](capacity=n_rows)
        for i in range(n_rows):
            ref b = self.bodies[i]
            if not b.active:
                self._bp_cache_valid[i] = False
                bp_in.add(Vec3(), Vec3(), False, False, b.filter)
                static_flags.append(True)
                continue
            var kin_moving = b.motion_mode == BODY_MOTION_KINEMATIC and (
                b.linear_vel.length_squared() > Float32(0.0) or b.angular_vel.length_squared() > Float32(0.0)
            )
            var is_moving = ((not b.is_static) and b.awake) or kin_moving
            var lo: Vec3
            var hi: Vec3
            var cached_same = (
                (not is_moving)
                and self._bp_cache_valid[i]
                and self._bp_cache_pos[i].x == b.pos.x
                and self._bp_cache_pos[i].y == b.pos.y
                and self._bp_cache_pos[i].z == b.pos.z
                and self._bp_cache_rot[i].x == b.rot.x
                and self._bp_cache_rot[i].y == b.rot.y
                and self._bp_cache_rot[i].z == b.rot.z
                and self._bp_cache_rot[i].w == b.rot.w
                and self._bp_cache_shape[i] == b.shape
                and self._bp_cache_shape_idx[i] == b.shape_index
                and self._bp_cache_half_extents[i].x == b.half_extents.x
                and self._bp_cache_half_extents[i].y == b.half_extents.y
                and self._bp_cache_half_extents[i].z == b.half_extents.z
                and self._bp_cache_radius[i] == b.radius
                and self._bp_cache_half_height[i] == b.half_height
            )
            if cached_same:
                lo = self._bp_cache_lo[i]
                hi = self._bp_cache_hi[i]
                self._bp_cache_hits += 1
            else:
                var tb = b.tight_aabb_full(self.hulls, self.meshes, self.heightfields, self.compounds)
                lo = tb[0] - spec
                hi = tb[1] + spec
                self._bp_cache_lo[i] = lo
                self._bp_cache_hi[i] = hi
                self._bp_cache_pos[i] = b.pos
                self._bp_cache_rot[i] = b.rot
                self._bp_cache_shape[i] = b.shape
                self._bp_cache_shape_idx[i] = b.shape_index
                self._bp_cache_half_extents[i] = b.half_extents
                self._bp_cache_radius[i] = b.radius
                self._bp_cache_half_height[i] = b.half_height
                self._bp_cache_valid[i] = True
            if is_moving:
                var v_pred = b.linear_vel
                var w_pred = b.angular_vel
                if b.enable_ccd and not b.is_static:
                    var g_y = Float32(0.0) if (i < len(is_veh) and is_veh[i]) else -(self.gravity * b.gravity_scale)
                    v_pred = v_pred + Vec3(Float32(0.0), g_y, Float32(0.0)) * step_dt + b.force_accum * (b.inv_mass * step_dt)
                    if i < len(veh_dv):
                        v_pred = v_pred + veh_dv[i]
                    if i < len(veh_dw):
                        w_pred = w_pred + veh_dw[i]
                var move = v_pred * step_dt
                lo = Vec3(min(lo.x, lo.x + move.x), min(lo.y, lo.y + move.y), min(lo.z, lo.z + move.z))
                hi = Vec3(max(hi.x, hi.x + move.x), max(hi.y, hi.y + move.y), max(hi.z, hi.z + move.z))
                if w_pred.length_squared() > Float32(1.0e-8):
                    var rot_rad = (b.radius + b.half_height) if b.shape == BODY_SHAPE_CAPSULE else b.radius
                    if b.shape == BODY_SHAPE_MESH_BVH8 or b.shape == BODY_SHAPE_HEIGHTFIELD:
                        rot_rad = max(rot_rad, max((hi - b.pos).length(), (lo - b.pos).length()))
                    var rot_pad = w_pred.length() * step_dt * rot_rad
                    var rp = Vec3(rot_pad, rot_pad, rot_pad)
                    lo = lo - rp
                    hi = hi + rp
            bp_in.add(lo, hi, True, is_moving, b.filter)
            static_flags.append(b.is_static and b.motion_mode != BODY_MOTION_KINEMATIC)

        self.split_broadphase.sync_from_input(bp_in, static_flags)
        var bp_res = PairResult()
        swap(bp_res, self._step_bp_result)
        self.split_broadphase.query_pairs_into(bp_res, pool_address)
        self._bp_in = bp_in^

        # 3. Island-partitioned TOI-sorted swept RCA CCD AFTER split_broadphase.query_pairs
        var ccd_pos_scale = List[Float32]()
        swap(ccd_pos_scale, self._step_ccd_pos_scale)
        if len(ccd_pos_scale) < n_rows:
            ccd_pos_scale.resize(n_rows, Float32(1.0))
        for i in range(n_rows):
            ccd_pos_scale[i] = Float32(1.0)
        var ccd_grav_done = List[Bool]()
        swap(ccd_grav_done, self._step_ccd_grav_done)
        if len(ccd_grav_done) < n_rows:
            ccd_grav_done.resize(n_rows, False)
        for i in range(n_rows):
            ccd_grav_done[i] = False
        self._run_ccd_clamp(step_dt, bp_res.pairs, is_veh, veh_dv, veh_dw, ccd_pos_scale, ccd_grav_done, pool_address)

        # 4. Discrete + Speculative Narrowphase (parallel over JobPool with reused per-chunk
        #    scratch buffers & cross-frame GJK hill-climbing hint persistence, #038)
        var raw_manifolds = List[ContactManifold]()
        swap(raw_manifolds, self._step_raw_manifolds)
        raw_manifolds.clear()
        if len(self._gjk_hints) > 16384:
            self._gjk_hints.clear()
        var n_pairs = len(bp_res.pairs)
        if pool_address != 0 and n_pairs >= _NARROWPHASE_PARALLEL_MIN:
            var job_count = (n_pairs + _NARROWPHASE_PAIRS_PER_JOB - 1) // _NARROWPHASE_PAIRS_PER_JOB
            var chunk_manifolds = List[List[ContactManifold]]()
            swap(chunk_manifolds, self._step_np_chunk_manifolds)
            while len(chunk_manifolds) < job_count:
                chunk_manifolds.append(List[ContactManifold]())
            for j in range(job_count):
                chunk_manifolds[j].clear()
            var chunk_scratches = List[_WorldNarrowphaseScratch]()
            swap(chunk_scratches, self._step_np_chunk_scratches)
            while len(chunk_scratches) < job_count:
                chunk_scratches.append(_WorldNarrowphaseScratch())
            var chunk_hints = List[List[Tuple[Int, Int]]]()
            swap(chunk_hints, self._step_np_chunk_hints)
            while len(chunk_hints) < job_count:
                chunk_hints.append(List[Tuple[Int, Int]]())
            for j in range(job_count):
                chunk_hints[j].clear()
            var np_shared = _NarrowphaseJobShared(
                Int(Pointer(to=self)),
                Int(Pointer(to=bp_res.pairs)),
                Int(Pointer(to=chunk_manifolds)),
                Int(Pointer(to=chunk_scratches)),
                Int(Pointer(to=chunk_hints)),
                n_pairs,
                n_rows,
                SPECULATIVE_DISTANCE,
                step_dt,
            )
            ref pool = Pointer[JobPool, origin=MutAnyOrigin](unsafe_from_address=pool_address)[unsafe_offset=0]
            run_parallel_ctx(pool, job_count, np_shared, _run_narrowphase_job)
            _ = np_shared.n_pairs
            _ = len(bp_res.pairs)
            var total_m = 0
            for j in range(job_count):
                total_m += len(chunk_manifolds[j])
                ref hu = chunk_hints[j]
                for hi in range(len(hu)):
                    self._gjk_hints[hu[hi][0]] = hu[hi][1]
            if total_m > 0:
                raw_manifolds.reserve(total_m)
                for j in range(job_count):
                    ref sub = chunk_manifolds[j]
                    for k in range(len(sub)):
                        if sub[k].count > 0 and sub[k].p0.depth < Float32(0.0):
                            self.speculative_contacts_generated += 1
                        var ra = sub[k].body_a
                        var rb = sub[k].body_b
                        if not self.bodies[ra].is_static and not self.bodies[ra].awake:
                            self.wake(ra)
                        if not self.bodies[rb].is_static and not self.bodies[rb].awake:
                            self.wake(rb)
                        raw_manifolds.append(sub[k].copy())
            self._step_np_chunk_manifolds = chunk_manifolds^
            self._step_np_chunk_scratches = chunk_scratches^
            self._step_np_chunk_hints = chunk_hints^
        else:
            var np_scratch = _WorldNarrowphaseScratch()
            swap(np_scratch, self._np_scratch)
            for pk in range(n_pairs):
                var code = bp_res.pairs[pk]
                var row_a = code // n_rows
                var row_b = code % n_rows
                if self.bodies[row_a].is_static and self.bodies[row_b].is_static:
                    continue
                var before_m = len(raw_manifolds)
                # Velocity-expanded speculative margin fed directly into solver_manifolds
                var rel_v = self.bodies[row_a].linear_vel - self.bodies[row_b].linear_vel
                var rel_ang = (
                    self.bodies[row_a].angular_vel.length() * self.bodies[row_a].radius
                    + self.bodies[row_b].angular_vel.length() * self.bodies[row_b].radius
                )
                var vel_spec = min(Float32(0.25), (rel_v.length() + rel_ang) * step_dt * Float32(0.5))
                var eff_spec = max(SPECULATIVE_DISTANCE, vel_spec)
                var id_a = self.bodies[row_a].id
                var id_b = self.bodies[row_b].id
                var pkey = _gjk_pair_key(id_a, id_b)
                var swapped_ids = id_a > id_b
                var prev_packed = self._lookup_gjk_hint(pkey)
                np_scratch.np.hint_a = (prev_packed & 0xFFFF) if swapped_ids else ((prev_packed >> 16) & 0xFFFF)
                np_scratch.np.hint_b = ((prev_packed >> 16) & 0xFFFF) if swapped_ids else (prev_packed & 0xFFFF)
                self._collide_pair_into_scratch(row_a, row_b, raw_manifolds, np_scratch, eff_spec)
                var new_packed = (
                    _pack_gjk_hint_pair(np_scratch.np.hint_b, np_scratch.np.hint_a)
                    if swapped_ids
                    else _pack_gjk_hint_pair(np_scratch.np.hint_a, np_scratch.np.hint_b)
                )
                if new_packed != prev_packed and new_packed != 0:
                    self._gjk_hints[pkey] = new_packed
                if len(raw_manifolds) > before_m:
                    for mi in range(before_m, len(raw_manifolds)):
                        if raw_manifolds[mi].count > 0 and raw_manifolds[mi].p0.depth < Float32(0.0):
                            self.speculative_contacts_generated += 1
                    if not self.bodies[row_a].is_static and not self.bodies[row_a].awake:
                        self.wake(row_a)
                    if not self.bodies[row_b].is_static and not self.bodies[row_b].awake:
                        self.wake(row_b)
            self._np_scratch = np_scratch^
        self._step_bp_result = bp_res^

        # Wake bodies linked to awake/moving bodies via unbroken joints & SixDofMotorJoints
        # Iterate to fixed-point so an entire joint chain wakes in a single tick regardless of joint order.
        var max_wake_passes = len(self.joints) + len(self.six_dof_joints) + 1
        var wake_pass = 0
        var woke_any = True
        while woke_any and wake_pass < max_wake_passes:
            woke_any = False
            wake_pass += 1
            for ji in range(len(self.joints)):
                if self.joints[ji].broken:
                    continue
                var sa = self.find_slot_by_id(self.joints[ji].body_a) if self.joints[ji].body_a != JOINT_WORLD else -1
                if self.joints[ji].body_a != JOINT_WORLD and sa < 0:
                    continue
                var sb = self.find_slot_by_id(self.joints[ji].body_b)
                if sb < 0:
                    continue
                if sa >= 0 and self.bodies[sa].awake and not self.bodies[sb].is_static and not self.bodies[sb].awake:
                    self.wake(sb)
                    woke_any = True
                elif sa >= 0 and self.bodies[sb].awake and not self.bodies[sa].is_static and not self.bodies[sa].awake:
                    self.wake(sa)
                    woke_any = True

            for s6i in range(len(self.six_dof_joints)):
                if self.six_dof_joints[s6i].broken:
                    continue
                var sa = self.find_slot_by_id(self.six_dof_joints[s6i].body_a) if self.six_dof_joints[s6i].body_a != JOINT_WORLD else -1
                if self.six_dof_joints[s6i].body_a != JOINT_WORLD and sa < 0:
                    continue
                var sb = self.find_slot_by_id(self.six_dof_joints[s6i].body_b)
                if sb < 0:
                    continue
                var driven = self.six_dof_joints[s6i].enable_linear_drive or self.six_dof_joints[s6i].enable_angular_drive
                if driven and not self.bodies[sb].is_static and not self.bodies[sb].awake:
                    self.wake(sb)
                    woke_any = True
                if driven and sa >= 0 and not self.bodies[sa].is_static and not self.bodies[sa].awake:
                    self.wake(sa)
                    woke_any = True
                if sa >= 0 and self.bodies[sa].awake and not self.bodies[sb].is_static and not self.bodies[sb].awake:
                    self.wake(sb)
                    woke_any = True
                elif sa >= 0 and self.bodies[sb].awake and not self.bodies[sa].is_static and not self.bodies[sa].awake:
                    self.wake(sa)
                    woke_any = True

        # 5. Build SolverBodies for all active, awake dynamic bodies, moving kinematic bodies,
        #    and active static/stationary-kinematic bodies serving as joint anchors
        var joint_anchor_needed = List[Bool](length=n_rows, fill=False)
        for ji in range(len(self.joints)):
            if self.joints[ji].broken:
                continue
            var sa = -1
            if self.joints[ji].body_a != JOINT_WORLD:
                sa = self.find_slot_by_id(self.joints[ji].body_a)
                if sa < 0 or not self.bodies[sa].active:
                    continue
            var sb = self.find_slot_by_id(self.joints[ji].body_b)
            if sb < 0 or not self.bodies[sb].active:
                continue
            var a_mov = (sa >= 0) and (
                (not self.bodies[sa].is_static and self.bodies[sa].awake)
                or (
                    self.bodies[sa].motion_mode == BODY_MOTION_KINEMATIC
                    and (self.bodies[sa].linear_vel.length_squared() > Float32(0.0) or self.bodies[sa].angular_vel.length_squared() > Float32(0.0))
                )
            )
            var b_mov = (not self.bodies[sb].is_static and self.bodies[sb].awake) or (
                self.bodies[sb].motion_mode == BODY_MOTION_KINEMATIC
                and (self.bodies[sb].linear_vel.length_squared() > Float32(0.0) or self.bodies[sb].angular_vel.length_squared() > Float32(0.0))
            )
            if not a_mov and not b_mov:
                continue
            if sa >= 0 and self.bodies[sa].is_static:
                joint_anchor_needed[sa] = True
            if self.bodies[sb].is_static:
                joint_anchor_needed[sb] = True

        for s6i in range(len(self.six_dof_joints)):
            if self.six_dof_joints[s6i].broken:
                continue
            var sa = -1
            if self.six_dof_joints[s6i].body_a != JOINT_WORLD:
                sa = self.find_slot_by_id(self.six_dof_joints[s6i].body_a)
                if sa < 0 or not self.bodies[sa].active:
                    continue
            var sb = self.find_slot_by_id(self.six_dof_joints[s6i].body_b)
            if sb < 0 or not self.bodies[sb].active:
                continue
            var a_mov = (sa >= 0) and (
                (not self.bodies[sa].is_static and self.bodies[sa].awake)
                or (
                    self.bodies[sa].motion_mode == BODY_MOTION_KINEMATIC
                    and (self.bodies[sa].linear_vel.length_squared() > Float32(0.0) or self.bodies[sa].angular_vel.length_squared() > Float32(0.0))
                )
            )
            var b_mov = (not self.bodies[sb].is_static and self.bodies[sb].awake) or (
                self.bodies[sb].motion_mode == BODY_MOTION_KINEMATIC
                and (self.bodies[sb].linear_vel.length_squared() > Float32(0.0) or self.bodies[sb].angular_vel.length_squared() > Float32(0.0))
            )
            if not a_mov and not b_mov:
                continue
            if sa >= 0 and self.bodies[sa].is_static:
                joint_anchor_needed[sa] = True
            if self.bodies[sb].is_static:
                joint_anchor_needed[sb] = True

        var row_to_solver = List[Int]()
        swap(row_to_solver, self._step_row_to_solver)
        if len(row_to_solver) < n_rows:
            row_to_solver.resize(n_rows, -1)
        for i in range(n_rows):
            row_to_solver[i] = -1
        var awake_slots = List[Int]()
        swap(awake_slots, self._step_awake_slots)
        awake_slots.clear()
        for i in range(n_rows):
            ref b = self.bodies[i]
            if not b.active:
                continue
            var kin_moving = b.motion_mode == BODY_MOTION_KINEMATIC and (
                b.linear_vel.length_squared() > Float32(0.0) or b.angular_vel.length_squared() > Float32(0.0)
            )
            if (not b.is_static and b.awake) or kin_moving or joint_anchor_needed[i]:
                row_to_solver[i] = len(awake_slots)
                awake_slots.append(i)

        var sbodies = SolverBodies()
        swap(sbodies, self.solver_bodies)
        sbodies.reset(len(awake_slots))
        self.solver_workspace.reset_pos_scale(len(awake_slots))
        for si in range(len(awake_slots)):
            var r = awake_slots[si]
            ref b = self.bodies[r]
            var com_w = b.world_com()
            var q_in = b.inertia_world_rot()
            sbodies.row[si] = r
            sbodies.px[si] = com_w.x
            sbodies.py[si] = com_w.y
            sbodies.pz[si] = com_w.z
            sbodies.qx[si] = q_in.x
            sbodies.qy[si] = q_in.y
            sbodies.qz[si] = q_in.z
            sbodies.qw[si] = q_in.w
            sbodies.vx[si] = b.linear_vel.x
            sbodies.vy[si] = b.linear_vel.y
            sbodies.vz[si] = b.linear_vel.z
            sbodies.wx[si] = b.angular_vel.x
            sbodies.wy[si] = b.angular_vel.y
            sbodies.wz[si] = b.angular_vel.z
            if ccd_pos_scale[r] < Float32(0.9999):
                self.solver_workspace.set_pos_scale(si, ccd_pos_scale[r])

            if b.motion_mode == BODY_MOTION_KINEMATIC or b.is_static:
                # Infinite mass in solver (`inv_mass = 0`, `inertia = 0`), zero gravity/damping,
                # while driving exact substepped normal & surface velocity `v + w x r`!
                sbodies.inv_mass[si] = Float32(0.0)
                sbodies.lin_damp[si] = Float32(0.0)
                sbodies.ang_damp[si] = Float32(0.0)
                sbodies.gravity[si] = Float32(0.0)
                continue

            sbodies.inv_mass[si] = b.inv_mass
            sbodies.lin_damp[si] = b.linear_damping
            sbodies.ang_damp[si] = b.angular_damping
            sbodies.gravity[si] = Float32(0.0) if (is_veh[r] or ccd_grav_done[r]) else (self.gravity * b.gravity_scale)
            sbodies.set_body_inertia(si, b.local_inertia)

            # Evaluate external forces, Beaufort water buoyancy/drag, and ForceWorld wind/fields
            var ext_f = b.force_accum
            var ext_tau = b.torque_accum
            var drag_target_sum = Vec3()
            var drag_rate = Float32(0.0)
            var ang_drag_rate = Float32(0.0)
            var has_field = ext_f.length_squared() > Float32(0.0) or ext_tau.length_squared() > Float32(0.0) or is_veh[r]

            var cur_submerged = Float32(0.0)
            var cur_water_id = -1
            var cur_eta = NO_WATER

            if self.water_enabled:
                if b.shape == BODY_SHAPE_SPHERE:
                    var bw: BuoyancyWrench
                    if self.shallow_water_enabled:
                        var sw_s = self.shallow_water.sample_surface(b.pos.x, b.pos.z)
                        bw = eval_sphere_buoyancy_drag(
                            b.pos, b.radius, b.linear_vel - sw_s[2], b.angular_vel,
                            self.time_s, sw_s[0], self.fluid_density, self.gravity,
                            use_waves=False,
                        )
                    else:
                        bw = eval_sphere_buoyancy_drag(
                            b.pos, b.radius, b.linear_vel, b.angular_vel,
                            self.time_s, self.water_level, self.fluid_density, self.gravity,
                            use_waves=self.water_use_waves,
                        )
                    if bw.submerged_fraction > Float32(0.0):
                        ext_f = ext_f + bw.force
                        ext_tau = ext_tau + bw.torque
                        cur_submerged = bw.submerged_fraction
                        cur_water_id = 0
                        cur_eta = bw.surface_eta
                        has_field = True
                        if self.shallow_water_enabled and b.linear_vel.length_squared() > Float32(0.04):
                            self.shallow_water.add_wake_impulse(b.pos.x, b.pos.z, b.linear_vel, max(Float32(0.5), b.radius), Float32(0.12))
                elif b.shape == BODY_SHAPE_COMPOUND and b.shape_index >= 0 and b.shape_index < len(self.compounds):
                    ref cmp = self.compounds[b.shape_index]
                    var n_ch = len(cmp.children)
                    var sub_sum = Float32(0.0)
                    var eta_acc = self.water_level
                    for ci in range(n_ch):
                        ref ch = cmp.children[ci]
                        var wp_wr = ch.world_pose(b.pos, b.rot)
                        var wp = wp_wr[0]
                        var wr = wp_wr[1]
                        var rel_r = wp - b.pos
                        var pt_v = b.linear_vel + b.angular_vel.cross(rel_r)
                        var surf_y = self.water_level
                        var flow_v = Vec3()
                        if self.shallow_water_enabled:
                            var sw_c = self.shallow_water.sample_surface(wp.x, wp.z)
                            surf_y = sw_c[0]
                            flow_v = sw_c[2]
                        var ch_bw: BuoyancyWrench
                        if ch.shape == COMPOUND_CHILD_SPHERE:
                            ch_bw = eval_sphere_buoyancy_drag(
                                wp, ch.radius, pt_v - flow_v, b.angular_vel,
                                self.time_s, surf_y, self.fluid_density, self.gravity,
                                use_waves=self.water_use_waves and not self.shallow_water_enabled,
                            )
                        elif ch.shape == COMPOUND_CHILD_CONVEX and len(ch.hull.vertices) >= 4:
                            if self.shallow_water_enabled:
                                ch_bw = eval_polyhedron_buoyancy_shallow_water(
                                    ch.hull, wp, wr, pt_v, b.angular_vel,
                                    self.shallow_water, self.fluid_density, self.gravity,
                                )
                            else:
                                ch_bw = eval_polyhedron_buoyancy_drag(
                                    ch.hull, wp, wr, pt_v, b.angular_vel,
                                    surf_y, flow_v, self.fluid_density, self.gravity,
                                )
                        else:
                            var ch_he = Vec3(ch.radius, ch.half_height + ch.radius, ch.radius) if ch.shape == COMPOUND_CHILD_CAPSULE else ch.half_extents
                            ch_bw = eval_box_buoyancy_drag(
                                wp, wr, ch_he, pt_v - flow_v, b.angular_vel,
                                self.time_s, surf_y, self.fluid_density, self.gravity,
                                use_waves=self.water_use_waves and not self.shallow_water_enabled,
                            )
                        if ch_bw.submerged_fraction > Float32(0.0):
                            ext_f = ext_f + ch_bw.force
                            ext_tau = ext_tau + ch_bw.torque + rel_r.cross(ch_bw.force)
                            sub_sum += ch_bw.submerged_fraction
                            eta_acc = ch_bw.surface_eta
                            has_field = True
                    if n_ch > 0 and sub_sum > Float32(0.0):
                        cur_submerged = min(Float32(1.0), sub_sum / Float32(n_ch))
                        cur_water_id = 0
                        cur_eta = eta_acc
                        if self.shallow_water_enabled and b.linear_vel.length_squared() > Float32(0.04):
                            self.shallow_water.add_wake_impulse(b.pos.x, b.pos.z, b.linear_vel, max(Float32(0.6), b.radius), Float32(0.12))
                else:
                    var he_b = Vec3(b.radius, b.half_height + b.radius, b.radius) if b.shape == BODY_SHAPE_CAPSULE else b.half_extents
                    var bw = eval_box_buoyancy_drag(
                        b.pos, b.rot, he_b, b.linear_vel, b.angular_vel,
                        self.time_s, self.water_level, self.fluid_density, self.gravity,
                        use_waves=self.water_use_waves,
                    )
                    if b.shape == BODY_SHAPE_CONVEX_HULL and b.shape_index >= 0 and b.shape_index < len(self.hulls):
                        if self.shallow_water_enabled:
                            bw = eval_polyhedron_buoyancy_shallow_water(
                                self.hulls[b.shape_index], b.pos, b.rot, b.linear_vel, b.angular_vel,
                                self.shallow_water, self.fluid_density, self.gravity,
                            )
                        else:
                            bw = eval_polyhedron_buoyancy_drag(
                                self.hulls[b.shape_index], b.pos, b.rot, b.linear_vel, b.angular_vel,
                                self.water_level, Vec3(), self.fluid_density, self.gravity,
                            )
                    elif self.shallow_water_enabled:
                        var sw_sample = self.shallow_water.sample_surface(b.pos.x, b.pos.z)
                        bw = eval_box_buoyancy_drag(
                            b.pos, b.rot, he_b, b.linear_vel - sw_sample[2], b.angular_vel,
                            self.time_s, sw_sample[0], self.fluid_density, self.gravity,
                            use_waves=False,
                        )
                    if bw.submerged_fraction > Float32(0.0):
                        ext_f = ext_f + bw.force
                        ext_tau = ext_tau + bw.torque
                        cur_submerged = bw.submerged_fraction
                        cur_water_id = 0
                        cur_eta = bw.surface_eta
                        has_field = True
                        if self.shallow_water_enabled and b.linear_vel.length_squared() > Float32(0.04):
                            self.shallow_water.add_wake_impulse(b.pos.x, b.pos.z, b.linear_vel, max(Float32(0.6), b.radius), Float32(0.12))

            for vi in range(len(self.force_world.volumes)):
                ref vol = self.force_world.volumes[vi]
                if (vol.mask & b.filter.category) == 0:
                    continue
                var w = vol.weight(b.pos)
                if w <= Float32(0.0):
                    continue
                if vol.target == TARGET_FORCE:
                    ext_f = ext_f + vol.vector * (w * b.mass)
                    has_field = True
                elif vol.target == TARGET_VELOCITY:
                    var r_v = min(MAX_FIELD_RATE, vol.rate * w)
                    drag_target_sum = drag_target_sum + vol.vector * r_v
                    drag_rate += r_v
                    has_field = True
                elif vol.target == TARGET_RADIAL:
                    var d_rad = vol.center - b.pos
                    var d_len = d_rad.length()
                    if d_len > Float32(1.0e-5):
                        ext_f = ext_f + d_rad * ((vol.strength * w * b.mass) / d_len)
                        has_field = True
                elif vol.target == TARGET_CURRENT:
                    # River / ocean current flow target weighted by cell_fill & volume weight
                    var cf = cell_fill(vol, b.pos, max(Float32(0.25), b.radius * Float32(2.0)))
                    var eff_w = max(w, cf)
                    var r_cur = min(MAX_FIELD_RATE, max(vol.rate, vol.drag) * eff_w)
                    drag_target_sum = drag_target_sum + vol.vector * r_cur
                    drag_rate += r_cur
                    has_field = True
                elif vol.target == TARGET_WAKE:
                    # Wake zone: inject body wake into ShallowWaterGrid and apply radial/directional wake push
                    var r_wk = min(MAX_FIELD_RATE, max(Float32(0.5), vol.rate) * w)
                    drag_target_sum = drag_target_sum + vol.vector * r_wk
                    drag_rate += r_wk
                    if self.shallow_water_enabled:
                        self.shallow_water.add_wake_impulse(
                            b.pos.x, b.pos.z, b.linear_vel + vol.vector, max(Float32(1.0), b.radius * Float32(2.0)), Float32(0.2 * w)
                        )
                    has_field = True
                elif vol.target == TARGET_WATER:
                    var surf_y = vol.surface()
                    var vol_rho = self.fluid_density * (vol.density / Float32(1.6))
                    var bw = eval_box_buoyancy_drag(
                        b.pos, b.rot, b.half_extents, b.linear_vel, b.angular_vel,
                        self.time_s, surf_y, vol_rho,
                        self.gravity, use_waves=False,
                    )
                    if b.shape == BODY_SHAPE_CONVEX_HULL and b.shape_index >= 0 and b.shape_index < len(self.hulls):
                        bw = eval_polyhedron_buoyancy_drag(
                            self.hulls[b.shape_index], b.pos, b.rot, b.linear_vel, b.angular_vel,
                            surf_y, vol.vector, vol_rho, self.gravity,
                        )
                    elif b.shape == BODY_SHAPE_SPHERE:
                        bw = eval_sphere_buoyancy_drag(
                            b.pos, b.radius, b.linear_vel, b.angular_vel,
                            self.time_s, surf_y, vol_rho, self.gravity, use_waves=False,
                        )
                    if bw.submerged_fraction > Float32(0.0):
                        ext_f = ext_f + bw.force
                        ext_tau = ext_tau + bw.torque
                        var r_w = min(MAX_FIELD_RATE, vol.drag * bw.submerged_fraction)
                        drag_target_sum = drag_target_sum + vol.vector * r_w
                        drag_rate += r_w
                        ang_drag_rate += vol.angular_drag * bw.submerged_fraction
                        cur_submerged = max(cur_submerged, bw.submerged_fraction)
                        cur_water_id = vol.id
                        cur_eta = surf_y
                        has_field = True

            if len(self.force_world.wind.sources) > 0 or len(self.force_world.wind.vorticles) > 0:
                var air_v = self.force_world.wind_at(b.pos)
                if air_v.length_squared() > Float32(1.0e-6) and cur_submerged < Float32(1.0):
                    var dry_share = Float32(1.0) - cur_submerged
                    var r_air = min(MAX_FIELD_RATE, Float32(0.75) * b.wind_area_over_mass * dry_share)
                    if r_air > Float32(0.0):
                        drag_target_sum = drag_target_sum + air_v * r_air
                        drag_rate += r_air
                        has_field = True

            var now_in_water = cur_submerged > Float32(0.0)
            if now_in_water and not b.in_water:
                var ev = PhysicsEvent(
                    EVENT_WATER_ENTER,
                    b.id,
                    cur_water_id,
                    Vec3(b.pos.x, cur_eta, b.pos.z),
                    Vec3(0, 1, 0),
                    abs(b.linear_vel.y),
                    b.mass * b.linear_vel.length(),
                )
                ev.material = b.material
                self.events.append(ev)
            elif (not now_in_water) and b.in_water:
                var ev = PhysicsEvent(
                    EVENT_WATER_EXIT,
                    b.id,
                    b.water_volume_id,
                    b.pos,
                    Vec3(0, 1, 0),
                    abs(b.linear_vel.y),
                    b.mass * b.linear_vel.length(),
                )
                ev.material = b.material
                self.events.append(ev)
            b.in_water = now_in_water
            if now_in_water:
                b.water_volume_id = cur_water_id

            if has_field:
                sbodies.field[si] = Float32(1.0)
                sbodies.ax[si] = ext_f.x * b.inv_mass
                sbodies.ay[si] = ext_f.y * b.inv_mass
                sbodies.az[si] = ext_f.z * b.inv_mass
                var alpha_w = sbodies.inertia(si).apply(ext_tau)
                sbodies.aax[si] = alpha_w.x
                sbodies.aay[si] = alpha_w.y
                sbodies.aaz[si] = alpha_w.z
                if is_veh[r]:
                    var inv_dt = Float32(1.0) / step_dt
                    sbodies.ax[si] += veh_dv[r].x * inv_dt
                    sbodies.ay[si] += veh_dv[r].y * inv_dt
                    sbodies.az[si] += veh_dv[r].z * inv_dt
                    sbodies.aax[si] += veh_dw[r].x * inv_dt
                    sbodies.aay[si] += veh_dw[r].y * inv_dt
                    sbodies.aaz[si] += veh_dw[r].z * inv_dt
                var capped_rate = min(MAX_FIELD_RATE, drag_rate)
                sbodies.rate[si] = capped_rate
                if drag_rate > Float32(1.0e-8):
                    var tv = drag_target_sum * (Float32(1.0) / drag_rate)
                    sbodies.tvx[si] = tv.x
                    sbodies.tvy[si] = tv.y
                    sbodies.tvz[si] = tv.z
                sbodies.arate[si] = min(MAX_FIELD_RATE, ang_drag_rate)

        # 5b. 2D shallow-water heightfield & GPU wind mirror bake
        # (Featherstone articulations and XPBD tearable cloth/ropes/TetMeshes now execute
        #  COUPLED inside `_solve_impl` `STAGE_SUBSTEP_HOOK` against live sub-stepped poses!)
        if len(self.force_world.wind.sources) > 0 or len(self.force_world.wind.vorticles) > 0:
            self.bake_wind_mirror()
        if self.shallow_water_enabled:
            var has_sw_wind = len(self.force_world.wind.sources) > 0 or len(self.force_world.wind.vorticles) > 0
            if has_sw_wind:
                var sw_n = self.shallow_water.nx * self.shallow_water.nz
                var sw_wx = List[Float32](length=sw_n, fill=Float32(0.0))
                var sw_wz = List[Float32](length=sw_n, fill=Float32(0.0))
                for iz in range(self.shallow_water.nz):
                    var cz = self.shallow_water.origin_z + (Float32(iz) + Float32(0.5)) * self.shallow_water.cell_size
                    for ix in range(self.shallow_water.nx):
                        var cx = self.shallow_water.origin_x + (Float32(ix) + Float32(0.5)) * self.shallow_water.cell_size
                        var k = iz * self.shallow_water.nx + ix
                        var eta_k = self.shallow_water.bed[k] + self.shallow_water.depth[k]
                        var wv_k = self.force_world.wind_at(Vec3(cx, eta_k, cz))
                        sw_wx[k] = wv_k.x
                        sw_wz[k] = wv_k.z
                self.shallow_water.step(step_dt, Vec3(), 2, sw_wx, sw_wz)
            else:
                self.shallow_water.step(step_dt, Vec3(), 2)

        # 6. Convert narrowphase ContactManifolds into solver Manifolds (explicit A->B to B->A normal negation!)
        var solver_manifolds = List[Manifold]()
        swap(solver_manifolds, self._step_solver_manifolds)
        solver_manifolds.clear()
        var graph_keys = List[Int]()
        swap(graph_keys, self._step_graph_keys)
        graph_keys.clear()
        var graph_ra = List[Int]()
        swap(graph_ra, self._step_graph_ra)
        graph_ra.clear()
        var graph_rb = List[Int]()
        swap(graph_rb, self._step_graph_rb)
        graph_rb.clear()

        for k in range(len(raw_manifolds)):
            var nm = raw_manifolds[k]
            var ra = nm.body_a
            var rb = nm.body_b
            var a_dyn = not self.bodies[ra].is_static and row_to_solver[ra] >= 0
            var b_dyn = not self.bodies[rb].is_static and row_to_solver[rb] >= 0
            if not a_dyn and not b_dyn:
                continue

            var a_kin_mov = self.bodies[ra].motion_mode == BODY_MOTION_KINEMATIC and (
                self.bodies[ra].linear_vel.length_squared() > Float32(0.0) or self.bodies[ra].angular_vel.length_squared() > Float32(0.0)
            )
            var b_kin_mov = self.bodies[rb].motion_mode == BODY_MOTION_KINEMATIC and (
                self.bodies[rb].linear_vel.length_squared() > Float32(0.0) or self.bodies[rb].angular_vel.length_squared() > Float32(0.0)
            )
            var a_solv = row_to_solver[ra] >= 0 and (not self.bodies[ra].is_static or a_kin_mov)
            var b_solv = row_to_solver[rb] >= 0 and (not self.bodies[rb].is_static or b_kin_mov)

            var m_a: Int
            var m_b: Int
            var b_moves: Bool
            var other_id: Int
            var solver_normal: Vec3
            var cache_a: Int
            var cache_b: Int

            if a_dyn and b_solv:
                m_a = ra
                m_b = rb
                b_moves = True
                other_id = self.bodies[rb].id
                solver_normal = -nm.normal
                cache_a = min(self.bodies[ra].id, self.bodies[rb].id)
                cache_b = max(self.bodies[ra].id, self.bodies[rb].id)
            elif b_dyn and a_solv:
                m_a = rb
                m_b = ra
                b_moves = True
                other_id = self.bodies[ra].id
                solver_normal = nm.normal
                cache_a = min(self.bodies[ra].id, self.bodies[rb].id)
                cache_b = max(self.bodies[ra].id, self.bodies[rb].id)
            elif a_dyn:
                m_a = ra
                m_b = -1
                b_moves = False
                # Unique negative ID per static slot (including static meshes & heightfields; zero aliasing!).
                other_id = static_other(rb)
                solver_normal = -nm.normal
                cache_a = self.bodies[ra].id
                cache_b = other_id
            else:
                m_a = rb
                m_b = -1
                b_moves = False
                other_id = static_other(ra)
                solver_normal = nm.normal
                cache_a = self.bodies[rb].id
                cache_b = other_id

            var sm = Manifold(m_a, m_b, b_moves, other_id, solver_normal)
            sm.points.reserve(nm.count)
            sm.ia = row_to_solver[m_a]
            sm.ib = row_to_solver[m_b] if b_moves else sbodies.static_index
            sm.friction = sqrt(max(Float32(0.0), self.bodies[ra].friction * self.bodies[rb].friction))
            sm.restitution = max(self.bodies[ra].restitution, self.bodies[rb].restitution)
            sm.rolling = max(self.bodies[ra].rolling_resistance, self.bodies[rb].rolling_resistance)

            var va = self.bodies[m_a].linear_vel
            var wa = self.bodies[m_a].angular_vel
            var pa = self.bodies[m_a].world_com()
            var vb = self.bodies[m_b].linear_vel if b_moves else Vec3()
            var wb = self.bodies[m_b].angular_vel if b_moves else Vec3()
            var pb = self.bodies[m_b].world_com() if b_moves else Vec3()
            var pb_shape = self.bodies[m_b].pos if b_moves else Vec3()

            for pi in range(nm.count):
                var cp = nm.get_point(pi)
                var feat = Int(cp.id)
                var anchor = self.bodies[m_b].rot.conjugate().rotate(cp.point - pb_shape) if b_moves else cp.point
                var cached = self.cache.warm(cache_a, cache_b, feat, solver_normal, anchor)
                var scp = SolverContactPoint(cp.point, cp.depth, feat)
                scp.id = cached.id
                scp.normal_impulse = cached.impulse
                scp.tangent_impulse = cached.tangent

                var dv = (va + wa.cross(cp.point - pa)) - (vb + wb.cross(cp.point - pb))
                scp.speed = max(Float32(0.0), -dv.dot(solver_normal))
                sm.points.append(scp)

            # 63-bit base key reserving 12 low bits for unique manifold ordinal (up to 4096 per pair).
            var pkey = ((cache_a & 0x1FFFFFF) << 38) | (((cache_b + (1 << 25)) & 0x3FFFFFF) << 12)
            graph_keys.append(pkey)
            graph_ra.append(m_a)
            graph_rb.append(m_b if b_moves else -1)
            solver_manifolds.append(sm^)

        # Sort manifolds deterministically by unique graph key for ConstraintGraph.assign
        # Strictly increasing keys already have ordinal zero and are in
        # solver order. Equal keys still need the per-pair ordinal below.
        var sorted_unique = True
        for i in range(1, len(graph_keys)):
            if graph_keys[i] <= graph_keys[i - 1]:
                sorted_unique = False
                break
        if len(solver_manifolds) > 0 and sorted_unique:
            var colours = self.graph.assign(graph_keys, graph_ra, graph_rb, n_rows)
            for mi in range(len(solver_manifolds)):
                solver_manifolds[mi].colour = colours[mi]
        elif len(solver_manifolds) > 0:
            var m_order = stable_order(graph_keys)
            var sorted_keys = List[Int](capacity=len(m_order))
            var sorted_ra = List[Int](capacity=len(m_order))
            var sorted_rb = List[Int](capacity=len(m_order))
            var sorted_ms = List[Manifold](capacity=len(m_order))
            var overflow_ms = List[Manifold]()
            var prev_base = -1
            var ord_sub = 0
            for idx in m_order:
                var base_k = graph_keys[idx]
                if len(sorted_keys) > 0 and base_k == prev_base:
                    ord_sub += 1
                else:
                    ord_sub = 0
                prev_base = base_k
                if ord_sub < 4096:
                    sorted_keys.append(base_k | ord_sub)
                    sorted_ra.append(graph_ra[idx])
                    sorted_rb.append(graph_rb[idx])
                    sorted_ms.append(solver_manifolds[idx].copy())
                else:
                    var om = solver_manifolds[idx].copy()
                    om.colour = OVERFLOW_COLOUR
                    overflow_ms.append(om^)
            var colours = self.graph.assign(sorted_keys, sorted_ra, sorted_rb, n_rows)
            for mi in range(len(sorted_ms)):
                sorted_ms[mi].colour = colours[mi]
            for oi in range(len(overflow_ms)):
                sorted_ms.append(overflow_ms[oi].copy())
            solver_manifolds = sorted_ms^

        # 7. Build JointRow table for active unbroken joints & SixDofMotorJoints
        var j_rows = List[JointRow]()
        swap(j_rows, self._step_j_rows)
        j_rows.clear()
        for ji in range(len(self.joints)):
            if self.joints[ji].broken:
                continue
            var slot_a = -1
            if self.joints[ji].body_a != JOINT_WORLD:
                slot_a = self.find_slot_by_id(self.joints[ji].body_a)
                if slot_a < 0 or not self.bodies[slot_a].active:
                    continue
            var slot_b = self.find_slot_by_id(self.joints[ji].body_b)
            if slot_b < 0 or not self.bodies[slot_b].active:
                continue
            var a_mov = (slot_a >= 0) and (
                (not self.bodies[slot_a].is_static)
                or (
                    self.bodies[slot_a].motion_mode == BODY_MOTION_KINEMATIC
                    and (self.bodies[slot_a].linear_vel.length_squared() > Float32(0.0) or self.bodies[slot_a].angular_vel.length_squared() > Float32(0.0))
                )
            )
            var b_mov = (not self.bodies[slot_b].is_static) or (
                self.bodies[slot_b].motion_mode == BODY_MOTION_KINEMATIC
                and (self.bodies[slot_b].linear_vel.length_squared() > Float32(0.0) or self.bodies[slot_b].angular_vel.length_squared() > Float32(0.0))
            )
            if not a_mov and not b_mov:
                continue
            var sa_idx = sbodies.static_index
            if slot_a >= 0:
                if row_to_solver[slot_a] < 0:
                    continue
                sa_idx = row_to_solver[slot_a]
            if row_to_solver[slot_b] < 0:
                continue
            var sb_idx = row_to_solver[slot_b]
            if sa_idx == sbodies.static_index and sb_idx == sbodies.static_index:
                continue
            j_rows.append(JointRow(ji, sa_idx, sb_idx, self.graph_soft_placeholder(), self.graph_soft_placeholder()))

        var s6_indices = List[Int]()
        swap(s6_indices, self._step_s6_indices)
        s6_indices.clear()
        var s6_sa = List[Int]()
        swap(s6_sa, self._step_s6_sa)
        s6_sa.clear()
        var s6_sb = List[Int]()
        swap(s6_sb, self._step_s6_sb)
        s6_sb.clear()
        var broken_s6 = List[Int]()
        swap(broken_s6, self._step_broken_s6)
        broken_s6.clear()
        for s6i in range(len(self.six_dof_joints)):
            if self.six_dof_joints[s6i].broken:
                continue
            var slot_a = -1
            if self.six_dof_joints[s6i].body_a != JOINT_WORLD:
                slot_a = self.find_slot_by_id(self.six_dof_joints[s6i].body_a)
                if slot_a < 0 or not self.bodies[slot_a].active:
                    continue
            var slot_b = self.find_slot_by_id(self.six_dof_joints[s6i].body_b)
            if slot_b < 0 or not self.bodies[slot_b].active:
                continue
            var a_mov = (slot_a >= 0) and (
                (not self.bodies[slot_a].is_static)
                or (
                    self.bodies[slot_a].motion_mode == BODY_MOTION_KINEMATIC
                    and (self.bodies[slot_a].linear_vel.length_squared() > Float32(0.0) or self.bodies[slot_a].angular_vel.length_squared() > Float32(0.0))
                )
            )
            var b_mov = (not self.bodies[slot_b].is_static) or (
                self.bodies[slot_b].motion_mode == BODY_MOTION_KINEMATIC
                and (self.bodies[slot_b].linear_vel.length_squared() > Float32(0.0) or self.bodies[slot_b].angular_vel.length_squared() > Float32(0.0))
            )
            if not a_mov and not b_mov:
                continue
            var sa_idx = sbodies.static_index
            if slot_a >= 0:
                if row_to_solver[slot_a] < 0:
                    continue
                sa_idx = row_to_solver[slot_a]
            if row_to_solver[slot_b] < 0:
                continue
            var sb_idx = row_to_solver[slot_b]
            if sa_idx != sbodies.static_index or sb_idx != sbodies.static_index:
                s6_indices.append(s6i)
                s6_sa.append(sa_idx)
                s6_sb.append(sb_idx)

        # 8. Solve soft contacts, joints, SixDofMotorJoints & coupled Featherstone/XPBD inside substeps (`h = dt / substeps`)
        var has_xpbd_hook = False
        for ci in range(len(self.tear_cloths)):
            if self.tear_cloths[ci].active:
                has_xpbd_hook = True
                break
        if not has_xpbd_hook:
            for ri in range(len(self.tear_ropes)):
                if self.tear_ropes[ri].active:
                    has_xpbd_hook = True
                    break
        if not has_xpbd_hook:
            for ti in range(len(self.tet_meshes)):
                if self.tet_meshes[ti].active:
                    has_xpbd_hook = True
                    break
        var has_artic_hook = len(self.articulations) > 0
        var has_substep_hook = has_xpbd_hook or has_artic_hook
        var xpbd_attach_bodies = List[Int]()
        var hook_islands = List[_SubstepHookIsland]()
        var hook_states = List[_SubstepHookIslandState]()
        var hook_order = List[Int]()
        self.last_substep_hook_islands = 0
        self.last_xpbd_attach_count = 0
        if has_substep_hook:
            var def_filt = CollisionFilter(CAT_ALL, CAT_ALL, 0)
            var hook_cands = List[Int](capacity=32)
            var grav_drift = Vec3(0.0, -Float32(0.5) * self.gravity * step_dt * step_dt, 0.0)
            var grav_margin = abs(self.gravity) * step_dt * step_dt
            var hook_items = List[_SubstepHookItem]()
            var item_coupled_slots = List[List[Int]]()

            # 8a. Build tick-swept AABBs for every articulation and active deformable (#037)
            if has_artic_hook:
                while len(self._artic_workspaces) < len(self.articulations):
                    self._artic_workspaces.append(FeatherstoneWorkspace())
                for ai in range(len(self.articulations)):
                    self._artic_workspaces[ai].prepare_kinematics(self.articulations[ai])
                    var n_links = len(self.articulations[ai].links)
                    var n_cols = len(self.articulations[ai].colliders)
                    var alo = self.articulations[ai].base_pos.to_vec3() - Vec3(0.5, 0.5, 0.5)
                    var ahi = self.articulations[ai].base_pos.to_vec3() + Vec3(0.5, 0.5, 0.5)
                    var has_col_aabb = False
                    for ci in range(n_cols):
                        var col = self.articulations[ai].colliders[ci]
                        var li = col.link_idx
                        if li < 0 or li >= n_links:
                            continue
                        var c_pos = (
                            self._artic_workspaces[ai].fk[li].r
                            + self._artic_workspaces[ai].fk[li].E.mul_transpose_vec(col.local_offset)
                        ).to_vec3()
                        var v_col = self.articulations[ai].link_point_world_velocity(
                            li, col.local_offset, self._artic_workspaces[ai].fk, self._artic_workspaces[ai].v_links
                        ).to_vec3()
                        var c_end = c_pos + v_col * step_dt + grav_drift
                        var link_rot = self._artic_workspaces[ai].fk[li].E.transpose().to_quat()
                        var c_rot = (link_rot * col.local_rot).normalized()
                        var c_rad = Float32(col.radius)
                        var ext_v = Vec3(c_rad, c_rad, c_rad)
                        if col.shape_kind == ARTIC_COLLIDER_CAPSULE:
                            var cap_ax = c_rot.rotate(Vec3(0.0, Float32(col.half_extents.y), 0.0))
                            ext_v = Vec3(abs(cap_ax.x) + c_rad, abs(cap_ax.y) + c_rad, abs(cap_ax.z) + c_rad)
                        elif col.shape_kind == ARTIC_COLLIDER_BOX:
                            var c_he = col.half_extents.to_vec3()
                            var ax = get_box_axes(c_rot)
                            ext_v = Vec3(
                                abs(ax[0].x) * c_he.x + abs(ax[1].x) * c_he.y + abs(ax[2].x) * c_he.z,
                                abs(ax[0].y) * c_he.x + abs(ax[1].y) * c_he.y + abs(ax[2].y) * c_he.z,
                                abs(ax[0].z) * c_he.x + abs(ax[1].z) * c_he.y + abs(ax[2].z) * c_he.z,
                            )
                        var margin_c = max(Float32(0.75), v_col.length() * step_dt * Float32(0.25) + grav_margin)
                        var pv = ext_v + Vec3(margin_c, margin_c, margin_c)
                        var clo = Vec3(min(c_pos.x, c_end.x), min(c_pos.y, c_end.y), min(c_pos.z, c_end.z)) - pv
                        var chi = Vec3(max(c_pos.x, c_end.x), max(c_pos.y, c_end.y), max(c_pos.z, c_end.z)) + pv
                        if not has_col_aabb:
                            alo = clo
                            ahi = chi
                            has_col_aabb = True
                        else:
                            alo = Vec3(min(alo.x, clo.x), min(alo.y, clo.y), min(alo.z, clo.z))
                            ahi = Vec3(max(ahi.x, chi.x), max(ahi.y, chi.y), max(ahi.z, chi.z))
                    hook_items.append(_SubstepHookItem(_HOOK_ITEM_ARTIC, ai, alo, ahi))
                    item_coupled_slots.append(List[Int]())

            if has_xpbd_hook:
                for ci in range(len(self.tear_cloths)):
                    if not self.tear_cloths[ci].active:
                        continue
                    var lo = Vec3()
                    var hi = Vec3()
                    var max_spd = Float32(0.0)
                    var n_p = len(self.tear_cloths[ci].position)
                    if n_p > 0:
                        lo = self.tear_cloths[ci].position[0]
                        hi = self.tear_cloths[ci].position[0]
                        for pi in range(n_p):
                            var p = self.tear_cloths[ci].position[pi]
                            var v = self.tear_cloths[ci].velocity[pi] if pi < len(self.tear_cloths[ci].velocity) else Vec3()
                            var p_end = p + v * step_dt + grav_drift
                            max_spd = max(max_spd, v.length())
                            lo = Vec3(min(lo.x, min(p.x, p_end.x)), min(lo.y, min(p.y, p_end.y)), min(lo.z, min(p.z, p_end.z)))
                            hi = Vec3(max(hi.x, max(p.x, p_end.x)), max(hi.y, max(p.y, p_end.y)), max(hi.z, max(p.z, p_end.z)))
                    var pad_c = max(Float32(0.75), max_spd * step_dt * Float32(0.25) + grav_margin)
                    var pv_c = Vec3(pad_c, pad_c, pad_c)
                    hook_items.append(_SubstepHookItem(_HOOK_ITEM_CLOTH, ci, lo - pv_c, hi + pv_c))
                    item_coupled_slots.append(List[Int]())

                for ri in range(len(self.tear_ropes)):
                    if not self.tear_ropes[ri].active:
                        continue
                    var lo = Vec3()
                    var hi = Vec3()
                    var max_spd = Float32(0.0)
                    var n_p = len(self.tear_ropes[ri].position)
                    if n_p > 0:
                        lo = self.tear_ropes[ri].position[0]
                        hi = self.tear_ropes[ri].position[0]
                        for pi in range(n_p):
                            var p = self.tear_ropes[ri].position[pi]
                            var v = self.tear_ropes[ri].velocity[pi] if pi < len(self.tear_ropes[ri].velocity) else Vec3()
                            var p_end = p + v * step_dt + grav_drift
                            max_spd = max(max_spd, v.length())
                            lo = Vec3(min(lo.x, min(p.x, p_end.x)), min(lo.y, min(p.y, p_end.y)), min(lo.z, min(p.z, p_end.z)))
                            hi = Vec3(max(hi.x, max(p.x, p_end.x)), max(hi.y, max(p.y, p_end.y)), max(hi.z, max(p.z, p_end.z)))
                    var pad_r = max(Float32(0.75), max_spd * step_dt * Float32(0.25) + grav_margin)
                    var pv_r = Vec3(pad_r, pad_r, pad_r)
                    hook_items.append(_SubstepHookItem(_HOOK_ITEM_ROPE, ri, lo - pv_r, hi + pv_r))
                    item_coupled_slots.append(List[Int]())

                for ti in range(len(self.tet_meshes)):
                    if not self.tet_meshes[ti].active:
                        continue
                    var lo = Vec3()
                    var hi = Vec3()
                    var max_spd = Float32(0.0)
                    var n_p = len(self.tet_meshes[ti].position)
                    if n_p > 0:
                        lo = self.tet_meshes[ti].position[0]
                        hi = self.tet_meshes[ti].position[0]
                        for pi in range(n_p):
                            var p = self.tet_meshes[ti].position[pi]
                            var v = self.tet_meshes[ti].velocity[pi] if pi < len(self.tet_meshes[ti].velocity) else Vec3()
                            var p_end = p + v * step_dt + grav_drift
                            max_spd = max(max_spd, v.length())
                            lo = Vec3(min(lo.x, min(p.x, p_end.x)), min(lo.y, min(p.y, p_end.y)), min(lo.z, min(p.z, p_end.z)))
                            hi = Vec3(max(hi.x, max(p.x, p_end.x)), max(hi.y, max(p.y, p_end.y)), max(hi.z, max(p.z, p_end.z)))
                    var pad_t = max(Float32(0.75), max_spd * step_dt * Float32(0.25) + grav_margin)
                    var pv_t = Vec3(pad_t, pad_t, pad_t)
                    hook_items.append(_SubstepHookItem(_HOOK_ITEM_TET, ti, lo - pv_t, hi + pv_t))
                    item_coupled_slots.append(List[Int]())

            var n_items = len(hook_items)
            if n_items > 0:
                var uf_parent = List[Int](capacity=n_items)
                for i in range(n_items):
                    uf_parent.append(i)

                # Union any hook items whose tick-swept AABBs overlap
                var all_lo = hook_items[0].lo
                var all_hi = hook_items[0].hi
                for i in range(n_items):
                    all_lo = Vec3(min(all_lo.x, hook_items[i].lo.x), min(all_lo.y, hook_items[i].lo.y), min(all_lo.z, hook_items[i].lo.z))
                    all_hi = Vec3(max(all_hi.x, hook_items[i].hi.x), max(all_hi.y, hook_items[i].hi.y), max(all_hi.z, hook_items[i].hi.z))
                    for j in range(i + 1, n_items):
                        if _hook_aabb_overlap(hook_items[i].lo, hook_items[i].hi, hook_items[j].lo, hook_items[j].hi):
                            _hook_uf_union(uf_parent, i, j)

                var body_owner_item = List[Int](length=n_rows, fill=-1)
                var attached_flag = List[Bool](length=max(1, sbodies.count), fill=False)

                # 8b. Couple explicit anchors/attachments on deformables (unioning shared non-static bodies)
                for item_i in range(n_items):
                    var it = hook_items[item_i]
                    if it.kind == _HOOK_ITEM_CLOTH:
                        var ci = it.index
                        for ai in range(len(self.tear_cloths[ci].anchors)):
                            var sl = self.find_slot_by_id(self.tear_cloths[ci].anchors[ai].body_id)
                            if sl >= 0 and sl < n_rows and self.bodies[sl].active:
                                if not self.bodies[sl].is_static:
                                    item_coupled_slots[item_i].append(sl)
                                    if body_owner_item[sl] < 0:
                                        body_owner_item[sl] = item_i
                                    else:
                                        _hook_uf_union(uf_parent, body_owner_item[sl], item_i)
                                if sl < len(row_to_solver) and row_to_solver[sl] >= 0 and row_to_solver[sl] < sbodies.count:
                                    var sbi = row_to_solver[sl]
                                    if not attached_flag[sbi]:
                                        attached_flag[sbi] = True
                                        xpbd_attach_bodies.append(sbi)
                        for ri in range(len(self.tear_cloths[ci].rigid_attachments)):
                            var sl = self.find_slot_by_id(self.tear_cloths[ci].rigid_attachments[ri].body_id)
                            if sl >= 0 and sl < n_rows and self.bodies[sl].active:
                                if not self.bodies[sl].is_static:
                                    item_coupled_slots[item_i].append(sl)
                                    if body_owner_item[sl] < 0:
                                        body_owner_item[sl] = item_i
                                    else:
                                        _hook_uf_union(uf_parent, body_owner_item[sl], item_i)
                                if sl < len(row_to_solver) and row_to_solver[sl] >= 0 and row_to_solver[sl] < sbodies.count:
                                    var sbi = row_to_solver[sl]
                                    if not attached_flag[sbi]:
                                        attached_flag[sbi] = True
                                        xpbd_attach_bodies.append(sbi)
                    elif it.kind == _HOOK_ITEM_ROPE:
                        var ri = it.index
                        for ai in range(len(self.tear_ropes[ri].anchors)):
                            var sl = self.find_slot_by_id(self.tear_ropes[ri].anchors[ai].body_id)
                            if sl >= 0 and sl < n_rows and self.bodies[sl].active:
                                if not self.bodies[sl].is_static:
                                    item_coupled_slots[item_i].append(sl)
                                    if body_owner_item[sl] < 0:
                                        body_owner_item[sl] = item_i
                                    else:
                                        _hook_uf_union(uf_parent, body_owner_item[sl], item_i)
                                if sl < len(row_to_solver) and row_to_solver[sl] >= 0 and row_to_solver[sl] < sbodies.count:
                                    var sbi = row_to_solver[sl]
                                    if not attached_flag[sbi]:
                                        attached_flag[sbi] = True
                                        xpbd_attach_bodies.append(sbi)
                        for ai in range(len(self.tear_ropes[ri].rigid_attachments)):
                            var sl = self.find_slot_by_id(self.tear_ropes[ri].rigid_attachments[ai].body_id)
                            if sl >= 0 and sl < n_rows and self.bodies[sl].active:
                                if not self.bodies[sl].is_static:
                                    item_coupled_slots[item_i].append(sl)
                                    if body_owner_item[sl] < 0:
                                        body_owner_item[sl] = item_i
                                    else:
                                        _hook_uf_union(uf_parent, body_owner_item[sl], item_i)
                                if sl < len(row_to_solver) and row_to_solver[sl] >= 0 and row_to_solver[sl] < sbodies.count:
                                    var sbi = row_to_solver[sl]
                                    if not attached_flag[sbi]:
                                        attached_flag[sbi] = True
                                        xpbd_attach_bodies.append(sbi)
                    elif it.kind == _HOOK_ITEM_TET:
                        var ti = it.index
                        for ai in range(len(self.tet_meshes[ti].attachments)):
                            var sl = self.find_slot_by_id(self.tet_meshes[ti].attachments[ai].body_id)
                            if sl >= 0 and sl < n_rows and self.bodies[sl].active:
                                if not self.bodies[sl].is_static:
                                    item_coupled_slots[item_i].append(sl)
                                    if body_owner_item[sl] < 0:
                                        body_owner_item[sl] = item_i
                                    else:
                                        _hook_uf_union(uf_parent, body_owner_item[sl], item_i)
                                if sl < len(row_to_solver) and row_to_solver[sl] >= 0 and row_to_solver[sl] < sbodies.count:
                                    var sbi = row_to_solver[sl]
                                    if not attached_flag[sbi]:
                                        attached_flag[sbi] = True
                                        xpbd_attach_bodies.append(sbi)

                # 8c. Tick-swept AABB check for every awake/moving dynamic & kinematic body (`v * dt` + conservative margin)
                # Prevents fast `<=64`-body islands from racing ahead to `t + dt` and missing high-speed hook collisions (#037)
                for si in range(len(awake_slots)):
                    var r = awake_slots[si]
                    if r < 0 or r >= n_rows or not self.bodies[r].active:
                        continue
                    var b_is_stat = self.bodies[r].is_static and self.bodies[r].motion_mode != BODY_MOTION_KINEMATIC
                    if b_is_stat:
                        continue
                    var tb = self.bodies[r].tight_aabb_full(self.hulls, self.meshes, self.heightfields, self.compounds)
                    var v0 = sbodies.velocity(si)
                    var g_y = -sbodies.gravity[si]
                    var v1 = v0 + Vec3(0.0, g_y * step_dt, 0.0)
                    var d0 = v0 * step_dt
                    var d1 = v1 * step_dt
                    var spd = max(v0.length(), v1.length())
                    var w_b = sbodies.angular(si)
                    var rot_rad = (
                        (self.bodies[r].radius + self.bodies[r].half_height)
                        if self.bodies[r].shape == BODY_SHAPE_CAPSULE
                        else self.bodies[r].radius
                    )
                    var margin_b = max(Float32(0.25), spd * step_dt * Float32(0.25)) + w_b.length() * step_dt * rot_rad
                    var mp = Vec3(margin_b, margin_b, margin_b)
                    var blo = Vec3(
                        min(tb[0].x, min(tb[0].x + d0.x, tb[0].x + d1.x)),
                        min(tb[0].y, min(tb[0].y + d0.y, tb[0].y + d1.y)),
                        min(tb[0].z, min(tb[0].z + d0.z, tb[0].z + d1.z)),
                    ) - mp
                    var bhi = Vec3(
                        max(tb[1].x, max(tb[1].x + d0.x, tb[1].x + d1.x)),
                        max(tb[1].y, max(tb[1].y + d0.y, tb[1].y + d1.y)),
                        max(tb[1].z, max(tb[1].z + d0.z, tb[1].z + d1.z)),
                    ) + mp
                    if not _hook_aabb_overlap(blo, bhi, all_lo, all_hi):
                        continue
                    for item_i in range(n_items):
                        if _hook_aabb_overlap(blo, bhi, hook_items[item_i].lo, hook_items[item_i].hi):
                            item_coupled_slots[item_i].append(r)
                            if body_owner_item[r] < 0:
                                body_owner_item[r] = item_i
                            else:
                                _hook_uf_union(uf_parent, body_owner_item[r], item_i)
                            if si >= 0 and si < sbodies.count and not attached_flag[si]:
                                attached_flag[si] = True
                                xpbd_attach_bodies.append(si)

                # 8d. Broadphase query for any sleeping non-static bodies inside each item's swept AABB
                for item_i in range(n_items):
                    hook_cands.clear()
                    self._query_bvh8_aabb_candidates(hook_items[item_i].lo, hook_items[item_i].hi, def_filt, -1, hook_cands)
                    for k in range(len(hook_cands)):
                        var cs = hook_cands[k]
                        if cs >= 0 and cs < n_rows and self.bodies[cs].active and not self.bodies[cs].is_static:
                            item_coupled_slots[item_i].append(cs)
                            if body_owner_item[cs] < 0:
                                body_owner_item[cs] = item_i
                            else:
                                _hook_uf_union(uf_parent, body_owner_item[cs], item_i)
                            if cs < len(row_to_solver) and row_to_solver[cs] >= 0 and row_to_solver[cs] < sbodies.count:
                                var sbi = row_to_solver[cs]
                                if not attached_flag[sbi]:
                                    attached_flag[sbi] = True
                                    xpbd_attach_bodies.append(sbi)

                # 8e. Materialize canonical disjoint `_SubstepHookIsland`s in deterministic root order (#037)
                var root_to_isl = List[Int](length=n_items, fill=-1)
                for i in range(n_items):
                    var rt = _hook_uf_find(uf_parent, i)
                    var isl_id = root_to_isl[rt]
                    if isl_id < 0:
                        isl_id = len(hook_islands)
                        root_to_isl[rt] = isl_id
                        hook_islands.append(_SubstepHookIsland())
                        hook_states.append(_SubstepHookIslandState())
                    var it = hook_items[i]
                    if it.kind == _HOOK_ITEM_ARTIC:
                        hook_islands[isl_id].artics.append(it.index)
                        hook_islands[isl_id].work_weight += (
                            max(1, self.articulations[it.index].total_dof) * 8
                            + len(self.articulations[it.index].colliders) * 4
                        )
                    elif it.kind == _HOOK_ITEM_CLOTH:
                        hook_islands[isl_id].cloths.append(it.index)
                        hook_islands[isl_id].work_weight += max(1, len(self.tear_cloths[it.index].position))
                    elif it.kind == _HOOK_ITEM_ROPE:
                        hook_islands[isl_id].ropes.append(it.index)
                        hook_islands[isl_id].work_weight += max(1, len(self.tear_ropes[it.index].position))
                    else:
                        hook_islands[isl_id].tets.append(it.index)
                        hook_islands[isl_id].work_weight += (
                            max(1, len(self.tet_meshes[it.index].tets)) * 4
                            + len(self.tet_meshes[it.index].position)
                        )
                    ref cslots = item_coupled_slots[i]
                    for ci_s in range(len(cslots)):
                        var cs_val = cslots[ci_s]
                        var dup = False
                        for ci_e in range(len(hook_islands[isl_id].coupled_slots)):
                            if hook_islands[isl_id].coupled_slots[ci_e] == cs_val:
                                dup = True
                                break
                        if not dup:
                            hook_islands[isl_id].coupled_slots.append(cs_val)
                # Build deterministic LPT (heaviest-first) dispatch order so heavy articulation/deformable
                # islands launch first across workers without starving tail workers (#037)
                var n_hi = len(hook_islands)
                hook_order = List[Int](capacity=n_hi)
                for ii in range(n_hi):
                    hook_order.append(ii)
                for ii in range(1, n_hi):
                    var key_idx = hook_order[ii]
                    var key_w = hook_islands[key_idx].work_weight
                    var jj = ii - 1
                    while jj >= 0 and (
                        hook_islands[hook_order[jj]].work_weight < key_w
                        or (hook_islands[hook_order[jj]].work_weight == key_w and hook_order[jj] > key_idx)
                    ):
                        hook_order[jj + 1] = hook_order[jj]
                        jj -= 1
                    hook_order[jj + 1] = key_idx
                self.last_substep_hook_islands = n_hi
                self.last_xpbd_attach_count = len(xpbd_attach_bodies)

        var xpbd_ctx = _XpbdSubstepCtx(
            Int(Pointer(to=self)),
            Int(Pointer(to=row_to_solver)),
            pool_address,
            Int(Pointer(to=hook_islands)) if len(hook_islands) > 0 else 0,
            Int(Pointer(to=hook_states)) if len(hook_states) > 0 else 0,
            Int(Pointer(to=hook_order)) if len(hook_order) > 0 else 0,
        )
        var hook_blocks = max(1, len(hook_islands)) if has_substep_hook else 1
        var solve_res: SolveResult
        if len(s6_indices) == 0:
            solve_res = solve_with_workspace(
                sbodies,
                solver_manifolds,
                self.joints,
                j_rows,
                self.settings,
                step_dt,
                pool_address,
                self.cpus,
                self.solver_workspace,
                _world_xpbd_substep_hook,
                Int(Pointer(to=xpbd_ctx)),
                has_substep_hook,
                xpbd_attach_bodies,
                hook_blocks,
            )
        else:
            solve_res = solve_with_six_dof_workspace(
                sbodies,
                solver_manifolds,
                self.joints,
                j_rows,
                self.six_dof_joints,
                s6_indices,
                s6_sa,
                s6_sb,
                broken_s6,
                self.settings,
                step_dt,
                pool_address,
                self.cpus,
                self.solver_workspace,
                _world_xpbd_substep_hook,
                Int(Pointer(to=xpbd_ctx)),
                has_substep_hook,
                xpbd_attach_bodies,
                hook_blocks,
            )
        _ = xpbd_ctx.world_addr
        _ = len(row_to_solver)
        _ = len(hook_islands)
        _ = len(hook_states)
        _ = len(hook_order)

        # 9. Write back integrated poses & velocities to bodies (post-CCD velocity already resolved in solver!)
        for si in range(len(awake_slots)):
            var r = awake_slots[si]
            var kin_moving = self.bodies[r].motion_mode == BODY_MOTION_KINEMATIC and (
                self.bodies[r].linear_vel.length_squared() > Float32(0.0) or self.bodies[r].angular_vel.length_squared() > Float32(0.0)
            )
            if not self.bodies[r].is_static or kin_moving:
                var q_new = (
                    (sbodies.orientation(si) * self.bodies[r].inertia_rot.conjugate()).normalized()
                    if (abs(self.bodies[r].inertia_rot.x) + abs(self.bodies[r].inertia_rot.y) + abs(self.bodies[r].inertia_rot.z) > Float32(1.0e-7))
                    else sbodies.orientation(si)
                )
                self.bodies[r].rot = q_new
                if self.bodies[r].local_com.length_squared() > Float32(1.0e-12):
                    self.bodies[r].pos = sbodies.center(si) - q_new.rotate(self.bodies[r].local_com)
                else:
                    self.bodies[r].pos = sbodies.center(si)
            if not self.bodies[r].is_static:
                self.bodies[r].linear_vel = sbodies.velocity(si)
                self.bodies[r].angular_vel = sbodies.angular(si)
            self.bodies[r].force_accum = Vec3()
            self.bodies[r].torque_accum = Vec3()

        # Return persisted workspaces back onto `self` (O(1) pointer move)
        self.solver_bodies = sbodies^
        self._step_raw_manifolds = raw_manifolds^
        self._step_row_to_solver = row_to_solver^
        self._step_awake_slots = awake_slots^
        self._step_graph_keys = graph_keys^
        self._step_graph_ra = graph_ra^
        self._step_graph_rb = graph_rb^
        self._step_j_rows = j_rows^
        self._step_s6_indices = s6_indices^
        self._step_s6_sa = s6_sa^
        self._step_s6_sb = s6_sb^
        self._step_ccd_pos_scale = ccd_pos_scale^
        self._step_ccd_grav_done = ccd_grav_done^

        # 9b. Sync post-solve body poses & velocities back to M2a subsystems
        if len(self.vehicles) > 0 or len(self.aero_bodies) > 0 or len(self.ragdolls) > 0:
            self._sync_m2_post_solve(step_dt)

        # 10. Persist solved impulses to ContactCache and record PairTouch for events
        var manifold_touched = List[Bool](length=len(solver_manifolds), fill=False)
        for mi in range(len(solver_manifolds)):
            ref sm = solver_manifolds[mi]
            var cache_a = min(self.bodies[sm.a].id, sm.other) if sm.b_moves else self.bodies[sm.a].id
            var cache_b = max(self.bodies[sm.a].id, sm.other) if sm.b_moves else sm.other
            var max_spd = Float32(0.0)
            var sum_imp = Float32(0.0)
            var has_pen = False
            var best_pt = sm.points[0].point if len(sm.points) > 0 else self.bodies[sm.a].pos
            for pi in range(len(sm.points)):
                ref scp = sm.points[pi]
                self.cache.store(cache_a, cache_b, scp.feature, scp.normal_impulse, scp.tangent_impulse)
                sum_imp += scp.total_impulse
                if scp.depth >= Float32(0.0):
                    has_pen = True
                if scp.speed >= max_spd:
                    max_spd = scp.speed
                    best_pt = scp.point
            if has_pen or sum_imp > Float32(0.0):
                manifold_touched[mi] = True
                self.cache.touch(cache_a, cache_b, max_spd, sum_imp, best_pt, sm.normal)

        var sleeping_ids = List[Int]()
        for i in range(n_rows):
            if self.bodies[i].active and not self.bodies[i].is_static and not self.bodies[i].awake:
                sleeping_ids.append(self.bodies[i].id)
        self.cache.keep_resting(sleeping_ids)
        self.cache.end_tick(self.events)

        # 11. Emit joint break events and collect island links (dynamic-dynamic only!)
        var body_ids = List[Int](capacity=n_rows)
        for i in range(n_rows):
            body_ids.append(self.bodies[i].id if self.bodies[i].active and not self.bodies[i].is_static else NO_ISLAND)

        var fractured_labels = List[Int]()
        for bi in range(len(solve_res.broken_joints)):
            var ji = solve_res.broken_joints[bi]
            var j = self.joints[ji]
            var slot_b = self.find_slot_by_id(j.body_b)
            var break_pt = Vec3()
            if slot_b >= 0:
                break_pt = self.bodies[slot_b].world_com() + rotate_vec(self.bodies[slot_b].inertia_world_rot(), j.local_b)
                self.wake(slot_b)
                if slot_b < len(self.islands.label) and self.islands.label[slot_b] != NO_ISLAND:
                    fractured_labels.append(self.islands.label[slot_b])
            var slot_a = self.find_slot_by_id(j.body_a) if j.body_a != JOINT_WORLD else -1
            if slot_a >= 0:
                self.wake(slot_a)
            self.events.append(PhysicsEvent(EVENT_JOINT_BREAK, j.id, j.body_b, break_pt))
        self.last_solve_result = solve_res^

        for bi in range(len(broken_s6)):
            var s6i = broken_s6[bi]
            var j6 = self.six_dof_joints[s6i]
            var slot_b = self.find_slot_by_id(j6.body_b)
            var break_pt = Vec3()
            if slot_b >= 0:
                break_pt = self.bodies[slot_b].world_com() + rotate_vec(self.bodies[slot_b].inertia_world_rot(), j6.local_anchor_b)
                self.wake(slot_b)
                if slot_b < len(self.islands.label) and self.islands.label[slot_b] != NO_ISLAND:
                    fractured_labels.append(self.islands.label[slot_b])
            var slot_a = self.find_slot_by_id(j6.body_a) if j6.body_a != JOINT_WORLD else -1
            if slot_a >= 0:
                self.wake(slot_a)
            self.events.append(PhysicsEvent(EVENT_JOINT_BREAK, j6.id, j6.body_b, break_pt))

        var link_a = List[Int]()
        var link_b = List[Int]()
        var link_ra = List[Int]()
        var link_rb = List[Int]()
        for mi in range(len(solver_manifolds)):
            if not manifold_touched[mi]:
                continue
            ref sm = solver_manifolds[mi]
            if sm.b_moves and sm.b >= 0 and not self.bodies[sm.a].is_static and not self.bodies[sm.b].is_static:
                var id0 = self.bodies[sm.a].id
                var id1 = self.bodies[sm.b].id
                if id0 < id1:
                    link_a.append(id0); link_b.append(id1); link_ra.append(sm.a); link_rb.append(sm.b)
                else:
                    link_a.append(id1); link_b.append(id0); link_ra.append(sm.b); link_rb.append(sm.a)

        for ji in range(len(self.joints)):
            if self.joints[ji].broken or self.joints[ji].body_a == JOINT_WORLD:
                continue
            var sa = self.find_slot_by_id(self.joints[ji].body_a)
            var sb = self.find_slot_by_id(self.joints[ji].body_b)
            if sa >= 0 and sb >= 0 and not self.bodies[sa].is_static and not self.bodies[sb].is_static:
                var id0 = self.bodies[sa].id
                var id1 = self.bodies[sb].id
                if id0 < id1:
                    link_a.append(id0); link_b.append(id1); link_ra.append(sa); link_rb.append(sb)
                else:
                    link_a.append(id1); link_b.append(id0); link_ra.append(sb); link_rb.append(sa)

        for s6i in range(len(self.six_dof_joints)):
            if self.six_dof_joints[s6i].broken or self.six_dof_joints[s6i].body_a == JOINT_WORLD:
                continue
            var sa = self.find_slot_by_id(self.six_dof_joints[s6i].body_a)
            var sb = self.find_slot_by_id(self.six_dof_joints[s6i].body_b)
            if sa >= 0 and sb >= 0 and not self.bodies[sa].is_static and not self.bodies[sb].is_static:
                var id0 = self.bodies[sa].id
                var id1 = self.bodies[sb].id
                if id0 < id1:
                    link_a.append(id0); link_b.append(id1); link_ra.append(sa); link_rb.append(sb)
                else:
                    link_a.append(id1); link_b.append(id0); link_ra.append(sb); link_rb.append(sa)

        for k in range(len(self.islands.link_a)):
            var sa = self.find_slot_by_id(self.islands.link_a[k])
            var sb = self.find_slot_by_id(self.islands.link_b[k])
            if sa >= 0 and sb >= 0 and not self.bodies[sa].is_static and not self.bodies[sb].is_static and not self.bodies[sa].awake and not self.bodies[sb].awake:
                link_a.append(self.islands.link_a[k])
                link_b.append(self.islands.link_b[k])
                link_ra.append(sa)
                link_rb.append(sb)

        self.islands.update_links(link_a, link_b, link_ra, link_rb, body_ids)
        self._island_index_dirty = True

        for fi in range(len(fractured_labels)):
            var fl = fractured_labels[fi]
            if self.islands.is_pending(fl):
                self.islands.split(fl, body_ids)

        var splits_done = 0
        while splits_done < ISLAND_SPLITS_PER_TICK and len(self.islands.pending) > 0:
            var lbl = self.islands.pending[0]
            self.islands.split(lbl, body_ids)
            splits_done += 1

        # 12. O(N) Island sleep evaluation via per-island open-addressed hash accumulators
        if self.enable_sleeping and n_rows > 0:
            var hcap = 16
            var htarget = (n_rows + len(self.islands.pending)) * 2 + 8
            while hcap < htarget:
                hcap *= 2
            var hmask = hcap - 1
            var isl_keys = List[Int](length=hcap, fill=NO_ISLAND)
            var isl_has_awake = List[Bool](length=hcap, fill=False)
            var isl_ready = List[Bool](length=hcap, fill=True)

            # Pending islands cannot sleep this tick
            for pi in range(len(self.islands.pending)):
                var plbl = self.islands.pending[pi]
                if plbl == NO_ISLAND:
                    continue
                var s = Int(mix64(UInt64(plbl))) & hmask
                while isl_keys[s] != NO_ISLAND and isl_keys[s] != plbl:
                    s = (s + 1) & hmask
                isl_keys[s] = plbl
                isl_ready[s] = False

            var lin_thresh2 = SLEEP_LIN_SPEED * SLEEP_LIN_SPEED
            var ang_thresh2 = SLEEP_ANG_SPEED * SLEEP_ANG_SPEED
            for i in range(n_rows):
                if not self.bodies[i].active or self.bodies[i].is_static:
                    continue
                if self.bodies[i].awake:
                    if not self.bodies[i].can_sleep:
                        self.bodies[i].sleep_ticks = 0
                    else:
                        var v2 = self.bodies[i].linear_vel.length_squared()
                        var w2 = self.bodies[i].angular_vel.length_squared()
                        if v2 <= lin_thresh2 and w2 <= ang_thresh2:
                            self.bodies[i].sleep_ticks += 1
                        else:
                            self.bodies[i].sleep_ticks = 0
                var lbl = self.islands.label[i]
                if lbl == NO_ISLAND:
                    continue
                var s = Int(mix64(UInt64(lbl))) & hmask
                while isl_keys[s] != NO_ISLAND and isl_keys[s] != lbl:
                    s = (s + 1) & hmask
                isl_keys[s] = lbl
                if self.bodies[i].awake:
                    isl_has_awake[s] = True
                if not self.bodies[i].can_sleep or self.bodies[i].sleep_ticks < self.sleep_threshold_ticks:
                    isl_ready[s] = False

            for i in range(n_rows):
                if not self.bodies[i].active or self.bodies[i].is_static:
                    continue
                var lbl = self.islands.label[i]
                if lbl == NO_ISLAND:
                    continue
                var s = Int(mix64(UInt64(lbl))) & hmask
                while isl_keys[s] != NO_ISLAND and isl_keys[s] != lbl:
                    s = (s + 1) & hmask
                if isl_keys[s] == lbl and isl_has_awake[s] and isl_ready[s]:
                    self.bodies[i].awake = False
                    self.bodies[i].linear_vel = Vec3()
                    self.bodies[i].angular_vel = Vec3()
                    self.events.append(PhysicsEvent(EVENT_SLEEP, self.bodies[i].id, 0))

        self._step_solver_manifolds = solver_manifolds^
        self._step_broken_s6 = broken_s6^

        # 13. Refresh sole unified `split_broadphase` to post-integration tight bounds for scene queries
        if self._step_bp_result.cells > 0:
            self._refit_broadphase()
        elif killed_any or len(self._step_awake_slots) > 0 or (len(self.split_broadphase.static_nodes8) == 0 and len(self.split_broadphase.dynamic_nodes8) == 0):
            self.rebuild_broadphase()
        sort_events(self.events)

    # =========================================================================
    # Bit-Exact Rollback & Play-In-Editor Snapshot Serialization
    # =========================================================================

    def _geometry_digest(self, mesh_count: Int, field_count: Int) -> UInt64:
        """Hash external collision geometry in slot order, excluding derived acceleration trees."""
        var h = _geometry_word(UInt64(0xcbf29ce484222325), UInt64(mesh_count))
        for i in range(mesh_count):
            ref mesh = self.meshes[i]
            h = _geometry_word(h, UInt64(len(mesh.triangles)))
            for tri in mesh.triangles:
                h = _geometry_vec(h, tri.v0)
                h = _geometry_vec(h, tri.v1)
                h = _geometry_vec(h, tri.v2)
                h = _geometry_vec(h, tri.normal)
                h = _geometry_word(h, UInt64(tri.active_edges))
                h = _geometry_word(h, UInt64(tri.material_id))
        h = _geometry_word(h, UInt64(field_count))
        for i in range(field_count):
            ref hf = self.heightfields[i]
            h = _geometry_word(h, UInt64(hf.nx))
            h = _geometry_word(h, UInt64(hf.nz))
            h = _geometry_vec(h, hf.origin)
            h = _geometry_word(h, UInt64(float32_bits(hf.cell_size)))
            h = _geometry_word(h, UInt64(float32_bits(hf.min_y)))
            h = _geometry_word(h, UInt64(float32_bits(hf.max_y)))
            h = _geometry_word(h, UInt64(float32_bits(hf.y_scale)))
            h = _geometry_word(h, UInt64(hf.material_id))
            h = _geometry_word(h, UInt64(len(hf.heights_u16)))
            for height in hf.heights_u16:
                h = _geometry_word(h, UInt64(height))
        return h

    def serialize(self, mut w: BlobWriter):
        """Writes 100% of dynamic `PhysicsWorld` state (`bodies`, `sleep_ticks`, `joints`,
        `six_dof_joints`, `cache`, `graph`, `islands`, `sensors`, `triggers`, `force_world`,
        `settings`, `hulls`, `compounds`) as an IEEE-754 bit-exact versioned `'PHYW'` blob."""
        w.begin(WORLD_BLOB_TAG, WORLD_BLOB_VERSION)
        var mesh_count = 0
        var field_count = 0
        if len(self.meshes) > 0 or len(self.heightfields) > 0:
            for b in self.bodies:
                if b.shape == BODY_SHAPE_MESH_BVH8:
                    mesh_count = max(mesh_count, b.shape_index + 1)
                elif b.shape == BODY_SHAPE_HEIGHTFIELD:
                    field_count = max(field_count, b.shape_index + 1)
        mesh_count = min(mesh_count, len(self.meshes))
        field_count = min(field_count, len(self.heightfields))
        w.integer(mesh_count)
        w.integer(field_count)
        w.u64(self._geometry_digest(mesh_count, field_count))

        # 1. World scalars & SolverSettings
        w.f32(self.gravity)
        w.boolean(self.water_enabled)
        w.f32(self.water_level)
        w.boolean(self.water_use_waves)
        w.f32(self.fluid_density)
        w.boolean(self.enable_sleeping)
        w.integer(self.sleep_threshold_ticks)
        w.f32(self.time_s)
        w.integer(self.tick)
        w.integer(self.next_body_id)
        w.integer(self.next_joint_id)
        w.integer(self.next_trigger_id)

        w.integer(self.settings.substeps)
        w.f32(self.settings.contact_hertz)
        w.f32(self.settings.damping_ratio)
        w.f32(self.settings.push_max_speed)
        w.f32(self.settings.restitution_threshold)
        w.f32(self.settings.max_speed)
        w.boolean(self.settings.warm_starting)
        w.boolean(self.settings.relax)
        w.f32(self.settings.rolling_resistance)
        w.boolean(self.settings.force_serial)

        # 2. ConvexHulls & CompoundShapes
        w.integer(len(self.hulls))
        for hi in range(len(self.hulls)):
            ref h = self.hulls[hi]
            w.integer(len(h.vertices))
            for vi in range(len(h.vertices)):
                w.vec3(h.vertices[vi])
            w.integer(len(h.indices))
            for ii in range(len(h.indices)):
                w.integer(Int(h.indices[ii]))

        w.integer(len(self.compounds))
        for ci in range(len(self.compounds)):
            self.compounds[ci].serialize(w)

        # 3. RigidBodies (100% of fields)
        w.integer(len(self.bodies))
        for bi in range(len(self.bodies)):
            ref b = self.bodies[bi]
            w.integer(b.id)
            w.integer(b.shape)
            w.integer(b.shape_index)
            w.u8(b.motion_mode)
            w.f32(b.radius)
            w.f32(b.half_height)
            w.vec3(b.half_extents)
            w.vec3(b.pos)
            w.quat(b.rot)
            w.vec3(b.linear_vel)
            w.vec3(b.angular_vel)
            w.f32(b.mass)
            w.f32(b.inv_mass)
            w.vec3(b.local_inertia)
            w.f32(b.friction)
            w.f32(b.restitution)
            w.f32(b.rolling_resistance)
            w.f32(b.linear_damping)
            w.f32(b.angular_damping)
            w.f32(b.gravity_scale)
            w.u32(b.filter.category)
            w.u32(b.filter.mask)
            w.integer(b.filter.group)
            w.boolean(b.is_static)
            w.boolean(b.active)
            w.boolean(b.awake)
            w.boolean(b.can_sleep)
            w.integer(b.sleep_ticks)
            w.boolean(b.in_water)
            w.integer(b.water_volume_id)
            w.integer(b.material)
            w.boolean(b.enable_ccd)
            w.f32(b.wind_area_over_mass)
            w.vec3(b.force_accum)
            w.vec3(b.torque_accum)
            w.vec3(b.local_com)
            w.quat(b.inertia_rot)

        # 4. Joints & SixDofMotorJoints
        w.integer(len(self.joints))
        for ji in range(len(self.joints)):
            self.joints[ji].serialize(w)

        w.integer(len(self.six_dof_joints))
        for s6i in range(len(self.six_dof_joints)):
            self.six_dof_joints[s6i].serialize(w)

        # 5. Sensors & TriggerVolumes + persisted overlap state
        w.integer(len(self.sensors))
        for si in range(len(self.sensors)):
            ref s = self.sensors[si]
            w.integer(s.id)
            w.vec3(s.center)
            w.vec3(s.half)
            w.f32(s.radius)
            w.u32(s.filter.category)
            w.u32(s.filter.mask)
            w.integer(s.filter.group)
        w.integer(len(self.sensor_inside_a))
        for k in range(len(self.sensor_inside_a)):
            w.integer(self.sensor_inside_a[k])
            w.integer(self.sensor_inside_b[k])

        w.integer(len(self.triggers))
        for ti in range(len(self.triggers)):
            ref tv = self.triggers[ti]
            w.integer(tv.id)
            w.integer(tv.shape)
            w.vec3(tv.pos)
            w.quat(tv.rot)
            w.vec3(tv.half_extents)
            w.f32(tv.radius)
            w.f32(tv.half_height)
            w.u32(tv.filter.category)
            w.u32(tv.filter.mask)
            w.integer(tv.filter.group)
            w.boolean(tv.active)
        w.integer(len(self.trigger_inside_a))
        for k in range(len(self.trigger_inside_a)):
            w.integer(self.trigger_inside_a[k])
            w.integer(self.trigger_inside_b[k])

        # 6. ContactCache, IslandSet, ConstraintGraph & ForceWorld
        self.cache.serialize(w)
        self.islands.serialize(w)
        w.integer(self.islands.splits)
        w.integer(self.islands.merges)
        self.graph.serialize(w)
        w.integer(self.graph.overflow)
        w.integer(self.graph.used)
        self.force_world.write(w)

        # 7. M2a unified tables (WORLD_BLOB_VERSION >= 2): vehicles, aero_bodies, ragdolls
        w.integer(len(self.vehicles))
        for vi in range(len(self.vehicles)):
            ref wv = self.vehicles[vi]
            w.integer(wv.body_id)
            w.u32(wv.wheel_filter.category)
            w.u32(wv.wheel_filter.mask)
            w.integer(wv.wheel_filter.group)
            w.boolean(wv.active)
            wv.chassis.serialize(w)

        w.integer(len(self.aero_bodies))
        for ai in range(len(self.aero_bodies)):
            ref ae = self.aero_bodies[ai]
            w.integer(ae.body_id)
            w.boolean(ae.active)
            ae.state.serialize(w)
            ae.config.serialize(w)
            ae.controls.serialize(w)

        w.integer(len(self.ragdolls))
        for ri in range(len(self.ragdolls)):
            ref hr = self.ragdolls[ri]
            hr.rag.serialize(w)
            w.integer(len(hr.limb_body_ids))
            for k in range(len(hr.limb_body_ids)):
                w.integer(hr.limb_body_ids[k])
            w.integer(len(hr.limb_align_quats))
            for k in range(len(hr.limb_align_quats)):
                w.quat(hr.limb_align_quats[k])
            w.integer(len(hr.joint_indices))
            for k in range(len(hr.joint_indices)):
                w.integer(hr.joint_indices[k])
            w.integer(len(hr.axis_align_quats))
            for k in range(len(hr.axis_align_quats)):
                w.quat(hr.axis_align_quats[k])
            w.integer(hr.filter_group)

        # 8. KCC trigger proxies (WORLD_BLOB_VERSION >= 3)
        w.integer(len(self.kcc_proxies))
        for ki in range(len(self.kcc_proxies)):
            ref kp = self.kcc_proxies[ki]
            w.integer(kp.id)
            w.vec3(kp.pos)
            w.vec3(kp.up)
            w.f32(kp.radius)
            w.f32(kp.half_height)
            w.u32(kp.filter.category)
            w.u32(kp.filter.mask)
            w.integer(kp.filter.group)
            w.boolean(kp.active)
            w.u64(kp.owner_key)

        # 9. Featherstone articulations (WORLD_BLOB_VERSION >= 6)
        w.integer(len(self.articulations))
        for ai in range(len(self.articulations)):
            self.articulations[ai].serialize(w)

        # 10. Canonical tearable XPBD cloths, ropes, and Neo-Hookean TetMeshes (WORLD_BLOB_VERSION >= 7)
        w.integer(len(self.tear_cloths))
        for ci in range(len(self.tear_cloths)):
            self.tear_cloths[ci].serialize(w)
        w.integer(len(self.tear_ropes))
        for ri in range(len(self.tear_ropes)):
            self.tear_ropes[ri].serialize(w)
        w.integer(len(self.tet_meshes))
        for ti in range(len(self.tet_meshes)):
            self.tet_meshes[ti].serialize(w)

        # 11. Deterministic GJK support-hint cache & Featherstone warm-start caches (WORLD_BLOB_VERSION >= 8) (#038/#040)
        var hint_keys = List[Int](capacity=len(self._gjk_hints))
        var hint_vals = List[Int](capacity=len(self._gjk_hints))
        for kv in self._gjk_hints.items():
            hint_keys.append(kv.key)
            hint_vals.append(kv.value)
        var hint_order = stable_order(hint_keys)
        w.integer(len(hint_order))
        for hi in range(len(hint_order)):
            var idx = hint_order[hi]
            w.integer(hint_keys[idx])
            w.integer(hint_vals[idx])

        w.integer(len(self._artic_workspaces))
        for wi in range(len(self._artic_workspaces)):
            ref ws = self._artic_workspaces[wi]
            var n_w = min(len(ws.warm_prev_keys), len(ws.warm_prev_imp))
            w.integer(n_w)
            for k in range(n_w):
                w.integer(ws.warm_prev_keys[k])
                w.u64(bitcast[DType.uint64](ws.warm_prev_imp[k].x))
                w.u64(bitcast[DType.uint64](ws.warm_prev_imp[k].y))
                w.u64(bitcast[DType.uint64](ws.warm_prev_imp[k].z))

        # 12. Phase 2 pairwise articulation-vs-articulation warm-start cache (WORLD_BLOB_VERSION >= 9) (#040)
        var n_pw = min(len(self._artic_pair_ws.warm_prev_keys), len(self._artic_pair_ws.warm_prev_imp))
        w.integer(n_pw)
        for k in range(n_pw):
            w.integer(self._artic_pair_ws.warm_prev_keys[k])
            w.u64(bitcast[DType.uint64](self._artic_pair_ws.warm_prev_imp[k].x))
            w.u64(bitcast[DType.uint64](self._artic_pair_ws.warm_prev_imp[k].y))
            w.u64(bitcast[DType.uint64](self._artic_pair_ws.warm_prev_imp[k].z))

        # 13. ShallowWaterGrid + TriggerVolume motion_mode (WORLD_BLOB_VERSION >= 10)
        w.boolean(self.shallow_water_enabled)
        if self.shallow_water_enabled:
            w.integer(self.shallow_water.nx)
            w.integer(self.shallow_water.nz)
            w.f32(self.shallow_water.cell_size)
            w.f32(self.shallow_water.origin_x)
            w.f32(self.shallow_water.origin_z)
            w.f32(self.shallow_water.base_level)
            w.f32(self.shallow_water.gravity)
            w.f32(self.shallow_water.damping)
            w.integer(self.shallow_water.steps_run)
            var sw_cells = self.shallow_water.nx * self.shallow_water.nz
            for ci in range(sw_cells):
                w.f32(self.shallow_water.bed[ci] if ci < len(self.shallow_water.bed) else Float32(0.0))
                w.f32(self.shallow_water.depth[ci] if ci < len(self.shallow_water.depth) else Float32(0.0))
                w.f32(self.shallow_water.vel_x[ci] if ci < len(self.shallow_water.vel_x) else Float32(0.0))
                w.f32(self.shallow_water.vel_z[ci] if ci < len(self.shallow_water.vel_z) else Float32(0.0))
        w.integer(len(self.triggers))
        for ti in range(len(self.triggers)):
            w.u8(self.triggers[ti].motion_mode)

        w.end()

    def deserialize(mut self, mut r: BlobReader) raises:
        """Restores 100% of dynamic `PhysicsWorld` state from a `'PHYW'` snapshot blob."""
        var ver = r.enter(WORLD_BLOB_TAG, WORLD_BLOB_VERSION)
        var mesh_count = len(self.meshes)
        var field_count = len(self.heightfields)
        if ver >= 4:
            mesh_count = r.integer()
            field_count = r.integer()
            var digest = r.u64()
            if (
                r.failed or mesh_count < 0 or mesh_count > len(self.meshes)
                or field_count < 0 or field_count > len(self.heightfields)
                or digest != self._geometry_digest(mesh_count, field_count)
            ):
                raise Error("physics world blob: external collision geometry mismatch")

        self.gravity = r.f32()
        self.water_enabled = r.boolean()
        self.water_level = r.f32()
        self.water_use_waves = r.boolean()
        self.fluid_density = r.f32()
        self.enable_sleeping = r.boolean()
        self.sleep_threshold_ticks = r.integer()
        self.time_s = r.f32()
        self.tick = r.integer()
        self.next_body_id = r.integer()
        self.next_joint_id = r.integer()
        self.next_trigger_id = r.integer()

        self.settings.substeps = max(1, min(64, r.integer()))
        self.settings.contact_hertz = r.f32()
        self.settings.damping_ratio = r.f32()
        self.settings.push_max_speed = r.f32()
        self.settings.restitution_threshold = r.f32()
        self.settings.max_speed = r.f32()
        self.settings.warm_starting = r.boolean()
        self.settings.relax = r.boolean()
        self.settings.rolling_resistance = r.f32()
        self.settings.force_serial = r.boolean()

        var n_hulls = r.integer()
        if r.failed or n_hulls < 0 or n_hulls > (1 << 16) or n_hulls > max(0, r.limit() - r.offset) // 16:
            raise Error("physics world blob: invalid hull count")
        self.hulls.clear()
        for _ in range(n_hulls):
            var nv = r.integer()
            if r.failed or nv < 0 or nv > (1 << 20) or nv > max(0, r.limit() - r.offset) // 12:
                raise Error("physics world blob: invalid hull vertex count")
            var verts = List[Vec3](capacity=nv)
            for _ in range(nv):
                verts.append(r.vec3())
            var ni = r.integer()
            if r.failed or ni < 0 or ni > (1 << 20) or ni > max(0, r.limit() - r.offset) // 8:
                raise Error("physics world blob: invalid hull index count")
            var idxs = List[Int32](capacity=ni)
            for _ in range(ni):
                var idx = r.integer()
                if r.failed or idx < 0 or idx >= nv:
                    raise Error("physics world blob: invalid hull vertex index")
                idxs.append(Int32(idx))
            self.hulls.append(ConvexHull(verts, idxs))

        var n_cmp = r.integer()
        if n_cmp < 0 or n_cmp > (1 << 16) or n_cmp > max(0, r.limit() - r.offset) // 16:
            raise Error("physics world blob: invalid compound count")
        self.compounds.clear()
        for _ in range(n_cmp):
            self.compounds.append(CompoundShape.deserialize(r))

        var n_bodies = r.integer()
        if n_bodies < 0 or n_bodies > (1 << 20) or n_bodies > max(0, r.limit() - r.offset) // 100:
            raise Error("physics world blob: invalid body count")
        self.bodies.clear()
        self.bodies.reserve(n_bodies)
        for _ in range(n_bodies):
            var b = RigidBody()
            b.id = r.integer()
            b.shape = r.integer()
            b.shape_index = r.integer()
            b.motion_mode = r.u8()
            b.radius = r.f32()
            b.half_height = r.f32()
            b.half_extents = r.vec3()
            b.pos = r.vec3()
            b.rot = r.quat()
            b.linear_vel = r.vec3()
            b.angular_vel = r.vec3()
            b.mass = r.f32()
            b.inv_mass = r.f32()
            b.local_inertia = r.vec3()
            b.friction = r.f32()
            b.restitution = r.f32()
            b.rolling_resistance = r.f32()
            b.linear_damping = r.f32()
            b.angular_damping = r.f32()
            b.gravity_scale = r.f32()
            var f_cat = r.u32()
            var f_mask = r.u32()
            var f_grp = r.integer()
            b.filter = CollisionFilter(f_cat, f_mask, f_grp)
            b.is_static = r.boolean()
            b.active = r.boolean()
            b.awake = r.boolean()
            b.can_sleep = r.boolean()
            b.sleep_ticks = r.integer()
            b.in_water = r.boolean()
            b.water_volume_id = r.integer()
            b.material = r.integer()
            b.enable_ccd = r.boolean()
            b.wind_area_over_mass = r.f32()
            b.force_accum = r.vec3()
            b.torque_accum = r.vec3()
            if ver >= 5:
                b.local_com = r.vec3()
                b.inertia_rot = r.quat()
            if r.failed or b.shape < 0 or b.shape > BODY_SHAPE_COMPOUND:
                raise Error("physics world blob: invalid body shape")
            if b.shape == BODY_SHAPE_CONVEX_HULL and (b.shape_index < 0 or b.shape_index >= len(self.hulls)):
                raise Error("physics world blob: convex hull shape_index out of bounds")
            if b.shape == BODY_SHAPE_MESH_BVH8 and (b.shape_index < 0 or b.shape_index >= mesh_count):
                raise Error("physics world blob: mesh shape_index out of bounds")
            if b.shape == BODY_SHAPE_HEIGHTFIELD and (b.shape_index < 0 or b.shape_index >= field_count):
                raise Error("physics world blob: heightfield shape_index out of bounds")
            if b.shape == BODY_SHAPE_COMPOUND and (b.shape_index < 0 or b.shape_index >= len(self.compounds)):
                raise Error("physics world blob: compound shape_index out of bounds")
            # PHYW v3 used default sphere bounds for external geometry.
            # Recompute them from the resident colliders after validating the slots.
            if ver <= 3:
                if b.shape == BODY_SHAPE_MESH_BVH8:
                    Self._set_mesh_bounds(b, self.meshes[b.shape_index])
                elif b.shape == BODY_SHAPE_HEIGHTFIELD:
                    Self._set_heightfield_bounds(b, self.heightfields[b.shape_index])
            self.bodies.append(b^)

        var n_joints = r.integer()
        if n_joints < 0 or n_joints > (1 << 20) or n_joints > max(0, r.limit() - r.offset) // 12:
            raise Error("physics world blob: invalid joint count")
        self.joints.clear()
        var j_ver = 4 if ver >= 9 else (3 if ver >= 6 else 2)
        for _ in range(n_joints):
            self.joints.append(Joint.deserialize(r, j_ver))

        var n_s6 = r.integer()
        if n_s6 < 0 or n_s6 > (1 << 16) or n_s6 > max(0, r.limit() - r.offset) // 12:
            raise Error("physics world blob: invalid six-dof joint count")
        self.six_dof_joints.clear()
        for _ in range(n_s6):
            self.six_dof_joints.append(SixDofMotorJoint.deserialize(r))

        var n_sens = r.integer()
        if n_sens < 0 or n_sens > (1 << 16) or n_sens > max(0, r.limit() - r.offset) // 52:
            raise Error("physics world blob: invalid sensor count")
        self.sensors.clear()
        for _ in range(n_sens):
            var s_id = r.integer()
            var s_c = r.vec3()
            var s_h = r.vec3()
            var s_rad = r.f32()
            var s_cat = r.u32()
            var s_mask = r.u32()
            var s_grp = r.integer()
            self.sensors.append(Sensor(s_id, s_c, s_h, s_rad, CollisionFilter(s_cat, s_mask, s_grp)))

        var n_sin = r.integer()
        if n_sin < 0 or n_sin > (1 << 20) or n_sin > max(0, r.limit() - r.offset) // 16:
            raise Error("physics world blob: invalid sensor_inside count")
        self.sensor_inside_a.clear()
        self.sensor_inside_b.clear()
        for _ in range(n_sin):
            self.sensor_inside_a.append(r.integer())
            self.sensor_inside_b.append(r.integer())

        var n_trig = r.integer()
        if n_trig < 0 or n_trig > (1 << 16) or n_trig > max(0, r.limit() - r.offset) // 81:
            raise Error("physics world blob: invalid trigger count")
        self.triggers.clear()
        for _ in range(n_trig):
            var tv_id = r.integer()
            var tv_sh = r.integer()
            var tv_p = r.vec3()
            var tv_q = r.quat()
            var tv_he = r.vec3()
            var tv_rad = r.f32()
            var tv_hh = r.f32()
            var tv_cat = r.u32()
            var tv_mask = r.u32()
            var tv_grp = r.integer()
            var tv_act = r.boolean()
            self.triggers.append(
                TriggerVolume(tv_id, tv_sh, tv_p, tv_q, tv_he, tv_rad, tv_hh, CollisionFilter(tv_cat, tv_mask, tv_grp), tv_act)
            )

        var n_tin = r.integer()
        if n_tin < 0 or n_tin > (1 << 20) or n_tin > max(0, r.limit() - r.offset) // 16:
            raise Error("physics world blob: invalid trigger_inside count")
        self.trigger_inside_a.clear()
        self.trigger_inside_b.clear()
        for _ in range(n_tin):
            self.trigger_inside_a.append(r.integer())
            self.trigger_inside_b.append(r.integer())
        self.trigger_events.clear()
        self.events.clear()

        self.cache.deserialize(r)
        self.islands.deserialize(r)
        self.islands.ensure_rows(len(self.bodies))
        self._island_index_dirty = True
        self._bp_topology_dirty = True
        self.islands.splits = r.integer()
        self.islands.merges = r.integer()
        self.graph.deserialize(r)
        self.graph.overflow = r.integer()
        self.graph.used = r.integer()
        self.force_world.read(r)
        self.force_world.tick = self.tick

        self.vehicles.clear()
        self.aero_bodies.clear()
        self.ragdolls.clear()
        self.kcc_proxies.clear()
        self.tear_cloths.clear()
        self.tear_ropes.clear()
        self.tet_meshes.clear()

        if ver >= 2:
            var n_veh = r.integer()
            if n_veh < 0 or n_veh > (1 << 16) or n_veh > max(0, r.limit() - r.offset) // 32:
                raise Error("physics world blob: invalid vehicle count")
            for _ in range(n_veh):
                var v_bid = r.integer()
                var wf_cat = r.u32()
                var wf_mask = r.u32()
                var wf_grp = r.integer()
                var v_act = r.boolean()
                var ch = VehicleChassis()
                ch.deserialize(r)
                self.vehicles.append(
                    WorldVehicle(ch^, v_bid, CollisionFilter(wf_cat, wf_mask, wf_grp), v_act)
                )

            var n_aero = r.integer()
            if n_aero < 0 or n_aero > (1 << 16) or n_aero > max(0, r.limit() - r.offset) // 32:
                raise Error("physics world blob: invalid aero count")
            for _ in range(n_aero):
                var a_bid = r.integer()
                var a_act = r.boolean()
                var a_st = Aero6DofState()
                var a_cfg = Aero6DofConfig()
                var a_ctrl = Aero6DofControls()
                a_st.deserialize(r)
                a_cfg.deserialize(r)
                a_ctrl.deserialize(r)
                self.aero_bodies.append(AeroBodyEntry(a_bid, a_st, a_cfg, a_ctrl, a_act))

            if ver < 7:
                var legacy_c = r.integer()
                var legacy_m = r.integer()
                if r.failed or legacy_c != 0 or legacy_m != 0:
                    raise Error("physics world blob: legacy v2..v6 cloth/rope entries unsupported in v7")

            var n_rag = r.integer()
            if n_rag < 0 or n_rag > (1 << 16) or n_rag > max(0, r.limit() - r.offset) // 32:
                raise Error("physics world blob: invalid ragdoll count")
            for _ in range(n_rag):
                var rag = ArticulatedRagdoll()
                rag.deserialize(r)
                var hr = _HostedRagdoll(rag^)
                var n_bids = r.integer()
                var n_limbs = len(hr.rag.limbs)
                if r.failed or n_bids < 0 or n_bids > 4096 or n_bids > max(0, r.limit() - r.offset) // 8 or n_bids != n_limbs:
                    raise Error("physics world blob: invalid ragdoll limb_body_ids count")
                for _ in range(n_bids):
                    var bid = r.integer()
                    if r.failed or bid < 0:
                        raise Error("physics world blob: invalid ragdoll limb body id")
                    hr.limb_body_ids.append(bid)
                var n_lq = r.integer()
                if r.failed or n_lq < 0 or n_lq > 4096 or n_lq > max(0, r.limit() - r.offset) // 16 or n_lq != n_limbs:
                    raise Error("physics world blob: invalid ragdoll limb_align_quats count")
                for _ in range(n_lq):
                    hr.limb_align_quats.append(r.quat())
                var n_ji = r.integer()
                if r.failed or n_ji < 0 or n_ji > 4096 or n_ji > max(0, r.limit() - r.offset) // 8 or n_ji != n_limbs:
                    raise Error("physics world blob: invalid ragdoll joint_indices count")
                for _ in range(n_ji):
                    var ji = r.integer()
                    if r.failed or ji < -1 or ji >= len(self.six_dof_joints):
                        raise Error("physics world blob: invalid ragdoll joint index")
                    hr.joint_indices.append(ji)
                var n_aq = r.integer()
                if r.failed or n_aq < 0 or n_aq > 4096 or n_aq > max(0, r.limit() - r.offset) // 16 or n_aq != n_limbs:
                    raise Error("physics world blob: invalid ragdoll axis_align_quats count")
                for _ in range(n_aq):
                    hr.axis_align_quats.append(r.quat())
                hr.filter_group = r.integer()
                self.ragdolls.append(hr^)

        if ver >= 3:
            var n_kcc = r.integer()
            if r.failed or n_kcc < 0 or n_kcc > (1 << 16) or n_kcc > max(0, r.limit() - r.offset) // 64:
                raise Error("physics world blob: invalid kcc_proxy count")
            for _ in range(n_kcc):
                var kp_id = r.integer()
                var kp_pos = r.vec3()
                var kp_up = r.vec3()
                var kp_rad = r.f32()
                var kp_hh = r.f32()
                var kp_fc = r.u32()
                var kp_fm = r.u32()
                var kp_fg = r.integer()
                var kp_act = r.boolean()
                var kp_own = r.u64()
                self.kcc_proxies.append(
                    KccTriggerProxy(
                        kp_id, kp_pos, kp_up, kp_rad, kp_hh,
                        CollisionFilter(kp_fc, kp_fm, kp_fg), kp_act, kp_own,
                    )
                )

        self.articulations.clear()
        if ver >= 6:
            var n_art = r.integer()
            if r.failed or n_art < 0 or n_art > (1 << 14):
                raise Error("physics world blob: invalid articulation count")
            for _ in range(n_art):
                self.articulations.append(FeatherstoneArticulation.deserialize(r))

        if ver >= 7:
            var n_tc = r.integer()
            if r.failed or n_tc < 0 or n_tc > (1 << 14):
                raise Error("physics world blob: invalid tearable cloth count")
            for _ in range(n_tc):
                self.tear_cloths.append(TearableCloth.deserialize(r))
            var n_tr = r.integer()
            if r.failed or n_tr < 0 or n_tr > (1 << 14):
                raise Error("physics world blob: invalid tearable rope count")
            for _ in range(n_tr):
                self.tear_ropes.append(TearableGrappleRope.deserialize(r))
            var n_tm = r.integer()
            if r.failed or n_tm < 0 or n_tm > (1 << 14):
                raise Error("physics world blob: invalid tet mesh count")
            for _ in range(n_tm):
                self.tet_meshes.append(TetMesh.deserialize(r))

        self._gjk_hints.clear()
        for wi in range(len(self._artic_workspaces)):
            self._artic_workspaces[wi].clear_warm_cache()
        self._artic_pair_ws.clear_warm_cache()
        if ver >= 8:
            var n_hints = r.integer()
            if r.failed or n_hints < 0 or n_hints > (1 << 16):
                raise Error("physics world blob: invalid gjk_hints count")
            for _ in range(n_hints):
                var hk = r.integer()
                var hv = r.integer()
                self._gjk_hints[hk] = hv
            var n_ws = r.integer()
            if r.failed or n_ws < 0 or n_ws > (1 << 14):
                raise Error("physics world blob: invalid articulation workspace count")
            while len(self._artic_workspaces) < n_ws:
                self._artic_workspaces.append(FeatherstoneWorkspace())
            for wi in range(n_ws):
                var n_we = r.integer()
                if r.failed or n_we < 0 or n_we > (1 << 14):
                    raise Error("physics world blob: invalid articulation warm-cache count")
                for _ in range(n_we):
                    var wk = r.integer()
                    var wx = bitcast[DType.float64](r.u64())
                    var wy = bitcast[DType.float64](r.u64())
                    var wz = bitcast[DType.float64](r.u64())
                    self._artic_workspaces[wi].warm_prev_keys.append(wk)
                    self._artic_workspaces[wi].warm_prev_imp.append(Vec3d(wx, wy, wz))
        if ver >= 9:
            var n_pw = r.integer()
            if r.failed or n_pw < 0 or n_pw > (1 << 14):
                raise Error("physics world blob: invalid articulation pair warm-cache count")
            for _ in range(n_pw):
                var wk = r.integer()
                var wx = bitcast[DType.float64](r.u64())
                var wy = bitcast[DType.float64](r.u64())
                var wz = bitcast[DType.float64](r.u64())
                self._artic_pair_ws.warm_prev_keys.append(wk)
                self._artic_pair_ws.warm_prev_imp.append(Vec3d(wx, wy, wz))

        if ver >= 10:
            self.shallow_water_enabled = r.boolean()
            if self.shallow_water_enabled:
                var sw_nx = r.integer()
                var sw_nz = r.integer()
                var sw_cs = r.f32()
                var sw_ox = r.f32()
                var sw_oz = r.f32()
                var sw_bl = r.f32()
                var sw_grav = r.f32()
                var sw_damp = r.f32()
                var sw_steps = r.integer()
                if r.failed or sw_nx < 4 or sw_nz < 4 or sw_nx * sw_nz > (1 << 20):
                    raise Error("physics world blob: invalid shallow_water grid dimensions")
                var sw_grid = ShallowWaterGrid(sw_nx, sw_nz, sw_cs, sw_ox, sw_oz, sw_bl)
                sw_grid.gravity = sw_grav
                sw_grid.damping = sw_damp
                sw_grid.steps_run = sw_steps
                var sw_cells = sw_nx * sw_nz
                if sw_cells > max(0, r.limit() - r.offset) // 16:
                    raise Error("physics world blob: truncated shallow_water cells")
                for ci in range(sw_cells):
                    sw_grid.bed[ci] = r.f32()
                    sw_grid.depth[ci] = r.f32()
                    sw_grid.vel_x[ci] = r.f32()
                    sw_grid.vel_z[ci] = r.f32()
                sw_grid.gpu_dirty = True
                self.shallow_water = sw_grid^
            else:
                self.shallow_water = ShallowWaterGrid(16, 16, 1.0, -8.0, -8.0, 0.0, 3.0)
            var n_tm_modes = r.integer()
            if r.failed or n_tm_modes < 0 or n_tm_modes != len(self.triggers):
                raise Error("physics world blob: invalid trigger motion_mode count")
            for ti in range(n_tm_modes):
                self.triggers[ti].motion_mode = r.u8()
        else:
            self.shallow_water_enabled = False

        r.leave()

        self.invalidate_bp_cache()
        self._rebuild_id_to_slot()
        self.rebuild_broadphase()

    @staticmethod
    @always_inline
    def graph_soft_placeholder() -> Softness:
        return Softness()
