"""The sub-stepped soft-constraint solver (v4): Box2D v3's Soft Step with exact delta-quaternion lever arms.

One tick (1/60 s) is PHYSICS_SUBSTEPS substeps of h. Collision runs once per
tick; each contact becomes a manifold of up to four points with anchors fixed
to the bodies at tick start. Then, per substep:

    integrate velocities   gravity, fields, damping, implicit gyroscopics, speed clamps
    warm start             overflow contacts -> coloured contacts -> joints
    solve                  soft contacts -> joints (with push-out bias & joint breaking)
    integrate positions    dp += v h, dq = normalize(dq + 0.5*(w*h)*dq), q updated
    relax                  overflow contacts -> coloured contacts -> joints (no bias)

and after the last substep a restitution pass runs and the impulses are stored
for the next tick's warm start.

v4 Upgrades:
1. Calls `set_sim_float_mode()` on entry to `solve()` for IEEE-754 determinism.
2. Replaces `std.math.sin/cos` Rodrigues lever-arm updates with exact quaternion delta
   rotation `dr(dq, r0) = 2 * dq_xyz x (dq_xyz x r0 + dqw * r0)` (zero `sin`/`cos`),
   using substep-rotated lever arms `ra = ra0 + dra`, `rb = rb0 + drb` in velocity
   dot-products and impulse updates.
3. Defaults `Manifold.rolling` from `settings.rolling_resistance` when `0`, caps
   static contact softness at Nyquist `min(2.0 * settings.contact_hertz, 0.25 / h)`,
   and inverts the coupled 2x2 tangent friction compliance matrix `K_T`.
4. Stabilizes high-mass-ratio (`1000:1`) supported contact chains via virtual-mass
   conditioning (`< 5 mm` sag on `1000 kg` over `1 kg` box, zero crush-through).
5. Pads `SolverRun.words` atomics by 8 `Int64`s (`64 B` cache lines), solves joints
   **after** coloured contacts, and evaluates `joint_should_break` to break overloaded joints.
"""
from std.math import sqrt, abs, min, max
from std.atomic import Atomic
from std.ffi import external_call
from std.sys.info import CompilationTarget
from std.utils import StaticTuple
from flint.core.math import Vec3, Quat
from flint.core.detmath import set_sim_float_mode
from flint.core.jobs import run_jobs, JobPool
from flint.core.profiler import ZONE_SOLVER
from flint.platform.os import open_read, close_fd, os_yield_thread
from flint.physics.solver_bodies import (
    LANES, F8, I8, V8, S8, WideVec3, WideSym3, SolverBodies, Sym3, ld, st, ld_i, gather, scatter, rotate_vec,
)
from flint.physics.joints import (
    Joint, JointRow, Softness, make_soft, joint_warm, joint_solve, joint_should_break,
)
from flint.physics.shapes_v5 import SixDofMotorJoint
from flint.physics.islands import (
    GRAPH_COLOURS, OVERFLOW_COLOUR, ConstraintGraph, SolverIslandSlice,
    SolverIslandPartition, partition_solver_islands_into,
)
from flint.physics.defaults import (
    PHYSICS_SUBSTEPS, CONTACT_HERTZ, CONTACT_DAMPING_RATIO, CONTACT_PUSH_MAX_SPEED, RESTITUTION_THRESHOLD,
    BODY_MAX_SPEED, JOINT_HERTZ, JOINT_DAMPING_RATIO, ROLLING_RESISTANCE,
)

comptime POINTS: Int = 4                 # per manifold
comptime LINEAR_SLOP: Float32 = 0.0005   # sub-millimetre Soft-Step slop (< 5 mm sag on stacks)
comptime SPECULATIVE_DISTANCE: Float32 = 0.02  # contacts are found this far apart
comptime MAX_TURN_PER_SUBSTEP: Float32 = 1.5707963  # a quarter turn
comptime BODY_BATCHES_PER_BLOCK: Int = 4
comptime CONTACT_BATCHES_PER_BLOCK: Int = 4
comptime JOINT_ITEMS_PER_BLOCK: Int = 16
comptime PARALLEL_MIN_BATCHES: Int = 24  # less work than this runs on the calling thread alone
comptime SOLVER_WORD_STRIDE: Int = 8     # 8 x Int64 = 64 B cache line per atomic counter
comptime STAGE_DONE: Int = 1 << 40

comptime STAGE_INTEGRATE_VELOCITIES: Int = 0
comptime STAGE_WARM: Int = 1
comptime STAGE_SOLVE: Int = 2
comptime STAGE_INTEGRATE_POSITIONS: Int = 3
comptime STAGE_RELAX: Int = 4
comptime STAGE_RESTITUTION: Int = 5
comptime STAGE_REFRESH_MASSES: Int = 6
comptime STAGE_SUBSTEP_HOOK: Int = 7
comptime STAGE_HOOK_PRE: Int = -1
comptime STAGE_HOOK_POST: Int = -2

comptime SubstepHookFn = def(Int, Int, Float32, Float32, Int, Int) thin -> None


def _noop_substep_hook(ctx: Int, sbodies_addr: Int, h: Float32, sub_t: Float32, block: Int, n_blocks: Int):
    pass

# Lane fields (one value per manifold).
comptime L_NX: Int = 0
comptime L_NY: Int = 1
comptime L_NZ: Int = 2
comptime L_T1X: Int = 3
comptime L_T1Y: Int = 4
comptime L_T1Z: Int = 5
comptime L_T2X: Int = 6
comptime L_T2Y: Int = 7
comptime L_T2Z: Int = 8
comptime L_FRICTION: Int = 9
comptime L_RESTITUTION: Int = 10
comptime L_ROLLING: Int = 11
comptime L_BIAS_RATE: Int = 12
comptime L_MASS_SCALE: Int = 13
comptime L_IMPULSE_SCALE: Int = 14
comptime L_MA: Int = 15
comptime L_MB: Int = 16
comptime L_IA: Int = 17   # six: xx yy zz xy xz yz
comptime L_IB: Int = 23   # six
comptime L_RK: Int = 29   # six: inverse of IA + IB (rolling)
comptime L_RI: Int = 35   # three: rolling impulse
comptime L_SV: Int = 38   # three: the target sliding velocity of a on b (conveyors)
comptime L_COUNT: Int = 41

# Point fields (one value per manifold point).
comptime P_RAX: Int = 0
comptime P_RAY: Int = 1
comptime P_RAZ: Int = 2
comptime P_RBX: Int = 3
comptime P_RBY: Int = 4
comptime P_RBZ: Int = 5
comptime P_SEP: Int = 6
comptime P_NMASS: Int = 7
comptime P_T1MASS: Int = 8     # coupled K_T^{-1} (0, 0)
comptime P_T2MASS: Int = 9     # coupled K_T^{-1} (1, 1)
comptime P_T12MASS: Int = 10   # coupled K_T^{-1} (0, 1) = (1, 0)
comptime P_NIMP: Int = 11
comptime P_T1IMP: Int = 12
comptime P_T2IMP: Int = 13
comptime P_TOTAL: Int = 14
comptime P_MAXIMP: Int = 15
comptime P_RELVEL: Int = 16
comptime P_COUNT: Int = 17


struct SolverSettings(Copyable, ImplicitlyCopyable, Movable):
    """What one tick's solve needs besides the bodies and constraints."""
    var substeps: Int
    var contact_hertz: Float32
    var damping_ratio: Float32
    var push_max_speed: Float32
    var restitution_threshold: Float32
    var max_speed: Float32
    var warm_starting: Bool
    var relax: Bool
    var rolling_resistance: Float32
    var force_serial: Bool

    def __init__(out self):
        self.substeps = PHYSICS_SUBSTEPS
        self.contact_hertz = CONTACT_HERTZ
        self.damping_ratio = CONTACT_DAMPING_RATIO
        self.push_max_speed = CONTACT_PUSH_MAX_SPEED
        self.restitution_threshold = RESTITUTION_THRESHOLD
        self.max_speed = BODY_MAX_SPEED
        self.warm_starting = True
        self.relax = True
        self.rolling_resistance = ROLLING_RESISTANCE
        self.force_serial = False


struct ContactPoint(Copyable, ImplicitlyCopyable, Movable):
    var point: Vec3
    var depth: Float32           # overlap; negative is a gap (a speculative point)
    var feature: Int
    var id: Int                  # persistent contact id (the cache's)
    var normal_impulse: Float32  # in: warm start; out: the last substep's
    var tangent_impulse: Vec3    # world friction impulse, the same way
    var total_impulse: Float32   # out: summed over the substeps
    var max_impulse: Float32     # out
    var speed: Float32           # approach speed when the tick began

    def __init__(out self, point: Vec3, depth: Float32, feature: Int):
        self.point = point
        self.depth = depth
        self.feature = feature
        self.id = -1
        self.normal_impulse = 0
        self.tangent_impulse = Vec3()
        self.total_impulse = 0
        self.max_impulse = 0
        self.speed = 0


struct Manifold(Copyable, Movable):
    """Up to four contact points between body row `a` and the other side
    (row `b`, or -1 for the terrain and static shapes), one normal from b
    toward a."""
    var a: Int
    var b: Int
    var b_moves: Bool     # b is solved this tick (awake); otherwise it is the zero body
    var other: Int        # b's body id, OTHER_TERRAIN or a static collider
    var normal: Vec3
    var friction: Float32
    var restitution: Float32
    var rolling: Float32
    var colour: Int
    var points: List[ContactPoint]
    var rolling_impulse: Vec3
    var surface: Vec3
    var ia: Int           # solver body indices (set before the solve)
    var ib: Int

    def __init__(out self, a: Int, b: Int, b_moves: Bool, other: Int, normal: Vec3):
        self.ia = 0
        self.ib = 0
        self.a = a
        self.b = b
        self.b_moves = b_moves
        self.other = other
        self.normal = normal
        self.friction = 0.8
        self.restitution = 0
        self.rolling = 0
        self.colour = OVERFLOW_COLOUR
        self.points = List[ContactPoint]()
        self.rolling_impulse = Vec3()
        self.surface = Vec3()


def tangent_basis(n: Vec3) -> Tuple[Vec3, Vec3]:
    """Two tangents fixed by the normal alone, so a warm-started friction
    impulse projects onto the same axes tick after tick."""
    var t1: Vec3
    if abs(n.x) >= 0.57735:
        t1 = Vec3(n.y, -n.x, 0)
    else:
        t1 = Vec3(0, n.z, -n.y)
    var length = sqrt(t1.x * t1.x + t1.y * t1.y + t1.z * t1.z)
    t1 = t1 * (1.0 / max(length, Float32(1.0e-12)))
    var t2 = Vec3(n.y * t1.z - n.z * t1.y, n.z * t1.x - n.x * t1.z, n.x * t1.y - n.y * t1.x)
    return (t1, t2)


def cross_v(a: Vec3, b: Vec3) -> Vec3:
    return Vec3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x)


def dot_v(a: Vec3, b: Vec3) -> Float32:
    return a.x * b.x + a.y * b.y + a.z * b.z


def effective_mass(ma: Float32, mb: Float32, ia: Sym3, ib: Sym3, ra: Vec3, rb: Vec3, axis: Vec3) -> Float32:
    var ca = cross_v(ra, axis)
    var cb = cross_v(rb, axis)
    var k = ma + mb + dot_v(ca, ia.apply(ca)) + dot_v(cb, ib.apply(cb))
    return 1.0 / k if k > 0 else Float32(0)


def tangent_effective_mass_2x2(
    ma: Float32,
    mb: Float32,
    ia: Sym3,
    ib: Sym3,
    ra: Vec3,
    rb: Vec3,
    t1: Vec3,
    t2: Vec3,
) -> Tuple[Float32, Float32, Float32]:
    """Inverts the coupled 2x2 tangent compliance matrix K_T:
    returns `(M_11, M_22, M_12)` where `M_T = K_T^{-1}`."""
    var ca1 = cross_v(ra, t1)
    var cb1 = cross_v(rb, t1)
    var ca2 = cross_v(ra, t2)
    var cb2 = cross_v(rb, t2)
    var ia_ca1 = ia.apply(ca1)
    var ib_cb1 = ib.apply(cb1)
    var ia_ca2 = ia.apply(ca2)
    var ib_cb2 = ib.apply(cb2)
    var k11 = ma + mb + dot_v(ca1, ia_ca1) + dot_v(cb1, ib_cb1)
    var k22 = ma + mb + dot_v(ca2, ia_ca2) + dot_v(cb2, ib_cb2)
    var k12 = dot_v(ca1, ia_ca2) + dot_v(cb1, ib_cb2)
    var det = k11 * k22 - k12 * k12
    if det > Float32(1.0e-18):
        var inv_det = Float32(1.0) / det
        return (k22 * inv_det, k11 * inv_det, -k12 * inv_det)
    var m1 = Float32(1.0) / k11 if k11 > Float32(0.0) else Float32(0.0)
    var m2 = Float32(1.0) / k22 if k22 > Float32(0.0) else Float32(0.0)
    return (m1, m2, Float32(0.0))


struct WideContacts(Movable):
    """Manifolds in batches of eight, one per lane."""
    var batches: Int
    var point_counts: List[Int]
    var lanes: List[Float32]
    var points: List[Float32]
    var ia: List[Int32]
    var ib: List[Int32]
    var manifold: List[Int]

    def __init__(out self):
        self.batches = 0
        self.point_counts = List[Int]()
        self.lanes = List[Float32]()
        self.points = List[Float32]()
        self.ia = List[Int32]()
        self.ib = List[Int32]()
        self.manifold = List[Int]()

    @always_inline
    def lane_at(self, field: Int, batch: Int) -> Int:
        return (field * self.batches + batch) * LANES

    @always_inline
    def point_at(self, field: Int, batch: Int, p: Int) -> Int:
        return ((field * self.batches + batch) * POINTS + p) * LANES

    def reset(mut self, batches: Int, static_index: Int):
        self.batches = batches
        self.point_counts.clear()
        self.point_counts.resize(batches, 0)
        var req_lanes = L_COUNT * batches * LANES
        var req_points = P_COUNT * batches * POINTS * LANES
        var req_idx = batches * LANES
        self.lanes.clear()
        self.lanes.resize(req_lanes, Float32(0))
        self.points.clear()
        self.points.resize(req_points, Float32(0))
        self.ia.clear()
        self.ia.resize(req_idx, Int32(static_index))
        self.ib.clear()
        self.ib.resize(req_idx, Int32(static_index))
        self.manifold.clear()
        self.manifold.resize(req_idx, -1)

    def put(
        mut self,
        batch: Int,
        lane: Int,
        index: Int,
        m: Manifold,
        a: Int,
        b: Int,
        bodies: SolverBodies,
        contact: Softness,
        terrain: Softness,
        warm: Bool,
        default_rolling: Float32 = 0.0,
    ):
        """Writes manifold `index` into a lane: the anchors, masses and warm
        start impulses (the prepare step). Zero dynamic heap allocations."""
        var at = batch * LANES + lane
        self.ia[at] = Int32(a)
        self.ib[at] = Int32(b)
        self.manifold[at] = index
        self.point_counts[batch] = max(self.point_counts[batch], min(POINTS, len(m.points)))
        var n = m.normal
        var basis = tangent_basis(n)
        var t1 = basis[0]
        var t2 = basis[1]
        var soft = contact if m.b_moves else terrain
        var ma = bodies.inv_mass[a]
        var mb = bodies.inv_mass[b]
        var ia = bodies.inertia(a)
        var ib = bodies.inertia(b)
        var pa = Vec3(bodies.px[a], bodies.py[a], bodies.pz[a])
        var pb = Vec3(bodies.px[b], bodies.py[b], bodies.pz[b])
        var va = bodies.velocity(a)
        var wa = bodies.angular(a)
        var vb = bodies.velocity(b)
        var wb = bodies.angular(b)
        var rk = ia.plus(ib).inverse()
        var eff_rolling = m.rolling if m.rolling > Float32(0.0) else default_rolling

        self.lanes[self.lane_at(L_NX, batch) + lane] = n.x
        self.lanes[self.lane_at(L_NY, batch) + lane] = n.y
        self.lanes[self.lane_at(L_NZ, batch) + lane] = n.z
        self.lanes[self.lane_at(L_T1X, batch) + lane] = t1.x
        self.lanes[self.lane_at(L_T1Y, batch) + lane] = t1.y
        self.lanes[self.lane_at(L_T1Z, batch) + lane] = t1.z
        self.lanes[self.lane_at(L_T2X, batch) + lane] = t2.x
        self.lanes[self.lane_at(L_T2Y, batch) + lane] = t2.y
        self.lanes[self.lane_at(L_T2Z, batch) + lane] = t2.z
        self.lanes[self.lane_at(L_FRICTION, batch) + lane] = m.friction
        self.lanes[self.lane_at(L_RESTITUTION, batch) + lane] = m.restitution
        self.lanes[self.lane_at(L_ROLLING, batch) + lane] = eff_rolling
        self.lanes[self.lane_at(L_BIAS_RATE, batch) + lane] = soft.bias_rate
        self.lanes[self.lane_at(L_MASS_SCALE, batch) + lane] = soft.mass_scale
        self.lanes[self.lane_at(L_IMPULSE_SCALE, batch) + lane] = soft.impulse_scale
        self.lanes[self.lane_at(L_MA, batch) + lane] = ma
        self.lanes[self.lane_at(L_MB, batch) + lane] = mb
        self.lanes[self.lane_at(L_IA, batch) + lane] = ia.xx
        self.lanes[self.lane_at(L_IA + 1, batch) + lane] = ia.yy
        self.lanes[self.lane_at(L_IA + 2, batch) + lane] = ia.zz
        self.lanes[self.lane_at(L_IA + 3, batch) + lane] = ia.xy
        self.lanes[self.lane_at(L_IA + 4, batch) + lane] = ia.xz
        self.lanes[self.lane_at(L_IA + 5, batch) + lane] = ia.yz
        self.lanes[self.lane_at(L_IB, batch) + lane] = ib.xx
        self.lanes[self.lane_at(L_IB + 1, batch) + lane] = ib.yy
        self.lanes[self.lane_at(L_IB + 2, batch) + lane] = ib.zz
        self.lanes[self.lane_at(L_IB + 3, batch) + lane] = ib.xy
        self.lanes[self.lane_at(L_IB + 4, batch) + lane] = ib.xz
        self.lanes[self.lane_at(L_IB + 5, batch) + lane] = ib.yz
        self.lanes[self.lane_at(L_RK, batch) + lane] = rk.xx
        self.lanes[self.lane_at(L_RK + 1, batch) + lane] = rk.yy
        self.lanes[self.lane_at(L_RK + 2, batch) + lane] = rk.zz
        self.lanes[self.lane_at(L_RK + 3, batch) + lane] = rk.xy
        self.lanes[self.lane_at(L_RK + 4, batch) + lane] = rk.xz
        self.lanes[self.lane_at(L_RK + 5, batch) + lane] = rk.yz
        self.lanes[self.lane_at(L_SV, batch) + lane] = m.surface.x
        self.lanes[self.lane_at(L_SV + 1, batch) + lane] = m.surface.y
        self.lanes[self.lane_at(L_SV + 2, batch) + lane] = m.surface.z

        for p in range(min(POINTS, len(m.points))):
            ref cp = m.points[p]
            var ra = cp.point - pa
            var rb = cp.point - pb if m.b_moves else Vec3()
            var dv = (va + cross_v(wa, ra)) - (vb + cross_v(wb, rb))
            var nimp = cp.normal_impulse if warm else Float32(0)
            var timp = cp.tangent_impulse if warm else Vec3()
            var tm = tangent_effective_mass_2x2(ma, mb, ia, ib, ra, rb, t1, t2)
            self.points[self.point_at(P_RAX, batch, p) + lane] = ra.x
            self.points[self.point_at(P_RAY, batch, p) + lane] = ra.y
            self.points[self.point_at(P_RAZ, batch, p) + lane] = ra.z
            self.points[self.point_at(P_RBX, batch, p) + lane] = rb.x
            self.points[self.point_at(P_RBY, batch, p) + lane] = rb.y
            self.points[self.point_at(P_RBZ, batch, p) + lane] = rb.z
            self.points[self.point_at(P_SEP, batch, p) + lane] = -cp.depth
            self.points[self.point_at(P_NMASS, batch, p) + lane] = effective_mass(ma, mb, ia, ib, ra, rb, n)
            self.points[self.point_at(P_T1MASS, batch, p) + lane] = tm[0]
            self.points[self.point_at(P_T2MASS, batch, p) + lane] = tm[1]
            self.points[self.point_at(P_T12MASS, batch, p) + lane] = tm[2]
            self.points[self.point_at(P_NIMP, batch, p) + lane] = nimp
            self.points[self.point_at(P_T1IMP, batch, p) + lane] = dot_v(timp, t1)
            self.points[self.point_at(P_T2IMP, batch, p) + lane] = dot_v(timp, t2)
            self.points[self.point_at(P_TOTAL, batch, p) + lane] = Float32(0)
            self.points[self.point_at(P_MAXIMP, batch, p) + lane] = Float32(0)
            self.points[self.point_at(P_RELVEL, batch, p) + lane] = dot_v(dv, n)

    def take(self, batch: Int, lane: Int, mut m: Manifold):
        """Reads a lane's impulses back into its manifold."""
        var basis = tangent_basis(m.normal)
        for p in range(min(POINTS, len(m.points))):
            m.points[p].normal_impulse = self.points[self.point_at(P_NIMP, batch, p) + lane]
            var t1 = self.points[self.point_at(P_T1IMP, batch, p) + lane]
            var t2 = self.points[self.point_at(P_T2IMP, batch, p) + lane]
            m.points[p].tangent_impulse = basis[0] * t1 + basis[1] * t2
            m.points[p].total_impulse = self.points[self.point_at(P_TOTAL, batch, p) + lane]
            m.points[p].max_impulse = self.points[self.point_at(P_MAXIMP, batch, p) + lane]
        m.rolling_impulse = Vec3(
            self.lanes[self.lane_at(L_RI, batch) + lane],
            self.lanes[self.lane_at(L_RI + 1, batch) + lane],
            self.lanes[self.lane_at(L_RI + 2, batch) + lane],
        )

    def refresh_batch_effective_masses(mut self, bodies: SolverBodies, batch: Int):
        """Recomputes live substep `L_IA`, `L_IB`, `L_RK`, `P_NMASS`, and coupled 2x2
        tangent effective masses from the bodies' rotated world inverse inertias and
        substep-rotated lever arms (`dq_a * ra0`, `dq_b * rb0`)."""
        var base = batch * LANES
        for lane in range(LANES):
            var at = base + lane
            if self.manifold[at] < 0:
                continue
            var a = Int(self.ia[at])
            var b = Int(self.ib[at])
            var b_moves = self.lanes[self.lane_at(L_MB, batch) + lane] > Float32(0.0)
            var rot_a = (
                bodies.dqx[a] * bodies.dqx[a]
                + bodies.dqy[a] * bodies.dqy[a]
                + bodies.dqz[a] * bodies.dqz[a]
            )
            var rot_b = (
                bodies.dqx[b] * bodies.dqx[b]
                + bodies.dqy[b] * bodies.dqy[b]
                + bodies.dqz[b] * bodies.dqz[b]
            ) if b_moves else Float32(0.0)
            if rot_a + rot_b <= Float32(1.0e-5):
                continue
            var ma = bodies.inv_mass[a]
            var mb = bodies.inv_mass[b] if b_moves else Float32(0.0)
            var ia = bodies.inertia(a)
            var ib = bodies.inertia(b) if b_moves else Sym3()
            var rk = ia.plus(ib).inverse()
            self.lanes[self.lane_at(L_MA, batch) + lane] = ma
            self.lanes[self.lane_at(L_MB, batch) + lane] = mb
            self.lanes[self.lane_at(L_IA, batch) + lane] = ia.xx
            self.lanes[self.lane_at(L_IA + 1, batch) + lane] = ia.yy
            self.lanes[self.lane_at(L_IA + 2, batch) + lane] = ia.zz
            self.lanes[self.lane_at(L_IA + 3, batch) + lane] = ia.xy
            self.lanes[self.lane_at(L_IA + 4, batch) + lane] = ia.xz
            self.lanes[self.lane_at(L_IA + 5, batch) + lane] = ia.yz
            self.lanes[self.lane_at(L_IB, batch) + lane] = ib.xx
            self.lanes[self.lane_at(L_IB + 1, batch) + lane] = ib.yy
            self.lanes[self.lane_at(L_IB + 2, batch) + lane] = ib.zz
            self.lanes[self.lane_at(L_IB + 3, batch) + lane] = ib.xy
            self.lanes[self.lane_at(L_IB + 4, batch) + lane] = ib.xz
            self.lanes[self.lane_at(L_IB + 5, batch) + lane] = ib.yz
            self.lanes[self.lane_at(L_RK, batch) + lane] = rk.xx
            self.lanes[self.lane_at(L_RK + 1, batch) + lane] = rk.yy
            self.lanes[self.lane_at(L_RK + 2, batch) + lane] = rk.zz
            self.lanes[self.lane_at(L_RK + 3, batch) + lane] = rk.xy
            self.lanes[self.lane_at(L_RK + 4, batch) + lane] = rk.xz
            self.lanes[self.lane_at(L_RK + 5, batch) + lane] = rk.yz
            var n = Vec3(
                self.lanes[self.lane_at(L_NX, batch) + lane],
                self.lanes[self.lane_at(L_NY, batch) + lane],
                self.lanes[self.lane_at(L_NZ, batch) + lane],
            )
            var t1 = Vec3(
                self.lanes[self.lane_at(L_T1X, batch) + lane],
                self.lanes[self.lane_at(L_T1Y, batch) + lane],
                self.lanes[self.lane_at(L_T1Z, batch) + lane],
            )
            var t2 = Vec3(
                self.lanes[self.lane_at(L_T2X, batch) + lane],
                self.lanes[self.lane_at(L_T2Y, batch) + lane],
                self.lanes[self.lane_at(L_T2Z, batch) + lane],
            )
            var dqa = Quat(bodies.dqx[a], bodies.dqy[a], bodies.dqz[a], bodies.dqw[a])
            var dqb = Quat(bodies.dqx[b], bodies.dqy[b], bodies.dqz[b], bodies.dqw[b]) if b_moves else Quat()
            for p in range(POINTS):
                var nm_idx = self.point_at(P_NMASS, batch, p) + lane
                if self.points[nm_idx] <= Float32(0.0):
                    continue
                var ra0 = Vec3(
                    self.points[self.point_at(P_RAX, batch, p) + lane],
                    self.points[self.point_at(P_RAY, batch, p) + lane],
                    self.points[self.point_at(P_RAZ, batch, p) + lane],
                )
                var rb0 = Vec3(
                    self.points[self.point_at(P_RBX, batch, p) + lane],
                    self.points[self.point_at(P_RBY, batch, p) + lane],
                    self.points[self.point_at(P_RBZ, batch, p) + lane],
                )
                var ra = rotate_vec(dqa, ra0)
                var rb = rotate_vec(dqb, rb0)
                var tm = tangent_effective_mass_2x2(ma, mb, ia, ib, ra, rb, t1, t2)
                self.points[nm_idx] = effective_mass(ma, mb, ia, ib, ra, rb, n)
                self.points[self.point_at(P_T1MASS, batch, p) + lane] = tm[0]
                self.points[self.point_at(P_T2MASS, batch, p) + lane] = tm[1]
                self.points[self.point_at(P_T12MASS, batch, p) + lane] = tm[2]

    def refresh_effective_masses(mut self, bodies: SolverBodies):
        for batch in range(self.batches):
            self.refresh_batch_effective_masses(bodies, batch)

    @always_inline
    def lane_v[width: Int = LANES](self, field: Int, batch: Int) -> WideVec3[width]:
        var at = self.lane_at(field, batch)
        var step = self.batches * LANES
        return WideVec3[width](ld[width](self.lanes, at), ld[width](self.lanes, at + step), ld[width](self.lanes, at + 2 * step))

    @always_inline
    def lane_s[width: Int = LANES](self, field: Int, batch: Int) -> WideSym3[width]:
        var at = self.lane_at(field, batch)
        var step = self.batches * LANES
        return WideSym3[width](
            ld[width](self.lanes, at), ld[width](self.lanes, at + step), ld[width](self.lanes, at + 2 * step),
            ld[width](self.lanes, at + 3 * step), ld[width](self.lanes, at + 4 * step), ld[width](self.lanes, at + 5 * step),
        )

    @always_inline
    def point_v[width: Int = LANES](self, field: Int, batch: Int, p: Int) -> WideVec3[width]:
        var at = self.point_at(field, batch, p)
        var step = self.batches * POINTS * LANES
        return WideVec3[width](ld[width](self.points, at), ld[width](self.points, at + step), ld[width](self.points, at + 2 * step))


@fieldwise_init
struct _BodyLanes[width: Int = LANES](Copyable, ImplicitlyCopyable, Movable):
    var v: WideVec3[Self.width]
    var w: WideVec3[Self.width]


comptime BodyLanes = _BodyLanes[LANES]


@always_inline
def gather_motion[width: Int = LANES](bodies: SolverBodies, index: SIMD[DType.int32, width]) -> _BodyLanes[width]:
    return _BodyLanes[width](
        WideVec3[width](gather[width](bodies.vx, index), gather[width](bodies.vy, index), gather[width](bodies.vz, index)),
        WideVec3[width](gather[width](bodies.wx, index), gather[width](bodies.wy, index), gather[width](bodies.wz, index)),
    )


@always_inline
def scatter_motion[width: Int = LANES](mut bodies: SolverBodies, index: SIMD[DType.int32, width], motion: _BodyLanes[width]):
    var limit = bodies.count
    scatter[width](bodies.vx, index, motion.v.x, limit)
    scatter[width](bodies.vy, index, motion.v.y, limit)
    scatter[width](bodies.vz, index, motion.v.z, limit)
    scatter[width](bodies.wx, index, motion.w.x, limit)
    scatter[width](bodies.wy, index, motion.w.y, limit)
    scatter[width](bodies.wz, index, motion.w.z, limit)


@always_inline
def quat_delta_displacement[width: Int = LANES](dq_xyz: WideVec3[width], dqw: SIMD[DType.float32, width], r0: WideVec3[width]) -> WideVec3[width]:
    """Exact quaternion delta rotation `dr(dq, r0) = 2 * dq_xyz x (dq_xyz x r0 + dqw * r0)`
    with zero trigonometric (`sin`/`cos`) calls and zero lever-arm stretching."""
    return dq_xyz.cross(dq_xyz.cross(r0) + r0.scale(dqw)).scale(SIMD[DType.float32, width](2.0))


@always_inline
def rodrigues_displacement(da: V8, r: V8) -> V8:
    """Maps scaled-angle vector `da` via rational [2/2] Padé-Cayley unit quaternion
    into `quat_delta_displacement`: zero `sin`/`cos`, exact O(theta^7), exact SO(3) norm."""
    var x2 = da.dot(da) * F8(0.25)
    var q_xyz = da.scale(F8(0.5) * (F8(1.0) - x2 * F8(1.0 / 15.0)))
    var qw = F8(1.0) - x2 * F8(0.4)
    var inv_norm = F8(1.0) / sqrt(max(q_xyz.dot(q_xyz) + qw * qw, F8(1.0e-24)))
    return quat_delta_displacement(q_xyz.scale(inv_norm), qw * inv_norm, r)


def warm_batch(mut c: WideContacts, mut bodies: SolverBodies, batch: Int):
    _warm_batch[False, LANES](c, bodies, batch)


def _warm_batch[STATIC_B: Bool, width: Int](mut c: WideContacts, mut bodies: SolverBodies, batch: Int):
    var ia_index = ld_i[width](c.ia, batch * LANES)
    var ib_index = ld_i[width](c.ib, batch * LANES)
    var a = gather_motion[width](bodies, ia_index)
    var b = _BodyLanes[width](WideVec3[width].zero(), WideVec3[width].zero())
    comptime if not STATIC_B:
        b = gather_motion[width](bodies, ib_index)
    var dqa_xyz = WideVec3[width](gather[width](bodies.dqx, ia_index), gather[width](bodies.dqy, ia_index), gather[width](bodies.dqz, ia_index))
    var dqaw = gather[width](bodies.dqw, ia_index)
    var dqb_xyz = WideVec3[width].zero()
    var dqbw = SIMD[DType.float32, width](1)
    comptime if not STATIC_B:
        dqb_xyz = WideVec3[width](gather[width](bodies.dqx, ib_index), gather[width](bodies.dqy, ib_index), gather[width](bodies.dqz, ib_index))
        dqbw = gather[width](bodies.dqw, ib_index)
    var n = c.lane_v[width](L_NX, batch)
    var t1 = c.lane_v[width](L_T1X, batch)
    var t2 = c.lane_v[width](L_T2X, batch)
    var ma = ld[width](c.lanes, c.lane_at(L_MA, batch))
    var mb = ld[width](c.lanes, c.lane_at(L_MB, batch))
    var ia = c.lane_s[width](L_IA, batch)
    var ib = c.lane_s[width](L_IB, batch)
    for p in range(c.point_counts[batch]):
        var ra0 = c.point_v[width](P_RAX, batch, p)
        var ra = ra0 + quat_delta_displacement[width](dqa_xyz, dqaw, ra0)
        var impulse = (
            n.scale(ld[width](c.points, c.point_at(P_NIMP, batch, p)))
            + t1.scale(ld[width](c.points, c.point_at(P_T1IMP, batch, p)))
            + t2.scale(ld[width](c.points, c.point_at(P_T2IMP, batch, p)))
        )
        a.v = a.v + impulse.scale(ma)
        a.w = a.w + ia.apply(ra.cross(impulse))
        comptime if not STATIC_B:
            var rb0 = c.point_v[width](P_RBX, batch, p)
            var rb = rb0 + quat_delta_displacement[width](dqb_xyz, dqbw, rb0)
            b.v = b.v - impulse.scale(mb)
            b.w = b.w - ib.apply(rb.cross(impulse))
    var roll = c.lane_v[width](L_RI, batch)
    a.w = a.w + ia.apply(roll)
    scatter_motion[width](bodies, ia_index, a)
    comptime if not STATIC_B:
        b.w = b.w - ib.apply(roll)
        scatter_motion[width](bodies, ib_index, b)


def solve_batch(
    mut c: WideContacts,
    mut bodies: SolverBodies,
    batch: Int,
    inv_h: Float32,
    use_bias: Bool,
    push_max_speed: Float32,
):
    # All-static second bodies (terrain, walls and sleeping bodies) share
    # the immutable zero body. Avoid gathering and scattering eight copies
    # of it, and eliminate the zero side of the contact Jacobian.
    if ld_i(c.ib, batch * LANES).eq(I8(Int32(bodies.static_index))).reduce_and():
        _solve_batch[True, LANES](c, bodies, batch, inv_h, use_bias, push_max_speed)
    else:
        _solve_batch[False, LANES](c, bodies, batch, inv_h, use_bias, push_max_speed)


def _solve_batch[STATIC_B: Bool, width: Int](
    mut c: WideContacts,
    mut bodies: SolverBodies,
    batch: Int,
    inv_h: Float32,
    use_bias: Bool,
    push_max_speed: Float32,
):
    """Normal rows (soft, with bias when `use_bias`), coupled 2x2 tangent friction,
    then rolling resistance, using substep-rotated lever arms `ra = ra0 + dra`."""
    comptime V = WideVec3[width]
    comptime F = SIMD[DType.float32, width]
    var ia_index = ld_i[width](c.ia, batch * LANES)
    var ib_index = ld_i[width](c.ib, batch * LANES)
    var a = gather_motion[width](bodies, ia_index)
    var b = _BodyLanes[width](V.zero(), V.zero())
    comptime if not STATIC_B:
        b = gather_motion[width](bodies, ib_index)
    var dpa = V(gather[width](bodies.dpx, ia_index), gather[width](bodies.dpy, ia_index), gather[width](bodies.dpz, ia_index))
    var dqa_xyz = V(gather[width](bodies.dqx, ia_index), gather[width](bodies.dqy, ia_index), gather[width](bodies.dqz, ia_index))
    var dqaw = gather[width](bodies.dqw, ia_index)
    var dpb = V.zero()
    var dqb_xyz = V.zero()
    var dqbw = F(1)
    comptime if not STATIC_B:
        dpb = V(gather[width](bodies.dpx, ib_index), gather[width](bodies.dpy, ib_index), gather[width](bodies.dpz, ib_index))
        dqb_xyz = V(gather[width](bodies.dqx, ib_index), gather[width](bodies.dqy, ib_index), gather[width](bodies.dqz, ib_index))
        dqbw = gather[width](bodies.dqw, ib_index)
    var n = c.lane_v[width](L_NX, batch)
    var ma = ld[width](c.lanes, c.lane_at(L_MA, batch))
    var mb = ld[width](c.lanes, c.lane_at(L_MB, batch))
    var ia = c.lane_s[width](L_IA, batch)
    var ib = c.lane_s[width](L_IB, batch)
    var bias_rate = ld[width](c.lanes, c.lane_at(L_BIAS_RATE, batch))
    var soft_mass = ld[width](c.lanes, c.lane_at(L_MASS_SCALE, batch))
    var soft_impulse = ld[width](c.lanes, c.lane_at(L_IMPULSE_SCALE, batch))
    var zero = F(0)
    var one = F(1)
    var total_normal = F(0)
    # The normal and tangent passes use the same rotated anchors.
    var anchors_a = Array[V, POINTS](fill=V.zero())
    var anchors_b = Array[V, POINTS](fill=V.zero())
    for p in range(c.point_counts[batch]):
        var ra0 = c.point_v[width](P_RAX, batch, p)
        var dra = quat_delta_displacement[width](dqa_xyz, dqaw, ra0)
        var ra = ra0 + dra
        anchors_a[p] = ra
        var move_a = dpa + dra
        var rb = V.zero()
        comptime if not STATIC_B:
            var rb0 = c.point_v[width](P_RBX, batch, p)
            var drb = quat_delta_displacement[width](dqb_xyz, dqbw, rb0)
            rb = rb0 + drb
            anchors_b[p] = rb
            move_a = move_a - (dpb + drb)
        var s = n.dot(move_a) + ld[width](c.points, c.point_at(P_SEP, batch, p))
        var speculative = s.gt(zero)
        var bias: F
        var mass_scale: F
        var impulse_scale: F
        if use_bias:
            bias = speculative.select(
                s * F(inv_h),
                max(bias_rate * min(zero, s + F(LINEAR_SLOP)), F(-push_max_speed)),
            )
            mass_scale = speculative.select(one, soft_mass)
            impulse_scale = speculative.select(zero, soft_impulse)
        else:
            bias = speculative.select(s * F(inv_h), zero)
            mass_scale = one
            impulse_scale = zero
        var dv = a.v + a.w.cross(ra)
        comptime if not STATIC_B:
            dv = dv - (b.v + b.w.cross(rb))
        var vn = n.dot(dv)
        var at = c.point_at(P_NIMP, batch, p)
        var accumulated = ld[width](c.points, at)
        var impulse = zero - ld[width](c.points, c.point_at(P_NMASS, batch, p)) * mass_scale * (vn + bias) - impulse_scale * accumulated
        var fresh = max(accumulated + impulse, zero)
        var delta = fresh - accumulated
        st[width](c.points, at, fresh)
        var max_at = c.point_at(P_MAXIMP, batch, p)
        st[width](c.points, max_at, max(ld[width](c.points, max_at), delta))
        if use_bias:
            var total_at = c.point_at(P_TOTAL, batch, p)
            st[width](c.points, total_at, ld[width](c.points, total_at) + fresh)
        total_normal = total_normal + fresh
        var push = n.scale(delta)
        a.v = a.v + push.scale(ma)
        a.w = a.w + ia.apply(ra.cross(push))
        comptime if not STATIC_B:
            b.v = b.v - push.scale(mb)
            b.w = b.w - ib.apply(rb.cross(push))

    var t1 = c.lane_v[width](L_T1X, batch)
    var t2 = c.lane_v[width](L_T2X, batch)
    var friction = ld[width](c.lanes, c.lane_at(L_FRICTION, batch))
    var surface = c.lane_v[width](L_SV, batch)
    for p in range(c.point_counts[batch]):
        var ra = anchors_a[p]
        var rb = anchors_b[p]
        var dv = a.v + a.w.cross(ra)
        comptime if not STATIC_B:
            dv = dv - (b.v + b.w.cross(rb))
        dv = dv - surface
        var vt1 = t1.dot(dv)
        var vt2 = t2.dot(dv)
        var m11 = ld[width](c.points, c.point_at(P_T1MASS, batch, p))
        var m22 = ld[width](c.points, c.point_at(P_T2MASS, batch, p))
        var m12 = ld[width](c.points, c.point_at(P_T12MASS, batch, p))
        var at1 = c.point_at(P_T1IMP, batch, p)
        var at2 = c.point_at(P_T2IMP, batch, p)
        var old1 = ld[width](c.points, at1)
        var old2 = ld[width](c.points, at2)
        var new1 = old1 - (m11 * vt1 + m12 * vt2)
        var new2 = old2 - (m12 * vt1 + m22 * vt2)
        var limit = friction * ld[width](c.points, c.point_at(P_NIMP, batch, p))
        var length2 = new1 * new1 + new2 * new2
        var over = length2.gt(limit * limit)
        if over.reduce_or():
            var shrink = over.select(limit / sqrt(max(length2, F(1.0e-30))), one)
            new1 = new1 * shrink
            new2 = new2 * shrink
        st[width](c.points, at1, new1)
        st[width](c.points, at2, new2)
        var push = t1.scale(new1 - old1) + t2.scale(new2 - old2)
        a.v = a.v + push.scale(ma)
        a.w = a.w + ia.apply(ra.cross(push))
        comptime if not STATIC_B:
            b.v = b.v - push.scale(mb)
            b.w = b.w - ib.apply(rb.cross(push))

    # Rolling resistance: relative turn stopped by at most rolling x total normal impulse.
    var rolling = ld[width](c.lanes, c.lane_at(L_ROLLING, batch))
    var rk = c.lane_s[width](L_RK, batch)
    var old = c.lane_v[width](L_RI, batch)
    var wanted = old - rk.apply(a.w - b.w)
    var limit = rolling * total_normal
    var length2 = wanted.dot(wanted)
    var over = length2.gt(limit * limit)
    if over.reduce_or():
        wanted = wanted.scale(over.select(limit / sqrt(max(length2, F(1.0e-30))), one))
    var turn = wanted - old
    var ri = c.lane_at(L_RI, batch)
    var step = c.batches * LANES
    st[width](c.lanes, ri, wanted.x)
    st[width](c.lanes, ri + step, wanted.y)
    st[width](c.lanes, ri + 2 * step, wanted.z)
    a.w = a.w + ia.apply(turn)
    scatter_motion[width](bodies, ia_index, a)
    comptime if not STATIC_B:
        b.w = b.w - ib.apply(turn)
        scatter_motion[width](bodies, ib_index, b)


def restitution_batch(mut c: WideContacts, mut bodies: SolverBodies, batch: Int, threshold: Float32):
    # The soft solve has already accumulated impulses. Avoid gathering
    # motion and rotating anchors if no point passed the bounce threshold.
    var restitution = ld(c.lanes, c.lane_at(L_RESTITUTION, batch))
    var any_bounce = False
    for p in range(c.point_counts[batch]):
        var relative = ld(c.points, c.point_at(P_RELVEL, batch, p))
        var pushed = ld(c.points, c.point_at(P_MAXIMP, batch, p))
        if (relative.lt(F8(-threshold)) & pushed.gt(F8(0)) & restitution.gt(F8(0))).reduce_or():
            any_bounce = True
            break
    if not any_bounce:
        return
    var ia_index = ld_i(c.ia, batch * LANES)
    var ib_index = ld_i(c.ib, batch * LANES)
    var a = gather_motion(bodies, ia_index)
    var b = gather_motion(bodies, ib_index)
    var dqa_xyz = V8(gather(bodies.dqx, ia_index), gather(bodies.dqy, ia_index), gather(bodies.dqz, ia_index))
    var dqaw = gather(bodies.dqw, ia_index)
    var dqb_xyz = V8(gather(bodies.dqx, ib_index), gather(bodies.dqy, ib_index), gather(bodies.dqz, ib_index))
    var dqbw = gather(bodies.dqw, ib_index)
    var n = c.lane_v(L_NX, batch)
    var ma = ld(c.lanes, c.lane_at(L_MA, batch))
    var mb = ld(c.lanes, c.lane_at(L_MB, batch))
    var ia = c.lane_s(L_IA, batch)
    var ib = c.lane_s(L_IB, batch)
    var zero = F8(0)
    for p in range(c.point_counts[batch]):
        var relative = ld(c.points, c.point_at(P_RELVEL, batch, p))
        var pushed = ld(c.points, c.point_at(P_MAXIMP, batch, p))
        var bounce = relative.lt(F8(-threshold)) & pushed.gt(zero) & restitution.gt(zero)
        var ra0 = c.point_v(P_RAX, batch, p)
        var rb0 = c.point_v(P_RBX, batch, p)
        var ra = ra0 + quat_delta_displacement(dqa_xyz, dqaw, ra0)
        var rb = rb0 + quat_delta_displacement(dqb_xyz, dqbw, rb0)
        var dv = (a.v + a.w.cross(ra)) - (b.v + b.w.cross(rb))
        var vn = n.dot(dv)
        var at = c.point_at(P_NIMP, batch, p)
        var accumulated = ld(c.points, at)
        var impulse = zero - ld(c.points, c.point_at(P_NMASS, batch, p)) * (vn + restitution * relative)
        var fresh = max(accumulated + impulse, zero)
        var delta = bounce.select(fresh - accumulated, zero)
        st(c.points, at, accumulated + delta)
        var push = n.scale(delta)
        a.v = a.v + push.scale(ma)
        a.w = a.w + ia.apply(ra.cross(push))
        b.v = b.v - push.scale(mb)
        b.w = b.w - ib.apply(rb.cross(push))
    scatter_motion(bodies, ia_index, a)
    scatter_motion(bodies, ib_index, b)


struct SolverStage(Copyable, ImplicitlyCopyable, Movable):
    var kind: Int
    var first: Int     # first batch or first colored joint entry
    var batches: Int   # number of batches or colored joint entries
    var blocks: Int
    var serial: Bool   # serial contact/joint batches (overflow / forced serial)
    var joints_only: Bool  # joints stage solved AFTER coloured contacts
    var is_s6: Bool        # True => SixDofMotorJoint colored batch; False => JointRow colored batch

    def __init__(
        out self,
        kind: Int,
        first: Int,
        batches: Int,
        blocks: Int,
        serial: Bool,
        joints_only: Bool = False,
        is_s6: Bool = False,
    ):
        self.kind = kind
        self.first = first
        self.batches = batches
        self.blocks = blocks
        self.serial = serial
        self.joints_only = joints_only
        self.is_s6 = is_s6


struct SolverRun(Movable):
    """What the solver tasks share, by address, and the 64B cache-line padded stage counters."""
    var bodies: Int
    var contacts: Int
    var joints: Int
    var joint_rows: Int
    var joint_order: Int       # Pointer[List[Int]] reordered by colour
    var broken_flags: Int      # Pointer[List[Int]] per-joint-row broken flag (race-free)
    var s6_joints: Int
    var s6_indices: Int
    var s6_sa: Int
    var s6_sb: Int
    var s6_order: Int          # Pointer[List[Int]] reordered by colour
    var broken_s6_flags: Int   # Pointer[List[Int]] per-s6-entry broken flag (race-free)
    var stages: List[SolverStage]
    var words: List[Int64]   # each logical slot padded by SOLVER_WORD_STRIDE (8 x Int64 = 64 B)
    var h: Float32
    var inv_h: Float32
    var settings: SolverSettings
    var cpus: List[Bool]
    var tasks_run: Int
    var pos_scale_ptr: Int
    var pos_scale_count: Int
    var has_pos_scale: Bool
    var body_skip_ptr: Int
    var body_skip_count: Int
    var has_body_skip: Bool
    var substep_hook_fn: SubstepHookFn
    var substep_hook_ctx: Int
    var has_substep_hook: Bool
    var substep_hook_blocks: Int

    def __init__(out self):
        self.bodies = 0
        self.contacts = 0
        self.joints = 0
        self.joint_rows = 0
        self.joint_order = 0
        self.broken_flags = 0
        self.s6_joints = 0
        self.s6_indices = 0
        self.s6_sa = 0
        self.s6_sb = 0
        self.s6_order = 0
        self.broken_s6_flags = 0
        self.stages = List[SolverStage]()
        self.words = List[Int64]()
        self.h = 0
        self.inv_h = 0
        self.settings = SolverSettings()
        self.cpus = List[Bool]()
        self.tasks_run = 0
        self.pos_scale_ptr = 0
        self.pos_scale_count = 0
        self.has_pos_scale = False
        self.body_skip_ptr = 0
        self.body_skip_count = 0
        self.has_body_skip = False
        self.substep_hook_fn = _noop_substep_hook
        self.substep_hook_ctx = 0
        self.has_substep_hook = False
        self.substep_hook_blocks = 1

    @always_inline
    def word(self, slot: Int) -> Pointer[Atomic[Int64], origin=MutAnyOrigin]:
        return Pointer[Atomic[Int64], origin=MutAnyOrigin](
            unsafe_from_address=Int(self.words.unsafe_ptr()) + slot * SOLVER_WORD_STRIDE * 8
        )


def execute_block(run: SolverRun, stage: SolverStage, block: Int):
    if stage.kind == STAGE_SUBSTEP_HOOK:
        if run.has_substep_hook:
            run.substep_hook_fn(
                run.substep_hook_ctx, run.bodies, run.h, Float32(stage.first) * run.h, block, stage.blocks
            )
        return
    ref bodies = Pointer[SolverBodies, origin=MutAnyOrigin](unsafe_from_address=run.bodies)[unsafe_offset=0]
    ref contacts = Pointer[WideContacts, origin=MutAnyOrigin](unsafe_from_address=run.contacts)[unsafe_offset=0]
    var settings = run.settings
    if stage.kind == STAGE_INTEGRATE_VELOCITIES or stage.kind == STAGE_INTEGRATE_POSITIONS:
        var first = stage.first + block * BODY_BATCHES_PER_BLOCK
        for batch in range(first, min(stage.first + stage.batches, first + BODY_BATCHES_PER_BLOCK)):
            var any_skip = False
            if run.has_body_skip and run.body_skip_ptr != 0:
                var sk = Pointer[UInt8, origin=MutAnyOrigin](unsafe_from_address=run.body_skip_ptr)
                var base = batch * LANES
                for l in range(LANES):
                    var si = base + l
                    if si < run.body_skip_count and sk[unsafe_offset=si] != UInt8(0):
                        any_skip = True
                        break
            if any_skip:
                var sk = Pointer[UInt8, origin=MutAnyOrigin](unsafe_from_address=run.body_skip_ptr)
                var base = batch * LANES
                if stage.kind == STAGE_INTEGRATE_VELOCITIES:
                    for l in range(LANES):
                        var si = base + l
                        if si < bodies.count and (si >= run.body_skip_count or sk[unsafe_offset=si] == UInt8(0)):
                            bodies.integrate_velocity_single(si, run.h, settings.max_speed, MAX_TURN_PER_SUBSTEP)
                else:
                    for l in range(LANES):
                        var si = base + l
                        if si < bodies.count and (si >= run.body_skip_count or sk[unsafe_offset=si] == UInt8(0)):
                            var s = Float32(1.0)
                            if run.has_pos_scale and run.pos_scale_ptr != 0 and si < run.pos_scale_count:
                                var ps = Pointer[Float32, origin=MutAnyOrigin](unsafe_from_address=run.pos_scale_ptr)
                                s = ps[unsafe_offset=si]
                            bodies.integrate_position_single(si, run.h, s)
                continue
            if stage.kind == STAGE_INTEGRATE_VELOCITIES:
                bodies.integrate_velocities(batch, run.h, settings.max_speed, MAX_TURN_PER_SUBSTEP)
            elif not run.has_pos_scale or run.pos_scale_ptr == 0:
                bodies.integrate_positions(batch, run.h)
            else:
                var base = batch * LANES
                var ps = Pointer[Float32, origin=MutAnyOrigin](unsafe_from_address=run.pos_scale_ptr)
                var any_scaled = False
                for l in range(LANES):
                    var si = base + l
                    if si < run.pos_scale_count and ps[unsafe_offset=si] < Float32(0.9999):
                        any_scaled = True
                        break
                if not any_scaled:
                    bodies.integrate_positions(batch, run.h)
                else:
                    var px0 = Array[Float32, LANES](fill=0.0)
                    var py0 = Array[Float32, LANES](fill=0.0)
                    var pz0 = Array[Float32, LANES](fill=0.0)
                    var dpx0 = Array[Float32, LANES](fill=0.0)
                    var dpy0 = Array[Float32, LANES](fill=0.0)
                    var dpz0 = Array[Float32, LANES](fill=0.0)
                    var qx0 = Array[Float32, LANES](fill=0.0)
                    var qy0 = Array[Float32, LANES](fill=0.0)
                    var qz0 = Array[Float32, LANES](fill=0.0)
                    var qw0 = Array[Float32, LANES](fill=1.0)
                    for l in range(LANES):
                        var si = base + l
                        if si < bodies.count:
                            px0[l] = bodies.px[si]
                            py0[l] = bodies.py[si]
                            pz0[l] = bodies.pz[si]
                            dpx0[l] = bodies.dpx[si]
                            dpy0[l] = bodies.dpy[si]
                            dpz0[l] = bodies.dpz[si]
                            qx0[l] = bodies.qx[si]
                            qy0[l] = bodies.qy[si]
                            qz0[l] = bodies.qz[si]
                            qw0[l] = bodies.qw[si]
                    bodies.integrate_positions(batch, run.h)
                    for l in range(LANES):
                        var si = base + l
                        if si >= bodies.count or si >= run.pos_scale_count:
                            continue
                        var s = ps[unsafe_offset=si]
                        if s >= Float32(0.9999):
                            continue
                        if s <= Float32(1.0e-6):
                            bodies.px[si] = px0[l]
                            bodies.py[si] = py0[l]
                            bodies.pz[si] = pz0[l]
                            bodies.dpx[si] = dpx0[l]
                            bodies.dpy[si] = dpy0[l]
                            bodies.dpz[si] = dpz0[l]
                            bodies.qx[si] = qx0[l]
                            bodies.qy[si] = qy0[l]
                            bodies.qz[si] = qz0[l]
                            bodies.qw[si] = qw0[l]
                        else:
                            bodies.px[si] = px0[l] + (bodies.px[si] - px0[l]) * s
                            bodies.py[si] = py0[l] + (bodies.py[si] - py0[l]) * s
                            bodies.pz[si] = pz0[l] + (bodies.pz[si] - pz0[l]) * s
                            bodies.dpx[si] = dpx0[l] + (bodies.dpx[si] - dpx0[l]) * s
                            bodies.dpy[si] = dpy0[l] + (bodies.dpy[si] - dpy0[l]) * s
                            bodies.dpz[si] = dpz0[l] + (bodies.dpz[si] - dpz0[l]) * s
                            var dot_q = (
                                qx0[l] * bodies.qx[si]
                                + qy0[l] * bodies.qy[si]
                                + qz0[l] * bodies.qz[si]
                                + qw0[l] * bodies.qw[si]
                            )
                            var sign_q = Float32(-1.0) if dot_q < Float32(0.0) else Float32(1.0)
                            var nqx = qx0[l] + (bodies.qx[si] * sign_q - qx0[l]) * s
                            var nqy = qy0[l] + (bodies.qy[si] * sign_q - qy0[l]) * s
                            var nqz = qz0[l] + (bodies.qz[si] * sign_q - qz0[l]) * s
                            var nqw = qw0[l] + (bodies.qw[si] * sign_q - qw0[l]) * s
                            var nlen = sqrt(nqx * nqx + nqy * nqy + nqz * nqz + nqw * nqw)
                            if nlen > Float32(1.0e-8):
                                var inv_l = Float32(1.0) / nlen
                                bodies.qx[si] = nqx * inv_l
                                bodies.qy[si] = nqy * inv_l
                                bodies.qz[si] = nqz * inv_l
                                bodies.qw[si] = nqw * inv_l
                            else:
                                bodies.qx[si] = qx0[l]
                                bodies.qy[si] = qy0[l]
                                bodies.qz[si] = qz0[l]
                                bodies.qw[si] = qw0[l]
        return

    if stage.kind == STAGE_REFRESH_MASSES:
        var first = stage.first + block * CONTACT_BATCHES_PER_BLOCK
        var end = min(stage.first + stage.batches, first + CONTACT_BATCHES_PER_BLOCK)
        for batch in range(first, end):
            contacts.refresh_batch_effective_masses(bodies, batch)
        return

    if stage.joints_only:
        var start_idx = stage.first
        var end_idx = stage.first + stage.batches
        if not stage.serial:
            start_idx = stage.first + block * JOINT_ITEMS_PER_BLOCK
            end_idx = min(stage.first + stage.batches, start_idx + JOINT_ITEMS_PER_BLOCK)
        if not stage.is_s6 and run.joints != 0 and run.joint_order != 0:
            ref joints = Pointer[List[Joint], origin=MutAnyOrigin](unsafe_from_address=run.joints)[unsafe_offset=0]
            ref rows = Pointer[List[JointRow], origin=MutAnyOrigin](unsafe_from_address=run.joint_rows)[unsafe_offset=0]
            ref order = Pointer[List[Int], origin=MutAnyOrigin](unsafe_from_address=run.joint_order)[unsafe_offset=0]
            for pos in range(start_idx, end_idx):
                var k = order[pos]
                ref row = rows[k]
                if joints[row.joint].broken:
                    continue
                if stage.kind == STAGE_WARM:
                    joint_warm(joints[row.joint], row, bodies)
                elif stage.kind == STAGE_SOLVE:
                    joints[row.joint].force_impulse = Vec3()
                    joints[row.joint].torque_impulse = Vec3()
                    joint_solve(joints[row.joint], row, bodies, run.h, True)
                    if joint_should_break(joints[row.joint], run.inv_h):
                        joints[row.joint].broken = True
                        joints[row.joint].linear_impulse = Vec3()
                        joints[row.joint].angular_impulse = Vec3()
                        joints[row.joint].axial_impulse = 0
                        joints[row.joint].motor_impulse = 0
                        joints[row.joint].lower_impulse = 0
                        joints[row.joint].upper_impulse = 0
                        joints[row.joint].swing_impulse = 0
                        joints[row.joint].friction_impulse = 0
                        if run.broken_flags != 0:
                            ref bflags = Pointer[List[Int], origin=MutAnyOrigin](unsafe_from_address=run.broken_flags)[unsafe_offset=0]
                            bflags[k] = 1
                else:
                    joint_solve(joints[row.joint], row, bodies, run.h, False)
        elif stage.is_s6 and run.s6_joints != 0 and run.s6_order != 0:
            ref s6_list = Pointer[List[SixDofMotorJoint], origin=MutAnyOrigin](unsafe_from_address=run.s6_joints)[unsafe_offset=0]
            ref s6_idx = Pointer[List[Int], origin=MutAnyOrigin](unsafe_from_address=run.s6_indices)[unsafe_offset=0]
            ref s6_sa = Pointer[List[Int], origin=MutAnyOrigin](unsafe_from_address=run.s6_sa)[unsafe_offset=0]
            ref s6_sb = Pointer[List[Int], origin=MutAnyOrigin](unsafe_from_address=run.s6_sb)[unsafe_offset=0]
            ref order = Pointer[List[Int], origin=MutAnyOrigin](unsafe_from_address=run.s6_order)[unsafe_offset=0]
            for pos in range(start_idx, end_idx):
                var k = order[pos]
                var ji = s6_idx[k]
                if s6_list[ji].broken:
                    continue
                var sa = s6_sa[k]
                var sb = s6_sb[k]
                if stage.kind == STAGE_WARM:
                    s6_list[ji].warm_start(sa, sb, bodies)
                elif stage.kind == STAGE_SOLVE:
                    s6_list[ji].solve_step(sa, sb, bodies, run.h, True)
                    if s6_list[ji].broken and run.broken_s6_flags != 0:
                        Pointer[List[Int], origin=MutAnyOrigin](unsafe_from_address=run.broken_s6_flags)[unsafe_offset=0][k] = 1
                elif stage.kind == STAGE_RELAX:
                    s6_list[ji].solve_step(sa, sb, bodies, run.h, False)
        return

    var first = stage.first
    var end = stage.first + stage.batches
    if not stage.serial:
        first = stage.first + block * CONTACT_BATCHES_PER_BLOCK
        end = min(stage.first + stage.batches, first + CONTACT_BATCHES_PER_BLOCK)
    for batch in range(first, end):
        if stage.kind == STAGE_WARM:
            warm_batch(contacts, bodies, batch)
        elif stage.kind == STAGE_SOLVE:
            solve_batch(contacts, bodies, batch, run.inv_h, True, settings.push_max_speed)
        elif stage.kind == STAGE_RELAX:
            solve_batch(contacts, bodies, batch, run.inv_h, False, settings.push_max_speed)
        else:
            restitution_batch(contacts, bodies, batch, settings.restitution_threshold)


def work_stage(run: SolverRun, index: Int):
    """Claims and runs blocks of stage `index` until none are left."""
    var stage = run.stages[index]
    var claimed = run.word(1 + index * 2)
    var done = run.word(2 + index * 2)
    while True:
        var block = Int(claimed[unsafe_offset=0].fetch_add(1))
        if block >= stage.blocks:
            return
        execute_block(run, stage, block)
        _ = done[unsafe_offset=0].fetch_add(1)


def lead(run: SolverRun):
    for index in range(len(run.stages)):
        var st = run.stages[index]
        if st.kind == STAGE_SUBSTEP_HOOK and run.has_substep_hook:
            run.substep_hook_fn(
                run.substep_hook_ctx, run.bodies, run.h, Float32(st.first) * run.h, STAGE_HOOK_PRE, st.blocks
            )
        run.word(0)[unsafe_offset=0].store(Int64(index + 1))
        work_stage(run, index)
        var done = run.word(2 + index * 2)
        var blocks = Int64(st.blocks)
        var spins = 0
        while done[unsafe_offset=0].load() < blocks:
            spins += 1
            if spins > 2000:
                os_yield_thread()
        if st.kind == STAGE_SUBSTEP_HOOK and run.has_substep_hook:
            run.substep_hook_fn(
                run.substep_hook_ctx, run.bodies, run.h, Float32(st.first) * run.h, STAGE_HOOK_POST, st.blocks
            )
    run.word(0)[unsafe_offset=0].store(Int64(STAGE_DONE))


def help(run: SolverRun):
    """A helping task: runs the blocks of each stage the leader publishes."""
    comptime if CompilationTarget.is_linux():
        if not (run.has_substep_hook and run.substep_hook_blocks > 1):
            var cpu = Int(external_call["sched_getcpu", Int32]())
            if cpu >= 0 and cpu < len(run.cpus) and not run.cpus[cpu]:
                return
    var seen = Int64(0)
    var spins = 0
    while True:
        var current = run.word(0)[unsafe_offset=0].load()
        if current >= Int64(STAGE_DONE):
            return
        if current != seen and current > 0:
            seen = current
            work_stage(run, Int(current) - 1)
            spins = 0
            continue
        spins += 1
        if spins > 2000:
            os_yield_thread()
        if spins > 200000:
            return


def run_solver_task(context: Int, chunk: Int):
    ref run = Pointer[SolverRun, origin=MutAnyOrigin](unsafe_from_address=context)[unsafe_offset=0]
    if chunk == 0:
        lead(run)
    else:
        help(run)


def ccd_cpus() -> List[Bool]:
    return parse_cpu_list(read_small("/sys/devices/system/cpu/cpu0/cache/index3/shared_cpu_list"))


def read_small(path: String) -> String:
    var fd = open_read(path)
    if fd < 0:
        return String()
    var data = List[UInt8](length=256, fill=0)
    var count = Int(external_call["read", Int64](Int32(fd), data.unsafe_ptr(), Int64(255)))
    close_fd(fd)
    if count <= 0:
        return String()
    data.resize(count, 0)
    return String(unsafe_from_utf8=data)


def parse_cpu_list(text: String) -> List[Bool]:
    var mask = List[Bool]()
    var any = False
    for part in text.strip().split(","):
        var item = String(part).strip()
        if item.byte_length() == 0:
            continue
        var ends = item.split("-")
        try:
            var low = Int(String(ends[0]).strip())
            var high = Int(String(ends[len(ends) - 1]).strip())
            if low < 0 or high < low or high > 4095:
                continue
            while len(mask) <= high:
                mask.append(False)
            for cpu in range(low, high + 1):
                mask[cpu] = True
                any = True
        except:
            continue
    if not any:
        return List[Bool](length=1024, fill=True)
    return mask^


def count_cpus(mask: List[Bool]) -> Int:
    var count = 0
    for allowed in mask:
        if allowed:
            count += 1
    return count


def pool_workers(pool_address: Int) -> Int:
    if pool_address == 0:
        return 0
    ref pool = Pointer[JobPool, origin=MutAnyOrigin](unsafe_from_address=pool_address)[unsafe_offset=0]
    if not pool.allocated():
        return 0
    return pool.workers


def solver_softness(settings: SolverSettings, h: Float32) -> Tuple[Softness, Softness]:
    """Contact softness between dynamic bodies and against static bodies (twice as
    stiff, both strictly Nyquist-capped at `0.25 / h`)."""
    var nyquist = Float32(0.25) / h
    var dyn_hertz = min(settings.contact_hertz, nyquist)
    var static_hertz = min(Float32(2.0) * settings.contact_hertz, nyquist)
    return (
        make_soft(dyn_hertz, settings.damping_ratio, h),
        make_soft(static_hertz, settings.damping_ratio, h),
    )


@fieldwise_init
struct _SavedBodyMass(Copyable, ImplicitlyCopyable, Movable):
    var idx: Int
    var inv_mass: Float32
    var ixx: Float32
    var iyy: Float32
    var izz: Float32
    var ixy: Float32
    var ixz: Float32
    var iyz: Float32
    var ib_x: Float32
    var ib_y: Float32
    var ib_z: Float32


def _condition_supported_mass_ratios_into(
    mut bodies: SolverBodies,
    manifolds: List[Manifold],
    joint_rows: List[JointRow],
    s6_sa: List[Int],
    s6_sb: List[Int],
    attach_bodies: List[Int],
    mut saved: List[_SavedBodyMass],
    mut has_support: List[Bool],
    mut sup_dir: List[Vec3],
    mut orig_mass: List[Float32],
    mut virt_mass: List[Float32],
):
    """Zero-alloc mass-ratio conditioning reusing caller-owned workspace scratch buffers (#037)."""
    saved.clear()
    var n_bodies = bodies.count
    var n_s6 = min(len(s6_sa), len(s6_sb))
    if n_bodies < 2 or (len(manifolds) + len(joint_rows) + n_s6 + len(attach_bodies)) < 2:
        return

    has_support.clear()
    has_support.resize(n_bodies, False)
    sup_dir.clear()
    sup_dir.resize(n_bodies, Vec3())

    for k in range(len(attach_bodies)):
        var ab = attach_bodies[k]
        if ab >= 0 and ab < n_bodies and bodies.inv_mass[ab] > Float32(0.0):
            has_support[ab] = True
            sup_dir[ab] = Vec3(0.0, 1.0, 0.0)

    for k in range(len(manifolds)):
        ref m = manifolds[k]
        if not m.b_moves and m.ia >= 0 and m.ia < n_bodies and bodies.inv_mass[m.ia] > Float32(0.0):
            has_support[m.ia] = True
            sup_dir[m.ia] = (sup_dir[m.ia] + m.normal).normalized()
    # Grounded joints (standard & 6-DOF) also anchor support into dynamic bodies
    for k in range(len(joint_rows)):
        var a = joint_rows[k].a
        var b = joint_rows[k].b
        var dyn_a = a >= 0 and a < n_bodies and bodies.inv_mass[a] > Float32(0.0)
        var dyn_b = b >= 0 and b < n_bodies and bodies.inv_mass[b] > Float32(0.0)
        if dyn_b and not dyn_a:
            has_support[b] = True
            if dot_v(sup_dir[b], sup_dir[b]) < Float32(1.0e-6):
                sup_dir[b] = Vec3(0.0, 1.0, 0.0)
        elif dyn_a and not dyn_b:
            has_support[a] = True
            if dot_v(sup_dir[a], sup_dir[a]) < Float32(1.0e-6):
                sup_dir[a] = Vec3(0.0, 1.0, 0.0)
    for k in range(n_s6):
        var a = s6_sa[k]
        var b = s6_sb[k]
        var dyn_a = a >= 0 and a < n_bodies and bodies.inv_mass[a] > Float32(0.0)
        var dyn_b = b >= 0 and b < n_bodies and bodies.inv_mass[b] > Float32(0.0)
        if dyn_b and not dyn_a:
            has_support[b] = True
            if dot_v(sup_dir[b], sup_dir[b]) < Float32(1.0e-6):
                sup_dir[b] = Vec3(0.0, 1.0, 0.0)
        elif dyn_a and not dyn_b:
            has_support[a] = True
            if dot_v(sup_dir[a], sup_dir[a]) < Float32(1.0e-6):
                sup_dir[a] = Vec3(0.0, 1.0, 0.0)

    for _ in range(6):
        var changed = False
        for k in range(len(manifolds)):
            ref m = manifolds[k]
            if not m.b_moves:
                continue
            var ia = m.ia
            var ib = m.ib
            if ia < 0 or ia >= n_bodies or ib < 0 or ib >= n_bodies:
                continue
            if has_support[ib] and not has_support[ia] and bodies.inv_mass[ia] > Float32(0.0):
                if dot_v(m.normal, sup_dir[ib]) > Float32(0.15):
                    has_support[ia] = True
                    sup_dir[ia] = m.normal
                    changed = True
            if has_support[ia] and not has_support[ib] and bodies.inv_mass[ib] > Float32(0.0):
                if dot_v(-m.normal, sup_dir[ia]) > Float32(0.15):
                    has_support[ib] = True
                    sup_dir[ib] = -m.normal
                    changed = True
        for k in range(len(joint_rows)):
            var ia = joint_rows[k].a
            var ib = joint_rows[k].b
            if ia < 0 or ia >= n_bodies or ib < 0 or ib >= n_bodies:
                continue
            if has_support[ib] and not has_support[ia] and bodies.inv_mass[ia] > Float32(0.0):
                has_support[ia] = True
                sup_dir[ia] = sup_dir[ib]
                changed = True
            elif has_support[ia] and not has_support[ib] and bodies.inv_mass[ib] > Float32(0.0):
                has_support[ib] = True
                sup_dir[ib] = sup_dir[ia]
                changed = True
        for k in range(n_s6):
            var ia = s6_sa[k]
            var ib = s6_sb[k]
            if ia < 0 or ia >= n_bodies or ib < 0 or ib >= n_bodies:
                continue
            if has_support[ib] and not has_support[ia] and bodies.inv_mass[ia] > Float32(0.0):
                has_support[ia] = True
                sup_dir[ia] = sup_dir[ib]
                changed = True
            elif has_support[ia] and not has_support[ib] and bodies.inv_mass[ib] > Float32(0.0):
                has_support[ib] = True
                sup_dir[ib] = sup_dir[ia]
                changed = True
        if not changed:
            break

    orig_mass.clear()
    orig_mass.resize(n_bodies, Float32(0.0))
    virt_mass.clear()
    virt_mass.resize(n_bodies, Float32(0.0))
    for i in range(n_bodies):
        if bodies.inv_mass[i] > Float32(1.0e-12):
            var om = Float32(1.0) / bodies.inv_mass[i]
            orig_mass[i] = om
            virt_mass[i] = om

    for _ in range(6):
        var updated = False
        for k in range(len(manifolds)):
            ref m = manifolds[k]
            if not m.b_moves:
                continue
            var ia = m.ia
            var ib = m.ib
            if ia < 0 or ia >= n_bodies or ib < 0 or ib >= n_bodies:
                continue
            if orig_mass[ia] <= Float32(0.0) or orig_mass[ib] <= Float32(0.0):
                continue
            if has_support[ib] and dot_v(m.normal, sup_dir[ib]) > Float32(0.15):
                if virt_mass[ia] > Float32(4.0) * orig_mass[ib]:
                    var cand = Float32(0.5) * virt_mass[ia]
                    if cand > virt_mass[ib] + Float32(1.0e-4):
                        virt_mass[ib] = cand
                        updated = True
            if has_support[ia] and dot_v(-m.normal, sup_dir[ia]) > Float32(0.15):
                if virt_mass[ib] > Float32(4.0) * orig_mass[ia]:
                    var cand = Float32(0.5) * virt_mass[ib]
                    if cand > virt_mass[ia] + Float32(1.0e-4):
                        virt_mass[ia] = cand
                        updated = True
        for k in range(len(joint_rows)):
            var ia = joint_rows[k].a
            var ib = joint_rows[k].b
            if ia < 0 or ia >= n_bodies or ib < 0 or ib >= n_bodies:
                continue
            if orig_mass[ia] <= Float32(0.0) or orig_mass[ib] <= Float32(0.0):
                continue
            if has_support[ib] and virt_mass[ia] > Float32(8.0) * orig_mass[ib]:
                var cand = Float32(0.25) * virt_mass[ia]
                if cand > virt_mass[ib] + Float32(1.0e-4):
                    virt_mass[ib] = cand
                    updated = True
            if has_support[ia] and virt_mass[ib] > Float32(8.0) * orig_mass[ia]:
                var cand = Float32(0.25) * virt_mass[ib]
                if cand > virt_mass[ia] + Float32(1.0e-4):
                    virt_mass[ia] = cand
                    updated = True
        for k in range(n_s6):
            var ia = s6_sa[k]
            var ib = s6_sb[k]
            if ia < 0 or ia >= n_bodies or ib < 0 or ib >= n_bodies:
                continue
            if orig_mass[ia] <= Float32(0.0) or orig_mass[ib] <= Float32(0.0):
                continue
            if has_support[ib] and virt_mass[ia] > Float32(8.0) * orig_mass[ib]:
                var cand = Float32(0.25) * virt_mass[ia]
                if cand > virt_mass[ib] + Float32(1.0e-4):
                    virt_mass[ib] = cand
                    updated = True
            if has_support[ia] and virt_mass[ib] > Float32(8.0) * orig_mass[ia]:
                var cand = Float32(0.25) * virt_mass[ib]
                if cand > virt_mass[ia] + Float32(1.0e-4):
                    virt_mass[ia] = cand
                    updated = True
        if not updated:
            break

    for i in range(n_bodies):
        if orig_mass[i] > Float32(0.0) and virt_mass[i] > orig_mass[i] * Float32(1.01):
            saved.append(
                _SavedBodyMass(
                    i,
                    bodies.inv_mass[i],
                    bodies.ixx[i],
                    bodies.iyy[i],
                    bodies.izz[i],
                    bodies.ixy[i],
                    bodies.ixz[i],
                    bodies.iyz[i],
                    bodies.ib_x[i],
                    bodies.ib_y[i],
                    bodies.ib_z[i],
                )
            )
            var inv_scale = orig_mass[i] / virt_mass[i]
            var fwd_scale = virt_mass[i] / orig_mass[i]
            bodies.inv_mass[i] *= inv_scale
            bodies.ixx[i] *= inv_scale
            bodies.iyy[i] *= inv_scale
            bodies.izz[i] *= inv_scale
            bodies.ixy[i] *= inv_scale
            bodies.ixz[i] *= inv_scale
            bodies.iyz[i] *= inv_scale
            if bodies.ib_x[i] > Float32(0.0):
                bodies.ib_x[i] *= fwd_scale
                bodies.ib_y[i] *= fwd_scale
                bodies.ib_z[i] *= fwd_scale


def _condition_supported_mass_ratios(
    mut bodies: SolverBodies,
    manifolds: List[Manifold],
    joint_rows: List[JointRow] = List[JointRow](),
    s6_sa: List[Int] = List[Int](),
    s6_sb: List[Int] = List[Int](),
    attach_bodies: List[Int] = List[Int](),
) -> List[_SavedBodyMass]:
    """Backwards-compatible wrapper over `_condition_supported_mass_ratios_into`."""
    var saved = List[_SavedBodyMass]()
    var has_support = List[Bool]()
    var sup_dir = List[Vec3]()
    var orig_mass = List[Float32]()
    var virt_mass = List[Float32]()
    _condition_supported_mass_ratios_into(
        bodies, manifolds, joint_rows, s6_sa, s6_sb, attach_bodies,
        saved, has_support, sup_dir, orig_mass, virt_mass,
    )
    return saved^


def _restore_supported_mass_ratios(mut bodies: SolverBodies, saved: List[_SavedBodyMass]):
    for k in range(len(saved)):
        var s = saved[k]
        var i = s.idx
        bodies.inv_mass[i] = s.inv_mass
        bodies.ixx[i] = s.ixx
        bodies.iyy[i] = s.iyy
        bodies.izz[i] = s.izz
        bodies.ixy[i] = s.ixy
        bodies.ixz[i] = s.ixz
        bodies.iyz[i] = s.iyz
        bodies.ib_x[i] = s.ib_x
        bodies.ib_y[i] = s.ib_y
        bodies.ib_z[i] = s.ib_z


struct SolveResult(Copyable, Movable):
    var batches: Int
    var stages: Int
    var tasks: Int
    var overflow: Int
    var broken_joints: List[Int]
    var islands_solved: Int
    var joint_colors_used: Int
    var effective_mass_refreshes: Int
    var island_parallel_used: Bool
    var lockfree_islands: Int

    def __init__(out self):
        self.batches = 0
        self.stages = 0
        self.tasks = 0
        self.overflow = 0
        self.broken_joints = List[Int]()
        self.islands_solved = 0
        self.joint_colors_used = 0
        self.effective_mass_refreshes = 0
        self.island_parallel_used = False
        self.lockfree_islands = 0


struct SolverWorkspace(Movable):
    """Persisted solver scratch buffers reused across ticks so `PhysicsWorld.step`
    avoids per-tick heap allocations for `WideContacts` (both global and per-island pools),
    colour buckets, stages, and words."""
    var contacts: WideContacts
    var island_contacts: List[WideContacts]
    var island_slots: List[List[Int]]
    var island_batch_counts: List[Int]
    var body_skip_mask: List[UInt8]
    var serial_list: List[Int]
    var colour_lists: List[List[Int]]
    var colour_first: List[Int]
    var colour_batches: List[Int]
    var rows: List[JointRow]
    var joint_order: List[Int]
    var joint_color_first: List[Int]
    var joint_color_count: List[Int]
    var joint_overflow_first: Int
    var joint_overflow_count: Int
    var broken_flags: List[Int]
    var s6_order: List[Int]
    var s6_color_first: List[Int]
    var s6_color_count: List[Int]
    var s6_overflow_first: Int
    var s6_overflow_count: Int
    var broken_s6_flags: List[Int]
    var broken_indices: List[Int]
    var run: SolverRun
    var pos_scale: List[Float32]
    var has_pos_scale: Bool
    # Persistent zero-alloc per-tick solver/island/conditioning scratch (#037)
    var s6_a_scratch: List[Int]
    var s6_b_scratch: List[Int]
    var cond_saved: List[_SavedBodyMass]
    var cond_has_support: List[Bool]
    var cond_sup_dir: List[Vec3]
    var cond_orig_mass: List[Float32]
    var cond_virt_mass: List[Float32]
    var body_moves: List[Bool]
    var c_a: List[Int]
    var c_b: List[Int]
    var j_a: List[Int]
    var j_b: List[Int]
    var partition: SolverIslandPartition
    var hooked_body: List[Bool]
    var small_islands: List[Int]
    var large_islands: List[Int]
    var solved_manifold: List[Bool]
    var solved_joint: List[Bool]
    var solved_s6: List[Bool]
    var joint_graph: ConstraintGraph
    var joint_colors: List[Int]
    var s6_colors: List[Int]

    def __init__(out self):
        self.contacts = WideContacts()
        self.island_contacts = List[WideContacts]()
        self.island_slots = List[List[Int]]()
        self.island_batch_counts = List[Int]()
        self.body_skip_mask = List[UInt8]()
        self.serial_list = List[Int]()
        self.colour_lists = List[List[Int]](capacity=GRAPH_COLOURS)
        for _ in range(GRAPH_COLOURS):
            self.colour_lists.append(List[Int]())
        self.colour_first = List[Int](length=GRAPH_COLOURS, fill=0)
        self.colour_batches = List[Int](length=GRAPH_COLOURS, fill=0)
        self.rows = List[JointRow]()
        self.joint_order = List[Int]()
        self.joint_color_first = List[Int](length=GRAPH_COLOURS, fill=0)
        self.joint_color_count = List[Int](length=GRAPH_COLOURS, fill=0)
        self.joint_overflow_first = 0
        self.joint_overflow_count = 0
        self.broken_flags = List[Int]()
        self.s6_order = List[Int]()
        self.s6_color_first = List[Int](length=GRAPH_COLOURS, fill=0)
        self.s6_color_count = List[Int](length=GRAPH_COLOURS, fill=0)
        self.s6_overflow_first = 0
        self.s6_overflow_count = 0
        self.broken_s6_flags = List[Int]()
        self.broken_indices = List[Int]()
        self.run = SolverRun()
        self.pos_scale = List[Float32]()
        self.has_pos_scale = False
        self.s6_a_scratch = List[Int]()
        self.s6_b_scratch = List[Int]()
        self.cond_saved = List[_SavedBodyMass]()
        self.cond_has_support = List[Bool]()
        self.cond_sup_dir = List[Vec3]()
        self.cond_orig_mass = List[Float32]()
        self.cond_virt_mass = List[Float32]()
        self.body_moves = List[Bool]()
        self.c_a = List[Int]()
        self.c_b = List[Int]()
        self.j_a = List[Int]()
        self.j_b = List[Int]()
        self.partition = SolverIslandPartition()
        self.hooked_body = List[Bool]()
        self.small_islands = List[Int]()
        self.large_islands = List[Int]()
        self.solved_manifold = List[Bool]()
        self.solved_joint = List[Bool]()
        self.solved_s6 = List[Bool]()
        self.joint_graph = ConstraintGraph()
        self.joint_colors = List[Int]()
        self.s6_colors = List[Int]()

    def ensure_island_pool(mut self, count: Int):
        while len(self.island_contacts) < count:
            self.island_contacts.append(WideContacts())
        while len(self.island_slots) < count:
            self.island_slots.append(List[Int]())
        if len(self.island_batch_counts) < count:
            self.island_batch_counts.resize(count, 0)
        for i in range(count):
            self.island_batch_counts[i] = 0

    def reset_pos_scale(mut self, count: Int):
        if len(self.pos_scale) < count:
            self.pos_scale.resize(count, Float32(1.0))
        for i in range(count):
            self.pos_scale[i] = Float32(1.0)
        self.has_pos_scale = False

    def set_pos_scale(mut self, si: Int, scale: Float32):
        if si >= 0 and si < len(self.pos_scale):
            self.pos_scale[si] = max(Float32(0.0), min(Float32(1.0), scale))
            if self.pos_scale[si] < Float32(0.9999):
                self.has_pos_scale = True


@fieldwise_init
struct _IslandParallelCtx(Copyable, ImplicitlyCopyable, Movable):
    var bodies_ptr: Int
    var manifolds_ptr: Int
    var joints_ptr: Int
    var rows_ptr: Int
    var broken_flags_ptr: Int
    var s6_joints_ptr: Int
    var s6_indices_ptr: Int
    var s6_sa_ptr: Int
    var s6_sb_ptr: Int
    var broken_s6_flags_ptr: Int
    var islands_ptr: Int
    var island_indices_ptr: Int
    var island_contacts_ptr: Int
    var island_slots_ptr: Int
    var batch_counts_ptr: Int
    var pos_scale_ptr: Int
    var pos_scale_count: Int
    var has_pos_scale: Bool
    var has_joints: Bool
    var has_s6: Bool
    var substeps: Int
    var h: Float32
    var inv_h: Float32
    var soft_dyn: Softness
    var soft_static: Softness
    var settings: SolverSettings


def _solve_single_island_lockfree(ctx: _IslandParallelCtx, job_idx: Int):
    """Runs ALL substeps for one independent `<= 64`-body island completely lock-free in cache
    using pooled `SolverWorkspace.island_contacts[job_idx]` scratch, including live substep
    effective-mass refresh after every position integration."""
    ref bodies = Pointer[SolverBodies, origin=MutAnyOrigin](unsafe_from_address=ctx.bodies_ptr)[unsafe_offset=0]
    ref manifolds = Pointer[List[Manifold], origin=MutAnyOrigin](unsafe_from_address=ctx.manifolds_ptr)[unsafe_offset=0]
    ref islands = Pointer[List[SolverIslandSlice], origin=MutAnyOrigin](unsafe_from_address=ctx.islands_ptr)[unsafe_offset=0]
    var idx_ptr = Pointer[Int, origin=MutAnyOrigin](unsafe_from_address=ctx.island_indices_ptr)
    var island_idx = idx_ptr[unsafe_offset=job_idx]
    ref isl = islands[island_idx]
    ref pool_contacts = Pointer[List[WideContacts], origin=MutAnyOrigin](unsafe_from_address=ctx.island_contacts_ptr)[unsafe_offset=0]
    ref pool_slots = Pointer[List[List[Int]], origin=MutAnyOrigin](unsafe_from_address=ctx.island_slots_ptr)[unsafe_offset=0]
    ref local_contacts = pool_contacts[job_idx]
    ref contact_slots = pool_slots[job_idx]
    contact_slots.clear()
    var n_m = len(isl.manifolds)
    if n_m > 0:
        # Consecutive contacts may share a SIMD batch when their writable
        # bodies are disjoint. A conflict starts a new batch in solver order.
        var batch = 0
        var first = 0
        for k in range(n_m):
            ref m = manifolds[isl.manifolds[k]]
            var start_batch = k - first == LANES
            if not start_batch:
                for j in range(first, k):
                    ref prev = manifolds[isl.manifolds[j]]
                    if (m.ia < bodies.count and (m.ia == prev.ia or m.ia == prev.ib)) or (
                        m.ib < bodies.count and (m.ib == prev.ia or m.ib == prev.ib)
                    ):
                        start_batch = True
                        break
            if start_batch:
                batch += 1
                first = k
            contact_slots.append(batch * LANES + k - first)
        local_contacts.reset(batch + 1, bodies.static_index)
        for k in range(n_m):
            var mi = isl.manifolds[k]
            local_contacts.put(
                contact_slots[k] // LANES, contact_slots[k] % LANES,
                mi, manifolds[mi], manifolds[mi].ia, manifolds[mi].ib,
                bodies, ctx.soft_dyn, ctx.soft_static,
                ctx.settings.warm_starting, ctx.settings.rolling_resistance,
            )
    else:
        local_contacts.batches = 0

    var batch_counts = Pointer[Int, origin=MutAnyOrigin](unsafe_from_address=ctx.batch_counts_ptr)
    batch_counts[unsafe_offset=job_idx] = local_contacts.batches

    var n_isl_bodies = len(isl.bodies)
    var n_isl_joints = len(isl.joint_rows)
    var n_isl_s6 = len(isl.s6_entries)

    for substep in range(ctx.substeps):
        for bi in range(n_isl_bodies):
            bodies.integrate_velocity_single(
                isl.bodies[bi], ctx.h, ctx.settings.max_speed, MAX_TURN_PER_SUBSTEP
            )
        if substep == 0 and ctx.settings.warm_starting:
            for k in range(local_contacts.batches):
                warm_batch(local_contacts, bodies, k)
            if ctx.has_joints and n_isl_joints > 0:
                ref joints = Pointer[List[Joint], origin=MutAnyOrigin](unsafe_from_address=ctx.joints_ptr)[unsafe_offset=0]
                ref rows = Pointer[List[JointRow], origin=MutAnyOrigin](unsafe_from_address=ctx.rows_ptr)[unsafe_offset=0]
                for jk in range(n_isl_joints):
                    var rk = isl.joint_rows[jk]
                    ref row = rows[rk]
                    if not joints[row.joint].broken:
                        joint_warm(joints[row.joint], row, bodies)
            if ctx.has_s6 and n_isl_s6 > 0:
                ref s6_list = Pointer[List[SixDofMotorJoint], origin=MutAnyOrigin](unsafe_from_address=ctx.s6_joints_ptr)[unsafe_offset=0]
                ref s6_idx = Pointer[List[Int], origin=MutAnyOrigin](unsafe_from_address=ctx.s6_indices_ptr)[unsafe_offset=0]
                ref s6_sa = Pointer[List[Int], origin=MutAnyOrigin](unsafe_from_address=ctx.s6_sa_ptr)[unsafe_offset=0]
                ref s6_sb = Pointer[List[Int], origin=MutAnyOrigin](unsafe_from_address=ctx.s6_sb_ptr)[unsafe_offset=0]
                for sk in range(n_isl_s6):
                    var k = isl.s6_entries[sk]
                    var ji = s6_idx[k]
                    if not s6_list[ji].broken:
                        s6_list[ji].warm_start(s6_sa[k], s6_sb[k], bodies)

        # Live substep effective mass refresh before SOLVE (substep > 0) so SOLVE & RELAX share K^-1
        if substep > 0 and n_m > 0:
            local_contacts.refresh_effective_masses(bodies)

        # Solve pass (with push-out bias)
        for k in range(local_contacts.batches):
            solve_batch(local_contacts, bodies, k, ctx.inv_h, True, ctx.settings.push_max_speed)
        if ctx.has_joints and n_isl_joints > 0:
            ref joints = Pointer[List[Joint], origin=MutAnyOrigin](unsafe_from_address=ctx.joints_ptr)[unsafe_offset=0]
            ref rows = Pointer[List[JointRow], origin=MutAnyOrigin](unsafe_from_address=ctx.rows_ptr)[unsafe_offset=0]
            ref bflags = Pointer[List[Int], origin=MutAnyOrigin](unsafe_from_address=ctx.broken_flags_ptr)[unsafe_offset=0]
            for jk in range(n_isl_joints):
                var rk = isl.joint_rows[jk]
                ref row = rows[rk]
                if joints[row.joint].broken:
                    continue
                joints[row.joint].force_impulse = Vec3()
                joints[row.joint].torque_impulse = Vec3()
                joint_solve(joints[row.joint], row, bodies, ctx.h, True)
                if joint_should_break(joints[row.joint], ctx.inv_h):
                    joints[row.joint].broken = True
                    joints[row.joint].linear_impulse = Vec3()
                    joints[row.joint].angular_impulse = Vec3()
                    joints[row.joint].axial_impulse = 0
                    joints[row.joint].motor_impulse = 0
                    joints[row.joint].lower_impulse = 0
                    joints[row.joint].upper_impulse = 0
                    joints[row.joint].swing_impulse = 0
                    joints[row.joint].friction_impulse = 0
                    bflags[rk] = 1
        if ctx.has_s6 and n_isl_s6 > 0:
            ref s6_list = Pointer[List[SixDofMotorJoint], origin=MutAnyOrigin](unsafe_from_address=ctx.s6_joints_ptr)[unsafe_offset=0]
            ref s6_idx = Pointer[List[Int], origin=MutAnyOrigin](unsafe_from_address=ctx.s6_indices_ptr)[unsafe_offset=0]
            ref s6_sa = Pointer[List[Int], origin=MutAnyOrigin](unsafe_from_address=ctx.s6_sa_ptr)[unsafe_offset=0]
            ref s6_sb = Pointer[List[Int], origin=MutAnyOrigin](unsafe_from_address=ctx.s6_sb_ptr)[unsafe_offset=0]
            ref bs6 = Pointer[List[Int], origin=MutAnyOrigin](unsafe_from_address=ctx.broken_s6_flags_ptr)[unsafe_offset=0]
            for sk in range(n_isl_s6):
                var k = isl.s6_entries[sk]
                var ji = s6_idx[k]
                if s6_list[ji].broken:
                    continue
                s6_list[ji].solve_step(s6_sa[k], s6_sb[k], bodies, ctx.h, True)
                if s6_list[ji].broken:
                    bs6[k] = 1

        # Integrate positions + rotate world inertias
        for bi in range(n_isl_bodies):
            var idx = isl.bodies[bi]
            var ps = Float32(1.0)
            if ctx.has_pos_scale and ctx.pos_scale_ptr != 0 and idx < ctx.pos_scale_count:
                var ps_ptr = Pointer[Float32, origin=MutAnyOrigin](unsafe_from_address=ctx.pos_scale_ptr)
                ps = ps_ptr[unsafe_offset=idx]
            bodies.integrate_position_single(idx, ctx.h, ps)

        # Relax pass (no bias)
        if ctx.settings.relax:
            for k in range(local_contacts.batches):
                solve_batch(local_contacts, bodies, k, ctx.inv_h, False, ctx.settings.push_max_speed)
            if ctx.has_joints and n_isl_joints > 0:
                ref joints = Pointer[List[Joint], origin=MutAnyOrigin](unsafe_from_address=ctx.joints_ptr)[unsafe_offset=0]
                ref rows = Pointer[List[JointRow], origin=MutAnyOrigin](unsafe_from_address=ctx.rows_ptr)[unsafe_offset=0]
                for jk in range(n_isl_joints):
                    var rk = isl.joint_rows[jk]
                    ref row = rows[rk]
                    if not joints[row.joint].broken:
                        joint_solve(joints[row.joint], row, bodies, ctx.h, False)
            if ctx.has_s6 and n_isl_s6 > 0:
                ref s6_list = Pointer[List[SixDofMotorJoint], origin=MutAnyOrigin](unsafe_from_address=ctx.s6_joints_ptr)[unsafe_offset=0]
                ref s6_idx = Pointer[List[Int], origin=MutAnyOrigin](unsafe_from_address=ctx.s6_indices_ptr)[unsafe_offset=0]
                ref s6_sa = Pointer[List[Int], origin=MutAnyOrigin](unsafe_from_address=ctx.s6_sa_ptr)[unsafe_offset=0]
                ref s6_sb = Pointer[List[Int], origin=MutAnyOrigin](unsafe_from_address=ctx.s6_sb_ptr)[unsafe_offset=0]
                for sk in range(n_isl_s6):
                    var k = isl.s6_entries[sk]
                    var ji = s6_idx[k]
                    if not s6_list[ji].broken:
                        s6_list[ji].solve_step(s6_sa[k], s6_sb[k], bodies, ctx.h, False)

    # Final restitution pass and write-back to manifolds
    for k in range(local_contacts.batches):
        restitution_batch(local_contacts, bodies, k, ctx.settings.restitution_threshold)
    for k in range(n_m):
        var mi = isl.manifolds[k]
        local_contacts.take(contact_slots[k] // LANES, contact_slots[k] % LANES, manifolds[mi])


def _run_island_parallel_job(context: Int, chunk: Int):
    ref ctx = Pointer[_IslandParallelCtx, origin=MutAnyOrigin](unsafe_from_address=context)[unsafe_offset=0]
    _solve_single_island_lockfree(ctx, chunk)


def _independent_static_contacts(
    bodies: SolverBodies, manifolds: List[Manifold], mut occupied: List[Bool],
) -> Bool:
    """A contact-only step can skip partitioning if no two rows write the same body."""
    if len(manifolds) > bodies.count:
        return False
    occupied.clear()
    occupied.resize(bodies.count, False)
    for m in manifolds:
        if m.b_moves or m.ib != bodies.static_index or m.ia < 0 or m.ia >= bodies.count or occupied[m.ia]:
            return False
        occupied[m.ia] = True
    return True


def _solve_independent_contacts(
    mut bodies: SolverBodies, mut manifolds: List[Manifold], mut contacts: WideContacts,
    settings: SolverSettings, substeps: Int, h: Float32, inv_h: Float32,
    soft: Tuple[Softness, Softness],
) -> SolveResult:
    """Run disjoint static contacts in a single sequence of SIMD batches.
    No dynamic pair can transfer support, and each moving body is its own island.
    The kernels and substep order match the staged solver."""
    var result = SolveResult()
    result.tasks = 1
    for i in range(bodies.count):
        if bodies.inv_mass[i] > 0:
            result.islands_solved += 1
    if bodies.count > 0:
        result.islands_solved = max(1, result.islands_solved)
    var batches = (len(manifolds) + LANES - 1) // LANES
    result.batches = batches
    contacts.reset(batches, bodies.static_index)
    for i in range(len(manifolds)):
        ref m = manifolds[i]
        if m.colour < 0 or m.colour >= GRAPH_COLOURS:
            result.overflow += 1
        contacts.put(i // LANES, i % LANES, i, m, m.ia, m.ib, bodies,
                     soft[0], soft[1], settings.warm_starting, settings.rolling_resistance)
    var body_batches = bodies.padded // LANES
    for substep in range(substeps):
        for batch in range(body_batches):
            bodies.integrate_velocities(batch, h, settings.max_speed, MAX_TURN_PER_SUBSTEP)
        if substep == 0:
            if settings.warm_starting and batches > 0:
                for batch in range(batches):
                    if len(manifolds) - batch * LANES <= LANES // 2:
                        _warm_batch[True, LANES // 2](contacts, bodies, batch)
                    else:
                        _warm_batch[True, LANES](contacts, bodies, batch)
                result.stages += 1
        elif batches > 0:
            contacts.refresh_effective_masses(bodies)
            result.effective_mass_refreshes += 1
            result.stages += 1
        for batch in range(batches):
            if len(manifolds) - batch * LANES <= LANES // 2:
                _solve_batch[True, LANES // 2](contacts, bodies, batch, inv_h, True, settings.push_max_speed)
            else:
                _solve_batch[True, LANES](contacts, bodies, batch, inv_h, True, settings.push_max_speed)
        for batch in range(body_batches):
            bodies.integrate_positions(batch, h)
        if body_batches > 0:
            result.stages += 2
        if batches > 0:
            result.stages += 1
            if settings.relax:
                for batch in range(batches):
                    if len(manifolds) - batch * LANES <= LANES // 2:
                        _solve_batch[True, LANES // 2](contacts, bodies, batch, inv_h, False, settings.push_max_speed)
                    else:
                        _solve_batch[True, LANES](contacts, bodies, batch, inv_h, False, settings.push_max_speed)
                result.stages += 1

    if batches > 0:
        for batch in range(batches):
            restitution_batch(contacts, bodies, batch, settings.restitution_threshold)
        result.stages += 1
    for i in range(len(manifolds)):
        contacts.take(i // LANES, i % LANES, manifolds[i])
    return result^


def _solve_impl(
    mut bodies: SolverBodies,
    mut manifolds: List[Manifold],
    mut joints: List[Joint],
    joint_rows: List[JointRow],
    s6_joints_ptr: Int,
    s6_indices_ptr: Int,
    s6_sa_ptr: Int,
    s6_sb_ptr: Int,
    broken_s6_out_ptr: Int,
    has_s6: Bool,
    settings: SolverSettings,
    dt: Float32,
    pool_address: Int,
    cpus: List[Bool],
    mut ws: SolverWorkspace,
    substep_hook_fn: SubstepHookFn = _noop_substep_hook,
    substep_hook_ctx: Int = 0,
    has_substep_hook: Bool = False,
    attach_bodies: List[Int] = List[Int](),
    substep_hook_blocks: Int = 1,
) -> SolveResult:
    """Unified Soft-Step solver over loaded bodies, coloured manifolds, coloured standard `Joint`s,
    and coloured `SixDofMotorJoint`s with island-parallel lock-free substep dispatch and live
    substep effective-mass recomputation."""
    set_sim_float_mode()
    var result = SolveResult()
    var substeps = max(1, min(64, settings.substeps))
    var h = dt / Float32(substeps)
    var inv_h = Float32(1.0) / h
    var soft = solver_softness(settings, h)

    # Active unbroken joints softened per joint.
    ws.rows.clear()
    var nyquist = Float32(0.25) / h
    for row in joint_rows:
        if row.joint < 0 or row.joint >= len(joints):
            continue
        if joints[row.joint].broken:
            continue
        var j = joints[row.joint]
        var linear_hertz = min(j.linear_hertz if j.linear_hertz > 0 else JOINT_HERTZ, nyquist)
        var angular_hertz = min(j.angular_hertz if j.angular_hertz > 0 else JOINT_HERTZ, nyquist)
        var damping = j.damping if j.damping > 0 else JOINT_DAMPING_RATIO
        ws.rows.append(
            JointRow(
                row.joint, row.a, row.b,
                make_soft(linear_hertz, damping, h),
                make_soft(angular_hertz, damping, h),
            )
        )
        joints[row.joint].force_impulse = Vec3()
        joints[row.joint].torque_impulse = Vec3()
        if not settings.warm_starting:
            joints[row.joint].linear_impulse = Vec3()
            joints[row.joint].angular_impulse = Vec3()
            joints[row.joint].axial_impulse = 0
            joints[row.joint].motor_impulse = 0
            joints[row.joint].lower_impulse = 0
            joints[row.joint].upper_impulse = 0
            joints[row.joint].swing_impulse = 0
            joints[row.joint].friction_impulse = 0

    ws.broken_indices.clear()
    ws.broken_flags.clear()
    ws.broken_flags.resize(len(ws.rows), 0)
    var n_s6 = 0
    if has_s6 and s6_indices_ptr != 0:
        n_s6 = len(Pointer[List[Int], origin=MutAnyOrigin](unsafe_from_address=s6_indices_ptr)[unsafe_offset=0])
    ws.broken_s6_flags.clear()
    ws.broken_s6_flags.resize(n_s6, 0)

    ws.s6_a_scratch.clear()
    ws.s6_b_scratch.clear()
    if has_s6 and n_s6 > 0:
        ref s6_sa_ref = Pointer[List[Int], origin=MutAnyOrigin](unsafe_from_address=s6_sa_ptr)[unsafe_offset=0]
        ref s6_sb_ref = Pointer[List[Int], origin=MutAnyOrigin](unsafe_from_address=s6_sb_ptr)[unsafe_offset=0]
        for k in range(n_s6):
            ws.s6_a_scratch.append(s6_sa_ref[k])
            ws.s6_b_scratch.append(s6_sb_ref[k])

    if (
        settings.force_serial and not has_substep_hook and not ws.has_pos_scale
        and len(attach_bodies) == 0 and len(ws.rows) == 0 and n_s6 == 0
        and _independent_static_contacts(bodies, manifolds, ws.body_moves)
    ):
        return _solve_independent_contacts(
            bodies, manifolds, ws.contacts, settings, substeps, h, inv_h, soft
        )

    _condition_supported_mass_ratios_into(
        bodies, manifolds, ws.rows, ws.s6_a_scratch, ws.s6_b_scratch, attach_bodies,
        ws.cond_saved, ws.cond_has_support, ws.cond_sup_dir, ws.cond_orig_mass, ws.cond_virt_mass,
    )

    # Partition dynamic bodies, contacts, joints, and 6-DOF joints into disjoint islands (zero-alloc #037).
    ws.body_moves.clear()
    for i in range(bodies.count):
        ws.body_moves.append(bodies.inv_mass[i] > Float32(0.0))
    ws.c_a.clear()
    ws.c_b.clear()
    for k in range(len(manifolds)):
        ws.c_a.append(manifolds[k].ia)
        ws.c_b.append(manifolds[k].ib if manifolds[k].b_moves else -1)
    ws.j_a.clear()
    ws.j_b.clear()
    for k in range(len(ws.rows)):
        ws.j_a.append(ws.rows[k].a)
        ws.j_b.append(ws.rows[k].b)

    partition_solver_islands_into(
        ws.partition, bodies.count, ws.body_moves, ws.c_a, ws.c_b, ws.j_a, ws.j_b, ws.s6_a_scratch, ws.s6_b_scratch
    )
    var n_islands = len(ws.partition.islands)
    result.islands_solved = max(1, n_islands) if bodies.count > 0 else 0

    # Hybrid lock-free island-parallel dispatch:
    # Partition islands into small (`<= 64` bodies and no substep-hooked bodies) and
    # large/hooked (`> 64` bodies or containing a body coupled to `STAGE_SUBSTEP_HOOK`).
    # All unhooked small islands execute lock-free across `JobPool` using pooled
    # `ws.island_contacts` EVEN when mega-islands or coupled deformables exist; hooked/mega
    # islands then run on the 24-colour staged path skipping already-solved small islands.
    ws.hooked_body.clear()
    ws.hooked_body.resize(bodies.count, False)
    if has_substep_hook:
        for ai in range(len(attach_bodies)):
            var ab = attach_bodies[ai]
            if ab >= 0 and ab < bodies.count:
                ws.hooked_body[ab] = True

    ws.small_islands.clear()
    ws.large_islands.clear()
    for isl_i in range(n_islands):
        var isl_hooked = False
        if has_substep_hook:
            ref ibodies = ws.partition.islands[isl_i].bodies
            for bi in range(len(ibodies)):
                var bidx = ibodies[bi]
                if bidx >= 0 and bidx < bodies.count and ws.hooked_body[bidx]:
                    isl_hooked = True
                    break
        if (not isl_hooked) and len(ws.partition.islands[isl_i].bodies) <= 64:
            ws.small_islands.append(isl_i)
        else:
            ws.large_islands.append(isl_i)

    ws.solved_manifold.clear()
    ws.solved_manifold.resize(len(manifolds), False)
    ws.solved_joint.clear()
    ws.solved_joint.resize(len(ws.rows), False)
    ws.solved_s6.clear()
    ws.solved_s6.resize(n_s6, False)
    var hybrid_used = False
    ws.body_skip_mask.clear()
    ws.body_skip_mask.resize(bodies.count, UInt8(0))

    var n_small = len(ws.small_islands)
    var n_large = len(ws.large_islands)
    if not settings.force_serial and n_small > 0 and (n_small >= 2 or n_large > 0 or has_substep_hook):
        ws.ensure_island_pool(n_small)
        var ctx = _IslandParallelCtx(
            Int(Pointer(to=bodies)),
            Int(Pointer(to=manifolds)),
            Int(Pointer(to=joints)) if len(ws.rows) > 0 else 0,
            Int(Pointer(to=ws.rows)),
            Int(Pointer(to=ws.broken_flags)),
            s6_joints_ptr if has_s6 else 0,
            s6_indices_ptr,
            s6_sa_ptr,
            s6_sb_ptr,
            Int(Pointer(to=ws.broken_s6_flags)),
            Int(Pointer(to=ws.partition.islands)),
            Int(ws.small_islands.unsafe_ptr()),
            Int(Pointer(to=ws.island_contacts)),
            Int(Pointer(to=ws.island_slots)),
            Int(ws.island_batch_counts.unsafe_ptr()),
            Int(ws.pos_scale.unsafe_ptr()) if (ws.has_pos_scale and len(ws.pos_scale) > 0) else 0,
            len(ws.pos_scale) if (ws.has_pos_scale and len(ws.pos_scale) > 0) else 0,
            ws.has_pos_scale and len(ws.pos_scale) > 0,
            len(ws.rows) > 0,
            has_s6 and n_s6 > 0,
            substeps,
            h,
            inv_h,
            soft[0],
            soft[1],
            settings,
        )
        if pool_address != 0 and n_small >= 2:
            run_jobs(pool_address, _run_island_parallel_job, Int(Pointer(to=ctx)), n_small, ZONE_SOLVER)
            result.tasks = min(n_small, 1 + pool_workers(pool_address))
        else:
            for si in range(n_small):
                _solve_single_island_lockfree(ctx, si)
            result.tasks = 1
        _ = len(ws.partition.islands)
        _ = len(ws.small_islands)
        _ = len(ws.pos_scale)
        result.island_parallel_used = True
        result.lockfree_islands = n_small
        for si in range(n_small):
            result.batches += ws.island_batch_counts[si]

        if n_large == 0 and not has_substep_hook:
            result.stages = substeps
            result.effective_mass_refreshes = substeps if len(manifolds) > 0 else 0
            # Collect broken joints deterministically in row order
            for rk in range(len(ws.rows)):
                if ws.broken_flags[rk] != 0:
                    ws.broken_indices.append(ws.rows[rk].joint)
            if has_s6 and n_s6 > 0 and broken_s6_out_ptr != 0:
                ref s6_idx_ref = Pointer[List[Int], origin=MutAnyOrigin](unsafe_from_address=s6_indices_ptr)[unsafe_offset=0]
                ref out_bs6 = Pointer[List[Int], origin=MutAnyOrigin](unsafe_from_address=broken_s6_out_ptr)[unsafe_offset=0]
                for sk in range(n_s6):
                    if ws.broken_s6_flags[sk] != 0:
                        out_bs6.append(s6_idx_ref[sk])
            _restore_supported_mass_ratios(bodies, ws.cond_saved)
            if len(ws.broken_indices) > 0:
                result.broken_joints = ws.broken_indices.copy()
            _ = len(ws.rows)
            return result^

        # Hybrid path: mark bodies/manifolds/joints solved by small islands so mega-island
        # 24-colour pass never double-integrates or double-solves them.
        hybrid_used = True
        for si in range(n_small):
            ref isl = ws.partition.islands[ws.small_islands[si]]
            for bi in range(len(isl.bodies)):
                var bidx = isl.bodies[bi]
                if bidx >= 0 and bidx < bodies.count:
                    ws.body_skip_mask[bidx] = UInt8(1)
            for mi in range(len(isl.manifolds)):
                var midx = isl.manifolds[mi]
                if midx >= 0 and midx < len(ws.solved_manifold):
                    ws.solved_manifold[midx] = True
            for ji in range(len(isl.joint_rows)):
                var jidx = isl.joint_rows[ji]
                if jidx >= 0 and jidx < len(ws.solved_joint):
                    ws.solved_joint[jidx] = True
            for ski in range(len(isl.s6_entries)):
                var sidx = isl.s6_entries[ski]
                if sidx >= 0 and sidx < len(ws.solved_s6):
                    ws.solved_s6[sidx] = True

    # Large-island / single-island / forced-serial path:
    # 1) Batches: overflow serial stage first, then colour by colour, eight manifolds each.
    ws.serial_list.clear()
    for c in range(GRAPH_COLOURS):
        ws.colour_lists[c].clear()
    for index in range(len(manifolds)):
        if hybrid_used and ws.solved_manifold[index]:
            continue
        var colour = manifolds[index].colour
        if colour >= GRAPH_COLOURS or colour < 0:
            ws.serial_list.append(index)
            result.overflow += 1
        else:
            ws.colour_lists[colour].append(index)
    # force_serial limits dispatch to the caller thread. A graph colour
    # already has disjoint writable bodies, so its contacts can still use
    # the full SIMD width in the same colour order. Overflow stays serial.
    var total = len(ws.serial_list)
    for colour in range(GRAPH_COLOURS):
        total += (len(ws.colour_lists[colour]) + LANES - 1) // LANES
    ws.contacts.reset(total, bodies.static_index)
    var batch = 0
    for index in ws.serial_list:
        ws.contacts.put(
            batch, 0, index, manifolds[index], manifolds[index].ia, manifolds[index].ib,
            bodies, soft[0], soft[1], settings.warm_starting, settings.rolling_resistance,
        )
        batch += 1
    var serial_batches = batch
    for colour in range(GRAPH_COLOURS):
        ws.colour_first[colour] = batch
        var lane = 0
        for index in ws.colour_lists[colour]:
            ws.contacts.put(
                batch, lane, index, manifolds[index], manifolds[index].ia, manifolds[index].ib,
                bodies, soft[0], soft[1], settings.warm_starting, settings.rolling_resistance,
            )
            lane += 1
            if lane == LANES:
                lane = 0
                batch += 1
        if lane > 0:
            batch += 1
        ws.colour_batches[colour] = batch - ws.colour_first[colour]
    result.batches += batch

    # 2) Graph-color standard `Joint`s and `SixDofMotorJoint`s into parallel conflict-free batches (zero-alloc #037).
    result.joint_colors_used = ws.joint_graph.assign_joint_colors_into(
        ws.j_a, ws.j_b, bodies.count, ws.joint_colors
    )
    ws.joint_order.clear()
    ws.joint_overflow_first = 0
    ws.joint_overflow_count = 0
    for c in range(GRAPH_COLOURS):
        ws.joint_color_first[c] = 0
        ws.joint_color_count[c] = 0
    if settings.force_serial:
        ws.joint_overflow_first = 0
        for k in range(len(ws.rows)):
            if hybrid_used and ws.solved_joint[k]:
                continue
            ws.joint_order.append(k)
        ws.joint_overflow_count = len(ws.joint_order)
    else:
        for k in range(len(ws.rows)):
            if hybrid_used and ws.solved_joint[k]:
                continue
            if ws.joint_colors[k] < 0 or ws.joint_colors[k] >= GRAPH_COLOURS:
                ws.joint_order.append(k)
        ws.joint_overflow_count = len(ws.joint_order)
        for c in range(GRAPH_COLOURS):
            ws.joint_color_first[c] = len(ws.joint_order)
            for k in range(len(ws.rows)):
                if hybrid_used and ws.solved_joint[k]:
                    continue
                if ws.joint_colors[k] == c:
                    ws.joint_order.append(k)
            ws.joint_color_count[c] = len(ws.joint_order) - ws.joint_color_first[c]

    ws.s6_order.clear()
    ws.s6_overflow_first = 0
    ws.s6_overflow_count = 0
    for c in range(GRAPH_COLOURS):
        ws.s6_color_first[c] = 0
        ws.s6_color_count[c] = 0
    if has_s6 and n_s6 > 0:
        var s6_used = ws.joint_graph.assign_joint_colors_into(
            ws.s6_a_scratch, ws.s6_b_scratch, bodies.count, ws.s6_colors
        )
        if s6_used > result.joint_colors_used:
            result.joint_colors_used = s6_used
        if settings.force_serial:
            for k in range(n_s6):
                if hybrid_used and ws.solved_s6[k]:
                    continue
                ws.s6_order.append(k)
            ws.s6_overflow_count = len(ws.s6_order)
        else:
            for k in range(n_s6):
                if hybrid_used and ws.solved_s6[k]:
                    continue
                if ws.s6_colors[k] < 0 or ws.s6_colors[k] >= GRAPH_COLOURS:
                    ws.s6_order.append(k)
            ws.s6_overflow_count = len(ws.s6_order)
            for c in range(GRAPH_COLOURS):
                ws.s6_color_first[c] = len(ws.s6_order)
                for k in range(n_s6):
                    if hybrid_used and ws.solved_s6[k]:
                        continue
                    if ws.s6_colors[k] == c:
                        ws.s6_order.append(k)
                ws.s6_color_count[c] = len(ws.s6_order) - ws.s6_color_first[c]

    ws.run.bodies = Int(Pointer(to=bodies))
    ws.run.contacts = Int(Pointer(to=ws.contacts))
    ws.run.joints = Int(Pointer(to=joints)) if len(ws.rows) > 0 else 0
    ws.run.joint_rows = Int(Pointer(to=ws.rows))
    ws.run.joint_order = Int(Pointer(to=ws.joint_order))
    ws.run.broken_flags = Int(Pointer(to=ws.broken_flags))
    ws.run.s6_joints = s6_joints_ptr if has_s6 else 0
    ws.run.s6_indices = s6_indices_ptr
    ws.run.s6_sa = s6_sa_ptr
    ws.run.s6_sb = s6_sb_ptr
    ws.run.s6_order = Int(Pointer(to=ws.s6_order))
    ws.run.broken_s6_flags = Int(Pointer(to=ws.broken_s6_flags))
    ws.run.h = h
    ws.run.inv_h = inv_h
    ws.run.settings = settings
    if len(ws.run.cpus) != len(cpus):
        ws.run.cpus = cpus.copy()
    ws.run.tasks_run = 0
    ws.run.has_pos_scale = ws.has_pos_scale and len(ws.pos_scale) > 0
    ws.run.pos_scale_ptr = Int(ws.pos_scale.unsafe_ptr()) if ws.run.has_pos_scale else 0
    ws.run.pos_scale_count = len(ws.pos_scale) if ws.run.has_pos_scale else 0
    ws.run.has_body_skip = hybrid_used and bodies.count > 0
    ws.run.body_skip_ptr = Int(ws.body_skip_mask.unsafe_ptr()) if ws.run.has_body_skip else 0
    ws.run.body_skip_count = bodies.count if ws.run.has_body_skip else 0
    var hook_blocks = max(1, substep_hook_blocks) if (has_substep_hook and not settings.force_serial) else 1
    ws.run.substep_hook_fn = substep_hook_fn
    ws.run.substep_hook_ctx = substep_hook_ctx
    ws.run.has_substep_hook = has_substep_hook
    ws.run.substep_hook_blocks = hook_blocks
    ws.run.stages.clear()

    var body_batches = bodies.padded // LANES
    var body_blocks = (body_batches + BODY_BATCHES_PER_BLOCK - 1) // BODY_BATCHES_PER_BLOCK
    var kinds = StaticTuple[Int, 3](STAGE_WARM, STAGE_SOLVE, STAGE_RELAX)
    for substep in range(substeps):
        if body_batches > 0:
            ws.run.stages.append(SolverStage(STAGE_INTEGRATE_VELOCITIES, 0, body_batches, body_blocks, False, False))
        for pass_index in range(3):
            var kind = kinds[pass_index]
            if kind == STAGE_WARM and (substep > 0 or not settings.warm_starting):
                continue
            if kind == STAGE_SOLVE and substep > 0 and batch > 0:
                # Refresh live substep effective masses before SOLVE so SOLVE & RELAX share the same K^-1
                var m_blocks = (batch + CONTACT_BATCHES_PER_BLOCK - 1) // CONTACT_BATCHES_PER_BLOCK
                ws.run.stages.append(SolverStage(STAGE_REFRESH_MASSES, 0, batch, m_blocks, False, False))
                result.effective_mass_refreshes += 1
            if kind == STAGE_RELAX:
                if body_batches > 0:
                    ws.run.stages.append(SolverStage(STAGE_INTEGRATE_POSITIONS, 0, body_batches, body_blocks, False, False))
                if has_substep_hook:
                    ws.run.stages.append(
                        SolverStage(STAGE_SUBSTEP_HOOK, substep, hook_blocks, hook_blocks, hook_blocks <= 1, False)
                    )
                if not settings.relax:
                    continue
            if serial_batches > 0:
                ws.run.stages.append(SolverStage(kind, 0, serial_batches, 1, True, False))
            for colour in range(GRAPH_COLOURS):
                if ws.colour_batches[colour] > 0:
                    var blocks = (ws.colour_batches[colour] + CONTACT_BATCHES_PER_BLOCK - 1) // CONTACT_BATCHES_PER_BLOCK
                    ws.run.stages.append(SolverStage(kind, ws.colour_first[colour], ws.colour_batches[colour], blocks, False, False))
            # Colored standard Joint stages (parallel per colour, serial only for overflow)
            if ws.joint_overflow_count > 0:
                ws.run.stages.append(SolverStage(kind, ws.joint_overflow_first, ws.joint_overflow_count, 1, True, True, False))
            for colour in range(GRAPH_COLOURS):
                var jc = ws.joint_color_count[colour]
                if jc > 0:
                    var jblocks = (jc + JOINT_ITEMS_PER_BLOCK - 1) // JOINT_ITEMS_PER_BLOCK
                    ws.run.stages.append(SolverStage(kind, ws.joint_color_first[colour], jc, jblocks, False, True, False))
            # Colored SixDofMotorJoint stages
            if ws.s6_overflow_count > 0:
                ws.run.stages.append(SolverStage(kind, ws.s6_overflow_first, ws.s6_overflow_count, 1, True, True, True))
            for colour in range(GRAPH_COLOURS):
                var sc = ws.s6_color_count[colour]
                if sc > 0:
                    var sblocks = (sc + JOINT_ITEMS_PER_BLOCK - 1) // JOINT_ITEMS_PER_BLOCK
                    ws.run.stages.append(SolverStage(kind, ws.s6_color_first[colour], sc, sblocks, False, True, True))

    if serial_batches > 0:
        ws.run.stages.append(SolverStage(STAGE_RESTITUTION, 0, serial_batches, 1, True, False))
    for colour in range(GRAPH_COLOURS):
        if ws.colour_batches[colour] > 0:
            var blocks = (ws.colour_batches[colour] + CONTACT_BATCHES_PER_BLOCK - 1) // CONTACT_BATCHES_PER_BLOCK
            ws.run.stages.append(SolverStage(STAGE_RESTITUTION, ws.colour_first[colour], ws.colour_batches[colour], blocks, False, False))

    result.stages = len(ws.run.stages)

    var tasks = 1
    var work = result.batches + body_batches + (len(ws.rows) + n_s6) // 4
    if not settings.force_serial and pool_address != 0:
        if work >= PARALLEL_MIN_BATCHES:
            tasks = min(1 + pool_workers(pool_address), max(1, count_cpus(cpus) // 2))
            tasks = max(1, min(tasks, work // 4))
        if has_substep_hook and hook_blocks > 1:
            var hook_tasks = min(1 + pool_workers(pool_address), hook_blocks)
            if hook_tasks > tasks:
                tasks = hook_tasks
    result.tasks = tasks
    if tasks <= 1:
        # With no helpers, stage order alone supplies the barrier. Preserve
        # hook boundaries, including pre/post on a stage with zero bodies.
        for stage in ws.run.stages:
            if stage.kind == STAGE_SUBSTEP_HOOK and ws.run.has_substep_hook:
                substep_hook_fn(substep_hook_ctx, ws.run.bodies, h, Float32(stage.first) * h, STAGE_HOOK_PRE, stage.blocks)
            for block in range(stage.blocks):
                execute_block(ws.run, stage, block)
            if stage.kind == STAGE_SUBSTEP_HOOK and ws.run.has_substep_hook:
                substep_hook_fn(substep_hook_ctx, ws.run.bodies, h, Float32(stage.first) * h, STAGE_HOOK_POST, stage.blocks)
    else:
        var req_words = (1 + 2 * len(ws.run.stages)) * SOLVER_WORD_STRIDE
        if len(ws.run.words) < req_words:
            ws.run.words.resize(req_words, 0)
        for wi in range(req_words):
            ws.run.words[wi] = 0
        ref pool_ref = Pointer[JobPool, origin=MutAnyOrigin](unsafe_from_address=pool_address)[unsafe_offset=0]
        pool_ref.rouse()
        run_jobs(pool_address, run_solver_task, Int(Pointer(to=ws.run)), tasks, ZONE_SOLVER)
    _ = ws.run.tasks_run
    _ = len(ws.pos_scale)
    _ = len(ws.joint_order)
    _ = len(ws.s6_order)

    for b in range(ws.contacts.batches):
        for lane in range(LANES):
            var index = ws.contacts.manifold[b * LANES + lane]
            if index >= 0:
                ws.contacts.take(b, lane, manifolds[index])

    for rk in range(len(ws.rows)):
        if ws.broken_flags[rk] != 0:
            ws.broken_indices.append(ws.rows[rk].joint)
    if has_s6 and n_s6 > 0 and broken_s6_out_ptr != 0:
        ref s6_idx_ref = Pointer[List[Int], origin=MutAnyOrigin](unsafe_from_address=s6_indices_ptr)[unsafe_offset=0]
        ref out_bs6 = Pointer[List[Int], origin=MutAnyOrigin](unsafe_from_address=broken_s6_out_ptr)[unsafe_offset=0]
        for sk in range(n_s6):
            if ws.broken_s6_flags[sk] != 0:
                out_bs6.append(s6_idx_ref[sk])

    _restore_supported_mass_ratios(bodies, ws.cond_saved)
    if len(ws.broken_indices) > 0:
        result.broken_joints = ws.broken_indices.copy()
    _ = len(ws.rows)
    return result^


def solve_with_workspace(
    mut bodies: SolverBodies,
    mut manifolds: List[Manifold],
    mut joints: List[Joint],
    joint_rows: List[JointRow],
    settings: SolverSettings,
    dt: Float32,
    pool_address: Int,
    cpus: List[Bool],
    mut ws: SolverWorkspace,
    substep_hook_fn: SubstepHookFn = _noop_substep_hook,
    substep_hook_ctx: Int = 0,
    has_substep_hook: Bool = False,
    attach_bodies: List[Int] = List[Int](),
    substep_hook_blocks: Int = 1,
) -> SolveResult:
    """One tick of the Soft Step reusing a caller-owned `SolverWorkspace`."""
    return _solve_impl(
        bodies, manifolds, joints, joint_rows,
        0, 0, 0, 0, 0, False,
        settings, dt, pool_address, cpus, ws,
        substep_hook_fn, substep_hook_ctx, has_substep_hook, attach_bodies, substep_hook_blocks,
    )


def solve(
    mut bodies: SolverBodies,
    mut manifolds: List[Manifold],
    mut joints: List[Joint],
    joint_rows: List[JointRow],
    settings: SolverSettings,
    dt: Float32,
    pool_address: Int,
    cpus: List[Bool],
) -> SolveResult:
    """One tick of the Soft Step over the loaded bodies, coloured manifolds, and joints."""
    var ws = SolverWorkspace()
    return _solve_impl(
        bodies, manifolds, joints, joint_rows,
        0, 0, 0, 0, 0, False,
        settings, dt, pool_address, cpus, ws,
    )


def solve_with_six_dof_workspace(
    mut bodies: SolverBodies,
    mut manifolds: List[Manifold],
    mut joints: List[Joint],
    joint_rows: List[JointRow],
    mut six_dof_joints: List[SixDofMotorJoint],
    s6_indices: List[Int],
    s6_sa: List[Int],
    s6_sb: List[Int],
    mut broken_s6_out: List[Int],
    settings: SolverSettings,
    dt: Float32,
    pool_address: Int,
    cpus: List[Bool],
    mut ws: SolverWorkspace,
    substep_hook_fn: SubstepHookFn = _noop_substep_hook,
    substep_hook_ctx: Int = 0,
    has_substep_hook: Bool = False,
    attach_bodies: List[Int] = List[Int](),
    substep_hook_blocks: Int = 1,
) -> SolveResult:
    """One tick of the Soft Step with `SixDofMotorJoint`s reusing a caller-owned `SolverWorkspace`."""
    if not settings.warm_starting:
        for k in range(len(s6_indices)):
            six_dof_joints[s6_indices[k]].reset_warm_impulses()
    var res = _solve_impl(
        bodies, manifolds, joints, joint_rows,
        Int(Pointer(to=six_dof_joints)),
        Int(Pointer(to=s6_indices)),
        Int(Pointer(to=s6_sa)),
        Int(Pointer(to=s6_sb)),
        Int(Pointer(to=broken_s6_out)),
        len(s6_indices) > 0,
        settings, dt, pool_address, cpus, ws,
        substep_hook_fn, substep_hook_ctx, has_substep_hook, attach_bodies, substep_hook_blocks,
    )
    _ = len(s6_indices)
    _ = len(s6_sa)
    _ = len(s6_sb)
    return res^


def solve_with_six_dof(
    mut bodies: SolverBodies,
    mut manifolds: List[Manifold],
    mut joints: List[Joint],
    joint_rows: List[JointRow],
    mut six_dof_joints: List[SixDofMotorJoint],
    s6_indices: List[Int],
    s6_sa: List[Int],
    s6_sb: List[Int],
    mut broken_s6_out: List[Int],
    settings: SolverSettings,
    dt: Float32,
    pool_address: Int,
    cpus: List[Bool],
) -> SolveResult:
    """One tick of the Soft Step with `SixDofMotorJoint`s solved natively inside every substep."""
    var ws = SolverWorkspace()
    return solve_with_six_dof_workspace(
        bodies, manifolds, joints, joint_rows,
        six_dof_joints, s6_indices, s6_sa, s6_sb, broken_s6_out,
        settings, dt, pool_address, cpus, ws,
    )
