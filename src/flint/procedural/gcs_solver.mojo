"""Pure-Mojo 1.3 2D Sketch & 3D Assembly Mate Geometric Constraint Solver (`flint.procedural.gcs_solver`).

PlaneGCS + SolveSpace parity clean-room implementation:
  - Contiguous `Float64` parameter vector `params` + `fixed` mask in `GcsSystem`.
  - Analytical residuals & analytical sparse Jacobian rows for:
    - 18 2D Sketch Constraints: `Coincident`, `Horizontal`, `Vertical`, `Parallel`,
      `Perpendicular`, `TangentLineCircle`, `TangentCircleCircle`, `EqualLength`,
      `Concentric`, `PointOnLine`, `PointOnCircle`, `Midpoint`, `SymmetricLine`,
      `DistancePP`, `DistancePL`, `Radius`, `AngleLL`, `FixParam`.
    - 5 3D Assembly Mates (`FrameSE3` = `tx, ty, tz, qw, qx, qy, qz`):
      `CoincidentPlane3D`, `CoaxialAxis3D`, `ParallelAxis3D`, `Distance3D`, `QuatUnitNorm`.
  - Connected-component Union-Find decomposition so independent sub-sketches solve
    and diagnose independently.
  - Powell's Dogleg / Levenberg-Marquardt trust-region solver using dense `Float64`
    Householder QR on `[J; sqrt(lambda) I]` (converges to `||r||_inf < 1e-10`).
  - Rank-Revealing Column-Pivoted QR Diagnostics (`GcsReport`): exact `dof = n_free - rank(J)`,
    `status` (`FULLY_CONSTRAINED`, `UNDER_CONSTRAINED`, `REDUNDANT`, `OVER_CONSTRAINED_CONFLICT`),
    `redundant_ids`, `conflicting_ids`, and `project_drag_delta` minimum-norm nullspace projection.
"""

from std.collections import List
from std.math import abs, atan2, max, min, sqrt

comptime GCS_PI: Float64 = 3.14159265358979323846
comptime GCS_TWO_PI: Float64 = 6.28318530717958647692

# 2D Constraint kinds (18 types)
comptime GCS_COINCIDENT: Int = 0
comptime GCS_HORIZONTAL: Int = 1
comptime GCS_VERTICAL: Int = 2
comptime GCS_PARALLEL: Int = 3
comptime GCS_PERPENDICULAR: Int = 4
comptime GCS_TANGENT_LINE_CIRCLE: Int = 5
comptime GCS_TANGENT_CIRCLE_CIRCLE: Int = 6
comptime GCS_EQUAL_LENGTH: Int = 7
comptime GCS_CONCENTRIC: Int = 8
comptime GCS_POINT_ON_LINE: Int = 9
comptime GCS_POINT_ON_CIRCLE: Int = 10
comptime GCS_MIDPOINT: Int = 11
comptime GCS_SYMMETRIC_LINE: Int = 12
comptime GCS_DISTANCE_PP: Int = 13
comptime GCS_DISTANCE_PL: Int = 14
comptime GCS_RADIUS: Int = 15
comptime GCS_ANGLE_LL: Int = 16
comptime GCS_FIX_PARAM: Int = 17

# 3D Assembly Mate kinds (5 types)
comptime GCS_COINCIDENT_PLANE_3D: Int = 18
comptime GCS_COAXIAL_AXIS_3D: Int = 19
comptime GCS_PARALLEL_AXIS_3D: Int = 20
comptime GCS_DISTANCE_3D: Int = 21
comptime GCS_QUAT_UNIT_NORM: Int = 22

# Solver diagnostic status codes
comptime GCS_STATUS_FULLY_CONSTRAINED: Int = 0
comptime GCS_STATUS_UNDER_CONSTRAINED: Int = 1
comptime GCS_STATUS_REDUNDANT: Int = 2
comptime GCS_STATUS_OVER_CONSTRAINED_CONFLICT: Int = 3


@fieldwise_init
struct Point2DRef(Copyable, ImplicitlyCopyable, Movable):
    """Parameter indices for a 2D sketch point `(x, y)`."""
    var x: Int
    var y: Int


@fieldwise_init
struct Circle2DRef(Copyable, ImplicitlyCopyable, Movable):
    """Parameter indices for a 2D circle `(cx, cy, r)`."""
    var cx: Int
    var cy: Int
    var r: Int


@fieldwise_init
struct FrameSE3Ref(Copyable, ImplicitlyCopyable, Movable):
    """Parameter indices for a 3D rigid body pose `(tx, ty, tz, qw, qx, qy, qz)`."""
    var tx: Int
    var ty: Int
    var tz: Int
    var qw: Int
    var qx: Int
    var qy: Int
    var qz: Int


@fieldwise_init
struct Vec3f64(Copyable, ImplicitlyCopyable, Movable):
    """Lightweight Float64 3D vector for 3D assembly mate geometry."""
    var x: Float64
    var y: Float64
    var z: Float64

    def dot(self, o: Vec3f64) -> Float64:
        return self.x * o.x + self.y * o.y + self.z * o.z

    def cross(self, o: Vec3f64) -> Vec3f64:
        return Vec3f64(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x,
        )

    def length(self) -> Float64:
        return sqrt(self.x * self.x + self.y * self.y + self.z * self.z)

    def normalized(self) -> Vec3f64:
        var l = self.length()
        if l < 1.0e-15:
            return Vec3f64(0.0, 0.0, 1.0)
        return Vec3f64(self.x / l, self.y / l, self.z / l)

    def __add__(self, o: Vec3f64) -> Vec3f64:
        return Vec3f64(self.x + o.x, self.y + o.y, self.z + o.z)

    def __sub__(self, o: Vec3f64) -> Vec3f64:
        return Vec3f64(self.x - o.x, self.y - o.y, self.z - o.z)

    def __mul__(self, s: Float64) -> Vec3f64:
        return Vec3f64(self.x * s, self.y * s, self.z * s)


@fieldwise_init
struct SparseEntry(Copyable, ImplicitlyCopyable, Movable):
    """Non-zero analytical Jacobian entry `(param_idx, partial_deriv)`."""
    var col: Int
    var val: Float64


struct JacobianRow(Copyable, Movable):
    """Single scalar residual and its analytical sparse gradient row."""
    var residual: Float64
    var constraint_id: Int
    var entries: List[SparseEntry]

    def __init__(out self, residual: Float64 = 0.0, constraint_id: Int = 0):
        self.residual = residual
        self.constraint_id = constraint_id
        self.entries = List[SparseEntry]()

    def __init__(out self, *, copy: Self):
        self.residual = copy.residual
        self.constraint_id = copy.constraint_id
        self.entries = copy.entries.copy()

    def add(mut self, col: Int, val: Float64):
        if col < 0:
            return
        for i in range(len(self.entries)):
            if self.entries[i].col == col:
                self.entries[i].val += val
                return
        self.entries.append(SparseEntry(col, val))


struct GcsConstraint(Copyable, Movable):
    """Unified 2D/3D geometric constraint descriptor."""
    var id: Int
    var kind: Int
    var p_idx: List[Int]
    var value: Float64
    var flag: Int  # e.g., tangent side (+1/-1/0) or internal circle tangency (1)
    # 3D local geometry payloads for assembly mates
    var local_pA: Vec3f64
    var local_nA: Vec3f64
    var local_uA: Vec3f64
    var local_vA: Vec3f64
    var local_pB: Vec3f64
    var local_nB: Vec3f64

    def __init__(out self, id: Int, kind: Int, value: Float64 = 0.0, flag: Int = 0):
        self.id = id
        self.kind = kind
        self.p_idx = List[Int]()
        self.value = value
        self.flag = flag
        self.local_pA = Vec3f64(0.0, 0.0, 0.0)
        self.local_nA = Vec3f64(0.0, 0.0, 1.0)
        self.local_uA = Vec3f64(1.0, 0.0, 0.0)
        self.local_vA = Vec3f64(0.0, 1.0, 0.0)
        self.local_pB = Vec3f64(0.0, 0.0, 0.0)
        self.local_nB = Vec3f64(0.0, 0.0, 1.0)

    def __init__(out self, *, copy: Self):
        self.id = copy.id
        self.kind = copy.kind
        self.p_idx = copy.p_idx.copy()
        self.value = copy.value
        self.flag = copy.flag
        self.local_pA = copy.local_pA
        self.local_nA = copy.local_nA
        self.local_uA = copy.local_uA
        self.local_vA = copy.local_vA
        self.local_pB = copy.local_pB
        self.local_nB = copy.local_nB


struct GcsReport(Copyable, Movable):
    """Rank-Revealing Column-Pivoted QR Diagnostics & Solve Summary."""
    var converged: Bool
    var iterations: Int
    var max_residual: Float64
    var n_free: Int
    var n_equations: Int
    var rank: Int
    var dof: Int
    var n_components: Int
    var status: Int
    var redundant_ids: List[Int]
    var conflicting_ids: List[Int]

    def __init__(out self):
        self.converged = False
        self.iterations = 0
        self.max_residual = 0.0
        self.n_free = 0
        self.n_equations = 0
        self.rank = 0
        self.dof = 0
        self.n_components = 0
        self.status = GCS_STATUS_UNDER_CONSTRAINED
        self.redundant_ids = List[Int]()
        self.conflicting_ids = List[Int]()

    def __init__(out self, *, copy: Self):
        self.converged = copy.converged
        self.iterations = copy.iterations
        self.max_residual = copy.max_residual
        self.n_free = copy.n_free
        self.n_equations = copy.n_equations
        self.rank = copy.rank
        self.dof = copy.dof
        self.n_components = copy.n_components
        self.status = copy.status
        self.redundant_ids = copy.redundant_ids.copy()
        self.conflicting_ids = copy.conflicting_ids.copy()


# ============================================================================
# Quaternion & Orthonormal Frame Helpers (Analytical Derivatives)
# ============================================================================


def _orthonormal_basis(axis_raw: Vec3f64) -> Tuple[Vec3f64, Vec3f64, Vec3f64]:
    """Return `(n, u, v)` orthonormal right-handed basis with `n = normalize(axis_raw)`."""
    var n = axis_raw.normalized()
    var ref_v = Vec3f64(1.0, 0.0, 0.0) if abs(n.x) < 0.8 else Vec3f64(0.0, 1.0, 0.0)
    var u = n.cross(ref_v).normalized()
    var v = n.cross(u).normalized()
    return (n, u, v)


def _quat_rotate_and_jac(
    w: Float64, x: Float64, y: Float64, z: Float64, v: Vec3f64
) -> Tuple[Vec3f64, Vec3f64, Vec3f64, Vec3f64, Vec3f64]:
    """Rotate `v` by quaternion `(w, x, y, z)` and return `(Rv, dRv/dw, dRv/dx, dRv/dy, dRv/dz)`."""
    var r00 = w * w + x * x - y * y - z * z
    var r01 = 2.0 * (x * y - w * z)
    var r02 = 2.0 * (x * z + w * y)
    var r10 = 2.0 * (x * y + w * z)
    var r11 = w * w - x * x + y * y - z * z
    var r12 = 2.0 * (y * z - w * x)
    var r20 = 2.0 * (x * z - w * y)
    var r21 = 2.0 * (y * z + w * x)
    var r22 = w * w - x * x - y * y + z * z

    var rv = Vec3f64(
        r00 * v.x + r01 * v.y + r02 * v.z,
        r10 * v.x + r11 * v.y + r12 * v.z,
        r20 * v.x + r21 * v.y + r22 * v.z,
    )
    var dw = Vec3f64(
        2.0 * (w * v.x - z * v.y + y * v.z),
        2.0 * (z * v.x + w * v.y - x * v.z),
        2.0 * (-y * v.x + x * v.y + w * v.z),
    )
    var dx = Vec3f64(
        2.0 * (x * v.x + y * v.y + z * v.z),
        2.0 * (y * v.x - x * v.y - w * v.z),
        2.0 * (z * v.x + w * v.y - x * v.z),
    )
    var dy = Vec3f64(
        2.0 * (-y * v.x + x * v.y + w * v.z),
        2.0 * (x * v.x + y * v.y + z * v.z),
        2.0 * (-w * v.x + z * v.y - y * v.z),
    )
    var dz = Vec3f64(
        2.0 * (-z * v.x - w * v.y + x * v.z),
        2.0 * (w * v.x - z * v.y + y * v.z),
        2.0 * (x * v.x + y * v.y + z * v.z),
    )
    return (rv, dw, dx, dy, dz)


def _wrap_angle_pi(a: Float64) -> Float64:
    var r = a
    while r > GCS_PI:
        r -= GCS_TWO_PI
    while r <= -GCS_PI:
        r += GCS_TWO_PI
    return r


def _append_unique(mut dst: List[Int], val: Int):
    for i in range(len(dst)):
        if dst[i] == val:
            return
    dst.append(val)


# ============================================================================
# Analytical Constraint Evaluation (Residuals + Sparse Jacobian Rows)
# ============================================================================


def _eval_point_line_dist_row(
    params: List[Float64],
    cid: Int,
    px_i: Int,
    py_i: Int,
    x1_i: Int,
    y1_i: Int,
    x2_i: Int,
    y2_i: Int,
    target_dist: Float64,
    signed_mode: Int,
    radius_idx: Int = -1,
) -> JacobianRow:
    """Evaluate distance from point `(px, py)` to line `(x1,y1)-(x2,y2)` minus target (or `params[radius_idx]`)."""
    var px = params[px_i]
    var py = params[py_i]
    var x1 = params[x1_i]
    var y1 = params[y1_i]
    var x2 = params[x2_i]
    var y2 = params[y2_i]
    var dx = x2 - x1
    var dy = y2 - y1
    var l2 = dx * dx + dy * dy
    var l = sqrt(l2)
    var row = JacobianRow(0.0, cid)
    var tgt = params[radius_idx] if radius_idx >= 0 else target_dist
    if l < 1.0e-12:
        row.residual = -tgt
        if radius_idx >= 0:
            row.add(radius_idx, -1.0)
        return row^

    var cross_val = dx * (py - y1) - dy * (px - x1)
    var d_signed = cross_val / l
    var sgn: Float64
    if signed_mode == 0:
        sgn = 1.0 if d_signed >= 0.0 else -1.0
    elif signed_mode < 0:
        sgn = -1.0
    else:
        sgn = 1.0

    # If exact zero target (`PointOnLine`), keep smooth signed distance without sign flip
    if radius_idx < 0 and target_dist == 0.0 and signed_mode == 0:
        sgn = 1.0

    row.residual = sgn * d_signed - tgt
    var inv_l = 1.0 / l
    var inv_l3 = 1.0 / (l2 * l)

    var dd_dpx = -dy * inv_l
    var dd_dpy = dx * inv_l
    var dd_dx1 = (y2 - py) * inv_l + cross_val * dx * inv_l3
    var dd_dy1 = (px - x2) * inv_l + cross_val * dy * inv_l3
    var dd_dx2 = (py - y1) * inv_l - cross_val * dx * inv_l3
    var dd_dy2 = (x1 - px) * inv_l - cross_val * dy * inv_l3

    row.add(px_i, sgn * dd_dpx)
    row.add(py_i, sgn * dd_dpy)
    row.add(x1_i, sgn * dd_dx1)
    row.add(y1_i, sgn * dd_dy1)
    row.add(x2_i, sgn * dd_dx2)
    row.add(y2_i, sgn * dd_dy2)
    if radius_idx >= 0:
        row.add(radius_idx, -1.0)
    return row^


def _eval_dot_vec3_row(
    cid: Int,
    fA: List[Int],
    fB: List[Int],
    uA_w: Vec3f64,
    duA_dw: Vec3f64,
    duA_dx: Vec3f64,
    duA_dy: Vec3f64,
    duA_dz: Vec3f64,
    nB_w: Vec3f64,
    dnB_dw: Vec3f64,
    dnB_dx: Vec3f64,
    dnB_dy: Vec3f64,
    dnB_dz: Vec3f64,
) -> JacobianRow:
    """Analytical residual & Jacobian for `dot(R(qA)*uA, R(qB)*nB) = 0`."""
    var row = JacobianRow(uA_w.dot(nB_w), cid)
    row.add(fA[3], duA_dw.dot(nB_w))
    row.add(fA[4], duA_dx.dot(nB_w))
    row.add(fA[5], duA_dy.dot(nB_w))
    row.add(fA[6], duA_dz.dot(nB_w))
    row.add(fB[3], uA_w.dot(dnB_dw))
    row.add(fB[4], uA_w.dot(dnB_dx))
    row.add(fB[5], uA_w.dot(dnB_dy))
    row.add(fB[6], uA_w.dot(dnB_dz))
    return row^


def _eval_point_proj_axis_row(
    cid: Int,
    fA: List[Int],
    fB: List[Int],
    dp: Vec3f64,
    axisA_w: Vec3f64,
    da_dw: Vec3f64,
    da_dx: Vec3f64,
    da_dy: Vec3f64,
    da_dz: Vec3f64,
    dpA_dw: Vec3f64,
    dpA_dx: Vec3f64,
    dpA_dy: Vec3f64,
    dpA_dz: Vec3f64,
    dpB_dw: Vec3f64,
    dpB_dx: Vec3f64,
    dpB_dy: Vec3f64,
    dpB_dz: Vec3f64,
    offset: Float64,
) -> JacobianRow:
    """Analytical residual & Jacobian for `dot(pB_w - pA_w, R(qA)*axisA) - offset = 0`."""
    var row = JacobianRow(dp.dot(axisA_w) - offset, cid)
    # d/dtA = -axisA_w, d/dtB = +axisA_w
    row.add(fA[0], -axisA_w.x)
    row.add(fA[1], -axisA_w.y)
    row.add(fA[2], -axisA_w.z)
    row.add(fB[0], axisA_w.x)
    row.add(fB[1], axisA_w.y)
    row.add(fB[2], axisA_w.z)
    # d/dqA = dot(-dpA_dq, axisA_w) + dot(dp, da_dq)
    row.add(fA[3], dp.dot(da_dw) - dpA_dw.dot(axisA_w))
    row.add(fA[4], dp.dot(da_dx) - dpA_dx.dot(axisA_w))
    row.add(fA[5], dp.dot(da_dy) - dpA_dy.dot(axisA_w))
    row.add(fA[6], dp.dot(da_dz) - dpA_dz.dot(axisA_w))
    # d/dqB = dot(dpB_dq, axisA_w)
    row.add(fB[3], dpB_dw.dot(axisA_w))
    row.add(fB[4], dpB_dx.dot(axisA_w))
    row.add(fB[5], dpB_dy.dot(axisA_w))
    row.add(fB[6], dpB_dz.dot(axisA_w))
    return row^


def _eval_constraint(params: List[Float64], c: GcsConstraint, mut rows: List[JacobianRow]):
    var k = c.kind
    var cid = c.id

    if k == GCS_COINCIDENT or k == GCS_CONCENTRIC:
        var r0 = JacobianRow(params[c.p_idx[0]] - params[c.p_idx[2]], cid)
        r0.add(c.p_idx[0], 1.0)
        r0.add(c.p_idx[2], -1.0)
        var r1 = JacobianRow(params[c.p_idx[1]] - params[c.p_idx[3]], cid)
        r1.add(c.p_idx[1], 1.0)
        r1.add(c.p_idx[3], -1.0)
        rows.append(r0^)
        rows.append(r1^)

    elif k == GCS_HORIZONTAL:
        var r = JacobianRow(params[c.p_idx[0]] - params[c.p_idx[1]], cid)
        r.add(c.p_idx[0], 1.0)
        r.add(c.p_idx[1], -1.0)
        rows.append(r^)

    elif k == GCS_VERTICAL:
        var r = JacobianRow(params[c.p_idx[0]] - params[c.p_idx[1]], cid)
        r.add(c.p_idx[0], 1.0)
        r.add(c.p_idx[1], -1.0)
        rows.append(r^)

    elif k == GCS_PARALLEL:
        var x1 = params[c.p_idx[0]]; var y1 = params[c.p_idx[1]]
        var x2 = params[c.p_idx[2]]; var y2 = params[c.p_idx[3]]
        var x3 = params[c.p_idx[4]]; var y3 = params[c.p_idx[5]]
        var x4 = params[c.p_idx[6]]; var y4 = params[c.p_idx[7]]
        var ux = x2 - x1; var uy = y2 - y1
        var vx = x4 - x3; var vy = y4 - y3
        var r = JacobianRow(ux * vy - uy * vx, cid)
        r.add(c.p_idx[0], -vy)
        r.add(c.p_idx[1], vx)
        r.add(c.p_idx[2], vy)
        r.add(c.p_idx[3], -vx)
        r.add(c.p_idx[4], uy)
        r.add(c.p_idx[5], -ux)
        r.add(c.p_idx[6], -uy)
        r.add(c.p_idx[7], ux)
        rows.append(r^)

    elif k == GCS_PERPENDICULAR:
        var x1 = params[c.p_idx[0]]; var y1 = params[c.p_idx[1]]
        var x2 = params[c.p_idx[2]]; var y2 = params[c.p_idx[3]]
        var x3 = params[c.p_idx[4]]; var y3 = params[c.p_idx[5]]
        var x4 = params[c.p_idx[6]]; var y4 = params[c.p_idx[7]]
        var ux = x2 - x1; var uy = y2 - y1
        var vx = x4 - x3; var vy = y4 - y3
        var r = JacobianRow(ux * vx + uy * vy, cid)
        r.add(c.p_idx[0], -vx)
        r.add(c.p_idx[1], -vy)
        r.add(c.p_idx[2], vx)
        r.add(c.p_idx[3], vy)
        r.add(c.p_idx[4], -ux)
        r.add(c.p_idx[5], -uy)
        r.add(c.p_idx[6], ux)
        r.add(c.p_idx[7], uy)
        rows.append(r^)

    elif k == GCS_TANGENT_LINE_CIRCLE:
        # p_idx = [x1, y1, x2, y2, cx, cy, r]
        rows.append(
            _eval_point_line_dist_row(
                params, cid,
                c.p_idx[4], c.p_idx[5],
                c.p_idx[0], c.p_idx[1], c.p_idx[2], c.p_idx[3],
                0.0, c.flag, c.p_idx[6],
            )
        )

    elif k == GCS_TANGENT_CIRCLE_CIRCLE:
        # p_idx = [cx1, cy1, r1, cx2, cy2, r2]; flag == 0 external (r1+r2), flag != 0 internal (|r1-r2|)
        var cx1 = params[c.p_idx[0]]; var cy1 = params[c.p_idx[1]]; var r1 = params[c.p_idx[2]]
        var cx2 = params[c.p_idx[3]]; var cy2 = params[c.p_idx[4]]; var r2 = params[c.p_idx[5]]
        var dx = cx2 - cx1; var dy = cy2 - cy1
        var dist = sqrt(dx * dx + dy * dy)
        var target_r: Float64
        var dr1: Float64
        var dr2: Float64
        if c.flag == 0:
            target_r = r1 + r2
            dr1 = -1.0
            dr2 = -1.0
        else:
            if r1 >= r2:
                target_r = r1 - r2
                dr1 = -1.0
                dr2 = 1.0
            else:
                target_r = r2 - r1
                dr1 = 1.0
                dr2 = -1.0
        var r = JacobianRow(dist - target_r, cid)
        if dist > 1.0e-12:
            var inv_d = 1.0 / dist
            r.add(c.p_idx[0], -dx * inv_d)
            r.add(c.p_idx[1], -dy * inv_d)
            r.add(c.p_idx[3], dx * inv_d)
            r.add(c.p_idx[4], dy * inv_d)
        r.add(c.p_idx[2], dr1)
        r.add(c.p_idx[5], dr2)
        rows.append(r^)

    elif k == GCS_EQUAL_LENGTH:
        var x1 = params[c.p_idx[0]]; var y1 = params[c.p_idx[1]]
        var x2 = params[c.p_idx[2]]; var y2 = params[c.p_idx[3]]
        var x3 = params[c.p_idx[4]]; var y3 = params[c.p_idx[5]]
        var x4 = params[c.p_idx[6]]; var y4 = params[c.p_idx[7]]
        var ux = x2 - x1; var uy = y2 - y1
        var vx = x4 - x3; var vy = y4 - y3
        var l1 = sqrt(ux * ux + uy * uy)
        var l2 = sqrt(vx * vx + vy * vy)
        var r = JacobianRow(l1 - l2, cid)
        if l1 > 1.0e-12:
            var i1 = 1.0 / l1
            r.add(c.p_idx[0], -ux * i1)
            r.add(c.p_idx[1], -uy * i1)
            r.add(c.p_idx[2], ux * i1)
            r.add(c.p_idx[3], uy * i1)
        if l2 > 1.0e-12:
            var i2 = 1.0 / l2
            r.add(c.p_idx[4], vx * i2)
            r.add(c.p_idx[5], vy * i2)
            r.add(c.p_idx[6], -vx * i2)
            r.add(c.p_idx[7], -vy * i2)
        rows.append(r^)

    elif k == GCS_POINT_ON_LINE:
        # p_idx = [px, py, x1, y1, x2, y2]
        rows.append(
            _eval_point_line_dist_row(
                params, cid,
                c.p_idx[0], c.p_idx[1],
                c.p_idx[2], c.p_idx[3], c.p_idx[4], c.p_idx[5],
                0.0, 0, -1,
            )
        )

    elif k == GCS_POINT_ON_CIRCLE:
        # p_idx = [px, py, cx, cy, r]
        var px = params[c.p_idx[0]]; var py = params[c.p_idx[1]]
        var cx = params[c.p_idx[2]]; var cy = params[c.p_idx[3]]
        var rad = params[c.p_idx[4]]
        var dx = px - cx; var dy = py - cy
        var dist = sqrt(dx * dx + dy * dy)
        var r = JacobianRow(dist - rad, cid)
        if dist > 1.0e-12:
            var inv_d = 1.0 / dist
            r.add(c.p_idx[0], dx * inv_d)
            r.add(c.p_idx[1], dy * inv_d)
            r.add(c.p_idx[2], -dx * inv_d)
            r.add(c.p_idx[3], -dy * inv_d)
        r.add(c.p_idx[4], -1.0)
        rows.append(r^)

    elif k == GCS_MIDPOINT:
        # p_idx = [mx, my, x1, y1, x2, y2]
        var r0 = JacobianRow(
            params[c.p_idx[0]] - 0.5 * (params[c.p_idx[2]] + params[c.p_idx[4]]), cid
        )
        r0.add(c.p_idx[0], 1.0)
        r0.add(c.p_idx[2], -0.5)
        r0.add(c.p_idx[4], -0.5)
        var r1 = JacobianRow(
            params[c.p_idx[1]] - 0.5 * (params[c.p_idx[3]] + params[c.p_idx[5]]), cid
        )
        r1.add(c.p_idx[1], 1.0)
        r1.add(c.p_idx[3], -0.5)
        r1.add(c.p_idx[5], -0.5)
        rows.append(r0^)
        rows.append(r1^)

    elif k == GCS_SYMMETRIC_LINE:
        # p_idx = [x1, y1, x2, y2, lx1, ly1, lx2, ly2]
        var x1 = params[c.p_idx[0]]; var y1 = params[c.p_idx[1]]
        var x2 = params[c.p_idx[2]]; var y2 = params[c.p_idx[3]]
        var lx1 = params[c.p_idx[4]]; var ly1 = params[c.p_idx[5]]
        var lx2 = params[c.p_idx[6]]; var ly2 = params[c.p_idx[7]]
        var mx = 0.5 * (x1 + x2); var my = 0.5 * (y1 + y2)
        var dx = lx2 - lx1; var dy = ly2 - ly1
        var l2 = dx * dx + dy * dy
        var l = sqrt(l2)
        var r0 = JacobianRow(0.0, cid)
        var r1 = JacobianRow(0.0, cid)
        if l > 1.0e-12:
            var inv_l = 1.0 / l
            var inv_l3 = 1.0 / (l2 * l)
            # r0: midpoint lies on line
            var c_mid = dx * (my - ly1) - dy * (mx - lx1)
            r0.residual = c_mid * inv_l
            r0.add(c.p_idx[0], -0.5 * dy * inv_l)
            r0.add(c.p_idx[1], 0.5 * dx * inv_l)
            r0.add(c.p_idx[2], -0.5 * dy * inv_l)
            r0.add(c.p_idx[3], 0.5 * dx * inv_l)
            r0.add(c.p_idx[4], (ly2 - my) * inv_l + c_mid * dx * inv_l3)
            r0.add(c.p_idx[5], (mx - lx2) * inv_l + c_mid * dy * inv_l3)
            r0.add(c.p_idx[6], (my - ly1) * inv_l - c_mid * dx * inv_l3)
            r0.add(c.p_idx[7], (lx1 - mx) * inv_l - c_mid * dy * inv_l3)
            # r1: (p2 - p1) perpendicular to (l2 - l1)
            var ux = x2 - x1; var uy = y2 - y1
            var s = ux * dx + uy * dy
            r1.residual = s * inv_l
            r1.add(c.p_idx[0], -dx * inv_l)
            r1.add(c.p_idx[1], -dy * inv_l)
            r1.add(c.p_idx[2], dx * inv_l)
            r1.add(c.p_idx[3], dy * inv_l)
            r1.add(c.p_idx[4], -ux * inv_l + s * dx * inv_l3)
            r1.add(c.p_idx[5], -uy * inv_l + s * dy * inv_l3)
            r1.add(c.p_idx[6], ux * inv_l - s * dx * inv_l3)
            r1.add(c.p_idx[7], uy * inv_l - s * dy * inv_l3)
        rows.append(r0^)
        rows.append(r1^)

    elif k == GCS_DISTANCE_PP:
        var x1 = params[c.p_idx[0]]; var y1 = params[c.p_idx[1]]
        var x2 = params[c.p_idx[2]]; var y2 = params[c.p_idx[3]]
        var dx = x2 - x1; var dy = y2 - y1
        var dist = sqrt(dx * dx + dy * dy)
        var r = JacobianRow(dist - c.value, cid)
        if dist > 1.0e-12:
            var inv_d = 1.0 / dist
            r.add(c.p_idx[0], -dx * inv_d)
            r.add(c.p_idx[1], -dy * inv_d)
            r.add(c.p_idx[2], dx * inv_d)
            r.add(c.p_idx[3], dy * inv_d)
        rows.append(r^)

    elif k == GCS_DISTANCE_PL:
        # p_idx = [px, py, x1, y1, x2, y2]
        rows.append(
            _eval_point_line_dist_row(
                params, cid,
                c.p_idx[0], c.p_idx[1],
                c.p_idx[2], c.p_idx[3], c.p_idx[4], c.p_idx[5],
                c.value, c.flag, -1,
            )
        )

    elif k == GCS_RADIUS or k == GCS_FIX_PARAM:
        var r = JacobianRow(params[c.p_idx[0]] - c.value, cid)
        r.add(c.p_idx[0], 1.0)
        rows.append(r^)

    elif k == GCS_ANGLE_LL:
        var x1 = params[c.p_idx[0]]; var y1 = params[c.p_idx[1]]
        var x2 = params[c.p_idx[2]]; var y2 = params[c.p_idx[3]]
        var x3 = params[c.p_idx[4]]; var y3 = params[c.p_idx[5]]
        var x4 = params[c.p_idx[6]]; var y4 = params[c.p_idx[7]]
        var ux = x2 - x1; var uy = y2 - y1
        var vx = x4 - x3; var vy = y4 - y3
        var lu2 = ux * ux + uy * uy
        var lv2 = vx * vx + vy * vy
        var ang = atan2(ux * vy - uy * vx, ux * vx + uy * vy)
        var diff = _wrap_angle_pi(ang - c.value)
        var r = JacobianRow(diff, cid)
        if lu2 > 1.0e-18:
            var du_x = uy / lu2
            var du_y = -ux / lu2
            r.add(c.p_idx[0], -du_x)
            r.add(c.p_idx[1], -du_y)
            r.add(c.p_idx[2], du_x)
            r.add(c.p_idx[3], du_y)
        if lv2 > 1.0e-18:
            var dv_x = -vy / lv2
            var dv_y = vx / lv2
            r.add(c.p_idx[4], -dv_x)
            r.add(c.p_idx[5], -dv_y)
            r.add(c.p_idx[6], dv_x)
            r.add(c.p_idx[7], dv_y)
        rows.append(r^)

    elif k == GCS_QUAT_UNIT_NORM:
        # p_idx = [qw, qx, qy, qz]
        var w = params[c.p_idx[0]]; var x = params[c.p_idx[1]]
        var y = params[c.p_idx[2]]; var z = params[c.p_idx[3]]
        var r = JacobianRow(w * w + x * x + y * y + z * z - 1.0, cid)
        r.add(c.p_idx[0], 2.0 * w)
        r.add(c.p_idx[1], 2.0 * x)
        r.add(c.p_idx[2], 2.0 * y)
        r.add(c.p_idx[3], 2.0 * z)
        rows.append(r^)

    elif k == GCS_PARALLEL_AXIS_3D:
        # p_idx = [fA(0..6), fB(7..13)] -> 2 independent residuals: dot(uA_w, nB_w)=0, dot(vA_w, nB_w)=0
        var fA = List[Int]()
        var fB = List[Int]()
        for i in range(7):
            fA.append(c.p_idx[i])
            fB.append(c.p_idx[7 + i])
        var uA_j = _quat_rotate_and_jac(params[fA[3]], params[fA[4]], params[fA[5]], params[fA[6]], c.local_uA)
        var vA_j = _quat_rotate_and_jac(params[fA[3]], params[fA[4]], params[fA[5]], params[fA[6]], c.local_vA)
        var nB_j = _quat_rotate_and_jac(params[fB[3]], params[fB[4]], params[fB[5]], params[fB[6]], c.local_nB)
        rows.append(_eval_dot_vec3_row(cid, fA, fB, uA_j[0], uA_j[1], uA_j[2], uA_j[3], uA_j[4], nB_j[0], nB_j[1], nB_j[2], nB_j[3], nB_j[4]))
        rows.append(_eval_dot_vec3_row(cid, fA, fB, vA_j[0], vA_j[1], vA_j[2], vA_j[3], vA_j[4], nB_j[0], nB_j[1], nB_j[2], nB_j[3], nB_j[4]))

    elif k == GCS_COINCIDENT_PLANE_3D:
        # 3 independent residuals: plane distance + 2 normal alignment rows
        var fA = List[Int]()
        var fB = List[Int]()
        for i in range(7):
            fA.append(c.p_idx[i])
            fB.append(c.p_idx[7 + i])
        var pA_j = _quat_rotate_and_jac(params[fA[3]], params[fA[4]], params[fA[5]], params[fA[6]], c.local_pA)
        var pB_j = _quat_rotate_and_jac(params[fB[3]], params[fB[4]], params[fB[5]], params[fB[6]], c.local_pB)
        var nA_j = _quat_rotate_and_jac(params[fA[3]], params[fA[4]], params[fA[5]], params[fA[6]], c.local_nA)
        var uA_j = _quat_rotate_and_jac(params[fA[3]], params[fA[4]], params[fA[5]], params[fA[6]], c.local_uA)
        var vA_j = _quat_rotate_and_jac(params[fA[3]], params[fA[4]], params[fA[5]], params[fA[6]], c.local_vA)
        var nB_j = _quat_rotate_and_jac(params[fB[3]], params[fB[4]], params[fB[5]], params[fB[6]], c.local_nB)
        var pA_w = Vec3f64(params[fA[0]], params[fA[1]], params[fA[2]]) + pA_j[0]
        var pB_w = Vec3f64(params[fB[0]], params[fB[1]], params[fB[2]]) + pB_j[0]
        var dp = pB_w - pA_w
        rows.append(_eval_point_proj_axis_row(
            cid, fA, fB, dp,
            nA_j[0], nA_j[1], nA_j[2], nA_j[3], nA_j[4],
            pA_j[1], pA_j[2], pA_j[3], pA_j[4],
            pB_j[1], pB_j[2], pB_j[3], pB_j[4],
            c.value,
        ))
        rows.append(_eval_dot_vec3_row(cid, fA, fB, uA_j[0], uA_j[1], uA_j[2], uA_j[3], uA_j[4], nB_j[0], nB_j[1], nB_j[2], nB_j[3], nB_j[4]))
        rows.append(_eval_dot_vec3_row(cid, fA, fB, vA_j[0], vA_j[1], vA_j[2], vA_j[3], vA_j[4], nB_j[0], nB_j[1], nB_j[2], nB_j[3], nB_j[4]))

    elif k == GCS_COAXIAL_AXIS_3D:
        # 4 independent residuals: 2 lateral point offsets + 2 axis alignment rows
        var fA = List[Int]()
        var fB = List[Int]()
        for i in range(7):
            fA.append(c.p_idx[i])
            fB.append(c.p_idx[7 + i])
        var pA_j = _quat_rotate_and_jac(params[fA[3]], params[fA[4]], params[fA[5]], params[fA[6]], c.local_pA)
        var pB_j = _quat_rotate_and_jac(params[fB[3]], params[fB[4]], params[fB[5]], params[fB[6]], c.local_pB)
        var uA_j = _quat_rotate_and_jac(params[fA[3]], params[fA[4]], params[fA[5]], params[fA[6]], c.local_uA)
        var vA_j = _quat_rotate_and_jac(params[fA[3]], params[fA[4]], params[fA[5]], params[fA[6]], c.local_vA)
        var nB_j = _quat_rotate_and_jac(params[fB[3]], params[fB[4]], params[fB[5]], params[fB[6]], c.local_nB)
        var pA_w = Vec3f64(params[fA[0]], params[fA[1]], params[fA[2]]) + pA_j[0]
        var pB_w = Vec3f64(params[fB[0]], params[fB[1]], params[fB[2]]) + pB_j[0]
        var dp = pB_w - pA_w
        rows.append(_eval_point_proj_axis_row(
            cid, fA, fB, dp,
            uA_j[0], uA_j[1], uA_j[2], uA_j[3], uA_j[4],
            pA_j[1], pA_j[2], pA_j[3], pA_j[4],
            pB_j[1], pB_j[2], pB_j[3], pB_j[4],
            0.0,
        ))
        rows.append(_eval_point_proj_axis_row(
            cid, fA, fB, dp,
            vA_j[0], vA_j[1], vA_j[2], vA_j[3], vA_j[4],
            pA_j[1], pA_j[2], pA_j[3], pA_j[4],
            pB_j[1], pB_j[2], pB_j[3], pB_j[4],
            0.0,
        ))
        rows.append(_eval_dot_vec3_row(cid, fA, fB, uA_j[0], uA_j[1], uA_j[2], uA_j[3], uA_j[4], nB_j[0], nB_j[1], nB_j[2], nB_j[3], nB_j[4]))
        rows.append(_eval_dot_vec3_row(cid, fA, fB, vA_j[0], vA_j[1], vA_j[2], vA_j[3], vA_j[4], nB_j[0], nB_j[1], nB_j[2], nB_j[3], nB_j[4]))

    elif k == GCS_DISTANCE_3D:
        var fA = List[Int]()
        var fB = List[Int]()
        for i in range(7):
            fA.append(c.p_idx[i])
            fB.append(c.p_idx[7 + i])
        var pA_j = _quat_rotate_and_jac(params[fA[3]], params[fA[4]], params[fA[5]], params[fA[6]], c.local_pA)
        var pB_j = _quat_rotate_and_jac(params[fB[3]], params[fB[4]], params[fB[5]], params[fB[6]], c.local_pB)
        var pA_w = Vec3f64(params[fA[0]], params[fA[1]], params[fA[2]]) + pA_j[0]
        var pB_w = Vec3f64(params[fB[0]], params[fB[1]], params[fB[2]]) + pB_j[0]
        var dp = pB_w - pA_w
        var dist = dp.length()
        var r = JacobianRow(dist - c.value, cid)
        if dist > 1.0e-12:
            var u = dp * (1.0 / dist)
            r.add(fA[0], -u.x)
            r.add(fA[1], -u.y)
            r.add(fA[2], -u.z)
            r.add(fB[0], u.x)
            r.add(fB[1], u.y)
            r.add(fB[2], u.z)
            r.add(fA[3], -u.dot(pA_j[1]))
            r.add(fA[4], -u.dot(pA_j[2]))
            r.add(fA[5], -u.dot(pA_j[3]))
            r.add(fA[6], -u.dot(pA_j[4]))
            r.add(fB[3], u.dot(pB_j[1]))
            r.add(fB[4], u.dot(pB_j[2]))
            r.add(fB[5], u.dot(pB_j[3]))
            r.add(fB[6], u.dot(pB_j[4]))
        rows.append(r^)


# ============================================================================
# Dense Float64 Householder QR & Rank-Revealing Column-Pivoted QR
# ============================================================================


def _householder_qr_solve(
    mut a_mat: List[Float64],
    mut b_vec: List[Float64],
    m: Int,
    n: Int,
) -> List[Float64]:
    """Solve `min ||A x - b||_2` via in-place Householder QR (`m >= n`, full column rank)."""
    var x = List[Float64](length=n, fill=0.0)
    if n == 0 or m < n:
        return x^

    for k in range(n):
        var norm2 = 0.0
        for i in range(k, m):
            var v = a_mat[i * n + k]
            norm2 += v * v
        var norm = sqrt(norm2)
        if norm < 1.0e-15:
            continue
        var x0 = a_mat[k * n + k]
        var alpha = -norm if x0 >= 0.0 else norm
        var v0 = x0 - alpha
        var beta_den = v0 * v0 + (norm2 - x0 * x0)
        if beta_den < 1.0e-30:
            continue
        var scale = 2.0 / beta_den

        # Store v temporarily in a small list for column k..m-1
        var v_len = m - k
        var v_vec = List[Float64](length=v_len, fill=0.0)
        v_vec[0] = v0
        for i in range(1, v_len):
            v_vec[i] = a_mat[(k + i) * n + k]

        # Apply H = I - scale * v v^T to columns k..n-1
        a_mat[k * n + k] = alpha
        for i in range(k + 1, m):
            a_mat[i * n + k] = 0.0
        for j in range(k + 1, n):
            var dot_vj = 0.0
            for i in range(v_len):
                dot_vj += v_vec[i] * a_mat[(k + i) * n + j]
            var fac = scale * dot_vj
            for i in range(v_len):
                a_mat[(k + i) * n + j] -= fac * v_vec[i]

        # Apply H to RHS b
        var dot_vb = 0.0
        for i in range(v_len):
            dot_vb += v_vec[i] * b_vec[k + i]
        var fac_b = scale * dot_vb
        for i in range(v_len):
            b_vec[k + i] -= fac_b * v_vec[i]

    # Back-substitution R x = Q^T b
    for i_rev in range(n):
        var i = n - 1 - i_rev
        var s = b_vec[i]
        for j in range(i + 1, n):
            s -= a_mat[i * n + j] * x[j]
        var diag = a_mat[i * n + i]
        if abs(diag) > 1.0e-15:
            x[i] = s / diag
        else:
            x[i] = 0.0
    return x^


struct PivotedQRResult(Copyable, Movable):
    """Result of Rank-Revealing Column-Pivoted Householder QR on `A (rows x cols)`."""
    var rows: Int
    var cols: Int
    var rank: Int
    var perm: List[Int]        # column permutation of length `cols`
    var q_basis: List[Float64] # `rows x rank` orthonormal column basis `Q_1` (row-major `i * rank + j`)
    var r_diag: List[Float64]  # diagonal entries `|R_kk|`

    def __init__(out self, rows: Int = 0, cols: Int = 0):
        self.rows = rows
        self.cols = cols
        self.rank = 0
        self.perm = List[Int]()
        self.q_basis = List[Float64]()
        self.r_diag = List[Float64]()

    def __init__(out self, *, copy: Self):
        self.rows = copy.rows
        self.cols = copy.cols
        self.rank = copy.rank
        self.perm = copy.perm.copy()
        self.q_basis = copy.q_basis.copy()
        self.r_diag = copy.r_diag.copy()


def _column_pivoted_qr(
    a_in: List[Float64], rows: Int, cols: Int, tol_rel: Float64 = 1.0e-9
) -> PivotedQRResult:
    """Rank-Revealing Column-Pivoted Householder QR of `A (rows x cols)`."""
    var res = PivotedQRResult(rows, cols)
    for j in range(cols):
        res.perm.append(j)
    if rows == 0 or cols == 0:
        return res^

    var a = a_in.copy()
    var k_max = min(rows, cols)
    # Track column squared norms
    var col_norm2 = List[Float64](length=cols, fill=0.0)
    for j in range(cols):
        var s = 0.0
        for i in range(rows):
            var v = a[i * cols + j]
            s += v * v
        col_norm2[j] = s

    # Store Householder reflectors to reconstruct Q_1 cleanly
    var h_vecs = List[List[Float64]]()
    var h_scales = List[Float64]()
    var max_r0 = 0.0
    var rank = 0

    for k in range(k_max):
        # Choose pivot column >= k with maximum residual norm
        var best_j = k
        var best_n2 = -1.0
        for j in range(k, cols):
            var s = 0.0
            for i in range(k, rows):
                var v = a[i * cols + j]
                s += v * v
            col_norm2[j] = s
            if s > best_n2:
                best_n2 = s
                best_j = j

        var pivot_norm = sqrt(max(0.0, best_n2))
        if k == 0:
            max_r0 = pivot_norm
        var tol = max(1.0e-10, Float64(max(rows, cols)) * tol_rel * max_r0)
        if pivot_norm <= tol:
            break

        # Swap columns k and best_j
        if best_j != k:
            var tmp_p = res.perm[k]
            res.perm[k] = res.perm[best_j]
            res.perm[best_j] = tmp_p
            var tmp_n = col_norm2[k]
            col_norm2[k] = col_norm2[best_j]
            col_norm2[best_j] = tmp_n
            for i in range(rows):
                var tmp_a = a[i * cols + k]
                a[i * cols + k] = a[i * cols + best_j]
                a[i * cols + best_j] = tmp_a

        var x0 = a[k * cols + k]
        var alpha = -pivot_norm if x0 >= 0.0 else pivot_norm
        var v0 = x0 - alpha
        var v_len = rows - k
        var v_vec = List[Float64](length=v_len, fill=0.0)
        v_vec[0] = v0
        var beta_den = v0 * v0
        for i in range(1, v_len):
            var vi = a[(k + i) * cols + k]
            v_vec[i] = vi
            beta_den += vi * vi

        var scale = 2.0 / beta_den if beta_den > 1.0e-30 else 0.0
        a[k * cols + k] = alpha
        for i in range(k + 1, rows):
            a[i * cols + k] = 0.0

        for j in range(k + 1, cols):
            var dot_vj = 0.0
            for i in range(v_len):
                dot_vj += v_vec[i] * a[(k + i) * cols + j]
            var fac = scale * dot_vj
            for i in range(v_len):
                a[(k + i) * cols + j] -= fac * v_vec[i]

        res.r_diag.append(abs(alpha))
        h_vecs.append(v_vec^)
        h_scales.append(scale)
        rank += 1

    res.rank = rank
    if rank > 0:
        # Build Q_1 (rows x rank) by applying reflectors in reverse to I[:, 0:rank]
        var q1 = List[Float64](length=rows * rank, fill=0.0)
        for j in range(rank):
            q1[j * rank + j] = 1.0
        for k_rev in range(rank):
            var k = rank - 1 - k_rev
            var scale = h_scales[k]
            var v_len = rows - k
            for j in range(k, rank):
                var dot_vq = 0.0
                for i in range(v_len):
                    dot_vq += h_vecs[k][i] * q1[(k + i) * rank + j]
                var fac = scale * dot_vq
                for i in range(v_len):
                    q1[(k + i) * rank + j] -= fac * h_vecs[k][i]
        res.q_basis = q1^
    return res^


# ============================================================================
# Union-Find Connected Components
# ============================================================================


struct _UnionFind(Copyable, Movable):
    var parent: List[Int]

    def __init__(out self, n: Int):
        self.parent = List[Int]()
        for i in range(n):
            self.parent.append(i)

    def __init__(out self, *, copy: Self):
        self.parent = copy.parent.copy()

    def find(mut self, x: Int) -> Int:
        var r = x
        while self.parent[r] != r:
            r = self.parent[r]
        var cur = x
        while self.parent[cur] != r:
            var nxt = self.parent[cur]
            self.parent[cur] = r
            cur = nxt
        return r

    def unite(mut self, a: Int, b: Int):
        var ra = self.find(a)
        var rb = self.find(b)
        if ra != rb:
            self.parent[rb] = ra


# ============================================================================
# GcsSystem: Main 2D Sketch & 3D Assembly Mate Solver
# ============================================================================


struct GcsSystem(Copyable, Movable):
    """2D/3D Geometric Constraint System with Dogleg/LM solver & QR-DOF diagnostics."""
    var params: List[Float64]
    var fixed: List[Bool]
    var constraints: List[GcsConstraint]

    def __init__(out self):
        self.params = List[Float64]()
        self.fixed = List[Bool]()
        self.constraints = List[GcsConstraint]()

    def __init__(out self, *, copy: Self):
        self.params = copy.params.copy()
        self.fixed = copy.fixed.copy()
        self.constraints = copy.constraints.copy()

    def add_param(mut self, val: Float64, is_fixed: Bool = False) -> Int:
        var idx = len(self.params)
        self.params.append(val)
        self.fixed.append(is_fixed)
        return idx

    def set_fixed(mut self, idx: Int, is_fixed: Bool):
        self.fixed[idx] = is_fixed

    def add_point2d(mut self, x: Float64, y: Float64, is_fixed: Bool = False) -> Point2DRef:
        var xi = self.add_param(x, is_fixed)
        var yi = self.add_param(y, is_fixed)
        return Point2DRef(xi, yi)

    def add_circle2d(
        mut self,
        cx: Float64,
        cy: Float64,
        r: Float64,
        fix_center: Bool = False,
        fix_radius: Bool = False,
    ) -> Circle2DRef:
        var cxi = self.add_param(cx, fix_center)
        var cyi = self.add_param(cy, fix_center)
        var ri = self.add_param(r, fix_radius)
        return Circle2DRef(cxi, cyi, ri)

    def add_frame_se3(
        mut self,
        tx: Float64 = 0.0,
        ty: Float64 = 0.0,
        tz: Float64 = 0.0,
        qw: Float64 = 1.0,
        qx: Float64 = 0.0,
        qy: Float64 = 0.0,
        qz: Float64 = 0.0,
        is_fixed: Bool = False,
        auto_unit_norm: Bool = True,
    ) -> FrameSE3Ref:
        var qn = sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
        var inv_q = 1.0 / qn if qn > 1.0e-12 else 1.0
        var f = FrameSE3Ref(
            self.add_param(tx, is_fixed),
            self.add_param(ty, is_fixed),
            self.add_param(tz, is_fixed),
            self.add_param(qw * inv_q, is_fixed),
            self.add_param(qx * inv_q, is_fixed),
            self.add_param(qy * inv_q, is_fixed),
            self.add_param(qz * inv_q, is_fixed),
        )
        if auto_unit_norm and not is_fixed:
            _ = self.add_quat_unit_norm(f)
        return f

    def _next_id(self) -> Int:
        return len(self.constraints)

    # --- 18 2D Sketch Constraints ---

    def add_coincident(mut self, p1: Point2DRef, p2: Point2DRef) -> Int:
        var c = GcsConstraint(self._next_id(), GCS_COINCIDENT)
        c.p_idx.append(p1.x); c.p_idx.append(p1.y)
        c.p_idx.append(p2.x); c.p_idx.append(p2.y)
        var cid = c.id
        self.constraints.append(c^)
        return cid

    def add_horizontal(mut self, p1: Point2DRef, p2: Point2DRef) -> Int:
        var c = GcsConstraint(self._next_id(), GCS_HORIZONTAL)
        c.p_idx.append(p1.y); c.p_idx.append(p2.y)
        var cid = c.id
        self.constraints.append(c^)
        return cid

    def add_vertical(mut self, p1: Point2DRef, p2: Point2DRef) -> Int:
        var c = GcsConstraint(self._next_id(), GCS_VERTICAL)
        c.p_idx.append(p1.x); c.p_idx.append(p2.x)
        var cid = c.id
        self.constraints.append(c^)
        return cid

    def add_parallel(mut self, p1: Point2DRef, p2: Point2DRef, p3: Point2DRef, p4: Point2DRef) -> Int:
        var c = GcsConstraint(self._next_id(), GCS_PARALLEL)
        c.p_idx.append(p1.x); c.p_idx.append(p1.y)
        c.p_idx.append(p2.x); c.p_idx.append(p2.y)
        c.p_idx.append(p3.x); c.p_idx.append(p3.y)
        c.p_idx.append(p4.x); c.p_idx.append(p4.y)
        var cid = c.id
        self.constraints.append(c^)
        return cid

    def add_perpendicular(mut self, p1: Point2DRef, p2: Point2DRef, p3: Point2DRef, p4: Point2DRef) -> Int:
        var c = GcsConstraint(self._next_id(), GCS_PERPENDICULAR)
        c.p_idx.append(p1.x); c.p_idx.append(p1.y)
        c.p_idx.append(p2.x); c.p_idx.append(p2.y)
        c.p_idx.append(p3.x); c.p_idx.append(p3.y)
        c.p_idx.append(p4.x); c.p_idx.append(p4.y)
        var cid = c.id
        self.constraints.append(c^)
        return cid

    def add_tangent_line_circle(
        mut self, l1: Point2DRef, l2: Point2DRef, circ: Circle2DRef, side: Int = 0
    ) -> Int:
        var c = GcsConstraint(self._next_id(), GCS_TANGENT_LINE_CIRCLE, 0.0, side)
        c.p_idx.append(l1.x); c.p_idx.append(l1.y)
        c.p_idx.append(l2.x); c.p_idx.append(l2.y)
        c.p_idx.append(circ.cx); c.p_idx.append(circ.cy); c.p_idx.append(circ.r)
        var cid = c.id
        self.constraints.append(c^)
        return cid

    def add_tangent_circle_circle(
        mut self, c1: Circle2DRef, c2: Circle2DRef, internal: Bool = False
    ) -> Int:
        var c = GcsConstraint(self._next_id(), GCS_TANGENT_CIRCLE_CIRCLE, 0.0, 1 if internal else 0)
        c.p_idx.append(c1.cx); c.p_idx.append(c1.cy); c.p_idx.append(c1.r)
        c.p_idx.append(c2.cx); c.p_idx.append(c2.cy); c.p_idx.append(c2.r)
        var cid = c.id
        self.constraints.append(c^)
        return cid

    def add_equal_length(mut self, p1: Point2DRef, p2: Point2DRef, p3: Point2DRef, p4: Point2DRef) -> Int:
        var c = GcsConstraint(self._next_id(), GCS_EQUAL_LENGTH)
        c.p_idx.append(p1.x); c.p_idx.append(p1.y)
        c.p_idx.append(p2.x); c.p_idx.append(p2.y)
        c.p_idx.append(p3.x); c.p_idx.append(p3.y)
        c.p_idx.append(p4.x); c.p_idx.append(p4.y)
        var cid = c.id
        self.constraints.append(c^)
        return cid

    def add_concentric(mut self, c1: Circle2DRef, c2: Circle2DRef) -> Int:
        var c = GcsConstraint(self._next_id(), GCS_CONCENTRIC)
        c.p_idx.append(c1.cx); c.p_idx.append(c1.cy)
        c.p_idx.append(c2.cx); c.p_idx.append(c2.cy)
        var cid = c.id
        self.constraints.append(c^)
        return cid

    def add_point_on_line(mut self, p: Point2DRef, l1: Point2DRef, l2: Point2DRef) -> Int:
        var c = GcsConstraint(self._next_id(), GCS_POINT_ON_LINE)
        c.p_idx.append(p.x); c.p_idx.append(p.y)
        c.p_idx.append(l1.x); c.p_idx.append(l1.y)
        c.p_idx.append(l2.x); c.p_idx.append(l2.y)
        var cid = c.id
        self.constraints.append(c^)
        return cid

    def add_point_on_circle(mut self, p: Point2DRef, circ: Circle2DRef) -> Int:
        var c = GcsConstraint(self._next_id(), GCS_POINT_ON_CIRCLE)
        c.p_idx.append(p.x); c.p_idx.append(p.y)
        c.p_idx.append(circ.cx); c.p_idx.append(circ.cy); c.p_idx.append(circ.r)
        var cid = c.id
        self.constraints.append(c^)
        return cid

    def add_midpoint(mut self, mid: Point2DRef, p1: Point2DRef, p2: Point2DRef) -> Int:
        var c = GcsConstraint(self._next_id(), GCS_MIDPOINT)
        c.p_idx.append(mid.x); c.p_idx.append(mid.y)
        c.p_idx.append(p1.x); c.p_idx.append(p1.y)
        c.p_idx.append(p2.x); c.p_idx.append(p2.y)
        var cid = c.id
        self.constraints.append(c^)
        return cid

    def add_symmetric_line(
        mut self, p1: Point2DRef, p2: Point2DRef, l1: Point2DRef, l2: Point2DRef
    ) -> Int:
        var c = GcsConstraint(self._next_id(), GCS_SYMMETRIC_LINE)
        c.p_idx.append(p1.x); c.p_idx.append(p1.y)
        c.p_idx.append(p2.x); c.p_idx.append(p2.y)
        c.p_idx.append(l1.x); c.p_idx.append(l1.y)
        c.p_idx.append(l2.x); c.p_idx.append(l2.y)
        var cid = c.id
        self.constraints.append(c^)
        return cid

    def add_distance_pp(mut self, p1: Point2DRef, p2: Point2DRef, dist: Float64) -> Int:
        var c = GcsConstraint(self._next_id(), GCS_DISTANCE_PP, dist)
        c.p_idx.append(p1.x); c.p_idx.append(p1.y)
        c.p_idx.append(p2.x); c.p_idx.append(p2.y)
        var cid = c.id
        self.constraints.append(c^)
        return cid

    def add_distance_pl(
        mut self, p: Point2DRef, l1: Point2DRef, l2: Point2DRef, dist: Float64, side: Int = 0
    ) -> Int:
        var c = GcsConstraint(self._next_id(), GCS_DISTANCE_PL, dist, side)
        c.p_idx.append(p.x); c.p_idx.append(p.y)
        c.p_idx.append(l1.x); c.p_idx.append(l1.y)
        c.p_idx.append(l2.x); c.p_idx.append(l2.y)
        var cid = c.id
        self.constraints.append(c^)
        return cid

    def add_radius(mut self, circ: Circle2DRef, radius: Float64) -> Int:
        var c = GcsConstraint(self._next_id(), GCS_RADIUS, radius)
        c.p_idx.append(circ.r)
        var cid = c.id
        self.constraints.append(c^)
        return cid

    def add_angle_ll(
        mut self,
        p1: Point2DRef,
        p2: Point2DRef,
        p3: Point2DRef,
        p4: Point2DRef,
        angle_rad: Float64,
    ) -> Int:
        var c = GcsConstraint(self._next_id(), GCS_ANGLE_LL, angle_rad)
        c.p_idx.append(p1.x); c.p_idx.append(p1.y)
        c.p_idx.append(p2.x); c.p_idx.append(p2.y)
        c.p_idx.append(p3.x); c.p_idx.append(p3.y)
        c.p_idx.append(p4.x); c.p_idx.append(p4.y)
        var cid = c.id
        self.constraints.append(c^)
        return cid

    def add_fix_param(mut self, param_idx: Int, target_val: Float64) -> Int:
        var c = GcsConstraint(self._next_id(), GCS_FIX_PARAM, target_val)
        c.p_idx.append(param_idx)
        var cid = c.id
        self.constraints.append(c^)
        return cid

    # --- 5 3D Assembly Mate Constraints ---

    def _append_frame_indices(self, mut c: GcsConstraint, f: FrameSE3Ref):
        c.p_idx.append(f.tx); c.p_idx.append(f.ty); c.p_idx.append(f.tz)
        c.p_idx.append(f.qw); c.p_idx.append(f.qx); c.p_idx.append(f.qy); c.p_idx.append(f.qz)

    def add_quat_unit_norm(mut self, f: FrameSE3Ref) -> Int:
        var c = GcsConstraint(self._next_id(), GCS_QUAT_UNIT_NORM)
        c.p_idx.append(f.qw); c.p_idx.append(f.qx); c.p_idx.append(f.qy); c.p_idx.append(f.qz)
        var cid = c.id
        self.constraints.append(c^)
        return cid

    def add_parallel_axis_3d(
        mut self, fA: FrameSE3Ref, axisA: Vec3f64, fB: FrameSE3Ref, axisB: Vec3f64
    ) -> Int:
        var c = GcsConstraint(self._next_id(), GCS_PARALLEL_AXIS_3D)
        self._append_frame_indices(c, fA)
        self._append_frame_indices(c, fB)
        var basis = _orthonormal_basis(axisA)
        c.local_nA = basis[0]
        c.local_uA = basis[1]
        c.local_vA = basis[2]
        c.local_nB = axisB.normalized()
        var cid = c.id
        self.constraints.append(c^)
        return cid

    def add_coincident_plane_3d(
        mut self,
        fA: FrameSE3Ref,
        ptA: Vec3f64,
        normalA: Vec3f64,
        fB: FrameSE3Ref,
        ptB: Vec3f64,
        normalB: Vec3f64,
        offset: Float64 = 0.0,
    ) -> Int:
        var c = GcsConstraint(self._next_id(), GCS_COINCIDENT_PLANE_3D, offset)
        self._append_frame_indices(c, fA)
        self._append_frame_indices(c, fB)
        var basis = _orthonormal_basis(normalA)
        c.local_pA = ptA
        c.local_nA = basis[0]
        c.local_uA = basis[1]
        c.local_vA = basis[2]
        c.local_pB = ptB
        c.local_nB = normalB.normalized()
        var cid = c.id
        self.constraints.append(c^)
        return cid

    def add_coaxial_axis_3d(
        mut self,
        fA: FrameSE3Ref,
        ptA: Vec3f64,
        axisA: Vec3f64,
        fB: FrameSE3Ref,
        ptB: Vec3f64,
        axisB: Vec3f64,
    ) -> Int:
        var c = GcsConstraint(self._next_id(), GCS_COAXIAL_AXIS_3D)
        self._append_frame_indices(c, fA)
        self._append_frame_indices(c, fB)
        var basis = _orthonormal_basis(axisA)
        c.local_pA = ptA
        c.local_nA = basis[0]
        c.local_uA = basis[1]
        c.local_vA = basis[2]
        c.local_pB = ptB
        c.local_nB = axisB.normalized()
        var cid = c.id
        self.constraints.append(c^)
        return cid

    def add_distance_3d(
        mut self,
        fA: FrameSE3Ref,
        ptA: Vec3f64,
        fB: FrameSE3Ref,
        ptB: Vec3f64,
        dist: Float64,
    ) -> Int:
        var c = GcsConstraint(self._next_id(), GCS_DISTANCE_3D, dist)
        self._append_frame_indices(c, fA)
        self._append_frame_indices(c, fB)
        c.local_pA = ptA
        c.local_pB = ptB
        var cid = c.id
        self.constraints.append(c^)
        return cid

    # --- Evaluation Helpers ---

    def evaluate_all_rows(self) -> List[JacobianRow]:
        var rows = List[JacobianRow]()
        for i in range(len(self.constraints)):
            _eval_constraint(self.params, self.constraints[i], rows)
        return rows^

    def _solve_component_dogleg(
        mut self,
        comp_params: List[Int],
        comp_cids: List[Int],
        tol: Float64,
        max_iter: Int,
    ) -> Tuple[Int, Float64]:
        """Powell's Dogleg / Levenberg-Marquardt trust-region solver on a connected component."""
        var n = len(comp_params)
        if n == 0 or len(comp_cids) == 0:
            return (0, 0.0)

        var param_to_local = List[Int](length=len(self.params), fill=-1)
        for i in range(n):
            param_to_local[comp_params[i]] = i

        var radius = 10.0
        var lam = 1.0e-6
        var iters = 0

        for it in range(max_iter):
            iters = it
            var rows = List[JacobianRow]()
            for ci in range(len(comp_cids)):
                _eval_constraint(self.params, self.constraints[comp_cids[ci]], rows)
            var m = len(rows)
            if m == 0:
                return (it, 0.0)

            var r_norm2 = 0.0
            var max_res = 0.0
            for i in range(m):
                var ri = rows[i].residual
                r_norm2 += ri * ri
                if abs(ri) > max_res:
                    max_res = abs(ri)
            if max_res < tol:
                return (it, max_res)

            # Build dense Jacobian J (m x n) and gradient g = J^T r
            var j_mat = List[Float64](length=m * n, fill=0.0)
            var g = List[Float64](length=n, fill=0.0)
            for i in range(m):
                var ri = rows[i].residual
                for e_idx in range(len(rows[i].entries)):
                    var ent = rows[i].entries[e_idx]
                    var loc = param_to_local[ent.col]
                    if loc >= 0:
                        j_mat[i * n + loc] += ent.val
                        g[loc] += ent.val * ri

            var g_norm2 = 0.0
            for j in range(n):
                g_norm2 += g[j] * g[j]
            if sqrt(g_norm2) < 1.0e-14:
                return (it, max_res)

            # Cauchy step p_sd = -alpha * g
            var jg_norm2 = 0.0
            for i in range(m):
                var s = 0.0
                for j in range(n):
                    s += j_mat[i * n + j] * g[j]
                jg_norm2 += s * s
            var alpha_sd = g_norm2 / max(jg_norm2, 1.0e-30)
            var p_sd = List[Float64](length=n, fill=0.0)
            var p_sd_norm2 = 0.0
            for j in range(n):
                var v = -alpha_sd * g[j]
                p_sd[j] = v
                p_sd_norm2 += v * v
            var p_sd_norm = sqrt(p_sd_norm2)

            # Regularized Gauss-Newton step via Householder QR on [J; sqrt(lam) I]
            var accepted = False
            for _ in range(10):
                var aug_m = m + n
                var aug_a = List[Float64](length=aug_m * n, fill=0.0)
                var aug_b = List[Float64](length=aug_m, fill=0.0)
                for i in range(m):
                    aug_b[i] = -rows[i].residual
                    for j in range(n):
                        aug_a[i * n + j] = j_mat[i * n + j]
                var s_lam = sqrt(lam)
                for j in range(n):
                    aug_a[(m + j) * n + j] = s_lam
                var p_gn = _householder_qr_solve(aug_a, aug_b, aug_m, n)

                var p_gn_norm2 = 0.0
                for j in range(n):
                    p_gn_norm2 += p_gn[j] * p_gn[j]
                var p_gn_norm = sqrt(p_gn_norm2)

                # Powell's Dogleg step combining p_sd and p_gn within trust `radius`
                var p_step = List[Float64](length=n, fill=0.0)
                if p_gn_norm <= radius:
                    for j in range(n):
                        p_step[j] = p_gn[j]
                elif p_sd_norm >= radius:
                    var sc = radius / max(p_sd_norm, 1.0e-30)
                    for j in range(n):
                        p_step[j] = p_sd[j] * sc
                else:
                    var d_dot_d = 0.0
                    var s_dot_d = 0.0
                    for j in range(n):
                        var dj = p_gn[j] - p_sd[j]
                        d_dot_d += dj * dj
                        s_dot_d += p_sd[j] * dj
                    var c_term = p_sd_norm2 - radius * radius
                    var disc = max(0.0, s_dot_d * s_dot_d - d_dot_d * c_term)
                    var tau = (-s_dot_d + sqrt(disc)) / max(d_dot_d, 1.0e-30)
                    tau = max(0.0, min(1.0, tau))
                    for j in range(n):
                        p_step[j] = p_sd[j] + tau * (p_gn[j] - p_sd[j])

                # Predicted reduction: 0.5*(||r||^2 - ||r + J p||^2)
                var lin_norm2 = 0.0
                for i in range(m):
                    var jp = rows[i].residual
                    for j in range(n):
                        jp += j_mat[i * n + j] * p_step[j]
                    lin_norm2 += jp * jp
                var pred_red = 0.5 * (r_norm2 - lin_norm2)

                # Trial evaluation
                var saved = List[Float64](length=n, fill=0.0)
                for j in range(n):
                    saved[j] = self.params[comp_params[j]]
                    self.params[comp_params[j]] = saved[j] + p_step[j]

                var trial_rows = List[JacobianRow]()
                for ci in range(len(comp_cids)):
                    _eval_constraint(self.params, self.constraints[comp_cids[ci]], trial_rows)
                var trial_norm2 = 0.0
                var trial_max = 0.0
                for i in range(len(trial_rows)):
                    var ri = trial_rows[i].residual
                    trial_norm2 += ri * ri
                    if abs(ri) > trial_max:
                        trial_max = abs(ri)

                var act_red = 0.5 * (r_norm2 - trial_norm2)
                var rho = act_red / max(pred_red, 1.0e-30)
                if act_red > 0.0 or trial_max < max_res:
                    accepted = True
                    if rho > 0.75:
                        radius = min(1.0e4, max(radius, 2.5 * p_gn_norm))
                        lam = max(1.0e-14, lam * 0.2)
                    elif rho < 0.25:
                        radius = max(1.0e-9, radius * 0.5)
                        lam = min(1.0e4, lam * 2.0)
                    else:
                        lam = max(1.0e-14, lam * 0.5)
                    break
                else:
                    # Reject and tighten trust region + increase LM damping
                    for j in range(n):
                        self.params[comp_params[j]] = saved[j]
                    radius = max(1.0e-11, radius * 0.35)
                    lam = min(1.0e6, max(lam * 8.0, 1.0e-7))

            if not accepted:
                break

        # Final residual evaluation
        var final_rows = List[JacobianRow]()
        for ci in range(len(comp_cids)):
            _eval_constraint(self.params, self.constraints[comp_cids[ci]], final_rows)
        var final_max_res = 0.0
        for i in range(len(final_rows)):
            if abs(final_rows[i].residual) > final_max_res:
                final_max_res = abs(final_rows[i].residual)
        return (iters + 1, final_max_res)

    def diagnose(self, conflict_tol: Float64 = 1.0e-7) -> GcsReport:
        """Compute exact Rank-Revealing Column-Pivoted QR DOF, redundancy & conflict diagnostics."""
        var rep = GcsReport()
        var n_params = len(self.params)
        var free_list = List[Int]()
        var param_to_free = List[Int](length=n_params, fill=-1)
        for i in range(n_params):
            if not self.fixed[i]:
                param_to_free[i] = len(free_list)
                free_list.append(i)
        var n_free = len(free_list)
        rep.n_free = n_free

        var rows = self.evaluate_all_rows()
        var m = len(rows)
        rep.n_equations = m
        var max_res = 0.0
        for i in range(m):
            var ar = abs(rows[i].residual)
            if ar > max_res:
                max_res = ar
        rep.max_residual = max_res
        rep.converged = max_res < 1.0e-9

        if m == 0:
            rep.rank = 0
            rep.dof = n_free
            rep.status = GCS_STATUS_FULLY_CONSTRAINED if n_free == 0 else GCS_STATUS_UNDER_CONSTRAINED
            return rep^

        if n_free == 0:
            rep.rank = 0
            rep.dof = 0
            for i in range(m):
                if abs(rows[i].residual) > conflict_tol:
                    _append_unique(rep.conflicting_ids, rows[i].constraint_id)
                else:
                    _append_unique(rep.redundant_ids, rows[i].constraint_id)
            if len(rep.conflicting_ids) > 0:
                rep.status = GCS_STATUS_OVER_CONSTRAINED_CONFLICT
            elif len(rep.redundant_ids) > 0:
                rep.status = GCS_STATUS_REDUNDANT
            else:
                rep.status = GCS_STATUS_FULLY_CONSTRAINED
            return rep^

        # Assemble J^T (n_free x m): column j of J^T is residual row j
        var jt = List[Float64](length=n_free * m, fill=0.0)
        for i in range(m):
            for e_idx in range(len(rows[i].entries)):
                var ent = rows[i].entries[e_idx]
                var fi = param_to_free[ent.col]
                if fi >= 0:
                    jt[fi * m + i] += ent.val

        var qr = _column_pivoted_qr(jt, n_free, m, 1.0e-9)
        rep.rank = qr.rank
        rep.dof = n_free - qr.rank

        # Unsatisfied constraints are conflicting
        for i in range(m):
            if abs(rows[i].residual) > conflict_tol:
                _append_unique(rep.conflicting_ids, rows[i].constraint_id)

        # Dependent rows (columns `rank .. m-1` of pivoted J^T) are redundant if satisfied, else conflicting
        for k in range(qr.rank, m):
            var row_idx = qr.perm[k]
            var cid = rows[row_idx].constraint_id
            if abs(rows[row_idx].residual) > conflict_tol:
                _append_unique(rep.conflicting_ids, cid)
            else:
                _append_unique(rep.redundant_ids, cid)

        if len(rep.conflicting_ids) > 0 or max_res > conflict_tol:
            rep.status = GCS_STATUS_OVER_CONSTRAINED_CONFLICT
        elif len(rep.redundant_ids) > 0:
            rep.status = GCS_STATUS_REDUNDANT
        elif rep.dof == 0:
            rep.status = GCS_STATUS_FULLY_CONSTRAINED
        else:
            rep.status = GCS_STATUS_UNDER_CONSTRAINED
        return rep^

    def solve(mut self, tol: Float64 = 1.0e-11, max_iter: Int = 100) -> GcsReport:
        """Decompose into connected components via Union-Find, solve each with Dogleg/LM, then diagnose."""
        var n_params = len(self.params)
        var uf = _UnionFind(n_params)

        # Union free parameters appearing in the same constraint
        for ci in range(len(self.constraints)):
            var first_free = -1
            for pi in range(len(self.constraints[ci].p_idx)):
                var p = self.constraints[ci].p_idx[pi]
                if not self.fixed[p]:
                    if first_free < 0:
                        first_free = p
                    else:
                        uf.unite(first_free, p)

        # Collect distinct component roots for free parameters that participate in constraints
        var root_to_comp = List[Int](length=n_params, fill=-1)
        var comp_params = List[List[Int]]()
        var comp_cids = List[List[Int]]()

        for ci in range(len(self.constraints)):
            var first_free = -1
            for pi in range(len(self.constraints[ci].p_idx)):
                var p = self.constraints[ci].p_idx[pi]
                if not self.fixed[p]:
                    first_free = p
                    break
            if first_free < 0:
                continue
            var root = uf.find(first_free)
            var cid_comp = root_to_comp[root]
            if cid_comp < 0:
                cid_comp = len(comp_params)
                root_to_comp[root] = cid_comp
                comp_params.append(List[Int]())
                comp_cids.append(List[Int]())
            comp_cids[cid_comp].append(ci)

        for p in range(n_params):
            if not self.fixed[p]:
                var root = uf.find(p)
                var cid_comp = root_to_comp[root]
                if cid_comp >= 0:
                    comp_params[cid_comp].append(p)

        var total_iters = 0
        for comp in range(len(comp_params)):
            var res = self._solve_component_dogleg(
                comp_params[comp], comp_cids[comp], tol, max_iter
            )
            total_iters += res[0]

        var rep = self.diagnose()
        rep.iterations = total_iters
        rep.n_components = len(comp_params)
        rep.converged = rep.max_residual < max(tol * 10.0, 1.0e-10)
        return rep^

    def project_drag_delta(self, raw_delta: List[Float64]) -> List[Float64]:
        """Project interactive drag delta onto `ker(J)` (minimum-norm tangent space projection)."""
        var n_params = len(self.params)
        var projected = List[Float64](length=n_params, fill=0.0)
        if len(raw_delta) != n_params:
            return projected^

        var free_list = List[Int]()
        var param_to_free = List[Int](length=n_params, fill=-1)
        for i in range(n_params):
            if not self.fixed[i]:
                param_to_free[i] = len(free_list)
                free_list.append(i)
        var n_free = len(free_list)
        if n_free == 0:
            return projected^

        var rows = self.evaluate_all_rows()
        var m = len(rows)
        if m == 0:
            for i in range(n_free):
                var pi = free_list[i]
                projected[pi] = raw_delta[pi]
            return projected^

        var jt = List[Float64](length=n_free * m, fill=0.0)
        for i in range(m):
            for e_idx in range(len(rows[i].entries)):
                var ent = rows[i].entries[e_idx]
                var fi = param_to_free[ent.col]
                if fi >= 0:
                    jt[fi * m + i] += ent.val

        var qr = _column_pivoted_qr(jt, n_free, m, 1.0e-9)
        var d_free = List[Float64](length=n_free, fill=0.0)
        for i in range(n_free):
            d_free[i] = raw_delta[free_list[i]]

        # d_proj = d_free - Q_1 * (Q_1^T * d_free)
        var r = qr.rank
        for j in range(r):
            var coeff = 0.0
            for i in range(n_free):
                coeff += qr.q_basis[i * r + j] * d_free[i]
            for i in range(n_free):
                d_free[i] -= coeff * qr.q_basis[i * r + j]

        for i in range(n_free):
            projected[free_list[i]] = d_free[i]
        return projected^

    def drag_and_solve(
        mut self, raw_delta: List[Float64], tol: Float64 = 1.0e-11, max_iter: Int = 80
    ) -> GcsReport:
        """Apply nullspace-projected drag delta and polish back onto the constraint manifold."""
        var d = self.project_drag_delta(raw_delta)
        for i in range(len(self.params)):
            if not self.fixed[i]:
                self.params[i] += d[i]
        return self.solve(tol, max_iter)
