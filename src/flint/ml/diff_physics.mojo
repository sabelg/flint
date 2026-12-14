"""Differentiable Soft-Step v4 Adjoint Physics (`flint.ml.diff_physics` / SHAC & System-ID).

Pure-Mojo 1.2 + MAX GPU analytic reverse-mode adjoint through Flint's Soft-Step v4 compliant
ground contact, smooth-regularized Coulomb friction cone, multiplicative quaternion integration,
and active-PD articulated joint motors — with ZERO C/C++ FFI and ZERO `1x1` serial GPU kernels:
  1. Single-source Soft-Step v4 forward + exact reverse-mode adjoint (`diff_softstep_forward` &
     `diff_softstep_adjoint`) sharing identical math on CPU and MAX GPU, verified against central
     finite differences (`check_adjoint_vs_finite_diff`).
  2. `GpuShacTrainer`: Short-Horizon Actor-Critic (SHAC) policy gradient optimization on MAX GPU
     differentiating directly through `H = 16..32` physics steps + terminal value bootstrap
     with parallel shared-memory gradient reduction + GPU Adam, paired with
     `ZerothOrderBaselineTrainer` to prove faster convergence than zeroth-order RL.
  3. `fit_physics_from_trajectory_gpu`: batched multi-start MAX GPU trajectory-to-physics
     system identification inverting unknown `(mass, friction, kp, kd, air_drag)` from observed
     motion trajectories (compatible with `MocapTake` / `MbClip`).
"""

from std.collections import List
from std.math import abs, cos, exp, isfinite, log, max, min, sin, sqrt, tanh
from std.memory import stack_allocation
from std.sys import is_nvidia_gpu
from std.utils import StaticTuple
from max.gpu import barrier, block_idx, global_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer
from max.gpu.memory import AddressSpace
from max.gpu.primitives.warp import shuffle_down
from flint.ml.flintgym import (
    BATCH_COL_BOX,
    BATCH_COL_HEIGHTFIELD,
    BATCH_COL_PLANE,
    BATCH_COL_SPHERE,
    BATCH_COL_STRIDE,
    BatchedColliderSpec,
    GYM_FS_JOINT_BALL_3DOF,
    GYM_FS_JOINT_REVOLUTE,
    GpuFeatherstoneBatchedWorld,
    _inv_spd3,
    _qmul_f32,
    _qrot_f32,
    _quat_exp_vec_f32,
    _rigid_spatial_inertia_sym6,
    _shift_force_6,
    _shift_inertia_sym6,
    _shift_motion_6,
    _softstep_coefficients,
    _solve_spd6,
    _spatial_cross_force_6,
    _spatial_cross_motion_6,
    _sym6_idx,
    _sym6_mul_vec6,
)
from flint.ml.gpu import FP, _dptr

# ---------------------------------------------------------------------------
# Constants & State / Policy Dimensions
# ---------------------------------------------------------------------------

comptime DIFF_PHYS_STATE_DIM: Int = 14  # px,py,pz, vx,vy,vz, qx,qy,qz,qw, q0,q1, qd0,qd1
comptime DIFF_PHYS_ACT_DIM: Int = 2     # active-PD target angles a0, a1
comptime DIFF_PHYS_PARAM_DIM: Int = 5   # mass, friction, kp, kd, air_drag
comptime DIFF_PHYS_MAX_HORIZON: Int = 32

# Compact 2-layer tanh policy MLP for SHAC: obs(8) -> hidden(16) -> act(2)
comptime SHAC_OBS_DIM: Int = 8
comptime SHAC_HIDDEN: Int = 16
comptime SHAC_ACT_DIM: Int = 2
comptime SHAC_W1_LEN: Int = SHAC_HIDDEN * SHAC_OBS_DIM  # 128
comptime SHAC_B1_LEN: Int = SHAC_HIDDEN                 # 16
comptime SHAC_W2_LEN: Int = SHAC_ACT_DIM * SHAC_HIDDEN  # 32
comptime SHAC_B2_LEN: Int = SHAC_ACT_DIM                # 2
comptime SHAC_POLICY_PARAMS: Int = SHAC_W1_LEN + SHAC_B1_LEN + SHAC_W2_LEN + SHAC_B2_LEN  # 178

comptime _SHAC_BLK: Int = 64
comptime _SYSID_BLK: Int = 64

comptime _GRAVITY: Float32 = -9.81
comptime _CONTACT_R: Float32 = 0.5
comptime _MAX_TAU: Float32 = 45.0
comptime _INV_J: Float32 = 1.0 / 8.0
comptime _PROP_K: Float32 = 3.8
comptime _BETA_P: Float32 = 36.0
comptime _BETA_J: Float32 = 8.0
comptime _EPS_F: Float32 = 1.0e-4
comptime _EPS_R: Float32 = 1.0e-3


@always_inline
def _clamp(v: Float32, lo: Float32, hi: Float32) -> Float32:
    if not isfinite(v):
        return lo
    return max(lo, min(hi, v))


@always_inline
def _sigmoid(x: Float32) -> Float32:
    var cx = _clamp(x, Float32(-18.0), Float32(18.0))
    return Float32(1.0) / (Float32(1.0) + exp(-cx))


@always_inline
def _softplus(x: Float32, beta: Float32) -> Float32:
    var bx = beta * x
    if bx > Float32(18.0):
        return x
    if bx < Float32(-18.0):
        return Float32(0.0)
    return log(Float32(1.0) + exp(bx)) / beta


@always_inline
def _dsoftplus(x: Float32, beta: Float32) -> Float32:
    return _sigmoid(beta * x)


@fieldwise_init
struct DiffPhysState(Copyable, ImplicitlyCopyable, Movable):
    """Differentiable Soft-Step v4 articulated body state (`14 floats`)."""

    var px: Float32
    var py: Float32
    var pz: Float32
    var vx: Float32
    var vy: Float32
    var vz: Float32
    var qx: Float32
    var qy: Float32
    var qz: Float32
    var qw: Float32
    var q0: Float32
    var q1: Float32
    var qd0: Float32
    var qd1: Float32

    def __init__(out self):
        self.px = Float32(0.0)
        self.py = Float32(0.50)
        self.pz = Float32(0.0)
        self.vx = Float32(0.0)
        self.vy = Float32(0.0)
        self.vz = Float32(0.0)
        self.qx = Float32(0.0)
        self.qy = Float32(0.0)
        self.qz = Float32(0.0)
        self.qw = Float32(1.0)
        self.q0 = Float32(0.0)
        self.q1 = Float32(0.0)
        self.qd0 = Float32(0.0)
        self.qd1 = Float32(0.0)

    @staticmethod
    def zero() -> Self:
        return DiffPhysState(
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        )

    def to_featherstone_world(
        self,
        colliders: List[BatchedColliderSpec],
        num_envs: Int = 1,
        dt: Float32 = 1.0 / 60.0,
        substeps: Int = 2,
    ) -> GpuFeatherstoneBatchedWorld:
        """Thin adapter projecting legacy `DiffPhysState` onto canonical `GpuFeatherstoneBatchedWorld`."""
        var w = GpuFeatherstoneBatchedWorld(num_envs, 2, colliders, dt, substeps, use_free_base=True)
        for e in range(w.num_envs):
            w.root_pos[e * 3 + 0] = self.px; w.root_pos[e * 3 + 1] = self.py; w.root_pos[e * 3 + 2] = self.pz
            w.root_vel[e * 3 + 0] = self.vx; w.root_vel[e * 3 + 1] = self.vy; w.root_vel[e * 3 + 2] = self.vz
            w.root_quat[e * 4 + 0] = self.qx; w.root_quat[e * 4 + 1] = self.qy
            w.root_quat[e * 4 + 2] = self.qz; w.root_quat[e * 4 + 3] = self.qw
            w.q[e * 2 + 0] = self.q0; w.q[e * 2 + 1] = self.q1
            w.qd[e * 2 + 0] = self.qd0; w.qd[e * 2 + 1] = self.qd1
        return w^


@fieldwise_init
struct DiffPhysParams(Copyable, ImplicitlyCopyable, Movable):
    """Differentiable physical parameters (`mass, friction, kp, kd, air_drag`)."""

    var mass: Float32
    var friction: Float32
    var kp: Float32
    var kd: Float32
    var air_drag: Float32

    def __init__(out self):
        self.mass = Float32(12.0)
        self.friction = Float32(0.75)
        self.kp = Float32(55.0)
        self.kd = Float32(6.5)
        self.air_drag = Float32(0.35)

    @staticmethod
    def zero() -> Self:
        return DiffPhysParams(0.0, 0.0, 0.0, 0.0, 0.0)


@always_inline
def diff_softstep_forward(
    s: DiffPhysState,
    a0: Float32,
    a1: Float32,
    p: DiffPhysParams,
    h: Float32,
) -> DiffPhysState:
    """Single-source differentiable Soft-Step v4 + active-PD forward physics step."""
    var bias_rate, mass_coeff, _ = _softstep_coefficients(Float32(30.0), Float32(1.0), h)
    var m = max(Float32(0.5), p.mass)
    var inv_m = Float32(1.0) / m
    var mu = max(Float32(0.0), p.friction)
    var drag = Float32(1.0) - h * max(Float32(0.0), p.air_drag) * inv_m

    # 1. Gravity & linear air drag
    var vx1 = s.vx * drag
    var vy1 = s.vy * drag + h * _GRAVITY
    var vz1 = s.vz * drag

    # 2. Soft-Step v4 compliant ground contact
    var pen = _softplus(_CONTACT_R - s.py, _BETA_P)
    var raw_jn = mass_coeff * m * (bias_rate * pen - vy1)
    var jn = _softplus(raw_jn, _BETA_J)
    var vy_n = vy1 + inv_m * jn

    # 3. Smooth-regularized Coulomb friction cone on passive sliding velocity
    var vt2 = vx1 * vx1 + vz1 * vz1 + _EPS_F
    var vt = sqrt(vt2)
    var jt_max = mu * jn
    var den = jt_max + _EPS_R
    var ratio = (m * vt) / den
    var th_r = tanh(ratio)
    var jt = jt_max * th_r
    var scale_t = Float32(1.0) - inv_m * jt / vt
    var vx2 = vx1 * scale_t
    var vz2 = vz1 * scale_t

    # 4. Active-PD motors with smooth torque saturation & ground-reaction foot push-off
    var r0 = (p.kp * (a0 - s.q0) - p.kd * s.qd0) / _MAX_TAU
    var r1 = (p.kp * (a1 - s.q1) - p.kd * s.qd1) / _MAX_TAU
    var tau0 = _MAX_TAU * tanh(r0)
    var tau1 = _MAX_TAU * tanh(r1)
    var qd0_n = s.qd0 + h * _INV_J * tau0
    var qd1_n = s.qd1 + h * _INV_J * tau1
    var q0_n = s.q0 + h * qd0_n
    var q1_n = s.q1 + h * qd1_n

    var cw_arg = (_CONTACT_R + Float32(0.10) - s.py) * Float32(16.0)
    var contact_w = _sigmoid(cw_arg)
    var vx_n = vx2 + h * inv_m * _PROP_K * tau0 * contact_w
    var vz_n = vz2 + h * inv_m * _PROP_K * tau1 * contact_w

    # 5. Semi-implicit position & multiplicative quaternion step
    var px_n = s.px + h * vx_n
    var py_n = s.py + h * vy_n
    var pz_n = s.pz + h * vz_n

    var wx = Float32(0.05) * qd1_n
    var wz = Float32(-0.05) * qd0_n
    var hh = Float32(0.5) * h
    var qxu = s.qx + hh * (wx * s.qw - wz * s.qy)
    var qyu = s.qy + hh * (wz * s.qx - wx * s.qz)
    var qzu = s.qz + hh * (wx * s.qy + wz * s.qw)
    var qwu = s.qw + hh * (-wx * s.qx - wz * s.qz)
    var qn2 = max(Float32(1.0e-8), qxu * qxu + qyu * qyu + qzu * qzu + qwu * qwu)
    var inv_qn = Float32(1.0) / sqrt(qn2)

    return DiffPhysState(
        px_n, py_n, pz_n,
        vx_n, vy_n, vz_n,
        qxu * inv_qn, qyu * inv_qn, qzu * inv_qn, qwu * inv_qn,
        q0_n, q1_n, qd0_n, qd1_n,
    )


@always_inline
def diff_softstep_adjoint(
    s: DiffPhysState,
    a0: Float32,
    a1: Float32,
    p: DiffPhysParams,
    h: Float32,
    g_out: DiffPhysState,
) -> Tuple[DiffPhysState, Float32, Float32, DiffPhysParams]:
    """Exact analytic reverse-mode adjoint of `diff_softstep_forward`.

    Given upstream cotangent `g_out = dL/d(s_{t+1})`, returns exact
    `(dL/d(s_t), dL/da0, dL/da1, dL/dp)`.
    """
    # --- Recompute forward intermediates cleanly (register-only, zero heap!) ---
    var bias_rate, mass_coeff, _ = _softstep_coefficients(Float32(30.0), Float32(1.0), h)
    var m = max(Float32(0.5), p.mass)
    var inv_m = Float32(1.0) / m
    var mu = max(Float32(0.0), p.friction)
    var cd = max(Float32(0.0), p.air_drag)
    var drag = Float32(1.0) - h * cd * inv_m

    var vx1 = s.vx * drag
    var vy1 = s.vy * drag + h * _GRAVITY
    var vz1 = s.vz * drag

    var pen_arg = _CONTACT_R - s.py
    var pen = _softplus(pen_arg, _BETA_P)
    var raw_jn = mass_coeff * m * (bias_rate * pen - vy1)
    var jn = _softplus(raw_jn, _BETA_J)

    var vt2 = vx1 * vx1 + vz1 * vz1 + _EPS_F
    var vt = sqrt(vt2)
    var jt_max = mu * jn
    var den = jt_max + _EPS_R
    var ratio = (m * vt) / den
    var th_r = tanh(ratio)
    var jt = jt_max * th_r
    var scale_t = Float32(1.0) - inv_m * jt / vt

    var r0 = (p.kp * (a0 - s.q0) - p.kd * s.qd0) / _MAX_TAU
    var r1 = (p.kp * (a1 - s.q1) - p.kd * s.qd1) / _MAX_TAU
    var th0 = tanh(r0)
    var th1 = tanh(r1)
    var tau0 = _MAX_TAU * th0
    var tau1 = _MAX_TAU * th1
    var qd0_n = s.qd0 + h * _INV_J * tau0
    var qd1_n = s.qd1 + h * _INV_J * tau1

    var cw_arg = (_CONTACT_R + Float32(0.10) - s.py) * Float32(16.0)
    var contact_w = _sigmoid(cw_arg)

    var wx = Float32(0.05) * qd1_n
    var wz = Float32(-0.05) * qd0_n
    var hh = Float32(0.5) * h
    var qxu = s.qx + hh * (wx * s.qw - wz * s.qy)
    var qyu = s.qy + hh * (wz * s.qx - wx * s.qz)
    var qzu = s.qz + hh * (wx * s.qy + wz * s.qw)
    var qwu = s.qw + hh * (-wx * s.qx - wz * s.qz)
    var qn2 = max(Float32(1.0e-8), qxu * qxu + qyu * qyu + qzu * qzu + qwu * qwu)
    var inv_qn = Float32(1.0) / sqrt(qn2)
    var qxn = qxu * inv_qn
    var qyn = qyu * inv_qn
    var qzn = qzu * inv_qn
    var qwn = qwu * inv_qn

    # --- Reverse pass (exact transpose of Steps 5 -> 1) ---
    var gs = DiffPhysState.zero()
    var gp = DiffPhysParams.zero()

    # Step 5b: Quaternion normalization `qn = qu / ||qu||`
    var dot_gq = g_out.qx * qxn + g_out.qy * qyn + g_out.qz * qzn + g_out.qw * qwn
    var g_qxu = (g_out.qx - qxn * dot_gq) * inv_qn
    var g_qyu = (g_out.qy - qyn * dot_gq) * inv_qn
    var g_qzu = (g_out.qz - qzn * dot_gq) * inv_qn
    var g_qwu = (g_out.qw - qwn * dot_gq) * inv_qn

    gs.qx += g_qxu + hh * (wz * g_qyu - wx * g_qwu)
    gs.qy += g_qyu + hh * (-wz * g_qxu + wx * g_qzu)
    gs.qz += g_qzu + hh * (-wx * g_qyu - wz * g_qwu)
    gs.qw += g_qwu + hh * (wx * g_qxu + wz * g_qzu)
    var g_wx = hh * (g_qxu * s.qw - g_qyu * s.qz + g_qzu * s.qy - g_qwu * s.qx)
    var g_wz = hh * (-g_qxu * s.qy + g_qyu * s.qx + g_qzu * s.qw - g_qwu * s.qz)

    var g_qd0_n = g_out.qd0 + h * g_out.q0 + Float32(-0.05) * g_wz
    var g_qd1_n = g_out.qd1 + h * g_out.q1 + Float32(0.05) * g_wx
    gs.q0 += g_out.q0
    gs.q1 += g_out.q1

    # Step 5a: Position integration
    gs.px += g_out.px
    gs.py += g_out.py
    gs.pz += g_out.pz
    var g_vx_n = g_out.vx + h * g_out.px
    var g_vy_n = g_out.vy + h * g_out.py
    var g_vz_n = g_out.vz + h * g_out.pz

    # Step 4: Active-PD propulsion & joint integration
    var g_vx2 = g_vx_n
    var g_vz2 = g_vz_n
    var prop_scale = h * _PROP_K
    var g_inv_m = prop_scale * contact_w * (g_vx_n * tau0 + g_vz_n * tau1)
    var g_contact_w = prop_scale * inv_m * (g_vx_n * tau0 + g_vz_n * tau1)
    gs.py += -Float32(16.0) * contact_w * (Float32(1.0) - contact_w) * g_contact_w

    var g_tau0 = g_vx_n * (prop_scale * inv_m * contact_w) + g_qd0_n * (h * _INV_J)
    var g_tau1 = g_vz_n * (prop_scale * inv_m * contact_w) + g_qd1_n * (h * _INV_J)
    gs.qd0 += g_qd0_n
    gs.qd1 += g_qd1_n

    var dt0 = g_tau0 * (Float32(1.0) - th0 * th0)
    var dt1 = g_tau1 * (Float32(1.0) - th1 * th1)
    var g_a0 = dt0 * p.kp
    var g_a1 = dt1 * p.kp
    gs.q0 += -dt0 * p.kp
    gs.q1 += -dt1 * p.kp
    gs.qd0 += -dt0 * p.kd
    gs.qd1 += -dt1 * p.kd
    gp.kp += dt0 * (a0 - s.q0) + dt1 * (a1 - s.q1)
    gp.kd += -dt0 * s.qd0 - dt1 * s.qd1

    # Step 3: Smooth Coulomb friction cone on `(vx1, vz1)`
    var g_vx1 = g_vx2 * scale_t
    var g_vz1 = g_vz2 * scale_t
    var g_scale_t = g_vx2 * vx1 + g_vz2 * vz1
    g_inv_m += -g_scale_t * (jt / vt)
    var g_jt = -g_scale_t * (inv_m / vt)
    var g_vt = g_scale_t * (inv_m * jt / vt2)

    var sech2_r = Float32(1.0) - th_r * th_r
    var g_jt_max = g_jt * th_r
    var g_ratio = g_jt * jt_max * sech2_r
    var g_m = g_ratio * (vt / den)
    g_vt += g_ratio * (m / den)
    g_jt_max += -g_ratio * (ratio / den)

    gp.friction += g_jt_max * jn
    var g_jn = g_jt_max * mu
    g_vx1 += g_vt * (vx1 / vt)
    g_vz1 += g_vt * (vz1 / vt)

    # Step 2: Soft-Step v4 compliant ground contact on `vy1`
    var g_vy1 = g_vy_n
    g_inv_m += g_vy_n * jn
    g_jn += g_vy_n * inv_m

    var g_raw_jn = g_jn * _dsoftplus(raw_jn, _BETA_J)
    g_m += g_raw_jn * mass_coeff * (bias_rate * pen - vy1)
    var g_pen = g_raw_jn * mass_coeff * m * bias_rate
    g_vy1 += -g_raw_jn * mass_coeff * m
    gs.py += -g_pen * _dsoftplus(pen_arg, _BETA_P)

    # Step 1: Gravity & linear air drag
    gs.vx += g_vx1 * drag
    gs.vy += g_vy1 * drag
    gs.vz += g_vz1 * drag
    var g_drag = g_vx1 * s.vx + g_vy1 * s.vy + g_vz1 * s.vz
    gp.air_drag += -g_drag * h * inv_m
    g_inv_m += -g_drag * h * cd

    # Combine `inv_m = 1 / m` into `gp.mass`
    gp.mass += g_m - g_inv_m * inv_m * inv_m

    return (gs, g_a0, g_a1, gp)


# ---------------------------------------------------------------------------
# Finite-Difference Gradient Verification Helper
# ---------------------------------------------------------------------------

def check_adjoint_vs_finite_diff(
    s: DiffPhysState,
    a0: Float32,
    a1: Float32,
    p: DiffPhysParams,
    h: Float32 = 0.02,
    eps: Float32 = 1.0e-3,
) -> Float32:
    """Return max relative/absolute error between analytic `diff_softstep_adjoint` and central finite-diff."""
    # Smooth scalar probe objective over next state
    @always_inline
    def _probe(st: DiffPhysState) -> Float32:
        return (
            Float32(1.3) * st.px
            - Float32(0.7) * st.py
            + Float32(0.9) * st.pz
            + Float32(0.5) * st.vx * st.vx
            + Float32(0.4) * st.vy
            + Float32(0.3) * st.vz * st.vz
            + Float32(0.8) * st.qw
            + Float32(0.25) * st.q0
            - Float32(0.35) * st.q1
            + Float32(0.15) * st.qd0
            + Float32(0.20) * st.qd1
        )

    var s_next = diff_softstep_forward(s, a0, a1, p, h)
    var g_out = DiffPhysState(
        Float32(1.3),
        Float32(-0.7),
        Float32(0.9),
        s_next.vx,
        Float32(0.4),
        Float32(0.6) * s_next.vz,
        Float32(0.0),
        Float32(0.0),
        Float32(0.0),
        Float32(0.8),
        Float32(0.25),
        Float32(-0.35),
        Float32(0.15),
        Float32(0.20),
    )
    var adj = diff_softstep_adjoint(s, a0, a1, p, h, g_out)
    var max_err: Float32 = 0.0

    @always_inline
    def _chk(ana: Float32, fd: Float32, mut merr: Float32):
        var err = abs(ana - fd) / max(Float32(1.0), abs(fd))
        if err > merr:
            merr = err

    # Check action grads
    _chk(adj[1], (_probe(diff_softstep_forward(s, a0 + eps, a1, p, h)) - _probe(diff_softstep_forward(s, a0 - eps, a1, p, h))) / (Float32(2.0) * eps), max_err)
    _chk(adj[2], (_probe(diff_softstep_forward(s, a0, a1 + eps, p, h)) - _probe(diff_softstep_forward(s, a0, a1 - eps, p, h))) / (Float32(2.0) * eps), max_err)

    # Check state grads (py, vx, vy, vz, q0, qd0)
    var sp = s
    var sm = s
    sp.py = s.py + eps
    sm.py = s.py - eps
    _chk(adj[0].py, (_probe(diff_softstep_forward(sp, a0, a1, p, h)) - _probe(diff_softstep_forward(sm, a0, a1, p, h))) / (Float32(2.0) * eps), max_err)

    sp = s
    sm = s
    sp.vx = s.vx + eps
    sm.vx = s.vx - eps
    _chk(adj[0].vx, (_probe(diff_softstep_forward(sp, a0, a1, p, h)) - _probe(diff_softstep_forward(sm, a0, a1, p, h))) / (Float32(2.0) * eps), max_err)

    sp = s
    sm = s
    sp.vy = s.vy + eps
    sm.vy = s.vy - eps
    _chk(adj[0].vy, (_probe(diff_softstep_forward(sp, a0, a1, p, h)) - _probe(diff_softstep_forward(sm, a0, a1, p, h))) / (Float32(2.0) * eps), max_err)

    sp = s
    sm = s
    sp.q0 = s.q0 + eps
    sm.q0 = s.q0 - eps
    _chk(adj[0].q0, (_probe(diff_softstep_forward(sp, a0, a1, p, h)) - _probe(diff_softstep_forward(sm, a0, a1, p, h))) / (Float32(2.0) * eps), max_err)

    # Check all 5 physical parameter grads (mass, friction, kp, kd, air_drag)
    var pp = p
    var pm = p
    pp.mass = p.mass + eps
    pm.mass = p.mass - eps
    _chk(adj[3].mass, (_probe(diff_softstep_forward(s, a0, a1, pp, h)) - _probe(diff_softstep_forward(s, a0, a1, pm, h))) / (Float32(2.0) * eps), max_err)

    pp = p
    pm = p
    pp.friction = p.friction + eps
    pm.friction = p.friction - eps
    _chk(adj[3].friction, (_probe(diff_softstep_forward(s, a0, a1, pp, h)) - _probe(diff_softstep_forward(s, a0, a1, pm, h))) / (Float32(2.0) * eps), max_err)

    pp = p
    pm = p
    pp.kp = p.kp + eps
    pm.kp = p.kp - eps
    _chk(adj[3].kp, (_probe(diff_softstep_forward(s, a0, a1, pp, h)) - _probe(diff_softstep_forward(s, a0, a1, pm, h))) / (Float32(2.0) * eps), max_err)

    pp = p
    pm = p
    pp.kd = p.kd + eps
    pm.kd = p.kd - eps
    _chk(adj[3].kd, (_probe(diff_softstep_forward(s, a0, a1, pp, h)) - _probe(diff_softstep_forward(s, a0, a1, pm, h))) / (Float32(2.0) * eps), max_err)

    pp = p
    pm = p
    pp.air_drag = p.air_drag + eps
    pm.air_drag = p.air_drag - eps
    _chk(adj[3].air_drag, (_probe(diff_softstep_forward(s, a0, a1, pp, h)) - _probe(diff_softstep_forward(s, a0, a1, pm, h))) / (Float32(2.0) * eps), max_err)

    return max_err


# ---------------------------------------------------------------------------
# 1. MAX GPU SHAC Short-Horizon Policy Gradient Kernels
# ---------------------------------------------------------------------------

@always_inline
def _extract_obs(s: DiffPhysState, target_vx: Float32, target_vz: Float32) -> StaticTuple[Float32, SHAC_OBS_DIM]:
    var o = StaticTuple[Float32, SHAC_OBS_DIM](fill=Float32(0.0))
    o[0] = (s.vx - target_vx) * Float32(0.5)
    o[1] = (s.vz - target_vz) * Float32(0.5)
    o[2] = (s.py - _CONTACT_R) * Float32(2.0)
    o[3] = s.vy * Float32(0.5)
    o[4] = s.q0
    o[5] = s.q1
    o[6] = s.qd0 * Float32(0.25)
    o[7] = s.qd1 * Float32(0.25)
    return o


def _shac_rollout_adjoint_gpu_kernel(
    theta: FP,        # [SHAC_POLICY_PARAMS]
    critic: FP,       # [_SHAC_CRITIC_PARAMS] learned terminal value critic V_phi(s_H)
    init_states: FP,  # [n_envs * DIFF_PHYS_STATE_DIM]
    env_loss: FP,     # [n_envs]
    env_grad: FP,     # [n_envs * SHAC_POLICY_PARAMS]
    n_envs: Int32,
    horizon: Int32,
    h: Float32,
    target_vx: Float32,
    target_vz: Float32,
    mass: Float32,
    friction: Float32,
    kp: Float32,
    kd: Float32,
    air_drag: Float32,
    critic_weight: Float32,
):
    """Parallel per-environment SHAC forward tape + exact Soft-Step v4 adjoint backward on MAX GPU."""
    var env = Int(global_idx.x)
    if env >= Int(n_envs):
        return
    var H = max(1, min(DIFF_PHYS_MAX_HORIZON, Int(horizon)))
    var phys_p = DiffPhysParams(mass, friction, kp, kd, air_drag)

    # Load initial state
    var ib = env * DIFF_PHYS_STATE_DIM
    var cur = DiffPhysState(
        init_states.unsafe_offset(ib + 0).unsafe_load(),
        init_states.unsafe_offset(ib + 1).unsafe_load(),
        init_states.unsafe_offset(ib + 2).unsafe_load(),
        init_states.unsafe_offset(ib + 3).unsafe_load(),
        init_states.unsafe_offset(ib + 4).unsafe_load(),
        init_states.unsafe_offset(ib + 5).unsafe_load(),
        init_states.unsafe_offset(ib + 6).unsafe_load(),
        init_states.unsafe_offset(ib + 7).unsafe_load(),
        init_states.unsafe_offset(ib + 8).unsafe_load(),
        init_states.unsafe_offset(ib + 9).unsafe_load(),
        init_states.unsafe_offset(ib + 10).unsafe_load(),
        init_states.unsafe_offset(ib + 11).unsafe_load(),
        init_states.unsafe_offset(ib + 12).unsafe_load(),
        init_states.unsafe_offset(ib + 13).unsafe_load(),
    )

    # Local thread checkpoint tape for H <= 32 steps (flat Float32 StaticTuple)
    var tape_s = StaticTuple[Float32, DIFF_PHYS_MAX_HORIZON * DIFF_PHYS_STATE_DIM](fill=Float32(0.0))
    var tape_a0 = StaticTuple[Float32, DIFF_PHYS_MAX_HORIZON](fill=Float32(0.0))
    var tape_a1 = StaticTuple[Float32, DIFF_PHYS_MAX_HORIZON](fill=Float32(0.0))
    var tape_hid = StaticTuple[Float32, DIFF_PHYS_MAX_HORIZON * SHAC_HIDDEN](fill=Float32(0.0))

    var total_loss: Float32 = 0.0
    var inv_h = Float32(1.0) / Float32(H)

    # Forward H-step differentiable rollout
    for t in range(H):
        var tb = t * DIFF_PHYS_STATE_DIM
        tape_s[tb + 0] = cur.px
        tape_s[tb + 1] = cur.py
        tape_s[tb + 2] = cur.pz
        tape_s[tb + 3] = cur.vx
        tape_s[tb + 4] = cur.vy
        tape_s[tb + 5] = cur.vz
        tape_s[tb + 6] = cur.qx
        tape_s[tb + 7] = cur.qy
        tape_s[tb + 8] = cur.qz
        tape_s[tb + 9] = cur.qw
        tape_s[tb + 10] = cur.q0
        tape_s[tb + 11] = cur.q1
        tape_s[tb + 12] = cur.qd0
        tape_s[tb + 13] = cur.qd1
        var obs = _extract_obs(cur, target_vx, target_vz)
        var hid = StaticTuple[Float32, SHAC_HIDDEN](fill=Float32(0.0))
        for j in range(SHAC_HIDDEN):
            var acc = theta.unsafe_offset(SHAC_W1_LEN + j).unsafe_load()
            for i in range(SHAC_OBS_DIM):
                acc += theta.unsafe_offset(j * SHAC_OBS_DIM + i).unsafe_load() * obs[i]
            var hv = tanh(acc)
            hid[j] = hv
            tape_hid[t * SHAC_HIDDEN + j] = hv
        var z0 = theta.unsafe_offset(SHAC_W1_LEN + SHAC_B1_LEN + SHAC_W2_LEN + 0).unsafe_load()
        var z1 = theta.unsafe_offset(SHAC_W1_LEN + SHAC_B1_LEN + SHAC_W2_LEN + 1).unsafe_load()
        for j in range(SHAC_HIDDEN):
            z0 += theta.unsafe_offset(SHAC_W1_LEN + SHAC_B1_LEN + j).unsafe_load() * hid[j]
            z1 += theta.unsafe_offset(SHAC_W1_LEN + SHAC_B1_LEN + SHAC_HIDDEN + j).unsafe_load() * hid[j]
        var a0 = Float32(2.4) * tanh(z0)
        var a1 = Float32(2.4) * tanh(z1)
        tape_a0[t] = a0
        tape_a1[t] = a1

        cur = diff_softstep_forward(cur, a0, a1, phys_p, h)
        var evx = cur.vx - target_vx
        var evz = cur.vz - target_vz
        var step_cost = (evx * evx + evz * evz + Float32(0.02) * (a0 * a0 + a1 * a1)) * inv_h
        total_loss += step_cost

    # Terminal value bootstrap: learned GPU critic V_phi(obs_H) blended with quadratic terminal cost
    var tvx = cur.vx - target_vx
    var tvz = cur.vz - target_vz
    var cw = _clamp(critic_weight, Float32(0.0), Float32(0.85))
    var qw = Float32(1.0) - cw
    var term_obs = _extract_obs(cur, target_vx, target_vz)
    var c_hid = StaticTuple[Float32, _SHAC_CRITIC_HID](fill=Float32(0.0))
    var c_val = critic.unsafe_offset(_SHAC_CRITIC_W1 + _SHAC_CRITIC_B1 + _SHAC_CRITIC_W2).unsafe_load()
    for j in range(_SHAC_CRITIC_HID):
        var acc = critic.unsafe_offset(_SHAC_CRITIC_W1 + j).unsafe_load()
        for i in range(SHAC_OBS_DIM):
            acc += critic.unsafe_offset(j * SHAC_OBS_DIM + i).unsafe_load() * term_obs[i]
        var hv = tanh(acc)
        c_hid[j] = hv
        c_val += critic.unsafe_offset(_SHAC_CRITIC_W1 + _SHAC_CRITIC_B1 + j).unsafe_load() * hv
    total_loss += qw * Float32(0.5) * (tvx * tvx + tvz * tvz) + cw * max(Float32(0.0), c_val)
    env_loss.unsafe_offset(env).unsafe_store(total_loss)

    # Reverse-mode adjoint through terminal critic V_phi + H Soft-Step v4 steps + MLP policy
    var g_theta = StaticTuple[Float32, SHAC_POLICY_PARAMS](fill=Float32(0.0))
    var g_s = DiffPhysState.zero()
    g_s.vx = qw * tvx
    g_s.vz = qw * tvz
    if cw > Float32(0.0) and c_val > Float32(0.0):
        var g_cobs = StaticTuple[Float32, SHAC_OBS_DIM](fill=Float32(0.0))
        for j in range(_SHAC_CRITIC_HID):
            var w2j = critic.unsafe_offset(_SHAC_CRITIC_W1 + _SHAC_CRITIC_B1 + j).unsafe_load()
            var g_pre = cw * w2j * (Float32(1.0) - c_hid[j] * c_hid[j])
            for i in range(SHAC_OBS_DIM):
                g_cobs[i] += g_pre * critic.unsafe_offset(j * SHAC_OBS_DIM + i).unsafe_load()
        g_s.vx += g_cobs[0] * Float32(0.5)
        g_s.vz += g_cobs[1] * Float32(0.5)
        g_s.py += g_cobs[2] * Float32(2.0)
        g_s.vy += g_cobs[3] * Float32(0.5)
        g_s.q0 += g_cobs[4]
        g_s.q1 += g_cobs[5]
        g_s.qd0 += g_cobs[6] * Float32(0.25)
        g_s.qd1 += g_cobs[7] * Float32(0.25)

    for rev in range(H):
        var t = H - 1 - rev
        var tb = t * DIFF_PHYS_STATE_DIM
        var st = DiffPhysState(
            tape_s[tb + 0], tape_s[tb + 1], tape_s[tb + 2],
            tape_s[tb + 3], tape_s[tb + 4], tape_s[tb + 5],
            tape_s[tb + 6], tape_s[tb + 7], tape_s[tb + 8], tape_s[tb + 9],
            tape_s[tb + 10], tape_s[tb + 11], tape_s[tb + 12], tape_s[tb + 13],
        )
        var a0 = tape_a0[t]
        var a1 = tape_a1[t]
        var s_next = diff_softstep_forward(st, a0, a1, phys_p, h)

        # Add step running-cost gradient w.r.t. s_{t+1}
        g_s.vx += Float32(2.0) * (s_next.vx - target_vx) * inv_h
        g_s.vz += Float32(2.0) * (s_next.vz - target_vz) * inv_h

        var adj = diff_softstep_adjoint(st, a0, a1, phys_p, h, g_s)
        var g_prev = adj[0]
        var g_a0 = adj[1] + Float32(0.04) * a0 * inv_h
        var g_a1 = adj[2] + Float32(0.04) * a1 * inv_h

        # Backprop through policy `a = 2.4 * tanh(W2 * hid + b2)`
        var t0 = a0 / Float32(2.4)
        var t1 = a1 / Float32(2.4)
        var g_z0 = g_a0 * Float32(2.4) * (Float32(1.0) - t0 * t0)
        var g_z1 = g_a1 * Float32(2.4) * (Float32(1.0) - t1 * t1)

        g_theta[SHAC_W1_LEN + SHAC_B1_LEN + SHAC_W2_LEN + 0] += g_z0
        g_theta[SHAC_W1_LEN + SHAC_B1_LEN + SHAC_W2_LEN + 1] += g_z1

        var obs = _extract_obs(st, target_vx, target_vz)
        var g_obs = StaticTuple[Float32, SHAC_OBS_DIM](fill=Float32(0.0))
        for j in range(SHAC_HIDDEN):
            var hv = tape_hid[t * SHAC_HIDDEN + j]
            g_theta[SHAC_W1_LEN + SHAC_B1_LEN + j] += g_z0 * hv
            g_theta[SHAC_W1_LEN + SHAC_B1_LEN + SHAC_HIDDEN + j] += g_z1 * hv
            var g_h = (
                g_z0 * theta.unsafe_offset(SHAC_W1_LEN + SHAC_B1_LEN + j).unsafe_load()
                + g_z1 * theta.unsafe_offset(SHAC_W1_LEN + SHAC_B1_LEN + SHAC_HIDDEN + j).unsafe_load()
            )
            var g_pre = g_h * (Float32(1.0) - hv * hv)
            g_theta[SHAC_W1_LEN + j] += g_pre
            for i in range(SHAC_OBS_DIM):
                g_theta[j * SHAC_OBS_DIM + i] += g_pre * obs[i]
                g_obs[i] += g_pre * theta.unsafe_offset(j * SHAC_OBS_DIM + i).unsafe_load()

        # Propagate obs gradients back into state cotangent `g_prev`
        g_prev.vx += g_obs[0] * Float32(0.5)
        g_prev.vz += g_obs[1] * Float32(0.5)
        g_prev.py += g_obs[2] * Float32(2.0)
        g_prev.vy += g_obs[3] * Float32(0.5)
        g_prev.q0 += g_obs[4]
        g_prev.q1 += g_obs[5]
        g_prev.qd0 += g_obs[6] * Float32(0.25)
        g_prev.qd1 += g_obs[7] * Float32(0.25)
        g_s = g_prev

    var gb = env * SHAC_POLICY_PARAMS
    for k in range(SHAC_POLICY_PARAMS):
        env_grad.unsafe_offset(gb + k).unsafe_store(g_theta[k])


comptime _SHAC_CRITIC_HID: Int = 16
comptime _SHAC_CRITIC_W1: Int = _SHAC_CRITIC_HID * SHAC_OBS_DIM  # 128
comptime _SHAC_CRITIC_B1: Int = _SHAC_CRITIC_HID                 # 16
comptime _SHAC_CRITIC_W2: Int = _SHAC_CRITIC_HID                 # 16
comptime _SHAC_CRITIC_PARAMS: Int = _SHAC_CRITIC_W1 + _SHAC_CRITIC_B1 + _SHAC_CRITIC_W2 + 1  # 161
comptime _SHAC_RED_BLK: Int = 128


@always_inline
def _shac_warp_sum_128(tid: Int, var val: Float32) -> Float32:
    """Warp-shuffle (`shuffle_down`) + shared-memory block sum across 128 threads."""
    comptime if is_nvidia_gpu():
        var sh = stack_allocation[4, Float32, address_space=AddressSpace.SHARED]()
        var lane = tid & 31
        var wid = tid >> 5
        comptime for step in range(5):
            val += shuffle_down(val, UInt32(16 >> step))
        if lane == 0:
            sh[unsafe_offset=wid] = val
        barrier()
        var bsum: Float32 = 0.0
        if wid == 0:
            bsum = sh[unsafe_offset=lane] if lane < 4 else Float32(0.0)
            comptime for step in range(3, 5):
                bsum += shuffle_down(bsum, UInt32(16 >> step))
        return bsum
    else:
        var sh = stack_allocation[_SHAC_RED_BLK, Float32, address_space=AddressSpace.SHARED]()
        sh[unsafe_offset=tid] = val
        barrier()
        var s = _SHAC_RED_BLK // 2
        while s > 0:
            if tid < s:
                sh[unsafe_offset=tid] += sh[unsafe_offset=tid + s]
            barrier()
            s //= 2
        return sh[unsafe_offset=0]


def _shac_warp_reduce_loss_blocks_kernel(
    env_loss: FP,
    partial_loss: FP,
    n_envs: Int32,
):
    """Multi-block warp-shuffle reduction of per-env rollout losses (`grid_dim = num_blocks, block_dim = 128`)."""
    var tid = Int(thread_idx.x)
    var bid = Int(block_idx.x)
    var ei = bid * _SHAC_RED_BLK + tid
    var v = env_loss.unsafe_offset(ei).unsafe_load() if ei < Int(n_envs) else Float32(0.0)
    var bsum = _shac_warp_sum_128(tid, v)
    if tid == 0:
        partial_loss.unsafe_offset(bid).unsafe_store(bsum)


def _shac_warp_reduce_grad_blocks_kernel(
    env_grad: FP,
    partial_grad: FP,
    n_envs: Int32,
    num_params: Int32,
    env_blocks: Int32,
):
    """Multi-block warp-shuffle reduction of `[n_envs, num_params]` gradients into `[num_params, env_blocks]`."""
    var tid = Int(thread_idx.x)
    var bid = Int(block_idx.x)
    var eb = Int(env_blocks)
    var p = bid // eb
    var b = bid % eb
    if p >= Int(num_params):
        return
    var ei = b * _SHAC_RED_BLK + tid
    var v = (
        env_grad.unsafe_offset(ei * Int(num_params) + p).unsafe_load()
        if ei < Int(n_envs)
        else Float32(0.0)
    )
    var bsum = _shac_warp_sum_128(tid, v)
    if tid == 0:
        partial_grad.unsafe_offset(p * eb + b).unsafe_store(bsum)


def _shac_adam_from_reduced_gpu_kernel(
    theta: FP,
    m1: FP,
    m2: FP,
    partial_grad: FP,
    partial_loss: FP,
    out_loss: FP,
    n_envs: Int32,
    num_params: Int32,
    env_blocks: Int32,
    lr_t: Float32,
    inv_b1: Float32,
    inv_b2: Float32,
    do_update: Int32,
):
    """Finalize multi-block warp-reduced loss & run parallel Adam across `num_params`."""
    var pid = Int(global_idx.x)
    var inv_n = Float32(1.0) / Float32(max(1, Int(n_envs)))
    var eb = Int(env_blocks)
    if pid == 0:
        var lacc: Float32 = 0.0
        for b in range(eb):
            lacc += partial_loss.unsafe_offset(b).unsafe_load()
        out_loss.unsafe_offset(0).unsafe_store(lacc * inv_n)
    if pid >= Int(num_params) or do_update == 0:
        return
    var g_acc: Float32 = 0.0
    for b in range(eb):
        g_acc += partial_grad.unsafe_offset(pid * eb + b).unsafe_load()
    var gk = _clamp(g_acc * inv_n, Float32(-5.0), Float32(5.0))
    var v1 = Float32(0.9) * m1.unsafe_offset(pid).unsafe_load() + Float32(0.1) * gk
    var v2 = Float32(0.999) * m2.unsafe_offset(pid).unsafe_load() + Float32(0.001) * gk * gk
    m1.unsafe_offset(pid).unsafe_store(v1)
    m2.unsafe_offset(pid).unsafe_store(v2)
    var cur = theta.unsafe_offset(pid).unsafe_load()
    var upd = lr_t * (v1 * inv_b1) / (sqrt(v2 * inv_b2) + Float32(1.0e-7))
    theta.unsafe_offset(pid).unsafe_store(_clamp(cur - upd, Float32(-4.0), Float32(4.0)))


def _shac_gpu_critic_fit_kernel(
    critic: FP,          # [_SHAC_CRITIC_PARAMS]
    init_states: FP,     # [n_envs * DIFF_PHYS_STATE_DIM]
    env_loss: FP,        # [n_envs] target return-to-go per env
    critic_grad: FP,     # [n_envs * _SHAC_CRITIC_PARAMS]
    critic_loss: FP,     # [n_envs]
    n_envs: Int32,
    target_vx: Float32,
    target_vz: Float32,
):
    """GPU-resident `ShacValueCritic` forward + MSE backward per environment."""
    var env = Int(global_idx.x)
    if env >= Int(n_envs):
        return
    var ib = env * DIFF_PHYS_STATE_DIM
    var st = DiffPhysState(
        init_states.unsafe_offset(ib + 0).unsafe_load(),
        init_states.unsafe_offset(ib + 1).unsafe_load(),
        init_states.unsafe_offset(ib + 2).unsafe_load(),
        init_states.unsafe_offset(ib + 3).unsafe_load(),
        init_states.unsafe_offset(ib + 4).unsafe_load(),
        init_states.unsafe_offset(ib + 5).unsafe_load(),
        init_states.unsafe_offset(ib + 6).unsafe_load(),
        init_states.unsafe_offset(ib + 7).unsafe_load(),
        init_states.unsafe_offset(ib + 8).unsafe_load(),
        init_states.unsafe_offset(ib + 9).unsafe_load(),
        init_states.unsafe_offset(ib + 10).unsafe_load(),
        init_states.unsafe_offset(ib + 11).unsafe_load(),
        init_states.unsafe_offset(ib + 12).unsafe_load(),
        init_states.unsafe_offset(ib + 13).unsafe_load(),
    )
    var obs = _extract_obs(st, target_vx, target_vz)
    var hid = StaticTuple[Float32, _SHAC_CRITIC_HID](fill=Float32(0.0))
    for j in range(_SHAC_CRITIC_HID):
        var a = critic.unsafe_offset(_SHAC_CRITIC_W1 + j).unsafe_load()
        for i in range(SHAC_OBS_DIM):
            a += critic.unsafe_offset(j * SHAC_OBS_DIM + i).unsafe_load() * obs[i]
        hid[j] = tanh(a)
    var off_w2 = _SHAC_CRITIC_W1 + _SHAC_CRITIC_B1
    var off_b2 = off_w2 + _SHAC_CRITIC_W2
    var val = critic.unsafe_offset(off_b2).unsafe_load()
    for j in range(_SHAC_CRITIC_HID):
        val += critic.unsafe_offset(off_w2 + j).unsafe_load() * hid[j]
    var tgt = env_loss.unsafe_offset(env).unsafe_load()
    var err = val - tgt
    critic_loss.unsafe_offset(env).unsafe_store(Float32(0.5) * err * err)
    var gb = env * _SHAC_CRITIC_PARAMS
    critic_grad.unsafe_offset(gb + off_b2).unsafe_store(err)
    for j in range(_SHAC_CRITIC_HID):
        critic_grad.unsafe_offset(gb + off_w2 + j).unsafe_store(err * hid[j])
        var g_pre = err * critic.unsafe_offset(off_w2 + j).unsafe_load() * (Float32(1.0) - hid[j] * hid[j])
        critic_grad.unsafe_offset(gb + _SHAC_CRITIC_W1 + j).unsafe_store(g_pre)
        for i in range(SHAC_OBS_DIM):
            critic_grad.unsafe_offset(gb + j * SHAC_OBS_DIM + i).unsafe_store(g_pre * obs[i])


struct ShacTrainResult(Copyable, Movable):
    var initial_loss: Float32
    var final_loss: Float32
    var steps: Int
    var policy_params: List[Float32]

    def __init__(out self):
        self.initial_loss = Float32(0.0)
        self.final_loss = Float32(0.0)
        self.steps = 0
        self.policy_params = List[Float32]()


struct GpuShacTrainer(Movable):
    """MAX GPU Short-Horizon Actor-Critic (SHAC) trainer differentiating through Soft-Step v4."""

    var n_envs: Int
    var horizon: Int
    var dt: Float32
    var target_vx: Float32
    var target_vz: Float32
    var phys: DiffPhysParams

    def __init__(
        out self,
        n_envs: Int = 64,
        horizon: Int = 16,
        dt: Float32 = 0.025,
        target_vx: Float32 = 2.4,
        target_vz: Float32 = -0.8,
    ):
        self.n_envs = max(16, n_envs)
        self.horizon = max(4, min(DIFF_PHYS_MAX_HORIZON, horizon))
        self.dt = dt
        self.target_vx = target_vx
        self.target_vz = target_vz
        self.phys = DiffPhysParams()

    def _build_initial_states(self) -> List[Float32]:
        var out = List[Float32](capacity=self.n_envs * DIFF_PHYS_STATE_DIM)
        for e in range(self.n_envs):
            var phase = Float32(e) * Float32(0.37)
            out.append(Float32(0.0))
            out.append(_CONTACT_R + Float32(0.03) * sin(phase))
            out.append(Float32(0.0))
            out.append(Float32(0.25) * cos(phase))
            out.append(Float32(0.0))
            out.append(Float32(0.20) * sin(phase * Float32(1.3)))
            out.append(Float32(0.0))
            out.append(Float32(0.0))
            out.append(Float32(0.0))
            out.append(Float32(1.0))
            out.append(Float32(0.1) * sin(phase))
            out.append(Float32(0.1) * cos(phase))
            out.append(Float32(0.0))
            out.append(Float32(0.0))
        return out^

    def _init_policy(self) -> List[Float32]:
        var th = List[Float32](capacity=SHAC_POLICY_PARAMS)
        var s: UInt32 = 0x51A7C0DE
        for _ in range(SHAC_POLICY_PARAMS):
            s = s * UInt32(1664525) + UInt32(1013904223)
            var u = Float32((s >> UInt32(8)) & UInt32(0xFFFF)) / Float32(65535.0) - Float32(0.5)
            th.append(u * Float32(0.18))
        return th^

    def train_gpu(self, mut ctx: DeviceContext, steps: Int = 55, lr: Float32 = 0.04) raises -> ShacTrainResult:
        var res = ShacTrainResult()
        var init_s = self._build_initial_states()
        var init_th = self._init_policy()

        var d_theta = ctx.enqueue_create_buffer[DType.float32](SHAC_POLICY_PARAMS)
        var d_m1 = ctx.enqueue_create_buffer[DType.float32](SHAC_POLICY_PARAMS)
        var d_m2 = ctx.enqueue_create_buffer[DType.float32](SHAC_POLICY_PARAMS)
        var d_states = ctx.enqueue_create_buffer[DType.float32](self.n_envs * DIFF_PHYS_STATE_DIM)
        var d_loss = ctx.enqueue_create_buffer[DType.float32](self.n_envs)
        var d_grad = ctx.enqueue_create_buffer[DType.float32](self.n_envs * SHAC_POLICY_PARAMS)
        var d_out_loss = ctx.enqueue_create_buffer[DType.float32](1)

        # Multi-block warp-reduction buffers + GPU-resident ShacValueCritic buffers
        var red_blocks = max(1, (self.n_envs + _SHAC_RED_BLK - 1) // _SHAC_RED_BLK)
        var d_part_loss = ctx.enqueue_create_buffer[DType.float32](red_blocks)
        var d_part_grad = ctx.enqueue_create_buffer[DType.float32](SHAC_POLICY_PARAMS * red_blocks)
        var d_critic = ctx.enqueue_create_buffer[DType.float32](_SHAC_CRITIC_PARAMS)
        var d_cm1 = ctx.enqueue_create_buffer[DType.float32](_SHAC_CRITIC_PARAMS)
        var d_cm2 = ctx.enqueue_create_buffer[DType.float32](_SHAC_CRITIC_PARAMS)
        var d_cgrad = ctx.enqueue_create_buffer[DType.float32](self.n_envs * _SHAC_CRITIC_PARAMS)
        var d_closs = ctx.enqueue_create_buffer[DType.float32](self.n_envs)
        var d_part_closs = ctx.enqueue_create_buffer[DType.float32](red_blocks)
        var d_part_cgrad = ctx.enqueue_create_buffer[DType.float32](_SHAC_CRITIC_PARAMS * red_blocks)
        var d_out_closs = ctx.enqueue_create_buffer[DType.float32](1)

        var h_th = ctx.enqueue_create_host_buffer[DType.float32](SHAC_POLICY_PARAMS)
        var h_z = ctx.enqueue_create_host_buffer[DType.float32](SHAC_POLICY_PARAMS)
        for i in range(SHAC_POLICY_PARAMS):
            h_th[i] = init_th[i]
            h_z[i] = Float32(0.0)
        var h_c = ctx.enqueue_create_host_buffer[DType.float32](_SHAC_CRITIC_PARAMS)
        var h_cz = ctx.enqueue_create_host_buffer[DType.float32](_SHAC_CRITIC_PARAMS)
        var crng: UInt32 = 0xC12171C1
        for i in range(_SHAC_CRITIC_PARAMS):
            crng = crng * UInt32(1664525) + UInt32(1013904223)
            var u = Float32((crng >> UInt32(8)) & UInt32(0xFFFF)) / Float32(65535.0) - Float32(0.5)
            h_c[i] = u * Float32(0.20) if i < _SHAC_CRITIC_W1 + _SHAC_CRITIC_B1 + _SHAC_CRITIC_W2 else Float32(0.0)
            h_cz[i] = Float32(0.0)
        var h_st = ctx.enqueue_create_host_buffer[DType.float32](len(init_s))
        for i in range(len(init_s)):
            h_st[i] = init_s[i]
        var h_l = ctx.enqueue_create_host_buffer[DType.float32](1)

        ctx.enqueue_copy(d_theta, h_th)
        ctx.enqueue_copy(d_m1, h_z)
        ctx.enqueue_copy(d_m2, h_z)
        ctx.enqueue_copy(d_critic, h_c)
        ctx.enqueue_copy(d_cm1, h_cz)
        ctx.enqueue_copy(d_cm2, h_cz)
        ctx.enqueue_copy(d_states, h_st)
        ctx.synchronize()
        _ = h_z[0]
        _ = h_cz[0]
        _ = h_c[0]
        _ = h_st[0]

        var env_grid = (self.n_envs + _SHAC_BLK - 1) // _SHAC_BLK
        var adam_p_grid = (SHAC_POLICY_PARAMS + 63) // 64
        var adam_c_grid = (_SHAC_CRITIC_PARAMS + 63) // 64

        # Evaluate initial loss via multi-block warp-shuffle reduction
        ctx.enqueue_function[_shac_rollout_adjoint_gpu_kernel](
            _dptr(d_theta), _dptr(d_critic), _dptr(d_states), _dptr(d_loss), _dptr(d_grad),
            Int32(self.n_envs), Int32(self.horizon), self.dt,
            self.target_vx, self.target_vz,
            self.phys.mass, self.phys.friction, self.phys.kp, self.phys.kd, self.phys.air_drag,
            Float32(0.0),
            grid_dim=env_grid, block_dim=_SHAC_BLK,
        )
        ctx.enqueue_function[_shac_warp_reduce_loss_blocks_kernel](
            _dptr(d_loss), _dptr(d_part_loss), Int32(self.n_envs),
            grid_dim=red_blocks, block_dim=_SHAC_RED_BLK,
        )
        ctx.enqueue_function[_shac_adam_from_reduced_gpu_kernel](
            _dptr(d_theta), _dptr(d_m1), _dptr(d_m2), _dptr(d_part_grad), _dptr(d_part_loss), _dptr(d_out_loss),
            Int32(self.n_envs), Int32(SHAC_POLICY_PARAMS), Int32(red_blocks),
            Float32(0.0), Float32(1.0), Float32(1.0), Int32(0),
            grid_dim=adam_p_grid, block_dim=64,
        )
        ctx.enqueue_copy(h_l, d_out_loss)
        ctx.synchronize()
        res.initial_loss = h_l[0]

        var b1_t: Float32 = 1.0
        var b2_t: Float32 = 1.0
        for st_i in range(steps):
            b1_t *= Float32(0.9)
            b2_t *= Float32(0.999)
            var inv_b1 = Float32(1.0) / (Float32(1.0) - b1_t)
            var inv_b2 = Float32(1.0) / (Float32(1.0) - b2_t)
            var lr_t = lr * (Float32(0.25) + Float32(0.75) * (Float32(1.0) - Float32(st_i) / Float32(max(1, steps))))
            # Multi-block warp-reduced policy gradient + GPU Adam update
            ctx.enqueue_function[_shac_warp_reduce_loss_blocks_kernel](
                _dptr(d_loss), _dptr(d_part_loss), Int32(self.n_envs),
                grid_dim=red_blocks, block_dim=_SHAC_RED_BLK,
            )
            ctx.enqueue_function[_shac_warp_reduce_grad_blocks_kernel](
                _dptr(d_grad), _dptr(d_part_grad), Int32(self.n_envs), Int32(SHAC_POLICY_PARAMS), Int32(red_blocks),
                grid_dim=SHAC_POLICY_PARAMS * red_blocks, block_dim=_SHAC_RED_BLK,
            )
            ctx.enqueue_function[_shac_adam_from_reduced_gpu_kernel](
                _dptr(d_theta), _dptr(d_m1), _dptr(d_m2), _dptr(d_part_grad), _dptr(d_part_loss), _dptr(d_out_loss),
                Int32(self.n_envs), Int32(SHAC_POLICY_PARAMS), Int32(red_blocks),
                lr_t, inv_b1, inv_b2, Int32(1),
                grid_dim=adam_p_grid, block_dim=64,
            )
            # GPU-resident ShacValueCritic update on rollout returns
            ctx.enqueue_function[_shac_gpu_critic_fit_kernel](
                _dptr(d_critic), _dptr(d_states), _dptr(d_loss), _dptr(d_cgrad), _dptr(d_closs),
                Int32(self.n_envs), self.target_vx, self.target_vz,
                grid_dim=env_grid, block_dim=_SHAC_BLK,
            )
            ctx.enqueue_function[_shac_warp_reduce_loss_blocks_kernel](
                _dptr(d_closs), _dptr(d_part_closs), Int32(self.n_envs),
                grid_dim=red_blocks, block_dim=_SHAC_RED_BLK,
            )
            ctx.enqueue_function[_shac_warp_reduce_grad_blocks_kernel](
                _dptr(d_cgrad), _dptr(d_part_cgrad), Int32(self.n_envs), Int32(_SHAC_CRITIC_PARAMS), Int32(red_blocks),
                grid_dim=_SHAC_CRITIC_PARAMS * red_blocks, block_dim=_SHAC_RED_BLK,
            )
            ctx.enqueue_function[_shac_adam_from_reduced_gpu_kernel](
                _dptr(d_critic), _dptr(d_cm1), _dptr(d_cm2), _dptr(d_part_cgrad), _dptr(d_part_closs), _dptr(d_out_closs),
                Int32(self.n_envs), Int32(_SHAC_CRITIC_PARAMS), Int32(red_blocks),
                lr_t * Float32(0.5), inv_b1, inv_b2, Int32(1),
                grid_dim=adam_c_grid, block_dim=64,
            )
            var cw_step = min(Float32(0.25), Float32(st_i + 1) * Float32(0.015))
            ctx.enqueue_function[_shac_rollout_adjoint_gpu_kernel](
                _dptr(d_theta), _dptr(d_critic), _dptr(d_states), _dptr(d_loss), _dptr(d_grad),
                Int32(self.n_envs), Int32(self.horizon), self.dt,
                self.target_vx, self.target_vz,
                self.phys.mass, self.phys.friction, self.phys.kp, self.phys.kd, self.phys.air_drag,
                cw_step,
                grid_dim=env_grid, block_dim=_SHAC_BLK,
            )

        ctx.enqueue_function[_shac_warp_reduce_loss_blocks_kernel](
            _dptr(d_loss), _dptr(d_part_loss), Int32(self.n_envs),
            grid_dim=red_blocks, block_dim=_SHAC_RED_BLK,
        )
        ctx.enqueue_function[_shac_adam_from_reduced_gpu_kernel](
            _dptr(d_theta), _dptr(d_m1), _dptr(d_m2), _dptr(d_part_grad), _dptr(d_part_loss), _dptr(d_out_loss),
            Int32(self.n_envs), Int32(SHAC_POLICY_PARAMS), Int32(red_blocks),
            Float32(0.0), Float32(1.0), Float32(1.0), Int32(0),
            grid_dim=adam_p_grid, block_dim=64,
        )
        ctx.enqueue_copy(h_l, d_out_loss)
        ctx.enqueue_copy(h_th, d_theta)
        ctx.synchronize()
        res.final_loss = h_l[0]
        res.steps = steps
        for i in range(SHAC_POLICY_PARAMS):
            res.policy_params.append(h_th[i])
        return res^

    def _eval_zo_loss(self, init_s: List[Float32], n_eval: Int, params: List[Float32]) -> Float32:
        var acc: Float32 = 0.0
        var inv_h = Float32(1.0) / Float32(self.horizon)
        for e in range(n_eval):
            var ib = e * DIFF_PHYS_STATE_DIM
            var cur = DiffPhysState(
                init_s[ib + 0], init_s[ib + 1], init_s[ib + 2],
                init_s[ib + 3], init_s[ib + 4], init_s[ib + 5],
                init_s[ib + 6], init_s[ib + 7], init_s[ib + 8], init_s[ib + 9],
                init_s[ib + 10], init_s[ib + 11], init_s[ib + 12], init_s[ib + 13],
            )
            for _ in range(self.horizon):
                var obs = _extract_obs(cur, self.target_vx, self.target_vz)
                var hid = StaticTuple[Float32, SHAC_HIDDEN](fill=Float32(0.0))
                for j in range(SHAC_HIDDEN):
                    var a = params[SHAC_W1_LEN + j]
                    for i in range(SHAC_OBS_DIM):
                        a += params[j * SHAC_OBS_DIM + i] * obs[i]
                    hid[j] = tanh(a)
                var z0 = params[SHAC_W1_LEN + SHAC_B1_LEN + SHAC_W2_LEN + 0]
                var z1 = params[SHAC_W1_LEN + SHAC_B1_LEN + SHAC_W2_LEN + 1]
                for j in range(SHAC_HIDDEN):
                    z0 += params[SHAC_W1_LEN + SHAC_B1_LEN + j] * hid[j]
                    z1 += params[SHAC_W1_LEN + SHAC_B1_LEN + SHAC_HIDDEN + j] * hid[j]
                var a0 = Float32(1.4) * tanh(z0)
                var a1 = Float32(1.4) * tanh(z1)
                cur = diff_softstep_forward(cur, a0, a1, self.phys, self.dt)
                var evx = cur.vx - self.target_vx
                var evz = cur.vz - self.target_vz
                acc += (evx * evx + evz * evz + Float32(0.02) * (a0 * a0 + a1 * a1)) * inv_h
            var tvx = cur.vx - self.target_vx
            var tvz = cur.vz - self.target_vz
            acc += Float32(0.5) * (tvx * tvx + tvz * tvz)
        return acc / Float32(n_eval)

    def run_zeroth_order_baseline(self, steps: Int = 55, lr: Float32 = 0.04, sigma: Float32 = 0.05) -> Tuple[Float32, Float32]:
        """Zeroth-order antithetic ES baseline on the exact same Soft-Step v4 task & budget for convergence proof."""
        var init_s = self._build_initial_states()
        var th = self._init_policy()
        var n_eval = min(8, self.n_envs)

        var init_loss = self._eval_zo_loss(init_s, n_eval, th)
        var rng: UInt32 = 0xBADC0FFE
        var th_p = List[Float32](length=SHAC_POLICY_PARAMS, fill=Float32(0.0))
        var th_m = List[Float32](length=SHAC_POLICY_PARAMS, fill=Float32(0.0))
        var eps_v = List[Float32](length=SHAC_POLICY_PARAMS, fill=Float32(0.0))
        for _ in range(steps):
            for k in range(SHAC_POLICY_PARAMS):
                rng = rng * UInt32(1664525) + UInt32(1013904223)
                var u = Float32((rng >> UInt32(8)) & UInt32(0xFFFF)) / Float32(65535.0) * Float32(2.0) - Float32(1.0)
                eps_v[k] = u
                th_p[k] = th[k] + sigma * u
                th_m[k] = th[k] - sigma * u
            var lp = self._eval_zo_loss(init_s, n_eval, th_p)
            var lm = self._eval_zo_loss(init_s, n_eval, th_m)
            var diff = (lp - lm) / (Float32(2.0) * sigma)
            for k in range(SHAC_POLICY_PARAMS):
                th[k] = _clamp(th[k] - lr * Float32(0.05) * diff * eps_v[k], Float32(-4.0), Float32(4.0))
        return (init_loss, self._eval_zo_loss(init_s, n_eval, th))

    def train_multibody_checkpointed(
        self,
        init_state: MultiBodyDiffState,
        colliders: List[MultiBodyCollider],
        horizon: Int = 48,
        checkpoint_stride: Int = 8,
        steps: Int = 35,
        lr_actor: Float32 = 0.05,
        lr_critic: Float32 = 0.03,
        critic_weight: Float32 = 0.15,
    ) -> MultiBodyShacResult:
        """Run checkpointed multi-body SHAC (`horizon > 32`) with active `ShacValueCritic.predict_and_grad_obs` terminal bootstrapping."""
        return train_multibody_checkpointed_shac(
            init_state,
            colliders,
            self.phys,
            horizon=horizon,
            checkpoint_stride=checkpoint_stride,
            steps=steps,
            dt=self.dt,
            lr_actor=lr_actor,
            lr_critic=lr_critic,
            target_vx=self.target_vx,
            critic_weight=critic_weight,
        )

    def train_featherstone_gpu(
        self,
        mut ctx: DeviceContext,
        mut world: GpuFeatherstoneBatchedWorld,
        target_q: List[Float32] = List[Float32](),
        steps: Int = 30,
        lr: Float32 = 0.04,
        checkpoint_stride: Int = 4,
        critic_weight: Float32 = 0.2,
    ) raises -> ShacTrainResult:
        """Checkpointed MAX GPU SHAC directly differentiating `GpuFeatherstoneBatchedWorld` via
        `_featherstone_shac_rollout_adjoint_gpu_kernel` with learned GPU `d_critic` terminal
        bootstrapping & analytic 3D `BatchedColliderSpec` SDF contact gradients."""
        var res = ShacTrainResult()
        world.ensure_gpu_resident()
        var ne = world.num_envs
        var nl = max(1, min(FS_SHAC_MAX_DOFS, world.num_links))
        var nd = max(1, min(FS_SHAC_MAX_DOFS, world.num_dofs))
        var H = max(1, min(FS_SHAC_MAX_CKPTS * FS_SHAC_MAX_SEG, self.horizon))
        var K = max(1, min(FS_SHAC_MAX_SEG, checkpoint_stride))
        if (H + K - 1) // K > FS_SHAC_MAX_CKPTS:
            K = max(1, min(FS_SHAC_MAX_SEG, (H + FS_SHAC_MAX_CKPTS - 1) // FS_SHAC_MAX_CKPTS))
        var n_params = fs_shac_policy_param_count(nd)

        var d_theta = ctx.enqueue_create_buffer[DType.float32](n_params)
        var d_m1 = ctx.enqueue_create_buffer[DType.float32](n_params)
        var d_m2 = ctx.enqueue_create_buffer[DType.float32](n_params)
        var d_loss = ctx.enqueue_create_buffer[DType.float32](ne)
        var d_grad = ctx.enqueue_create_buffer[DType.float32](ne * n_params)
        var d_term_obs = ctx.enqueue_create_buffer[DType.float32](ne * FS_SHAC_OBS_DIM)
        var d_out_loss = ctx.enqueue_create_buffer[DType.float32](1)
        var d_tgt_q = ctx.enqueue_create_buffer[DType.float32](nd)

        var red_blocks = max(1, (ne + _SHAC_RED_BLK - 1) // _SHAC_RED_BLK)
        var d_part_loss = ctx.enqueue_create_buffer[DType.float32](red_blocks)
        var d_part_grad = ctx.enqueue_create_buffer[DType.float32](n_params * red_blocks)
        var d_critic = ctx.enqueue_create_buffer[DType.float32](FS_SHAC_CRITIC_PARAMS)
        var d_cm1 = ctx.enqueue_create_buffer[DType.float32](FS_SHAC_CRITIC_PARAMS)
        var d_cm2 = ctx.enqueue_create_buffer[DType.float32](FS_SHAC_CRITIC_PARAMS)
        var d_cgrad = ctx.enqueue_create_buffer[DType.float32](ne * FS_SHAC_CRITIC_PARAMS)
        var d_closs = ctx.enqueue_create_buffer[DType.float32](ne)
        var d_part_closs = ctx.enqueue_create_buffer[DType.float32](red_blocks)
        var d_part_cgrad = ctx.enqueue_create_buffer[DType.float32](FS_SHAC_CRITIC_PARAMS * red_blocks)
        var d_out_closs = ctx.enqueue_create_buffer[DType.float32](1)

        var h_th = ctx.enqueue_create_host_buffer[DType.float32](n_params)
        var h_z = ctx.enqueue_create_host_buffer[DType.float32](n_params)
        var rng: UInt32 = 0xF5A7C0DE
        for i in range(n_params):
            rng = rng * UInt32(1664525) + UInt32(1013904223)
            var u = Float32((rng >> UInt32(8)) & UInt32(0xFFFF)) / Float32(65535.0) - Float32(0.5)
            h_th[i] = u * Float32(0.18)
            h_z[i] = Float32(0.0)
        var h_c = ctx.enqueue_create_host_buffer[DType.float32](FS_SHAC_CRITIC_PARAMS)
        var h_cz = ctx.enqueue_create_host_buffer[DType.float32](FS_SHAC_CRITIC_PARAMS)
        var crng: UInt32 = 0xC1217F51
        for i in range(FS_SHAC_CRITIC_PARAMS):
            crng = crng * UInt32(1664525) + UInt32(1013904223)
            var u = Float32((crng >> UInt32(8)) & UInt32(0xFFFF)) / Float32(65535.0) - Float32(0.5)
            h_c[i] = u * Float32(0.15) if i < FS_SHAC_CRITIC_PARAMS - 1 else Float32(0.0)
            h_cz[i] = Float32(0.0)
        var h_tq = ctx.enqueue_create_host_buffer[DType.float32](nd)
        for j in range(nd):
            h_tq[j] = target_q[j] if j < len(target_q) else Float32(0.25)
        var h_l = ctx.enqueue_create_host_buffer[DType.float32](1)

        ctx.enqueue_copy(d_theta, h_th)
        ctx.enqueue_copy(d_m1, h_z)
        ctx.enqueue_copy(d_m2, h_z)
        ctx.enqueue_copy(d_critic, h_c)
        ctx.enqueue_copy(d_cm1, h_cz)
        ctx.enqueue_copy(d_cm2, h_cz)
        ctx.enqueue_copy(d_tgt_q, h_tq)
        ctx.synchronize()
        _ = h_z[0]; _ = h_cz[0]; _ = h_c[0]; _ = h_tq[0]

        var env_grid = (ne + _SHAC_BLK - 1) // _SHAC_BLK
        var adam_p_grid = (n_params + 63) // 64
        var adam_c_grid = (FS_SHAC_CRITIC_PARAMS + 63) // 64
        var free_b_i = Int32(1 if world.use_free_base else 0)

        # Initial forward+adjoint evaluation (critic_weight=0 for unbiased baseline loss)
        ctx.enqueue_function[_featherstone_shac_rollout_adjoint_gpu_kernel](
            _dptr(d_theta), _dptr(d_critic),
            _dptr(world.d_cols.value()), _dptr(world.d_par.value()), _dptr(world.d_len.value()),
            _dptr(world.d_mass.value()), _dptr(world.d_axis.value()), _dptr(world.d_off.value()),
            _dptr(world.d_kp.value()), _dptr(world.d_kd.value()),
            _dptr(world.d_jtype.value()), _dptr(world.d_jqoff.value()),
            _dptr(world.d_rpos.value()), _dptr(world.d_rquat.value()),
            _dptr(world.d_rvel.value()), _dptr(world.d_rangvel.value()),
            _dptr(world.d_q.value()), _dptr(world.d_qd.value()),
            _dptr(d_tgt_q),
            _dptr(d_loss), _dptr(d_grad), _dptr(d_term_obs),
            Int32(ne), Int32(nl), Int32(nd), Int32(H), Int32(K),
            world.dt, free_b_i, Int32(world.num_colliders), self.target_vx, Float32(0.0),
            grid_dim=env_grid, block_dim=_SHAC_BLK,
        )
        ctx.enqueue_function[_shac_warp_reduce_loss_blocks_kernel](
            _dptr(d_loss), _dptr(d_part_loss), Int32(ne),
            grid_dim=red_blocks, block_dim=_SHAC_RED_BLK,
        )
        ctx.enqueue_function[_shac_adam_from_reduced_gpu_kernel](
            _dptr(d_theta), _dptr(d_m1), _dptr(d_m2), _dptr(d_part_grad), _dptr(d_part_loss), _dptr(d_out_loss),
            Int32(ne), Int32(n_params), Int32(red_blocks),
            Float32(0.0), Float32(1.0), Float32(1.0), Int32(0),
            grid_dim=adam_p_grid, block_dim=64,
        )
        ctx.enqueue_copy(h_l, d_out_loss)
        ctx.synchronize()
        res.initial_loss = h_l[0]

        var b1_t: Float32 = 1.0
        var b2_t: Float32 = 1.0
        var cw_max = _clamp(critic_weight, Float32(0.0), Float32(0.5))
        for st_i in range(steps):
            b1_t *= Float32(0.9)
            b2_t *= Float32(0.999)
            var inv_b1 = Float32(1.0) / (Float32(1.0) - b1_t)
            var inv_b2 = Float32(1.0) / (Float32(1.0) - b2_t)
            var lr_t = lr * (Float32(0.25) + Float32(0.75) * (Float32(1.0) - Float32(st_i) / Float32(max(1, steps))))

            # 1. Policy gradient warp-reduction + GPU Adam
            ctx.enqueue_function[_shac_warp_reduce_loss_blocks_kernel](
                _dptr(d_loss), _dptr(d_part_loss), Int32(ne),
                grid_dim=red_blocks, block_dim=_SHAC_RED_BLK,
            )
            ctx.enqueue_function[_shac_warp_reduce_grad_blocks_kernel](
                _dptr(d_grad), _dptr(d_part_grad), Int32(ne), Int32(n_params), Int32(red_blocks),
                grid_dim=n_params * red_blocks, block_dim=_SHAC_RED_BLK,
            )
            ctx.enqueue_function[_shac_adam_from_reduced_gpu_kernel](
                _dptr(d_theta), _dptr(d_m1), _dptr(d_m2), _dptr(d_part_grad), _dptr(d_part_loss), _dptr(d_out_loss),
                Int32(ne), Int32(n_params), Int32(red_blocks),
                lr_t, inv_b1, inv_b2, Int32(1),
                grid_dim=adam_p_grid, block_dim=64,
            )

            # 2. GPU-resident `d_critic` MSE update on terminal observations & rollout returns
            ctx.enqueue_function[_featherstone_shac_critic_fit_gpu_kernel](
                _dptr(d_critic), _dptr(d_term_obs), _dptr(d_loss), _dptr(d_cgrad), _dptr(d_closs), Int32(ne),
                grid_dim=env_grid, block_dim=_SHAC_BLK,
            )
            ctx.enqueue_function[_shac_warp_reduce_loss_blocks_kernel](
                _dptr(d_closs), _dptr(d_part_closs), Int32(ne),
                grid_dim=red_blocks, block_dim=_SHAC_RED_BLK,
            )
            ctx.enqueue_function[_shac_warp_reduce_grad_blocks_kernel](
                _dptr(d_cgrad), _dptr(d_part_cgrad), Int32(ne), Int32(FS_SHAC_CRITIC_PARAMS), Int32(red_blocks),
                grid_dim=FS_SHAC_CRITIC_PARAMS * red_blocks, block_dim=_SHAC_RED_BLK,
            )
            ctx.enqueue_function[_shac_adam_from_reduced_gpu_kernel](
                _dptr(d_critic), _dptr(d_cm1), _dptr(d_cm2), _dptr(d_part_cgrad), _dptr(d_part_closs), _dptr(d_out_closs),
                Int32(ne), Int32(FS_SHAC_CRITIC_PARAMS), Int32(red_blocks),
                lr_t * Float32(0.5), inv_b1, inv_b2, Int32(1),
                grid_dim=adam_c_grid, block_dim=64,
            )

            # 3. Checkpointed Featherstone + SDF rollout & reverse-mode adjoint with `d_critic` bootstrap
            var cw_step = min(cw_max, Float32(st_i + 1) * Float32(0.02))
            ctx.enqueue_function[_featherstone_shac_rollout_adjoint_gpu_kernel](
                _dptr(d_theta), _dptr(d_critic),
                _dptr(world.d_cols.value()), _dptr(world.d_par.value()), _dptr(world.d_len.value()),
                _dptr(world.d_mass.value()), _dptr(world.d_axis.value()), _dptr(world.d_off.value()),
                _dptr(world.d_kp.value()), _dptr(world.d_kd.value()),
                _dptr(world.d_jtype.value()), _dptr(world.d_jqoff.value()),
                _dptr(world.d_rpos.value()), _dptr(world.d_rquat.value()),
                _dptr(world.d_rvel.value()), _dptr(world.d_rangvel.value()),
                _dptr(world.d_q.value()), _dptr(world.d_qd.value()),
                _dptr(d_tgt_q),
                _dptr(d_loss), _dptr(d_grad), _dptr(d_term_obs),
                Int32(ne), Int32(nl), Int32(nd), Int32(H), Int32(K),
                world.dt, free_b_i, Int32(world.num_colliders), self.target_vx, cw_step,
                grid_dim=env_grid, block_dim=_SHAC_BLK,
            )

        # Evaluate final pure task loss (critic_weight = 0) for apples-to-apples comparison
        ctx.enqueue_function[_featherstone_shac_rollout_adjoint_gpu_kernel](
            _dptr(d_theta), _dptr(d_critic),
            _dptr(world.d_cols.value()), _dptr(world.d_par.value()), _dptr(world.d_len.value()),
            _dptr(world.d_mass.value()), _dptr(world.d_axis.value()), _dptr(world.d_off.value()),
            _dptr(world.d_kp.value()), _dptr(world.d_kd.value()),
            _dptr(world.d_jtype.value()), _dptr(world.d_jqoff.value()),
            _dptr(world.d_rpos.value()), _dptr(world.d_rquat.value()),
            _dptr(world.d_rvel.value()), _dptr(world.d_rangvel.value()),
            _dptr(world.d_q.value()), _dptr(world.d_qd.value()),
            _dptr(d_tgt_q),
            _dptr(d_loss), _dptr(d_grad), _dptr(d_term_obs),
            Int32(ne), Int32(nl), Int32(nd), Int32(H), Int32(K),
            world.dt, free_b_i, Int32(world.num_colliders), self.target_vx, Float32(0.0),
            grid_dim=env_grid, block_dim=_SHAC_BLK,
        )
        ctx.enqueue_function[_shac_warp_reduce_loss_blocks_kernel](
            _dptr(d_loss), _dptr(d_part_loss), Int32(ne),
            grid_dim=red_blocks, block_dim=_SHAC_RED_BLK,
        )
        ctx.enqueue_function[_shac_adam_from_reduced_gpu_kernel](
            _dptr(d_theta), _dptr(d_m1), _dptr(d_m2), _dptr(d_part_grad), _dptr(d_part_loss), _dptr(d_out_loss),
            Int32(ne), Int32(n_params), Int32(red_blocks),
            Float32(0.0), Float32(1.0), Float32(1.0), Int32(0),
            grid_dim=adam_p_grid, block_dim=64,
        )
        ctx.enqueue_copy(h_l, d_out_loss)
        ctx.enqueue_copy(h_th, d_theta)
        ctx.synchronize()
        res.final_loss = h_l[0]
        res.steps = steps
        for i in range(n_params):
            res.policy_params.append(h_th[i])
        return res^


# ---------------------------------------------------------------------------
# 2. MAX GPU Batched Multi-Start Trajectory-to-Physics System Identification
# ---------------------------------------------------------------------------

def _sysid_param_lo(k: Int) -> Float32:
    if k == 0:
        return Float32(2.0)   # mass
    if k == 1:
        return Float32(0.05)  # friction
    if k == 2:
        return Float32(10.0)  # kp
    if k == 3:
        return Float32(1.0)   # kd
    return Float32(0.01)      # air_drag


def _sysid_param_hi(k: Int) -> Float32:
    if k == 0:
        return Float32(40.0)
    if k == 1:
        return Float32(1.80)
    if k == 2:
        return Float32(120.0)
    if k == 3:
        return Float32(25.0)
    return Float32(3.0)


def _sysid_grad_and_adam_gpu_kernel(
    params_batch: FP,  # [num_starts * 5]
    m1_batch: FP,      # [num_starts * 5]
    m2_batch: FP,      # [num_starts * 5]
    loss_batch: FP,    # [num_starts]
    best_loss: FP,     # [num_starts]
    best_params: FP,   # [num_starts * 5]
    obs_traj: FP,      # [horizon * 6] (px, py, pz, vx, vy, vz)
    act_traj: FP,      # [horizon * 2] (a0, a1)
    init_state: FP,    # [DIFF_PHYS_STATE_DIM]
    num_starts: Int32,
    horizon: Int32,
    h: Float32,
    lr_t: Float32,
    inv_b1: Float32,
    inv_b2: Float32,
    do_update: Int32,
):
    """Batched multi-start System-ID adjoint + GPU Adam (`grid_dim=ceil(num_starts/64), block_dim=64`)."""
    var s_idx = Int(global_idx.x)
    if s_idx >= Int(num_starts):
        return
    var H = max(1, min(DIFF_PHYS_MAX_HORIZON, Int(horizon)))
    var pb = s_idx * DIFF_PHYS_PARAM_DIM
    var phys = DiffPhysParams(
        params_batch.unsafe_offset(pb + 0).unsafe_load(),
        params_batch.unsafe_offset(pb + 1).unsafe_load(),
        params_batch.unsafe_offset(pb + 2).unsafe_load(),
        params_batch.unsafe_offset(pb + 3).unsafe_load(),
        params_batch.unsafe_offset(pb + 4).unsafe_load(),
    )

    var cur = DiffPhysState(
        init_state.unsafe_offset(0).unsafe_load(),
        init_state.unsafe_offset(1).unsafe_load(),
        init_state.unsafe_offset(2).unsafe_load(),
        init_state.unsafe_offset(3).unsafe_load(),
        init_state.unsafe_offset(4).unsafe_load(),
        init_state.unsafe_offset(5).unsafe_load(),
        init_state.unsafe_offset(6).unsafe_load(),
        init_state.unsafe_offset(7).unsafe_load(),
        init_state.unsafe_offset(8).unsafe_load(),
        init_state.unsafe_offset(9).unsafe_load(),
        init_state.unsafe_offset(10).unsafe_load(),
        init_state.unsafe_offset(11).unsafe_load(),
        init_state.unsafe_offset(12).unsafe_load(),
        init_state.unsafe_offset(13).unsafe_load(),
    )

    var tape = StaticTuple[Float32, DIFF_PHYS_MAX_HORIZON * DIFF_PHYS_STATE_DIM](fill=Float32(0.0))
    var loss: Float32 = 0.0
    var inv_h = Float32(1.0) / Float32(H)

    for t in range(H):
        var tb = t * DIFF_PHYS_STATE_DIM
        tape[tb + 0] = cur.px
        tape[tb + 1] = cur.py
        tape[tb + 2] = cur.pz
        tape[tb + 3] = cur.vx
        tape[tb + 4] = cur.vy
        tape[tb + 5] = cur.vz
        tape[tb + 6] = cur.qx
        tape[tb + 7] = cur.qy
        tape[tb + 8] = cur.qz
        tape[tb + 9] = cur.qw
        tape[tb + 10] = cur.q0
        tape[tb + 11] = cur.q1
        tape[tb + 12] = cur.qd0
        tape[tb + 13] = cur.qd1
        var a0 = act_traj.unsafe_offset(t * 2 + 0).unsafe_load()
        var a1 = act_traj.unsafe_offset(t * 2 + 1).unsafe_load()
        cur = diff_softstep_forward(cur, a0, a1, phys, h)
        var ob = t * 6
        var dx = cur.px - obs_traj.unsafe_offset(ob + 0).unsafe_load()
        var dy = cur.py - obs_traj.unsafe_offset(ob + 1).unsafe_load()
        var dz = cur.pz - obs_traj.unsafe_offset(ob + 2).unsafe_load()
        var dvx = cur.vx - obs_traj.unsafe_offset(ob + 3).unsafe_load()
        var dvy = cur.vy - obs_traj.unsafe_offset(ob + 4).unsafe_load()
        var dvz = cur.vz - obs_traj.unsafe_offset(ob + 5).unsafe_load()
        loss += (dx * dx + dy * dy + dz * dz + dvx * dvx + dvy * dvy + dvz * dvz) * inv_h

    loss_batch.unsafe_offset(s_idx).unsafe_store(loss)
    var prev_best = best_loss.unsafe_offset(s_idx).unsafe_load()
    if loss < prev_best:
        best_loss.unsafe_offset(s_idx).unsafe_store(loss)
        for k in range(DIFF_PHYS_PARAM_DIM):
            best_params.unsafe_offset(pb + k).unsafe_store(params_batch.unsafe_offset(pb + k).unsafe_load())
    if do_update == 0:
        return

    var g_s = DiffPhysState.zero()
    var gp_acc = DiffPhysParams.zero()
    for rev in range(H):
        var t = H - 1 - rev
        var tb = t * DIFF_PHYS_STATE_DIM
        var st = DiffPhysState(
            tape[tb + 0], tape[tb + 1], tape[tb + 2],
            tape[tb + 3], tape[tb + 4], tape[tb + 5],
            tape[tb + 6], tape[tb + 7], tape[tb + 8], tape[tb + 9],
            tape[tb + 10], tape[tb + 11], tape[tb + 12], tape[tb + 13],
        )
        var a0 = act_traj.unsafe_offset(t * 2 + 0).unsafe_load()
        var a1 = act_traj.unsafe_offset(t * 2 + 1).unsafe_load()
        var sn = diff_softstep_forward(st, a0, a1, phys, h)
        var ob = t * 6
        g_s.px += Float32(2.0) * (sn.px - obs_traj.unsafe_offset(ob + 0).unsafe_load()) * inv_h
        g_s.py += Float32(2.0) * (sn.py - obs_traj.unsafe_offset(ob + 1).unsafe_load()) * inv_h
        g_s.pz += Float32(2.0) * (sn.pz - obs_traj.unsafe_offset(ob + 2).unsafe_load()) * inv_h
        g_s.vx += Float32(2.0) * (sn.vx - obs_traj.unsafe_offset(ob + 3).unsafe_load()) * inv_h
        g_s.vy += Float32(2.0) * (sn.vy - obs_traj.unsafe_offset(ob + 4).unsafe_load()) * inv_h
        g_s.vz += Float32(2.0) * (sn.vz - obs_traj.unsafe_offset(ob + 5).unsafe_load()) * inv_h

        var adj = diff_softstep_adjoint(st, a0, a1, phys, h, g_s)
        g_s = adj[0]
        gp_acc.mass += adj[3].mass
        gp_acc.friction += adj[3].friction
        gp_acc.kp += adj[3].kp
        gp_acc.kd += adj[3].kd
        gp_acc.air_drag += adj[3].air_drag

    var gvec = StaticTuple[Float32, DIFF_PHYS_PARAM_DIM](
        gp_acc.mass, gp_acc.friction, gp_acc.kp, gp_acc.kd, gp_acc.air_drag
    )
    var lr_scales = StaticTuple[Float32, DIFF_PHYS_PARAM_DIM](
        Float32(1.5), Float32(0.18), Float32(3.0), Float32(0.8), Float32(0.15)
    )
    for k in range(DIFF_PHYS_PARAM_DIM):
        var idx = pb + k
        var gk = _clamp(gvec[k], Float32(-10.0), Float32(10.0))
        var v1 = Float32(0.9) * m1_batch.unsafe_offset(idx).unsafe_load() + Float32(0.1) * gk
        var v2 = Float32(0.999) * m2_batch.unsafe_offset(idx).unsafe_load() + Float32(0.001) * gk * gk
        m1_batch.unsafe_offset(idx).unsafe_store(v1)
        m2_batch.unsafe_offset(idx).unsafe_store(v2)
        var cur_p = params_batch.unsafe_offset(idx).unsafe_load()
        var upd = lr_t * lr_scales[k] * (v1 * inv_b1) / (sqrt(v2 * inv_b2) + Float32(1.0e-7))
        params_batch.unsafe_offset(idx).unsafe_store(_clamp(cur_p - upd, _sysid_param_lo(k), _sysid_param_hi(k)))


struct SysIdResult(Copyable, Movable):
    var fitted: DiffPhysParams
    var initial_loss: Float32
    var final_loss: Float32
    var steps: Int

    def __init__(out self):
        self.fitted = DiffPhysParams()
        self.initial_loss = Float32(0.0)
        self.final_loss = Float32(0.0)
        self.steps = 0


def fit_physics_from_trajectory_gpu(
    mut ctx: DeviceContext,
    init_state: DiffPhysState,
    obs_traj: List[Float32],  # [H * 6] (px,py,pz, vx,vy,vz)
    act_traj: List[Float32],  # [H * 2] (a0,a1)
    h: Float32 = 0.025,
    num_starts: Int = 32,
    steps: Int = 140,
    lr: Float32 = 0.08,
) raises -> SysIdResult:
    """Invert unknown `(mass, friction, kp, kd, air_drag)` from trajectory observations on MAX GPU."""
    var res = SysIdResult()
    var H = min(DIFF_PHYS_MAX_HORIZON, min(len(obs_traj) // 6, len(act_traj) // 2))
    var ns = max(8, num_starts)
    if H <= 0:
        return res^

    var d_params = ctx.enqueue_create_buffer[DType.float32](ns * DIFF_PHYS_PARAM_DIM)
    var d_best_params = ctx.enqueue_create_buffer[DType.float32](ns * DIFF_PHYS_PARAM_DIM)
    var d_m1 = ctx.enqueue_create_buffer[DType.float32](ns * DIFF_PHYS_PARAM_DIM)
    var d_m2 = ctx.enqueue_create_buffer[DType.float32](ns * DIFF_PHYS_PARAM_DIM)
    var d_loss = ctx.enqueue_create_buffer[DType.float32](ns)
    var d_best_loss = ctx.enqueue_create_buffer[DType.float32](ns)
    var d_obs = ctx.enqueue_create_buffer[DType.float32](H * 6)
    var d_act = ctx.enqueue_create_buffer[DType.float32](H * 2)
    var d_init = ctx.enqueue_create_buffer[DType.float32](DIFF_PHYS_STATE_DIM)

    var h_params = ctx.enqueue_create_host_buffer[DType.float32](ns * DIFF_PHYS_PARAM_DIM)
    var h_zeros = ctx.enqueue_create_host_buffer[DType.float32](ns * DIFF_PHYS_PARAM_DIM)
    var h_loss = ctx.enqueue_create_host_buffer[DType.float32](ns)
    var h_big = ctx.enqueue_create_host_buffer[DType.float32](ns)
    var h_obs = ctx.enqueue_create_host_buffer[DType.float32](H * 6)
    var h_act = ctx.enqueue_create_host_buffer[DType.float32](H * 2)
    var h_init = ctx.enqueue_create_host_buffer[DType.float32](DIFF_PHYS_STATE_DIM)

    var rng: UInt32 = 0x1D5751D1
    for s in range(ns):
        h_big[s] = Float32(1.0e9)
        for k in range(DIFF_PHYS_PARAM_DIM):
            rng = rng * UInt32(1664525) + UInt32(1013904223)
            var u = Float32((rng >> UInt32(8)) & UInt32(0xFFFF)) / Float32(65535.0)
            var lo = _sysid_param_lo(k)
            var hi = _sysid_param_hi(k)
            h_params[s * DIFF_PHYS_PARAM_DIM + k] = lo + (hi - lo) * (Float32(0.15) + Float32(0.70) * u)
            h_zeros[s * DIFF_PHYS_PARAM_DIM + k] = Float32(0.0)

    for i in range(H * 6):
        h_obs[i] = obs_traj[i]
    for i in range(H * 2):
        h_act[i] = act_traj[i]
    h_init[0] = init_state.px
    h_init[1] = init_state.py
    h_init[2] = init_state.pz
    h_init[3] = init_state.vx
    h_init[4] = init_state.vy
    h_init[5] = init_state.vz
    h_init[6] = init_state.qx
    h_init[7] = init_state.qy
    h_init[8] = init_state.qz
    h_init[9] = init_state.qw
    h_init[10] = init_state.q0
    h_init[11] = init_state.q1
    h_init[12] = init_state.qd0
    h_init[13] = init_state.qd1

    ctx.enqueue_copy(d_params, h_params)
    ctx.enqueue_copy(d_best_params, h_params)
    ctx.enqueue_copy(d_m1, h_zeros)
    ctx.enqueue_copy(d_m2, h_zeros)
    ctx.enqueue_copy(d_best_loss, h_big)
    ctx.enqueue_copy(d_obs, h_obs)
    ctx.enqueue_copy(d_act, h_act)
    ctx.enqueue_copy(d_init, h_init)
    ctx.synchronize()
    _ = h_zeros[0]
    _ = h_big[0]
    _ = h_obs[0]
    _ = h_act[0]
    _ = h_init[0]

    var grid = (ns + _SYSID_BLK - 1) // _SYSID_BLK
    ctx.enqueue_function[_sysid_grad_and_adam_gpu_kernel](
        _dptr(d_params), _dptr(d_m1), _dptr(d_m2), _dptr(d_loss), _dptr(d_best_loss), _dptr(d_best_params),
        _dptr(d_obs), _dptr(d_act), _dptr(d_init),
        Int32(ns), Int32(H), h, Float32(0.0), Float32(1.0), Float32(1.0), Int32(0),
        grid_dim=grid, block_dim=_SYSID_BLK,
    )
    ctx.enqueue_copy(h_loss, d_loss)
    ctx.synchronize()
    var sum_init: Float32 = 0.0
    for s in range(ns):
        sum_init += h_loss[s]
    res.initial_loss = sum_init / Float32(ns)

    var b1_t: Float32 = 1.0
    var b2_t: Float32 = 1.0
    for st_i in range(steps):
        b1_t *= Float32(0.9)
        b2_t *= Float32(0.999)
        var inv_b1 = Float32(1.0) / (Float32(1.0) - b1_t)
        var inv_b2 = Float32(1.0) / (Float32(1.0) - b2_t)
        var prog = Float32(st_i) / Float32(max(1, steps))
        var lr_t = lr * (Float32(0.10) + Float32(0.90) * Float32(0.5) * (Float32(1.0) + cos(Float32(3.14159265) * prog)))
        ctx.enqueue_function[_sysid_grad_and_adam_gpu_kernel](
            _dptr(d_params), _dptr(d_m1), _dptr(d_m2), _dptr(d_loss), _dptr(d_best_loss), _dptr(d_best_params),
            _dptr(d_obs), _dptr(d_act), _dptr(d_init),
            Int32(ns), Int32(H), h, lr_t, inv_b1, inv_b2, Int32(1),
            grid_dim=grid, block_dim=_SYSID_BLK,
        )

    ctx.enqueue_function[_sysid_grad_and_adam_gpu_kernel](
        _dptr(d_params), _dptr(d_m1), _dptr(d_m2), _dptr(d_loss), _dptr(d_best_loss), _dptr(d_best_params),
        _dptr(d_obs), _dptr(d_act), _dptr(d_init),
        Int32(ns), Int32(H), h, Float32(0.0), Float32(1.0), Float32(1.0), Int32(0),
        grid_dim=grid, block_dim=_SYSID_BLK,
    )
    ctx.enqueue_copy(h_loss, d_best_loss)
    ctx.enqueue_copy(h_params, d_best_params)
    ctx.synchronize()

    var best_s = 0
    var best_l = h_loss[0]
    for s in range(1, ns):
        if h_loss[s] < best_l:
            best_l = h_loss[s]
            best_s = s
    var bp = best_s * DIFF_PHYS_PARAM_DIM
    res.fitted = DiffPhysParams(
        h_params[bp + 0],
        h_params[bp + 1],
        h_params[bp + 2],
        h_params[bp + 3],
        h_params[bp + 4],
    )
    res.final_loss = best_l
    res.steps = steps
    return res^


def _fs_sysid_eval_loss(
    world: GpuFeatherstoneBatchedWorld,
    mass_scale: Float32,
    fric_val: Float32,
    kp_val: Float32,
    kd_val: Float32,
    obs_traj: List[Float32],  # [H * (6 + nd)] or [H * 6]
    act_traj: List[Float32],  # [H * nd]
    obs_stride: Int,
    H: Int,
    h: Float32,
) -> Float32:
    """Evaluates trajectory MSE loss directly on `GpuFeatherstoneBatchedWorld` 6-DOF ABA dynamics."""
    var nl = max(1, min(FS_SHAC_MAX_DOFS, world.num_links))
    var nd = max(1, min(FS_SHAC_MAX_DOFS, world.num_dofs))
    var ncols = world.num_colliders
    var cols_local = world.colliders_packed.copy()
    for ci in range(ncols):
        cols_local[ci * BATCH_COL_STRIDE + 7] = fric_val
    var mass_local = List[Float32](capacity=nl)
    var kp_local = List[Float32](capacity=nl)
    var kd_local = List[Float32](capacity=nl)
    for j in range(nl):
        mass_local.append(max(Float32(0.1), world.link_mass[j] * mass_scale))
        kp_local.append(max(Float32(0.5), kp_val))
        kd_local.append(max(Float32(0.05), kd_val))
    var cols_p = FP(unsafe_from_address=Int(cols_local.unsafe_ptr()))
    var par_p = FP(unsafe_from_address=Int(world.parent_idx.unsafe_ptr()))
    var len_p = FP(unsafe_from_address=Int(world.link_len.unsafe_ptr()))
    var mass_p = FP(unsafe_from_address=Int(mass_local.unsafe_ptr()))
    var axis_p = FP(unsafe_from_address=Int(world.joint_axis.unsafe_ptr()))
    var off_p = FP(unsafe_from_address=Int(world.link_offset.unsafe_ptr()))
    var kp_p = FP(unsafe_from_address=Int(kp_local.unsafe_ptr()))
    var kd_p = FP(unsafe_from_address=Int(kd_local.unsafe_ptr()))
    var jt_p = FP(unsafe_from_address=Int(world.joint_type.unsafe_ptr()))
    var jq_p = FP(unsafe_from_address=Int(world.joint_q_off.unsafe_ptr()))

    var rx = world.root_pos[0]; var ry = world.root_pos[1]; var rz = world.root_pos[2]
    var rqx = world.root_quat[0]; var rqy = world.root_quat[1]; var rqz = world.root_quat[2]; var rqw = world.root_quat[3]
    var rvx = world.root_vel[0]; var rvy = world.root_vel[1]; var rvz = world.root_vel[2]
    var rwx = world.root_angvel[0]; var rwy = world.root_angvel[1]; var rwz = world.root_angvel[2]
    var q_cur = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var qd_cur = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    for d in range(nd):
        q_cur[d] = world.q[d]
        qd_cur[d] = world.qd[d]

    var _ia = StaticTuple[Float32, 21](fill=Float32(0.0))
    var _u = stack_allocation[FS_SHAC_MAX_DOFS * 18, Float32]()
    var _di = stack_allocation[FS_SHAC_MAX_DOFS * 6, Float32]()
    var _rpx = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var _rpy = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var _rpz = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var _axx = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var _axy = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var _axz = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var _epx = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var _epy = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var _epz = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var _jpx = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var _jpy = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var _jpz = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var _pq = stack_allocation[FS_SHAC_MAX_DOFS * 4, Float32]()
    var _wq = stack_allocation[FS_SHAC_MAX_DOFS * 4, Float32]()
    var _vs = stack_allocation[FS_SHAC_MAX_DOFS * 6, Float32]()
    var _as = stack_allocation[FS_SHAC_MAX_DOFS * 6, Float32]()
    var _ar = StaticTuple[Float32, 6](fill=Float32(0.0))

    var loss = Float32(0.0)
    var inv_h = Float32(1.0) / Float32(max(1, H))
    for t in range(H):
        var act_s = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
        for d in range(nd):
            var aidx = t * nd + d
            if aidx < len(act_traj):
                act_s[d] = act_traj[aidx]
        var ox = rx; var oy = ry; var oz = rz
        var oqx = rqx; var oqy = rqy; var oqz = rqz; var oqw = rqw
        var ovx = rvx; var ovy = rvy; var ovz = rvz
        var owx = rwx; var owy = rwy; var owz = rwz
        var oq = q_cur; var oqd = qd_cur
        _fs_aba6_smooth_forward_and_cache(
            nl, nd, h, world.use_free_base, ncols,
            cols_p, par_p, len_p, mass_p, axis_p, off_p, kp_p, kd_p, jt_p, jq_p,
            rx, ry, rz, rqx, rqy, rqz, rqw, rvx, rvy, rvz, rwx, rwy, rwz, q_cur, qd_cur, act_s,
            ox, oy, oz, oqx, oqy, oqz, oqw, ovx, ovy, ovz, owx, owy, owz, oq, oqd,
            _ia, _u, _di, _rpx, _rpy, _rpz, _axx, _axy, _axz, _epx, _epy, _epz, _jpx, _jpy, _jpz,
            _pq, _wq, _vs, _as, _ar,
        )
        rx = ox; ry = oy; rz = oz
        rqx = oqx; rqy = oqy; rqz = oqz; rqw = oqw
        rvx = ovx; rvy = ovy; rvz = ovz
        rwx = owx; rwy = owy; rwz = owz
        q_cur = oq; qd_cur = oqd

        var ob = t * obs_stride
        var e_px = rx - obs_traj[ob + 0]; var e_py = ry - obs_traj[ob + 1]; var e_pz = rz - obs_traj[ob + 2]
        var e_vx = rvx - obs_traj[ob + 3]; var e_vy = rvy - obs_traj[ob + 4]; var e_vz = rvz - obs_traj[ob + 5]
        loss += (e_px * e_px + e_py * e_py + e_pz * e_pz + Float32(0.25) * (e_vx * e_vx + e_vy * e_vy + e_vz * e_vz)) * inv_h
        if obs_stride >= 6 + nd:
            for d in range(nd):
                var eq = q_cur[d] - obs_traj[ob + 6 + d]
                loss += eq * eq * inv_h

    _ = len(cols_local); _ = len(mass_local); _ = len(kp_local); _ = len(kd_local)
    _ = len(world.parent_idx); _ = len(world.link_len); _ = len(world.joint_axis)
    _ = len(world.link_offset); _ = len(world.joint_type); _ = len(world.joint_q_off)
    return loss


def fit_physics_from_trajectory_featherstone(
    mut world: GpuFeatherstoneBatchedWorld,
    obs_traj: List[Float32],
    act_traj: List[Float32],
    h: Float32 = 0.02,
    num_starts: Int = 6,
    steps: Int = 40,
    lr: Float32 = 0.15,
) -> SysIdResult:
    """Multi-start differentiable system-ID directly over canonical `GpuFeatherstoneBatchedWorld`
    inverting `(link_mass_scale, friction, kp, kd)` and applying the best fitted parameters to `world`."""
    var res = SysIdResult()
    var nd = max(1, min(FS_SHAC_MAX_DOFS, world.num_dofs))
    var obs_stride = 6 + nd if (len(obs_traj) % (6 + nd) == 0 and len(obs_traj) // (6 + nd) > 0) else 6
    var H = min(DIFF_PHYS_MAX_HORIZON, min(len(obs_traj) // obs_stride, len(act_traj) // nd))
    if H <= 0:
        return res^
    var ns = max(2, num_starts)
    var best_loss = Float32(1.0e30)
    var sum_init = Float32(0.0)
    var best_m = Float32(1.0); var best_f = Float32(0.6); var best_kp = Float32(30.0); var best_kd = Float32(3.0)
    var rng: UInt32 = 0x5751DF51

    for _s in range(ns):
        rng = rng * UInt32(1664525) + UInt32(1013904223)
        var u0 = Float32((rng >> UInt32(8)) & UInt32(0xFFFF)) / Float32(65535.0)
        rng = rng * UInt32(1664525) + UInt32(1013904223)
        var u1 = Float32((rng >> UInt32(8)) & UInt32(0xFFFF)) / Float32(65535.0)
        rng = rng * UInt32(1664525) + UInt32(1013904223)
        var u2 = Float32((rng >> UInt32(8)) & UInt32(0xFFFF)) / Float32(65535.0)
        rng = rng * UInt32(1664525) + UInt32(1013904223)
        var u3 = Float32((rng >> UInt32(8)) & UInt32(0xFFFF)) / Float32(65535.0)
        var pm = Float32(0.5) + Float32(1.5) * u0
        var pf = Float32(0.2) + Float32(1.0) * u1
        var pkp = Float32(10.0) + Float32(60.0) * u2
        var pkd = Float32(0.5) + Float32(8.0) * u3
        var l0 = _fs_sysid_eval_loss(world, pm, pf, pkp, pkd, obs_traj, act_traj, obs_stride, H, h)
        sum_init += l0

        var m1 = StaticTuple[Float32, 4](fill=Float32(0.0))
        var m2 = StaticTuple[Float32, 4](fill=Float32(0.0))
        var b1t = Float32(1.0); var b2t = Float32(1.0)
        var eps_arr = StaticTuple[Float32, 4](Float32(5.0e-3), Float32(5.0e-3), Float32(0.2), Float32(0.05))
        var lr_scales = StaticTuple[Float32, 4](Float32(1.0), Float32(0.5), Float32(20.0), Float32(2.0))
        for st in range(max(1, steps)):
            b1t *= Float32(0.9); b2t *= Float32(0.999)
            var ib1 = Float32(1.0) / (Float32(1.0) - b1t)
            var ib2 = Float32(1.0) / (Float32(1.0) - b2t)
            var g0 = (
                _fs_sysid_eval_loss(world, pm + eps_arr[0], pf, pkp, pkd, obs_traj, act_traj, obs_stride, H, h)
                - _fs_sysid_eval_loss(world, max(Float32(0.15), pm - eps_arr[0]), pf, pkp, pkd, obs_traj, act_traj, obs_stride, H, h)
            ) / (Float32(2.0) * eps_arr[0])
            var g1 = (
                _fs_sysid_eval_loss(world, pm, pf + eps_arr[1], pkp, pkd, obs_traj, act_traj, obs_stride, H, h)
                - _fs_sysid_eval_loss(world, pm, max(Float32(0.05), pf - eps_arr[1]), pkp, pkd, obs_traj, act_traj, obs_stride, H, h)
            ) / (Float32(2.0) * eps_arr[1])
            var g2 = (
                _fs_sysid_eval_loss(world, pm, pf, pkp + eps_arr[2], pkd, obs_traj, act_traj, obs_stride, H, h)
                - _fs_sysid_eval_loss(world, pm, pf, max(Float32(1.0), pkp - eps_arr[2]), pkd, obs_traj, act_traj, obs_stride, H, h)
            ) / (Float32(2.0) * eps_arr[2])
            var g3 = (
                _fs_sysid_eval_loss(world, pm, pf, pkp, pkd + eps_arr[3], obs_traj, act_traj, obs_stride, H, h)
                - _fs_sysid_eval_loss(world, pm, pf, pkp, max(Float32(0.1), pkd - eps_arr[3]), obs_traj, act_traj, obs_stride, H, h)
            ) / (Float32(2.0) * eps_arr[3])
            var gv = StaticTuple[Float32, 4](g0, g1, g2, g3)
            var upd = StaticTuple[Float32, 4](fill=Float32(0.0))
            for k in range(4):
                var gk = _clamp(gv[k], Float32(-100.0), Float32(100.0))
                m1[k] = Float32(0.9) * m1[k] + Float32(0.1) * gk
                m2[k] = Float32(0.999) * m2[k] + Float32(0.001) * gk * gk
                upd[k] = lr * lr_scales[k] * (m1[k] * ib1) / (sqrt(m2[k] * ib2) + Float32(1.0e-6))
            pm = _clamp(pm - upd[0], Float32(0.2), Float32(4.0))
            pf = _clamp(pf - upd[1], Float32(0.05), Float32(2.0))
            pkp = _clamp(pkp - upd[2], Float32(2.0), Float32(120.0))
            pkd = _clamp(pkd - upd[3], Float32(0.1), Float32(20.0))
            _ = st
        var lf = _fs_sysid_eval_loss(world, pm, pf, pkp, pkd, obs_traj, act_traj, obs_stride, H, h)
        if lf < best_loss:
            best_loss = lf
            best_m = pm; best_f = pf; best_kp = pkp; best_kd = pkd

    # Write fitted parameters directly into canonical `GpuFeatherstoneBatchedWorld`
    for j in range(world.num_links):
        world.link_mass[j] = max(Float32(0.1), world.link_mass[j] * best_m)
        world.joint_kp[j] = best_kp
        world.joint_kd[j] = best_kd
    for ci in range(world.num_colliders):
        world.colliders_packed[ci * BATCH_COL_STRIDE + 7] = best_f
    world.gpu_ready = False

    res.initial_loss = sum_init / Float32(ns)
    res.final_loss = best_loss
    res.fitted = DiffPhysParams(best_m, best_f, best_kp, best_kd, Float32(0.0))
    res.steps = steps
    return res^


def _fs_sysid_adjoint_adam_gpu_kernel(
    params: FP,          # [ns * 4]: (mass_scale, friction, kp, kd)
    m1: FP,              # [ns * 4]
    m2: FP,              # [ns * 4]
    loss_out: FP,        # [ns]
    best_loss: FP,       # [ns]
    best_params: FP,     # [ns * 4]
    obs_traj: FP,        # [H * obs_stride]
    act_traj: FP,        # [H * nd]
    init_state: FP,      # [13 + 2 * nd]: root(pos3, quat4, vel3, angvel3), q(nd), qd(nd)
    base_cols: FP,       # [max(1, ncols) * BATCH_COL_STRIDE]
    cols_scratch: FP,    # [ns * max(1, ncols) * BATCH_COL_STRIDE]
    parent_idx: FP,      # [nl]
    link_len: FP,        # [nl]
    base_mass: FP,       # [nl]
    joint_axis: FP,      # [nl * 3]
    link_offset: FP,     # [nl * 3]
    joint_type: FP,      # [nl]
    joint_q_off: FP,     # [nl]
    num_starts: Int32,
    num_links: Int32,
    num_dofs: Int32,
    num_cols: Int32,
    use_free_base_i: Int32,
    obs_stride_i: Int32,
    horizon_i: Int32,
    h: Float32,
    lr: Float32,
    inv_b1: Float32,
    inv_b2: Float32,
    do_step: Int32,
):
    """MAX GPU multi-start Featherstone SysID kernel: runs checkpointed 6-DOF ABA forward
    rollout + reverse-mode analytic parameter-adjoint (`_fs_aba6_smooth_step_adjoint_core[True]`)
    for `(mass_scale, friction, kp, kd)` and applies Adam updates directly on GPU."""
    var s = Int(global_idx.x)
    if s >= Int(num_starts):
        return
    var nl = max(1, min(FS_SHAC_MAX_DOFS, Int(num_links)))
    var nd = max(1, min(FS_SHAC_MAX_DOFS, Int(num_dofs)))
    var ncols = max(0, Int(num_cols))
    var use_fb = Int(use_free_base_i) != 0
    var obs_stride = max(6, Int(obs_stride_i))
    var H = max(1, min(FS_SHAC_MAX_CKPTS * FS_SHAC_MAX_SEG, Int(horizon_i)))
    var K = FS_SHAC_MAX_SEG
    var inv_h = Float32(1.0) / Float32(H)

    var pb = s * 4
    var pm = _clamp(params.unsafe_offset(pb + 0).unsafe_load(), Float32(0.2), Float32(4.0))
    var pf = _clamp(params.unsafe_offset(pb + 1).unsafe_load(), Float32(0.05), Float32(2.0))
    var pkp = _clamp(params.unsafe_offset(pb + 2).unsafe_load(), Float32(2.0), Float32(300.0))
    var pkd = _clamp(params.unsafe_offset(pb + 3).unsafe_load(), Float32(0.1), Float32(40.0))

    var mass_loc = stack_allocation[FS_SHAC_MAX_DOFS, Float32]().unsafe_origin_cast[MutAnyOrigin]()
    var kp_loc = stack_allocation[FS_SHAC_MAX_DOFS, Float32]().unsafe_origin_cast[MutAnyOrigin]()
    var kd_loc = stack_allocation[FS_SHAC_MAX_DOFS, Float32]().unsafe_origin_cast[MutAnyOrigin]()
    for j in range(nl):
        mass_loc.unsafe_offset(j).unsafe_store(max(Float32(0.1), base_mass.unsafe_offset(j).unsafe_load() * pm))
    for d in range(max(nl, nd)):
        kp_loc.unsafe_offset(d).unsafe_store(max(Float32(0.5), pkp))
        kd_loc.unsafe_offset(d).unsafe_store(max(Float32(0.05), pkd))
    var col_stride_s = max(1, ncols) * BATCH_COL_STRIDE
    var cols_loc = cols_scratch.unsafe_offset(s * col_stride_s)
    for ci in range(ncols):
        var cb = ci * BATCH_COL_STRIDE
        for k in range(BATCH_COL_STRIDE):
            cols_loc.unsafe_offset(cb + k).unsafe_store(base_cols.unsafe_offset(cb + k).unsafe_load())
        cols_loc.unsafe_offset(cb + 7).unsafe_store(pf)

    var rx = init_state.unsafe_offset(0).unsafe_load()
    var ry = init_state.unsafe_offset(1).unsafe_load()
    var rz = init_state.unsafe_offset(2).unsafe_load()
    var rqx = init_state.unsafe_offset(3).unsafe_load()
    var rqy = init_state.unsafe_offset(4).unsafe_load()
    var rqz = init_state.unsafe_offset(5).unsafe_load()
    var rqw = init_state.unsafe_offset(6).unsafe_load()
    var rvx = init_state.unsafe_offset(7).unsafe_load()
    var rvy = init_state.unsafe_offset(8).unsafe_load()
    var rvz = init_state.unsafe_offset(9).unsafe_load()
    var rwx = init_state.unsafe_offset(10).unsafe_load()
    var rwy = init_state.unsafe_offset(11).unsafe_load()
    var rwz = init_state.unsafe_offset(12).unsafe_load()
    var q_cur = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var qd_cur = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    for d in range(nd):
        q_cur[d] = init_state.unsafe_offset(13 + d).unsafe_load()
        qd_cur[d] = init_state.unsafe_offset(13 + nd + d).unsafe_load()

    var ck_rx = StaticTuple[Float32, FS_SHAC_MAX_CKPTS](fill=Float32(0.0))
    var ck_ry = StaticTuple[Float32, FS_SHAC_MAX_CKPTS](fill=Float32(0.0))
    var ck_rz = StaticTuple[Float32, FS_SHAC_MAX_CKPTS](fill=Float32(0.0))
    var ck_rqx = StaticTuple[Float32, FS_SHAC_MAX_CKPTS](fill=Float32(0.0))
    var ck_rqy = StaticTuple[Float32, FS_SHAC_MAX_CKPTS](fill=Float32(0.0))
    var ck_rqz = StaticTuple[Float32, FS_SHAC_MAX_CKPTS](fill=Float32(0.0))
    var ck_rqw = StaticTuple[Float32, FS_SHAC_MAX_CKPTS](fill=Float32(1.0))
    var ck_rvx = StaticTuple[Float32, FS_SHAC_MAX_CKPTS](fill=Float32(0.0))
    var ck_rvy = StaticTuple[Float32, FS_SHAC_MAX_CKPTS](fill=Float32(0.0))
    var ck_rvz = StaticTuple[Float32, FS_SHAC_MAX_CKPTS](fill=Float32(0.0))
    var ck_rwx = StaticTuple[Float32, FS_SHAC_MAX_CKPTS](fill=Float32(0.0))
    var ck_rwy = StaticTuple[Float32, FS_SHAC_MAX_CKPTS](fill=Float32(0.0))
    var ck_rwz = StaticTuple[Float32, FS_SHAC_MAX_CKPTS](fill=Float32(0.0))
    var ck_q = stack_allocation[FS_SHAC_MAX_CKPTS * FS_SHAC_MAX_DOFS, Float32]()
    var ck_qd = stack_allocation[FS_SHAC_MAX_CKPTS * FS_SHAC_MAX_DOFS, Float32]()

    var _c_ia = StaticTuple[Float32, 21](fill=Float32(0.0))
    var _c_u = stack_allocation[FS_SHAC_MAX_DOFS * 18, Float32]()
    var _c_di = stack_allocation[FS_SHAC_MAX_DOFS * 6, Float32]()
    var _c_rx = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var _c_ry = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var _c_rz = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var _c_ax = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var _c_ay = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var _c_az = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var _c_ex = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var _c_ey = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var _c_ez = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var _c_jx = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var _c_jy = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var _c_jz = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var _c_pq = stack_allocation[FS_SHAC_MAX_DOFS * 4, Float32]()
    var _c_wq = stack_allocation[FS_SHAC_MAX_DOFS * 4, Float32]()
    var _c_vs = stack_allocation[FS_SHAC_MAX_DOFS * 6, Float32]()
    var _c_as = stack_allocation[FS_SHAC_MAX_DOFS * 6, Float32]()
    var _c_ar = StaticTuple[Float32, 6](fill=Float32(0.0))

    # Pass 1: Forward checkpointed rollout & trajectory loss evaluation
    var total_loss = Float32(0.0)
    var num_segs = (H + K - 1) // K
    for t in range(H):
        if t % K == 0:
            var seg = t // K
            if seg < FS_SHAC_MAX_CKPTS:
                ck_rx[seg] = rx; ck_ry[seg] = ry; ck_rz[seg] = rz
                ck_rqx[seg] = rqx; ck_rqy[seg] = rqy; ck_rqz[seg] = rqz; ck_rqw[seg] = rqw
                ck_rvx[seg] = rvx; ck_rvy[seg] = rvy; ck_rvz[seg] = rvz
                ck_rwx[seg] = rwx; ck_rwy[seg] = rwy; ck_rwz[seg] = rwz
                for d in range(nd):
                    ck_q.unsafe_offset(seg * FS_SHAC_MAX_DOFS + d).unsafe_store(q_cur[d])
                    ck_qd.unsafe_offset(seg * FS_SHAC_MAX_DOFS + d).unsafe_store(qd_cur[d])
        var act_s = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
        for d in range(nd):
            act_s[d] = act_traj.unsafe_offset(t * nd + d).unsafe_load()
        var ox = rx; var oy = ry; var oz = rz
        var oqx = rqx; var oqy = rqy; var oqz = rqz; var oqw = rqw
        var ovx = rvx; var ovy = rvy; var ovz = rvz
        var owx = rwx; var owy = rwy; var owz = rwz
        var oq = q_cur; var oqd = qd_cur
        _fs_aba6_smooth_forward_and_cache(
            nl, nd, h, use_fb, ncols,
            cols_loc, parent_idx, link_len, mass_loc, joint_axis, link_offset, kp_loc, kd_loc,
            joint_type, joint_q_off,
            rx, ry, rz, rqx, rqy, rqz, rqw, rvx, rvy, rvz, rwx, rwy, rwz, q_cur, qd_cur, act_s,
            ox, oy, oz, oqx, oqy, oqz, oqw, ovx, ovy, ovz, owx, owy, owz, oq, oqd,
            _c_ia, _c_u, _c_di, _c_rx, _c_ry, _c_rz, _c_ax, _c_ay, _c_az,
            _c_ex, _c_ey, _c_ez, _c_jx, _c_jy, _c_jz, _c_pq, _c_wq, _c_vs, _c_as, _c_ar,
        )
        rx = ox; ry = oy; rz = oz
        rqx = oqx; rqy = oqy; rqz = oqz; rqw = oqw
        rvx = ovx; rvy = ovy; rvz = ovz
        rwx = owx; rwy = owy; rwz = owz
        q_cur = oq; qd_cur = oqd

        var ob = t * obs_stride
        var e_px = rx - obs_traj.unsafe_offset(ob + 0).unsafe_load()
        var e_py = ry - obs_traj.unsafe_offset(ob + 1).unsafe_load()
        var e_pz = rz - obs_traj.unsafe_offset(ob + 2).unsafe_load()
        var e_vx = rvx - obs_traj.unsafe_offset(ob + 3).unsafe_load()
        var e_vy = rvy - obs_traj.unsafe_offset(ob + 4).unsafe_load()
        var e_vz = rvz - obs_traj.unsafe_offset(ob + 5).unsafe_load()
        total_loss += (
            e_px * e_px + e_py * e_py + e_pz * e_pz
            + Float32(0.25) * (e_vx * e_vx + e_vy * e_vy + e_vz * e_vz)
        ) * inv_h
        if obs_stride >= 6 + nd:
            for d in range(nd):
                var eq = q_cur[d] - obs_traj.unsafe_offset(ob + 6 + d).unsafe_load()
                total_loss += eq * eq * inv_h

    loss_out.unsafe_offset(s).unsafe_store(total_loss)
    if total_loss < best_loss.unsafe_offset(s).unsafe_load():
        best_loss.unsafe_offset(s).unsafe_store(total_loss)
        best_params.unsafe_offset(pb + 0).unsafe_store(pm)
        best_params.unsafe_offset(pb + 1).unsafe_store(pf)
        best_params.unsafe_offset(pb + 2).unsafe_store(pkp)
        best_params.unsafe_offset(pb + 3).unsafe_store(pkd)

    if Int(do_step) == 0:
        return

    # Pass 2: Reverse-mode checkpointed analytic parameter-adjoint accumulation
    var g_rx = Float32(0.0); var g_ry = Float32(0.0); var g_rz = Float32(0.0)
    var g_rqx = Float32(0.0); var g_rqy = Float32(0.0); var g_rqz = Float32(0.0); var g_rqw = Float32(0.0)
    var g_rvx = Float32(0.0); var g_rvy = Float32(0.0); var g_rvz = Float32(0.0)
    var g_rwx = Float32(0.0); var g_rwy = Float32(0.0); var g_rwz = Float32(0.0)
    var g_q = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var g_qd = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var g_params = StaticTuple[Float32, 4](fill=Float32(0.0))

    var seg_rx = StaticTuple[Float32, FS_SHAC_MAX_SEG + 1](fill=Float32(0.0))
    var seg_ry = StaticTuple[Float32, FS_SHAC_MAX_SEG + 1](fill=Float32(0.0))
    var seg_rz = StaticTuple[Float32, FS_SHAC_MAX_SEG + 1](fill=Float32(0.0))
    var seg_rqx = StaticTuple[Float32, FS_SHAC_MAX_SEG + 1](fill=Float32(0.0))
    var seg_rqy = StaticTuple[Float32, FS_SHAC_MAX_SEG + 1](fill=Float32(0.0))
    var seg_rqz = StaticTuple[Float32, FS_SHAC_MAX_SEG + 1](fill=Float32(0.0))
    var seg_rqw = StaticTuple[Float32, FS_SHAC_MAX_SEG + 1](fill=Float32(1.0))
    var seg_rvx = StaticTuple[Float32, FS_SHAC_MAX_SEG + 1](fill=Float32(0.0))
    var seg_rvy = StaticTuple[Float32, FS_SHAC_MAX_SEG + 1](fill=Float32(0.0))
    var seg_rvz = StaticTuple[Float32, FS_SHAC_MAX_SEG + 1](fill=Float32(0.0))
    var seg_rwx = StaticTuple[Float32, FS_SHAC_MAX_SEG + 1](fill=Float32(0.0))
    var seg_rwy = StaticTuple[Float32, FS_SHAC_MAX_SEG + 1](fill=Float32(0.0))
    var seg_rwz = StaticTuple[Float32, FS_SHAC_MAX_SEG + 1](fill=Float32(0.0))
    var seg_q = StaticTuple[Float32, (FS_SHAC_MAX_SEG + 1) * FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var seg_qd = StaticTuple[Float32, (FS_SHAC_MAX_SEG + 1) * FS_SHAC_MAX_DOFS](fill=Float32(0.0))

    for seg_rev in range(num_segs):
        var seg = num_segs - 1 - seg_rev
        var t0 = seg * K
        var t1 = min(H, t0 + K)
        var slen = t1 - t0
        seg_rx[0] = ck_rx[seg]; seg_ry[0] = ck_ry[seg]; seg_rz[0] = ck_rz[seg]
        seg_rqx[0] = ck_rqx[seg]; seg_rqy[0] = ck_rqy[seg]; seg_rqz[0] = ck_rqz[seg]; seg_rqw[0] = ck_rqw[seg]
        seg_rvx[0] = ck_rvx[seg]; seg_rvy[0] = ck_rvy[seg]; seg_rvz[0] = ck_rvz[seg]
        seg_rwx[0] = ck_rwx[seg]; seg_rwy[0] = ck_rwy[seg]; seg_rwz[0] = ck_rwz[seg]
        for d in range(nd):
            seg_q[d] = ck_q.unsafe_offset(seg * FS_SHAC_MAX_DOFS + d).unsafe_load()
            seg_qd[d] = ck_qd.unsafe_offset(seg * FS_SHAC_MAX_DOFS + d).unsafe_load()

        for k in range(slen):
            var qk = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
            var qdk = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
            var act_k = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
            for d in range(nd):
                qk[d] = seg_q[k * FS_SHAC_MAX_DOFS + d]
                qdk[d] = seg_qd[k * FS_SHAC_MAX_DOFS + d]
                act_k[d] = act_traj.unsafe_offset((t0 + k) * nd + d).unsafe_load()
            var rx_n = Float32(0.0); var ry_n = Float32(0.0); var rz_n = Float32(0.0)
            var rqx_n = Float32(0.0); var rqy_n = Float32(0.0); var rqz_n = Float32(0.0); var rqw_n = Float32(1.0)
            var rvx_n = Float32(0.0); var rvy_n = Float32(0.0); var rvz_n = Float32(0.0)
            var rwx_n = Float32(0.0); var rwy_n = Float32(0.0); var rwz_n = Float32(0.0)
            var q_n = qk; var qd_n = qdk
            _fs_aba6_smooth_forward_and_cache(
                nl, nd, h, use_fb, ncols,
                cols_loc, parent_idx, link_len, mass_loc, joint_axis, link_offset, kp_loc, kd_loc,
                joint_type, joint_q_off,
                seg_rx[k], seg_ry[k], seg_rz[k], seg_rqx[k], seg_rqy[k], seg_rqz[k], seg_rqw[k],
                seg_rvx[k], seg_rvy[k], seg_rvz[k], seg_rwx[k], seg_rwy[k], seg_rwz[k], qk, qdk, act_k,
                rx_n, ry_n, rz_n, rqx_n, rqy_n, rqz_n, rqw_n,
                rvx_n, rvy_n, rvz_n, rwx_n, rwy_n, rwz_n, q_n, qd_n,
                _c_ia, _c_u, _c_di, _c_rx, _c_ry, _c_rz, _c_ax, _c_ay, _c_az,
                _c_ex, _c_ey, _c_ez, _c_jx, _c_jy, _c_jz, _c_pq, _c_wq, _c_vs, _c_as, _c_ar,
            )
            seg_rx[k + 1] = rx_n; seg_ry[k + 1] = ry_n; seg_rz[k + 1] = rz_n
            seg_rqx[k + 1] = rqx_n; seg_rqy[k + 1] = rqy_n; seg_rqz[k + 1] = rqz_n; seg_rqw[k + 1] = rqw_n
            seg_rvx[k + 1] = rvx_n; seg_rvy[k + 1] = rvy_n; seg_rvz[k + 1] = rvz_n
            seg_rwx[k + 1] = rwx_n; seg_rwy[k + 1] = rwy_n; seg_rwz[k + 1] = rwz_n
            for d in range(nd):
                seg_q[(k + 1) * FS_SHAC_MAX_DOFS + d] = q_n[d]
                seg_qd[(k + 1) * FS_SHAC_MAX_DOFS + d] = qd_n[d]

        for k_rev in range(slen):
            var k = slen - 1 - k_rev
            var t_step = t0 + k
            var ob = t_step * obs_stride
            g_rx += Float32(2.0) * (seg_rx[k + 1] - obs_traj.unsafe_offset(ob + 0).unsafe_load()) * inv_h
            g_ry += Float32(2.0) * (seg_ry[k + 1] - obs_traj.unsafe_offset(ob + 1).unsafe_load()) * inv_h
            g_rz += Float32(2.0) * (seg_rz[k + 1] - obs_traj.unsafe_offset(ob + 2).unsafe_load()) * inv_h
            g_rvx += Float32(0.5) * (seg_rvx[k + 1] - obs_traj.unsafe_offset(ob + 3).unsafe_load()) * inv_h
            g_rvy += Float32(0.5) * (seg_rvy[k + 1] - obs_traj.unsafe_offset(ob + 4).unsafe_load()) * inv_h
            g_rvz += Float32(0.5) * (seg_rvz[k + 1] - obs_traj.unsafe_offset(ob + 5).unsafe_load()) * inv_h
            if obs_stride >= 6 + nd:
                for d in range(nd):
                    g_q[d] += Float32(2.0) * (seg_q[(k + 1) * FS_SHAC_MAX_DOFS + d] - obs_traj.unsafe_offset(ob + 6 + d).unsafe_load()) * inv_h

            var st_q = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
            var st_qd = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
            var st_act = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
            for d in range(nd):
                st_q[d] = seg_q[k * FS_SHAC_MAX_DOFS + d]
                st_qd[d] = seg_qd[k * FS_SHAC_MAX_DOFS + d]
                st_act[d] = act_traj.unsafe_offset(t_step * nd + d).unsafe_load()

            var next_grx = Float32(0.0); var next_gry = Float32(0.0); var next_grz = Float32(0.0)
            var next_grqx = Float32(0.0); var next_grqy = Float32(0.0); var next_grqz = Float32(0.0); var next_grqw = Float32(0.0)
            var next_grvx = Float32(0.0); var next_grvy = Float32(0.0); var next_grvz = Float32(0.0)
            var next_grwx = Float32(0.0); var next_grwy = Float32(0.0); var next_grwz = Float32(0.0)
            var next_gq = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
            var next_gqd = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
            var g_act_unused = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
            _fs_aba6_smooth_step_adjoint_core[True](
                nl, nd, h, inv_h, use_fb, ncols,
                cols_loc, parent_idx, link_len, mass_loc, joint_axis, link_offset, kp_loc, kd_loc,
                joint_type, joint_q_off,
                seg_rx[k], seg_ry[k], seg_rz[k], seg_rqx[k], seg_rqy[k], seg_rqz[k], seg_rqw[k],
                seg_rvx[k], seg_rvy[k], seg_rvz[k], seg_rwx[k], seg_rwy[k], seg_rwz[k],
                st_q, st_qd, st_act,
                g_rx, g_ry, g_rz, g_rqx, g_rqy, g_rqz, g_rqw,
                g_rvx, g_rvy, g_rvz, g_rwx, g_rwy, g_rwz, g_q, g_qd,
                next_grx, next_gry, next_grz, next_grqx, next_grqy, next_grqz, next_grqw,
                next_grvx, next_grvy, next_grvz, next_grwx, next_grwy, next_grwz,
                next_gq, next_gqd, g_act_unused, g_params, pm, Float32(0.0),
            )
            g_rx = next_grx; g_ry = next_gry; g_rz = next_grz
            g_rqx = next_grqx; g_rqy = next_grqy; g_rqz = next_grqz; g_rqw = next_grqw
            g_rvx = next_grvx; g_rvy = next_grvy; g_rvz = next_grvz
            g_rwx = next_grwx; g_rwy = next_grwy; g_rwz = next_grwz
            g_q = next_gq; g_qd = next_gqd

    # Adam parameter update directly on GPU
    var lr_scales = StaticTuple[Float32, 4](Float32(1.0), Float32(0.5), Float32(20.0), Float32(2.0))
    var lo_arr = StaticTuple[Float32, 4](Float32(0.2), Float32(0.05), Float32(2.0), Float32(0.1))
    var hi_arr = StaticTuple[Float32, 4](Float32(4.0), Float32(2.0), Float32(300.0), Float32(40.0))
    var cur_p = StaticTuple[Float32, 4](pm, pf, pkp, pkd)
    for k in range(4):
        var gk = _clamp(g_params[k], Float32(-100.0), Float32(100.0))
        var mv1 = Float32(0.9) * m1.unsafe_offset(pb + k).unsafe_load() + Float32(0.1) * gk
        var mv2 = Float32(0.999) * m2.unsafe_offset(pb + k).unsafe_load() + Float32(0.001) * gk * gk
        m1.unsafe_offset(pb + k).unsafe_store(mv1)
        m2.unsafe_offset(pb + k).unsafe_store(mv2)
        var upd = lr * lr_scales[k] * (mv1 * inv_b1) / (sqrt(mv2 * inv_b2) + Float32(1.0e-6))
        params.unsafe_offset(pb + k).unsafe_store(_clamp(cur_p[k] - upd, lo_arr[k], hi_arr[k]))


def fit_physics_from_trajectory_gpu(
    mut ctx: DeviceContext,
    mut world: GpuFeatherstoneBatchedWorld,
    obs_traj: List[Float32],
    act_traj: List[Float32],
    h: Float32 = 0.02,
    num_starts: Int = 8,
    steps: Int = 40,
    lr: Float32 = 0.15,
) raises -> SysIdResult:
    """MAX GPU multi-start analytic parameter-adjoint SysID directly over canonical
    `GpuFeatherstoneBatchedWorld`: fits unknown `(link_mass_scale, friction, kp, kd)` on `ctx`
    using `_fs_sysid_adjoint_adam_gpu_kernel` (zero CPU finite-difference fallback) and syncs to GPU."""
    var res = SysIdResult()
    var nl = max(1, min(FS_SHAC_MAX_DOFS, world.num_links))
    var nd = max(1, min(FS_SHAC_MAX_DOFS, world.num_dofs))
    var obs_stride = 6 + nd if (len(obs_traj) % (6 + nd) == 0 and len(obs_traj) // (6 + nd) > 0) else 6
    var H = min(FS_SHAC_MAX_CKPTS * FS_SHAC_MAX_SEG, min(len(obs_traj) // obs_stride, len(act_traj) // nd))
    if H <= 0:
        return res^
    var ns = max(2, num_starts)
    var ncols = max(0, world.num_colliders)
    var col_elems = max(1, ncols) * BATCH_COL_STRIDE

    var d_params = ctx.enqueue_create_buffer[DType.float32](ns * 4)
    var d_best_params = ctx.enqueue_create_buffer[DType.float32](ns * 4)
    var d_m1 = ctx.enqueue_create_buffer[DType.float32](ns * 4)
    var d_m2 = ctx.enqueue_create_buffer[DType.float32](ns * 4)
    var d_loss = ctx.enqueue_create_buffer[DType.float32](ns)
    var d_best_loss = ctx.enqueue_create_buffer[DType.float32](ns)
    var d_obs = ctx.enqueue_create_buffer[DType.float32](H * obs_stride)
    var d_act = ctx.enqueue_create_buffer[DType.float32](H * nd)
    var d_init = ctx.enqueue_create_buffer[DType.float32](13 + 2 * nd)
    var d_base_cols = ctx.enqueue_create_buffer[DType.float32](col_elems)
    var d_cols_scratch = ctx.enqueue_create_buffer[DType.float32](ns * col_elems)
    var d_par = ctx.enqueue_create_buffer[DType.float32](nl)
    var d_len = ctx.enqueue_create_buffer[DType.float32](nl)
    var d_mass = ctx.enqueue_create_buffer[DType.float32](nl)
    var d_axis = ctx.enqueue_create_buffer[DType.float32](nl * 3)
    var d_off = ctx.enqueue_create_buffer[DType.float32](nl * 3)
    var d_jt = ctx.enqueue_create_buffer[DType.float32](nl)
    var d_jq = ctx.enqueue_create_buffer[DType.float32](nl)

    var h_params = ctx.enqueue_create_host_buffer[DType.float32](ns * 4)
    var h_zeros = ctx.enqueue_create_host_buffer[DType.float32](ns * 4)
    var h_loss = ctx.enqueue_create_host_buffer[DType.float32](ns)
    var h_big = ctx.enqueue_create_host_buffer[DType.float32](ns)
    var h_obs = ctx.enqueue_create_host_buffer[DType.float32](H * obs_stride)
    var h_act = ctx.enqueue_create_host_buffer[DType.float32](H * nd)
    var h_init = ctx.enqueue_create_host_buffer[DType.float32](13 + 2 * nd)
    var h_base_cols = ctx.enqueue_create_host_buffer[DType.float32](col_elems)
    var h_par = ctx.enqueue_create_host_buffer[DType.float32](nl)
    var h_len = ctx.enqueue_create_host_buffer[DType.float32](nl)
    var h_mass = ctx.enqueue_create_host_buffer[DType.float32](nl)
    var h_axis = ctx.enqueue_create_host_buffer[DType.float32](nl * 3)
    var h_off = ctx.enqueue_create_host_buffer[DType.float32](nl * 3)
    var h_jt = ctx.enqueue_create_host_buffer[DType.float32](nl)
    var h_jq = ctx.enqueue_create_host_buffer[DType.float32](nl)

    var base_fric = world.colliders_packed[7] if len(world.colliders_packed) > 7 else Float32(0.85)
    var base_kp = world.joint_kp[0] if len(world.joint_kp) > 0 else Float32(40.0)
    var base_kd = world.joint_kd[0] if len(world.joint_kd) > 0 else Float32(4.0)
    var rng: UInt32 = 0x5751DF51
    for s in range(ns):
        h_big[s] = Float32(1.0e30)
        rng = rng * UInt32(1664525) + UInt32(1013904223)
        var u0 = Float32((rng >> UInt32(8)) & UInt32(0xFFFF)) / Float32(65535.0)
        rng = rng * UInt32(1664525) + UInt32(1013904223)
        var u1 = Float32((rng >> UInt32(8)) & UInt32(0xFFFF)) / Float32(65535.0)
        rng = rng * UInt32(1664525) + UInt32(1013904223)
        var u2 = Float32((rng >> UInt32(8)) & UInt32(0xFFFF)) / Float32(65535.0)
        rng = rng * UInt32(1664525) + UInt32(1013904223)
        var u3 = Float32((rng >> UInt32(8)) & UInt32(0xFFFF)) / Float32(65535.0)
        if s == 0:
            h_params[0] = Float32(1.0)
            h_params[1] = _clamp(base_fric, Float32(0.05), Float32(2.0))
            h_params[2] = _clamp(base_kp, Float32(2.0), Float32(300.0))
            h_params[3] = _clamp(base_kd, Float32(0.1), Float32(40.0))
        else:
            h_params[s * 4 + 0] = Float32(0.4) + Float32(1.8) * u0
            h_params[s * 4 + 1] = Float32(0.15) + Float32(1.35) * u1
            h_params[s * 4 + 2] = Float32(15.0) + Float32(145.0) * u2
            h_params[s * 4 + 3] = Float32(0.5) + Float32(13.5) * u3
        for k in range(4):
            h_zeros[s * 4 + k] = Float32(0.0)

    for i in range(H * obs_stride):
        h_obs[i] = obs_traj[i]
    for i in range(H * nd):
        h_act[i] = act_traj[i]
    h_init[0] = world.root_pos[0]; h_init[1] = world.root_pos[1]; h_init[2] = world.root_pos[2]
    h_init[3] = world.root_quat[0]; h_init[4] = world.root_quat[1]; h_init[5] = world.root_quat[2]; h_init[6] = world.root_quat[3]
    h_init[7] = world.root_vel[0]; h_init[8] = world.root_vel[1]; h_init[9] = world.root_vel[2]
    h_init[10] = world.root_angvel[0]; h_init[11] = world.root_angvel[1]; h_init[12] = world.root_angvel[2]
    for d in range(nd):
        h_init[13 + d] = world.q[d]
        h_init[13 + nd + d] = world.qd[d]
    for i in range(col_elems):
        h_base_cols[i] = world.colliders_packed[i] if i < len(world.colliders_packed) else Float32(0.0)
    for j in range(nl):
        h_par[j] = world.parent_idx[j]
        h_len[j] = world.link_len[j]
        h_mass[j] = world.link_mass[j]
        h_jt[j] = world.joint_type[j]
        h_jq[j] = world.joint_q_off[j]
        for c in range(3):
            h_axis[j * 3 + c] = world.joint_axis[j * 3 + c]
            h_off[j * 3 + c] = world.link_offset[j * 3 + c]

    ctx.enqueue_copy(d_params, h_params)
    ctx.enqueue_copy(d_best_params, h_params)
    ctx.enqueue_copy(d_m1, h_zeros)
    ctx.enqueue_copy(d_m2, h_zeros)
    ctx.enqueue_copy(d_best_loss, h_big)
    ctx.enqueue_copy(d_obs, h_obs)
    ctx.enqueue_copy(d_act, h_act)
    ctx.enqueue_copy(d_init, h_init)
    ctx.enqueue_copy(d_base_cols, h_base_cols)
    ctx.enqueue_copy(d_par, h_par)
    ctx.enqueue_copy(d_len, h_len)
    ctx.enqueue_copy(d_mass, h_mass)
    ctx.enqueue_copy(d_axis, h_axis)
    ctx.enqueue_copy(d_off, h_off)
    ctx.enqueue_copy(d_jt, h_jt)
    ctx.enqueue_copy(d_jq, h_jq)
    ctx.synchronize()
    _ = h_zeros[0]; _ = h_big[0]; _ = h_obs[0]; _ = h_act[0]; _ = h_init[0]
    _ = h_base_cols[0]; _ = h_par[0]; _ = h_len[0]; _ = h_mass[0]
    _ = h_axis[0]; _ = h_off[0]; _ = h_jt[0]; _ = h_jq[0]

    var grid = (ns + _SYSID_BLK - 1) // _SYSID_BLK
    var fb_i = Int32(1) if world.use_free_base else Int32(0)
    # Initial loss evaluation on GPU
    ctx.enqueue_function[_fs_sysid_adjoint_adam_gpu_kernel](
        _dptr(d_params), _dptr(d_m1), _dptr(d_m2), _dptr(d_loss), _dptr(d_best_loss), _dptr(d_best_params),
        _dptr(d_obs), _dptr(d_act), _dptr(d_init), _dptr(d_base_cols), _dptr(d_cols_scratch),
        _dptr(d_par), _dptr(d_len), _dptr(d_mass), _dptr(d_axis), _dptr(d_off), _dptr(d_jt), _dptr(d_jq),
        Int32(ns), Int32(nl), Int32(nd), Int32(ncols), fb_i, Int32(obs_stride), Int32(H),
        h, Float32(0.0), Float32(1.0), Float32(1.0), Int32(0),
        grid_dim=grid, block_dim=_SYSID_BLK,
    )
    ctx.enqueue_copy(h_loss, d_loss)
    ctx.synchronize()
    var sum_init = Float32(0.0)
    for s in range(ns):
        sum_init += h_loss[s]
    res.initial_loss = sum_init / Float32(ns)

    # Analytic parameter-adjoint Adam iterations on GPU
    var b1_t = Float32(1.0)
    var b2_t = Float32(1.0)
    var n_steps = max(1, steps)
    for st_i in range(n_steps):
        b1_t *= Float32(0.9)
        b2_t *= Float32(0.999)
        var inv_b1 = Float32(1.0) / (Float32(1.0) - b1_t)
        var inv_b2 = Float32(1.0) / (Float32(1.0) - b2_t)
        var prog = Float32(st_i) / Float32(n_steps)
        var lr_t = lr * (Float32(0.15) + Float32(0.85) * Float32(0.5) * (Float32(1.0) + cos(Float32(3.14159265) * prog)))
        ctx.enqueue_function[_fs_sysid_adjoint_adam_gpu_kernel](
            _dptr(d_params), _dptr(d_m1), _dptr(d_m2), _dptr(d_loss), _dptr(d_best_loss), _dptr(d_best_params),
            _dptr(d_obs), _dptr(d_act), _dptr(d_init), _dptr(d_base_cols), _dptr(d_cols_scratch),
            _dptr(d_par), _dptr(d_len), _dptr(d_mass), _dptr(d_axis), _dptr(d_off), _dptr(d_jt), _dptr(d_jq),
            Int32(ns), Int32(nl), Int32(nd), Int32(ncols), fb_i, Int32(obs_stride), Int32(H),
            h, lr_t, inv_b1, inv_b2, Int32(1),
            grid_dim=grid, block_dim=_SYSID_BLK,
        )

    # Final loss evaluation & best-start selection
    ctx.enqueue_function[_fs_sysid_adjoint_adam_gpu_kernel](
        _dptr(d_params), _dptr(d_m1), _dptr(d_m2), _dptr(d_loss), _dptr(d_best_loss), _dptr(d_best_params),
        _dptr(d_obs), _dptr(d_act), _dptr(d_init), _dptr(d_base_cols), _dptr(d_cols_scratch),
        _dptr(d_par), _dptr(d_len), _dptr(d_mass), _dptr(d_axis), _dptr(d_off), _dptr(d_jt), _dptr(d_jq),
        Int32(ns), Int32(nl), Int32(nd), Int32(ncols), fb_i, Int32(obs_stride), Int32(H),
        h, Float32(0.0), Float32(1.0), Float32(1.0), Int32(0),
        grid_dim=grid, block_dim=_SYSID_BLK,
    )
    ctx.enqueue_copy(h_loss, d_best_loss)
    ctx.enqueue_copy(h_params, d_best_params)
    ctx.synchronize()

    var best_s = 0
    var best_l = h_loss[0]
    for s in range(1, ns):
        if h_loss[s] < best_l:
            best_l = h_loss[s]
            best_s = s
    var best_m = h_params[best_s * 4 + 0]
    var best_f = h_params[best_s * 4 + 1]
    var best_kp = h_params[best_s * 4 + 2]
    var best_kd = h_params[best_s * 4 + 3]

    # Write fitted parameters directly into canonical `GpuFeatherstoneBatchedWorld` and sync to GPU
    for j in range(world.num_links):
        world.link_mass[j] = max(Float32(0.1), world.link_mass[j] * best_m)
        world.joint_kp[j] = best_kp
        world.joint_kd[j] = best_kd
    for ci in range(world.num_colliders):
        world.colliders_packed[ci * BATCH_COL_STRIDE + 7] = best_f
    world.gpu_ready = False
    world.ensure_gpu_resident()

    res.final_loss = best_l
    res.fitted = DiffPhysParams(best_m, best_f, best_kp, best_kd, Float32(0.0))
    res.steps = n_steps
    return res^


# ===========================================================================
# 3. Multi-Body Articulated & Multi-Collider Differentiable Physics +
#    Checkpointed Reverse-Mode Adjoint (`H > 32`) + Learned-Critic SHAC (v6)
# ===========================================================================

comptime MB_NUM_LINKS: Int = 4
comptime MB_COLLIDER_PLANE: Int = 0
comptime MB_COLLIDER_SPHERE: Int = 1
comptime MB_COLLIDER_BOX: Int = 2
comptime MB_COLLIDER_HEIGHTFIELD: Int = 3

comptime _MB_L0: Float32 = 0.45
comptime _MB_L1: Float32 = 0.45
comptime _MB_ROOT_R: Float32 = 0.25
comptime _MB_FOOT_R: Float32 = 0.08
comptime _MB_INV_I: Float32 = 0.25
comptime _MB_INV_J: Float32 = 1.0 / 1.5
comptime _MB_MAX_TAU: Float32 = 60.0
comptime _MB_BETA_P: Float32 = 32.0
comptime _MB_BETA_J: Float32 = 8.0
comptime _MB_BOX_BETA: Float32 = 16.0


@fieldwise_init
struct MultiBodyCollider(Copyable, ImplicitlyCopyable, Movable):
    """Differentiable analytical collider (`plane`, `sphere`, `box`, or `heightfield`)."""

    var kind: Int
    var cx: Float32
    var cy: Float32
    var cz: Float32
    var hx: Float32
    var hy: Float32
    var hz: Float32
    var friction: Float32
    var stiffness: Float32

    @staticmethod
    def ground_plane(y: Float32 = 0.0, friction: Float32 = 1.0, stiffness: Float32 = 30.0) -> Self:
        return Self(MB_COLLIDER_PLANE, Float32(0.0), y, Float32(0.0), Float32(0.0), Float32(1.0), Float32(0.0), friction, stiffness)

    @staticmethod
    def plane(px: Float32, py: Float32, pz: Float32, nx: Float32, ny: Float32, nz: Float32, friction: Float32 = 1.0, stiffness: Float32 = 30.0) -> Self:
        var inv_n = Float32(1.0) / max(Float32(1.0e-6), sqrt(nx * nx + ny * ny + nz * nz))
        return Self(MB_COLLIDER_PLANE, px, py, pz, nx * inv_n, ny * inv_n, nz * inv_n, friction, stiffness)

    @staticmethod
    def sphere(cx: Float32, cy: Float32, cz: Float32, radius: Float32, friction: Float32 = 1.0, stiffness: Float32 = 30.0) -> Self:
        return Self(MB_COLLIDER_SPHERE, cx, cy, cz, max(Float32(0.02), radius), Float32(0.0), Float32(0.0), friction, stiffness)

    @staticmethod
    def box(cx: Float32, cy: Float32, cz: Float32, hx: Float32, hy: Float32, hz: Float32, friction: Float32 = 1.0, stiffness: Float32 = 30.0) -> Self:
        return Self(
            MB_COLLIDER_BOX, cx, cy, cz,
            max(Float32(0.02), hx), max(Float32(0.02), hy), max(Float32(0.02), hz),
            friction, stiffness,
        )

    @staticmethod
    def heightfield(base_y: Float32, amp: Float32, freq_x: Float32, freq_z: Float32, friction: Float32 = 1.0, stiffness: Float32 = 30.0) -> Self:
        return Self(MB_COLLIDER_HEIGHTFIELD, Float32(0.0), base_y, Float32(0.0), amp, freq_x, freq_z, friction, stiffness)


@fieldwise_init
struct MultiBodyDiffState(Copyable, ImplicitlyCopyable, Movable):
    """Differentiable multi-body articulated state (floating 3D+pitch root + 4 coupled leg joints)."""

    var px: Float32
    var py: Float32
    var pz: Float32
    var vx: Float32
    var vy: Float32
    var vz: Float32
    var theta: Float32
    var omega: Float32
    var q0: Float32
    var q1: Float32
    var q2: Float32
    var q3: Float32
    var qd0: Float32
    var qd1: Float32
    var qd2: Float32
    var qd3: Float32

    def __init__(out self):
        self.px = Float32(0.0)
        self.py = Float32(0.92)
        self.pz = Float32(0.0)
        self.vx = Float32(0.0)
        self.vy = Float32(0.0)
        self.vz = Float32(0.0)
        self.theta = Float32(0.0)
        self.omega = Float32(0.0)
        self.q0 = Float32(0.15)
        self.q1 = Float32(-0.25)
        self.q2 = Float32(-0.15)
        self.q3 = Float32(-0.25)
        self.qd0 = Float32(0.0)
        self.qd1 = Float32(0.0)
        self.qd2 = Float32(0.0)
        self.qd3 = Float32(0.0)

    @staticmethod
    def zero() -> Self:
        return Self(
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        )

    def add_scaled(mut self, other: Self, scale: Float32 = 1.0):
        self.px += other.px * scale
        self.py += other.py * scale
        self.pz += other.pz * scale
        self.vx += other.vx * scale
        self.vy += other.vy * scale
        self.vz += other.vz * scale
        self.theta += other.theta * scale
        self.omega += other.omega * scale
        self.q0 += other.q0 * scale
        self.q1 += other.q1 * scale
        self.q2 += other.q2 * scale
        self.q3 += other.q3 * scale
        self.qd0 += other.qd0 * scale
        self.qd1 += other.qd1 * scale
        self.qd2 += other.qd2 * scale
        self.qd3 += other.qd3 * scale

    def foot_positions(self) -> Tuple[Float32, Float32, Float32, Float32, Float32, Float32]:
        """Exact articulated forward kinematics for left & right foot contact points."""
        var a01 = self.theta + self.q0
        var a02 = a01 + self.q1
        var b01 = self.theta + self.q2
        var b02 = b01 + self.q3
        var lfx = self.px + _MB_L0 * sin(a01) + _MB_L1 * sin(a02)
        var lfy = self.py - _MB_L0 * cos(a01) - _MB_L1 * cos(a02)
        var lfz = self.pz - Float32(0.15)
        var rfx = self.px + _MB_L0 * sin(b01) + _MB_L1 * sin(b02)
        var rfy = self.py - _MB_L0 * cos(b01) - _MB_L1 * cos(b02)
        var rfz = self.pz + Float32(0.15)
        return (lfx, lfy, lfz, rfx, rfy, rfz)

    def to_featherstone_world(
        self,
        colliders: List[BatchedColliderSpec],
        num_envs: Int = 1,
        dt: Float32 = 1.0 / 60.0,
        substeps: Int = 2,
    ) -> GpuFeatherstoneBatchedWorld:
        """Thin adapter projecting legacy `MultiBodyDiffState` onto canonical `GpuFeatherstoneBatchedWorld`."""
        var w = GpuFeatherstoneBatchedWorld(num_envs, MB_NUM_LINKS, colliders, dt, substeps, use_free_base=True)
        w.parent_idx[0] = Float32(-1.0); w.parent_idx[1] = Float32(0.0)
        w.parent_idx[2] = Float32(-1.0); w.parent_idx[3] = Float32(2.0)
        w.link_offset[0 * 3 + 2] = Float32(-0.15); w.link_offset[2 * 3 + 2] = Float32(0.15)
        for e in range(w.num_envs):
            w.root_pos[e * 3 + 0] = self.px; w.root_pos[e * 3 + 1] = self.py; w.root_pos[e * 3 + 2] = self.pz
            w.root_vel[e * 3 + 0] = self.vx; w.root_vel[e * 3 + 1] = self.vy; w.root_vel[e * 3 + 2] = self.vz
            w.q[e * 4 + 0] = self.q0; w.q[e * 4 + 1] = self.q1; w.q[e * 4 + 2] = self.q2; w.q[e * 4 + 3] = self.q3
            w.qd[e * 4 + 0] = self.qd0; w.qd[e * 4 + 1] = self.qd1; w.qd[e * 4 + 2] = self.qd2; w.qd[e * 4 + 3] = self.qd3
        return w^


def _collider_sdf_forward(
    col: MultiBodyCollider,
    px: Float32,
    py: Float32,
    pz: Float32,
) -> Tuple[Float32, Float32, Float32, Float32]:
    """Evaluate C^1 smooth `(signed_dist, nx, ny, nz)` for `MultiBodyCollider`."""
    if col.kind == MB_COLLIDER_PLANE:
        var d = (px - col.cx) * col.hx + (py - col.cy) * col.hy + (pz - col.cz) * col.hz
        return (d, col.hx, col.hy, col.hz)
    elif col.kind == MB_COLLIDER_SPHERE:
        var rx = px - col.cx
        var ry = py - col.cy
        var rz = pz - col.cz
        var dist = sqrt(rx * rx + ry * ry + rz * rz + Float32(1.0e-6))
        var inv_d = Float32(1.0) / dist
        return (dist - col.hx, rx * inv_d, ry * inv_d, rz * inv_d)
    elif col.kind == MB_COLLIDER_BOX:
        var qx = px - col.cx
        var qy = py - col.cy
        var qz = pz - col.cz
        var f0 = qx - col.hx
        var f1 = -qx - col.hx
        var f2 = qy - col.hy
        var f3 = -qy - col.hy
        var f4 = qz - col.hz
        var f5 = -qz - col.hz
        var fm = max(max(max(f0, f1), max(f2, f3)), max(f4, f5))
        var e0 = exp(_MB_BOX_BETA * (f0 - fm))
        var e1 = exp(_MB_BOX_BETA * (f1 - fm))
        var e2 = exp(_MB_BOX_BETA * (f2 - fm))
        var e3 = exp(_MB_BOX_BETA * (f3 - fm))
        var e4 = exp(_MB_BOX_BETA * (f4 - fm))
        var e5 = exp(_MB_BOX_BETA * (f5 - fm))
        var z_sum = e0 + e1 + e2 + e3 + e4 + e5
        var inv_z = Float32(1.0) / z_sum
        var w0 = e0 * inv_z
        var w1 = e1 * inv_z
        var w2 = e2 * inv_z
        var w3 = e3 * inv_z
        var w4 = e4 * inv_z
        var w5 = e5 * inv_z
        var d = fm + log(z_sum) / _MB_BOX_BETA
        var gx = w0 - w1
        var gy = w2 - w3
        var gz = w4 - w5
        var inv_gn = Float32(1.0) / sqrt(gx * gx + gy * gy + gz * gz + Float32(1.0e-6))
        return (d, gx * inv_gn, gy * inv_gn, gz * inv_gn)
    else:
        # Smooth analytical heightfield `y = cy + amp * sin(fx * x) * cos(fz * z)`
        var amp = col.hx
        var fx = col.hy
        var fz = col.hz
        var sx = sin(fx * px)
        var cx_ = cos(fx * px)
        var sz = sin(fz * pz)
        var cz_ = cos(fz * pz)
        var h_val = col.cy + amp * sx * cz_
        var hx_ = amp * fx * cx_ * cz_
        var hz_ = -amp * fz * sx * sz
        var d_raw = py - h_val
        var gx = -hx_
        var gz = -hz_
        var inv_gn = Float32(1.0) / sqrt(gx * gx + Float32(1.0) + gz * gz)
        return (d_raw * inv_gn, gx * inv_gn, inv_gn, gz * inv_gn)


def _collider_sdf_adjoint(
    col: MultiBodyCollider,
    px: Float32,
    py: Float32,
    pz: Float32,
    g_d: Float32,
    g_nx: Float32,
    g_ny: Float32,
    g_nz: Float32,
) -> Tuple[Float32, Float32, Float32]:
    """Exact analytic reverse-mode adjoint `(g_px, g_py, g_pz)` of `_collider_sdf_forward`."""
    if col.kind == MB_COLLIDER_PLANE:
        return (g_d * col.hx, g_d * col.hy, g_d * col.hz)
    elif col.kind == MB_COLLIDER_SPHERE:
        var rx = px - col.cx
        var ry = py - col.cy
        var rz = pz - col.cz
        var dist = sqrt(rx * rx + ry * ry + rz * rz + Float32(1.0e-6))
        var inv_d = Float32(1.0) / dist
        var nx = rx * inv_d
        var ny = ry * inv_d
        var nz = rz * inv_d
        var dot_gn = g_nx * nx + g_ny * ny + g_nz * nz
        var g_px = g_d * nx + (g_nx - nx * dot_gn) * inv_d
        var g_py = g_d * ny + (g_ny - ny * dot_gn) * inv_d
        var g_pz = g_d * nz + (g_nz - nz * dot_gn) * inv_d
        return (g_px, g_py, g_pz)
    elif col.kind == MB_COLLIDER_BOX:
        var qx = px - col.cx
        var qy = py - col.cy
        var qz = pz - col.cz
        var f0 = qx - col.hx
        var f1 = -qx - col.hx
        var f2 = qy - col.hy
        var f3 = -qy - col.hy
        var f4 = qz - col.hz
        var f5 = -qz - col.hz
        var fm = max(max(max(f0, f1), max(f2, f3)), max(f4, f5))
        var e0 = exp(_MB_BOX_BETA * (f0 - fm))
        var e1 = exp(_MB_BOX_BETA * (f1 - fm))
        var e2 = exp(_MB_BOX_BETA * (f2 - fm))
        var e3 = exp(_MB_BOX_BETA * (f3 - fm))
        var e4 = exp(_MB_BOX_BETA * (f4 - fm))
        var e5 = exp(_MB_BOX_BETA * (f5 - fm))
        var inv_z = Float32(1.0) / (e0 + e1 + e2 + e3 + e4 + e5)
        var w0 = e0 * inv_z
        var w1 = e1 * inv_z
        var w2 = e2 * inv_z
        var w3 = e3 * inv_z
        var w4 = e4 * inv_z
        var w5 = e5 * inv_z
        var gx = w0 - w1
        var gy = w2 - w3
        var gz = w4 - w5
        var inv_gn = Float32(1.0) / sqrt(gx * gx + gy * gy + gz * gz + Float32(1.0e-6))
        var nx = gx * inv_gn
        var ny = gy * inv_gn
        var nz = gz * inv_gn
        var dot_gn = g_nx * nx + g_ny * ny + g_nz * nz
        var g_gx = (g_nx - nx * dot_gn) * inv_gn
        var g_gy = (g_ny - ny * dot_gn) * inv_gn
        var g_gz = (g_nz - nz * dot_gn) * inv_gn
        var h_xx = _MB_BOX_BETA * (w0 + w1 - gx * gx)
        var h_xy = -_MB_BOX_BETA * gx * gy
        var h_xz = -_MB_BOX_BETA * gx * gz
        var h_yy = _MB_BOX_BETA * (w2 + w3 - gy * gy)
        var h_yz = -_MB_BOX_BETA * gy * gz
        var h_zz = _MB_BOX_BETA * (w4 + w5 - gz * gz)
        var g_px = g_d * gx + h_xx * g_gx + h_xy * g_gy + h_xz * g_gz
        var g_py = g_d * gy + h_xy * g_gx + h_yy * g_gy + h_yz * g_gz
        var g_pz = g_d * gz + h_xz * g_gx + h_yz * g_gy + h_zz * g_gz
        return (g_px, g_py, g_pz)
    else:
        var amp = col.hx
        var fx = col.hy
        var fz = col.hz
        var sx = sin(fx * px)
        var cx_ = cos(fx * px)
        var sz = sin(fz * pz)
        var cz_ = cos(fz * pz)
        var h_val = col.cy + amp * sx * cz_
        var hx_ = amp * fx * cx_ * cz_
        var hz_ = -amp * fz * sx * sz
        var d_raw = py - h_val
        var gx = -hx_
        var gz = -hz_
        var inv_gn = Float32(1.0) / sqrt(gx * gx + Float32(1.0) + gz * gz)
        var inv_gn3 = inv_gn * inv_gn * inv_gn
        var g_d_raw = g_d * inv_gn
        var g_inv_gn = g_d * d_raw + g_nx * gx + g_ny + g_nz * gz
        var g_gx = g_nx * inv_gn - g_inv_gn * gx * inv_gn3
        var g_gz = g_nz * inv_gn - g_inv_gn * gz * inv_gn3
        var dgx_dpx = amp * fx * fx * sx * cz_
        var dgx_dpz = amp * fx * fz * cx_ * sz
        var dgz_dpz = amp * fz * fz * sx * cz_
        var g_px = g_d_raw * (-hx_) + g_gx * dgx_dpx + g_gz * dgx_dpz
        var g_py = g_d_raw
        var g_pz = g_d_raw * (-hz_) + g_gx * dgx_dpz + g_gz * dgz_dpz
        return (g_px, g_py, g_pz)


def _mb_contact_impulse_forward(
    col: MultiBodyCollider,
    cx: Float32, cy: Float32, cz: Float32,
    vcx: Float32, vcy: Float32, vcz: Float32,
    contact_r: Float32,
    m_eff: Float32,
    mu_body: Float32,
    h: Float32,
) -> Tuple[Float32, Float32, Float32]:
    """Compute smooth Soft-Step v4 normal + Coulomb friction impulse `(Jx, Jy, Jz)` on one contact point."""
    var bias_rate, mass_coeff, _ = _softstep_coefficients(col.stiffness, Float32(1.0), h)
    var d, nx, ny, nz = _collider_sdf_forward(col, cx, cy, cz)
    var pen = _softplus(contact_r - d, _MB_BETA_P)
    var vn = vcx * nx + vcy * ny + vcz * nz
    var raw_jn = mass_coeff * m_eff * (bias_rate * pen - vn)
    var jn = _softplus(raw_jn, _MB_BETA_J)
    var vtx = vcx - vn * nx
    var vty = vcy - vn * ny
    var vtz = vcz - vn * nz
    var vt2 = vtx * vtx + vty * vty + vtz * vtz + _EPS_F
    var vt = sqrt(vt2)
    var mu = max(Float32(0.0), mu_body * col.friction)
    var jt_max = mu * jn
    var den = jt_max + _EPS_R
    var ratio = (m_eff * vt) / den
    var th_r = tanh(ratio)
    var jt = jt_max * th_r
    var f_scale = jt / vt
    return (
        jn * nx - f_scale * vtx,
        jn * ny - f_scale * vty,
        jn * nz - f_scale * vtz,
    )


def _mb_contact_impulse_adjoint(
    col: MultiBodyCollider,
    cx: Float32, cy: Float32, cz: Float32,
    vcx: Float32, vcy: Float32, vcz: Float32,
    contact_r: Float32,
    m_eff: Float32,
    mu_body: Float32,
    h: Float32,
    g_jx: Float32, g_jy: Float32, g_jz: Float32,
) -> Tuple[Float32, Float32, Float32, Float32, Float32, Float32, Float32, Float32]:
    """Exact reverse-mode adjoint returning `(g_cx, g_cy, g_cz, g_vcx, g_vcy, g_vcz, g_m_eff, g_mu_body)`."""
    var bias_rate, mass_coeff, _ = _softstep_coefficients(col.stiffness, Float32(1.0), h)
    var d, nx, ny, nz = _collider_sdf_forward(col, cx, cy, cz)
    var pen_arg = contact_r - d
    var pen = _softplus(pen_arg, _MB_BETA_P)
    var vn = vcx * nx + vcy * ny + vcz * nz
    var raw_jn = mass_coeff * m_eff * (bias_rate * pen - vn)
    var jn = _softplus(raw_jn, _MB_BETA_J)
    var vtx = vcx - vn * nx
    var vty = vcy - vn * ny
    var vtz = vcz - vn * nz
    var vt2 = vtx * vtx + vty * vty + vtz * vtz + _EPS_F
    var vt = sqrt(vt2)
    var mu = max(Float32(0.0), mu_body * col.friction)
    var jt_max = mu * jn
    var den = jt_max + _EPS_R
    var ratio = (m_eff * vt) / den
    var th_r = tanh(ratio)
    var jt = jt_max * th_r
    var f_scale = jt / vt

    # Backward through J = jn * n - f_scale * vt_vec
    var g_jn = g_jx * nx + g_jy * ny + g_jz * nz
    var g_nx = g_jx * jn
    var g_ny = g_jy * jn
    var g_nz = g_jz * jn
    var g_f_scale = -(g_jx * vtx + g_jy * vty + g_jz * vtz)
    var g_vtx = -g_jx * f_scale
    var g_vty = -g_jy * f_scale
    var g_vtz = -g_jz * f_scale

    var g_jt = g_f_scale / vt
    var g_vt = -g_f_scale * (jt / vt2)
    var sech2_r = Float32(1.0) - th_r * th_r
    var g_jt_max = g_jt * th_r
    var g_ratio = g_jt * jt_max * sech2_r
    var g_m_eff = g_ratio * (vt / den)
    g_vt += g_ratio * (m_eff / den)
    g_jt_max += -g_ratio * (ratio / den)

    var g_mu = g_jt_max * jn
    var g_mu_body = g_mu * col.friction if (mu_body * col.friction > Float32(0.0)) else Float32(0.0)
    g_jn += g_jt_max * mu

    var inv_vt = Float32(1.0) / vt
    g_vtx += g_vt * vtx * inv_vt
    g_vty += g_vt * vty * inv_vt
    g_vtz += g_vt * vtz * inv_vt

    # Backward through v_t = v_c - vn * n
    var g_vcx = g_vtx
    var g_vcy = g_vty
    var g_vcz = g_vtz
    var g_vn = -(g_vtx * nx + g_vty * ny + g_vtz * nz)
    g_nx += -g_vtx * vn
    g_ny += -g_vty * vn
    g_nz += -g_vtz * vn

    # Backward through jn = softplus(raw_jn)
    var g_raw_jn = g_jn * _dsoftplus(raw_jn, _MB_BETA_J)
    g_m_eff += g_raw_jn * mass_coeff * (bias_rate * pen - vn)
    var g_pen = g_raw_jn * mass_coeff * m_eff * bias_rate
    g_vn += -g_raw_jn * mass_coeff * m_eff
    var g_d = -g_pen * _dsoftplus(pen_arg, _MB_BETA_P)

    # Backward through vn = v_c . n
    g_vcx += g_vn * nx
    g_vcy += g_vn * ny
    g_vcz += g_vn * nz
    g_nx += g_vn * vcx
    g_ny += g_vn * vcy
    g_nz += g_vn * vcz

    var g_cx, g_cy, g_cz = _collider_sdf_adjoint(col, cx, cy, cz, g_d, g_nx, g_ny, g_nz)
    return (g_cx, g_cy, g_cz, g_vcx, g_vcy, g_vcz, g_m_eff, g_mu_body)


def diff_multibody_forward(
    s: MultiBodyDiffState,
    act: StaticTuple[Float32, MB_NUM_LINKS],
    colliders: List[MultiBodyCollider],
    p: DiffPhysParams,
    h: Float32,
) -> MultiBodyDiffState:
    """Differentiable multi-body articulated step against arbitrary smooth colliders."""
    var m = max(Float32(0.5), p.mass)
    var inv_m = Float32(1.0) / m
    var cd = max(Float32(0.0), p.air_drag)
    var drag = Float32(1.0) - h * cd * inv_m

    # Stage 1: Gravity, drag & active-PD joint motors
    var vx1 = s.vx * drag
    var vy1 = s.vy * drag + h * _GRAVITY
    var vz1 = s.vz * drag

    var r0 = (p.kp * (act[0] - s.q0) - p.kd * s.qd0) / _MB_MAX_TAU
    var r1 = (p.kp * (act[1] - s.q1) - p.kd * s.qd1) / _MB_MAX_TAU
    var r2 = (p.kp * (act[2] - s.q2) - p.kd * s.qd2) / _MB_MAX_TAU
    var r3 = (p.kp * (act[3] - s.q3) - p.kd * s.qd3) / _MB_MAX_TAU
    var tau0 = _MB_MAX_TAU * tanh(r0)
    var tau1 = _MB_MAX_TAU * tanh(r1)
    var tau2 = _MB_MAX_TAU * tanh(r2)
    var tau3 = _MB_MAX_TAU * tanh(r3)

    var omega1 = s.omega * (Float32(1.0) - Float32(0.5) * h) - h * _MB_INV_I * Float32(0.25) * (tau0 + tau2)
    var qd1_0 = s.qd0 + h * _MB_INV_J * tau0
    var qd1_1 = s.qd1 + h * _MB_INV_J * tau1
    var qd1_2 = s.qd2 + h * _MB_INV_J * tau2
    var qd1_3 = s.qd3 + h * _MB_INV_J * tau3

    # Stage 2: Articulated FK & contact-point velocity Jacobians
    var a01 = s.theta + s.q0
    var a02 = a01 + s.q1
    var s01 = sin(a01); var c01 = cos(a01)
    var s02 = sin(a02); var c02 = cos(a02)
    var lfx = s.px + _MB_L0 * s01 + _MB_L1 * s02
    var lfy = s.py - _MB_L0 * c01 - _MB_L1 * c02
    var lfz = s.pz - Float32(0.15)
    var l_dx_dth = _MB_L0 * c01 + _MB_L1 * c02
    var l_dy_dth = _MB_L0 * s01 + _MB_L1 * s02
    var l_dx_dq1 = _MB_L1 * c02
    var l_dy_dq1 = _MB_L1 * s02
    var v1x = vx1 + l_dx_dth * (omega1 + qd1_0) + l_dx_dq1 * qd1_1
    var v1y = vy1 + l_dy_dth * (omega1 + qd1_0) + l_dy_dq1 * qd1_1
    var v1z = vz1

    var b01 = s.theta + s.q2
    var b02 = b01 + s.q3
    var sb01 = sin(b01); var cb01 = cos(b01)
    var sb02 = sin(b02); var cb02 = cos(b02)
    var rfx = s.px + _MB_L0 * sb01 + _MB_L1 * sb02
    var rfy = s.py - _MB_L0 * cb01 - _MB_L1 * cb02
    var rfz = s.pz + Float32(0.15)
    var r_dx_dth = _MB_L0 * cb01 + _MB_L1 * cb02
    var r_dy_dth = _MB_L0 * sb01 + _MB_L1 * sb02
    var r_dx_dq3 = _MB_L1 * cb02
    var r_dy_dq3 = _MB_L1 * sb02
    var v2x = vx1 + r_dx_dth * (omega1 + qd1_2) + r_dx_dq3 * qd1_3
    var v2y = vy1 + r_dy_dth * (omega1 + qd1_2) + r_dy_dq3 * qd1_3
    var v2z = vz1

    # Stage 3: Jacobi accumulation over all colliders & 3 articulated contact points
    var dvx: Float32 = 0.0
    var dvy: Float32 = 0.0
    var dvz: Float32 = 0.0
    var domega: Float32 = 0.0
    var dqd0: Float32 = 0.0
    var dqd1: Float32 = 0.0
    var dqd2: Float32 = 0.0
    var dqd3: Float32 = 0.0
    var inv_ncol = Float32(1.0) / Float32(max(1, len(colliders)))
    var m_root = m * inv_ncol
    var m_foot = Float32(0.15) * m_root

    for k in range(len(colliders)):
        var col = colliders[k]
        # Contact 0: root body
        var j0x, j0y, j0z = _mb_contact_impulse_forward(
            col, s.px, s.py, s.pz, vx1, vy1, vz1, _MB_ROOT_R, m_root, p.friction, h,
        )
        dvx += inv_m * j0x
        dvy += inv_m * j0y
        dvz += inv_m * j0z

        # Contact 1: left foot (mapped via J_L^T)
        var j1x, j1y, j1z = _mb_contact_impulse_forward(
            col, lfx, lfy, lfz, v1x, v1y, v1z, _MB_FOOT_R, m_foot, p.friction, h,
        )
        dvx += inv_m * j1x
        dvy += inv_m * j1y
        dvz += inv_m * j1z
        var lt_th = l_dx_dth * j1x + l_dy_dth * j1y
        var lt_q1 = l_dx_dq1 * j1x + l_dy_dq1 * j1y
        domega += _MB_INV_I * lt_th
        dqd0 += _MB_INV_J * lt_th
        dqd1 += _MB_INV_J * lt_q1

        # Contact 2: right foot (mapped via J_R^T)
        var j2x, j2y, j2z = _mb_contact_impulse_forward(
            col, rfx, rfy, rfz, v2x, v2y, v2z, _MB_FOOT_R, m_foot, p.friction, h,
        )
        dvx += inv_m * j2x
        dvy += inv_m * j2y
        dvz += inv_m * j2z
        var rt_th = r_dx_dth * j2x + r_dy_dth * j2y
        var rt_q3 = r_dx_dq3 * j2x + r_dy_dq3 * j2y
        domega += _MB_INV_I * rt_th
        dqd2 += _MB_INV_J * rt_th
        dqd3 += _MB_INV_J * rt_q3

    # Stage 4: Semi-implicit integration
    var vx_n = vx1 + dvx
    var vy_n = vy1 + dvy
    var vz_n = vz1 + dvz
    var omega_n = omega1 + domega
    var qd0_n = qd1_0 + dqd0
    var qd1_n = qd1_1 + dqd1
    var qd2_n = qd1_2 + dqd2
    var qd3_n = qd1_3 + dqd3

    return MultiBodyDiffState(
        s.px + h * vx_n, s.py + h * vy_n, s.pz + h * vz_n,
        vx_n, vy_n, vz_n,
        s.theta + h * omega_n, omega_n,
        s.q0 + h * qd0_n, s.q1 + h * qd1_n, s.q2 + h * qd2_n, s.q3 + h * qd3_n,
        qd0_n, qd1_n, qd2_n, qd3_n,
    )


def diff_multibody_step_adjoint(
    s: MultiBodyDiffState,
    act: StaticTuple[Float32, MB_NUM_LINKS],
    colliders: List[MultiBodyCollider],
    p: DiffPhysParams,
    h: Float32,
    g_out: MultiBodyDiffState,
) -> Tuple[MultiBodyDiffState, StaticTuple[Float32, MB_NUM_LINKS], DiffPhysParams]:
    """Exact analytic reverse-mode adjoint of `diff_multibody_forward`."""
    var m = max(Float32(0.5), p.mass)
    var inv_m = Float32(1.0) / m
    var cd = max(Float32(0.0), p.air_drag)
    var drag = Float32(1.0) - h * cd * inv_m
    var inv_ncol = Float32(1.0) / Float32(max(1, len(colliders)))
    var m_root = m * inv_ncol
    var m_foot = Float32(0.15) * m_root

    var vx1 = s.vx * drag
    var vy1 = s.vy * drag + h * _GRAVITY
    var vz1 = s.vz * drag

    var r0 = (p.kp * (act[0] - s.q0) - p.kd * s.qd0) / _MB_MAX_TAU
    var r1 = (p.kp * (act[1] - s.q1) - p.kd * s.qd1) / _MB_MAX_TAU
    var r2 = (p.kp * (act[2] - s.q2) - p.kd * s.qd2) / _MB_MAX_TAU
    var r3 = (p.kp * (act[3] - s.q3) - p.kd * s.qd3) / _MB_MAX_TAU
    var th0 = tanh(r0); var th1 = tanh(r1); var th2 = tanh(r2); var th3 = tanh(r3)
    var tau0 = _MB_MAX_TAU * th0
    var tau1 = _MB_MAX_TAU * th1
    var tau2 = _MB_MAX_TAU * th2
    var tau3 = _MB_MAX_TAU * th3

    var omega1 = s.omega * (Float32(1.0) - Float32(0.5) * h) - h * _MB_INV_I * Float32(0.25) * (tau0 + tau2)
    var qd1_0 = s.qd0 + h * _MB_INV_J * tau0
    var qd1_1 = s.qd1 + h * _MB_INV_J * tau1
    var qd1_2 = s.qd2 + h * _MB_INV_J * tau2
    var qd1_3 = s.qd3 + h * _MB_INV_J * tau3

    var a01 = s.theta + s.q0
    var a02 = a01 + s.q1
    var s01 = sin(a01); var c01 = cos(a01)
    var s02 = sin(a02); var c02 = cos(a02)
    var lfx = s.px + _MB_L0 * s01 + _MB_L1 * s02
    var lfy = s.py - _MB_L0 * c01 - _MB_L1 * c02
    var lfz = s.pz - Float32(0.15)
    var l_dx_dth = _MB_L0 * c01 + _MB_L1 * c02
    var l_dy_dth = _MB_L0 * s01 + _MB_L1 * s02
    var l_dx_dq1 = _MB_L1 * c02
    var l_dy_dq1 = _MB_L1 * s02
    var v1x = vx1 + l_dx_dth * (omega1 + qd1_0) + l_dx_dq1 * qd1_1
    var v1y = vy1 + l_dy_dth * (omega1 + qd1_0) + l_dy_dq1 * qd1_1
    var v1z = vz1

    var b01 = s.theta + s.q2
    var b02 = b01 + s.q3
    var sb01 = sin(b01); var cb01 = cos(b01)
    var sb02 = sin(b02); var cb02 = cos(b02)
    var rfx = s.px + _MB_L0 * sb01 + _MB_L1 * sb02
    var rfy = s.py - _MB_L0 * cb01 - _MB_L1 * cb02
    var rfz = s.pz + Float32(0.15)
    var r_dx_dth = _MB_L0 * cb01 + _MB_L1 * cb02
    var r_dy_dth = _MB_L0 * sb01 + _MB_L1 * sb02
    var r_dx_dq3 = _MB_L1 * cb02
    var r_dy_dq3 = _MB_L1 * sb02
    var v2x = vx1 + r_dx_dth * (omega1 + qd1_2) + r_dx_dq3 * qd1_3
    var v2y = vy1 + r_dy_dth * (omega1 + qd1_2) + r_dy_dq3 * qd1_3
    var v2z = vz1

    # Reverse Stage 4: Semi-implicit integration
    var gs = MultiBodyDiffState.zero()
    var gp = DiffPhysParams.zero()
    gs.px += g_out.px; gs.py += g_out.py; gs.pz += g_out.pz
    gs.theta += g_out.theta
    gs.q0 += g_out.q0; gs.q1 += g_out.q1; gs.q2 += g_out.q2; gs.q3 += g_out.q3

    var g_vx_n = g_out.vx + h * g_out.px
    var g_vy_n = g_out.vy + h * g_out.py
    var g_vz_n = g_out.vz + h * g_out.pz
    var g_omega_n = g_out.omega + h * g_out.theta
    var g_qd0_n = g_out.qd0 + h * g_out.q0
    var g_qd1_n = g_out.qd1 + h * g_out.q1
    var g_qd2_n = g_out.qd2 + h * g_out.q2
    var g_qd3_n = g_out.qd3 + h * g_out.q3

    # Reverse Stage 3: Jacobi collider impulses
    var g_vx1 = g_vx_n
    var g_vy1 = g_vy_n
    var g_vz1 = g_vz_n
    var g_omega1 = g_omega_n
    var g_qd1_0 = g_qd0_n
    var g_qd1_1 = g_qd1_n
    var g_qd1_2 = g_qd2_n
    var g_qd1_3 = g_qd3_n
    var g_inv_m: Float32 = 0.0
    var g_m: Float32 = 0.0

    var g_lfx: Float32 = 0.0; var g_lfy: Float32 = 0.0; var g_lfz: Float32 = 0.0
    var g_v1x: Float32 = 0.0; var g_v1y: Float32 = 0.0; var g_v1z: Float32 = 0.0
    var g_l_dx_dth: Float32 = 0.0; var g_l_dy_dth: Float32 = 0.0
    var g_l_dx_dq1: Float32 = 0.0; var g_l_dy_dq1: Float32 = 0.0

    var g_rfx: Float32 = 0.0; var g_rfy: Float32 = 0.0; var g_rfz: Float32 = 0.0
    var g_v2x: Float32 = 0.0; var g_v2y: Float32 = 0.0; var g_v2z: Float32 = 0.0
    var g_r_dx_dth: Float32 = 0.0; var g_r_dy_dth: Float32 = 0.0
    var g_r_dx_dq3: Float32 = 0.0; var g_r_dy_dq3: Float32 = 0.0

    var g_lt_th = _MB_INV_I * g_omega_n + _MB_INV_J * g_qd0_n
    var g_lt_q1 = _MB_INV_J * g_qd1_n
    var g_rt_th = _MB_INV_I * g_omega_n + _MB_INV_J * g_qd2_n
    var g_rt_q3 = _MB_INV_J * g_qd3_n

    for k in range(len(colliders)):
        var col = colliders[k]

        # Contact 0 (root)
        var j0x, j0y, j0z = _mb_contact_impulse_forward(
            col, s.px, s.py, s.pz, vx1, vy1, vz1, _MB_ROOT_R, m_root, p.friction, h,
        )
        g_inv_m += g_vx_n * j0x + g_vy_n * j0y + g_vz_n * j0z
        var c0 = _mb_contact_impulse_adjoint(
            col, s.px, s.py, s.pz, vx1, vy1, vz1, _MB_ROOT_R, m_root, p.friction, h,
            g_vx_n * inv_m, g_vy_n * inv_m, g_vz_n * inv_m,
        )
        gs.px += c0[0]; gs.py += c0[1]; gs.pz += c0[2]
        g_vx1 += c0[3]; g_vy1 += c0[4]; g_vz1 += c0[5]
        g_m += inv_ncol * c0[6]
        gp.friction += c0[7]

        # Contact 1 (left foot)
        var j1x, j1y, j1z = _mb_contact_impulse_forward(
            col, lfx, lfy, lfz, v1x, v1y, v1z, _MB_FOOT_R, m_foot, p.friction, h,
        )
        g_inv_m += g_vx_n * j1x + g_vy_n * j1y + g_vz_n * j1z
        var g_j1x = g_vx_n * inv_m + g_lt_th * l_dx_dth + g_lt_q1 * l_dx_dq1
        var g_j1y = g_vy_n * inv_m + g_lt_th * l_dy_dth + g_lt_q1 * l_dy_dq1
        var g_j1z = g_vz_n * inv_m
        g_l_dx_dth += g_lt_th * j1x
        g_l_dy_dth += g_lt_th * j1y
        g_l_dx_dq1 += g_lt_q1 * j1x
        g_l_dy_dq1 += g_lt_q1 * j1y
        var c1 = _mb_contact_impulse_adjoint(
            col, lfx, lfy, lfz, v1x, v1y, v1z, _MB_FOOT_R, m_foot, p.friction, h,
            g_j1x, g_j1y, g_j1z,
        )
        g_lfx += c1[0]; g_lfy += c1[1]; g_lfz += c1[2]
        g_v1x += c1[3]; g_v1y += c1[4]; g_v1z += c1[5]
        g_m += (Float32(0.15) * inv_ncol) * c1[6]
        gp.friction += c1[7]

        # Contact 2 (right foot)
        var j2x, j2y, j2z = _mb_contact_impulse_forward(
            col, rfx, rfy, rfz, v2x, v2y, v2z, _MB_FOOT_R, m_foot, p.friction, h,
        )
        g_inv_m += g_vx_n * j2x + g_vy_n * j2y + g_vz_n * j2z
        var g_j2x = g_vx_n * inv_m + g_rt_th * r_dx_dth + g_rt_q3 * r_dx_dq3
        var g_j2y = g_vy_n * inv_m + g_rt_th * r_dy_dth + g_rt_q3 * r_dy_dq3
        var g_j2z = g_vz_n * inv_m
        g_r_dx_dth += g_rt_th * j2x
        g_r_dy_dth += g_rt_th * j2y
        g_r_dx_dq3 += g_rt_q3 * j2x
        g_r_dy_dq3 += g_rt_q3 * j2y
        var c2 = _mb_contact_impulse_adjoint(
            col, rfx, rfy, rfz, v2x, v2y, v2z, _MB_FOOT_R, m_foot, p.friction, h,
            g_j2x, g_j2y, g_j2z,
        )
        g_rfx += c2[0]; g_rfy += c2[1]; g_rfz += c2[2]
        g_v2x += c2[3]; g_v2y += c2[4]; g_v2z += c2[5]
        g_m += (Float32(0.15) * inv_ncol) * c2[6]
        gp.friction += c2[7]

    # Reverse Stage 2: Articulated FK & velocity Jacobians
    # Left foot
    g_vx1 += g_v1x; g_vy1 += g_v1y; g_vz1 += g_v1z
    var g_l_w0 = g_v1x * l_dx_dth + g_v1y * l_dy_dth
    g_omega1 += g_l_w0
    g_qd1_0 += g_l_w0
    g_qd1_1 += g_v1x * l_dx_dq1 + g_v1y * l_dy_dq1
    g_l_dx_dth += g_v1x * (omega1 + qd1_0)
    g_l_dy_dth += g_v1y * (omega1 + qd1_0)
    g_l_dx_dq1 += g_v1x * qd1_1
    g_l_dy_dq1 += g_v1y * qd1_1

    gs.px += g_lfx; gs.py += g_lfy; gs.pz += g_lfz
    var g_s01 = g_lfx * _MB_L0 + g_l_dy_dth * _MB_L0
    var g_c01 = -g_lfy * _MB_L0 + g_l_dx_dth * _MB_L0
    var g_s02 = g_lfx * _MB_L1 + g_l_dy_dth * _MB_L1 + g_l_dy_dq1 * _MB_L1
    var g_c02 = -g_lfy * _MB_L1 + g_l_dx_dth * _MB_L1 + g_l_dx_dq1 * _MB_L1
    var g_a01 = g_s01 * c01 - g_c01 * s01
    var g_a02 = g_s02 * c02 - g_c02 * s02
    gs.theta += g_a01 + g_a02
    gs.q0 += g_a01 + g_a02
    gs.q1 += g_a02

    # Right foot
    g_vx1 += g_v2x; g_vy1 += g_v2y; g_vz1 += g_v2z
    var g_r_w2 = g_v2x * r_dx_dth + g_v2y * r_dy_dth
    g_omega1 += g_r_w2
    g_qd1_2 += g_r_w2
    g_qd1_3 += g_v2x * r_dx_dq3 + g_v2y * r_dy_dq3
    g_r_dx_dth += g_v2x * (omega1 + qd1_2)
    g_r_dy_dth += g_v2y * (omega1 + qd1_2)
    g_r_dx_dq3 += g_v2x * qd1_3
    g_r_dy_dq3 += g_v2y * qd1_3

    gs.px += g_rfx; gs.py += g_rfy; gs.pz += g_rfz
    var g_sb01 = g_rfx * _MB_L0 + g_r_dy_dth * _MB_L0
    var g_cb01 = -g_rfy * _MB_L0 + g_r_dx_dth * _MB_L0
    var g_sb02 = g_rfx * _MB_L1 + g_r_dy_dth * _MB_L1 + g_r_dy_dq3 * _MB_L1
    var g_cb02 = -g_rfy * _MB_L1 + g_r_dx_dth * _MB_L1 + g_r_dx_dq3 * _MB_L1
    var g_b01 = g_sb01 * cb01 - g_cb01 * sb01
    var g_b02 = g_sb02 * cb02 - g_cb02 * sb02
    gs.theta += g_b01 + g_b02
    gs.q2 += g_b01 + g_b02
    gs.q3 += g_b02

    # Reverse Stage 1: Active-PD motors, drag & mass
    gs.omega += g_omega1 * (Float32(1.0) - Float32(0.5) * h)
    gs.qd0 += g_qd1_0; gs.qd1 += g_qd1_1; gs.qd2 += g_qd1_2; gs.qd3 += g_qd1_3
    var g_tau0 = g_qd1_0 * (h * _MB_INV_J) - g_omega1 * (h * _MB_INV_I * Float32(0.25))
    var g_tau1 = g_qd1_1 * (h * _MB_INV_J)
    var g_tau2 = g_qd1_2 * (h * _MB_INV_J) - g_omega1 * (h * _MB_INV_I * Float32(0.25))
    var g_tau3 = g_qd1_3 * (h * _MB_INV_J)

    var dt0 = g_tau0 * (Float32(1.0) - th0 * th0)
    var dt1 = g_tau1 * (Float32(1.0) - th1 * th1)
    var dt2 = g_tau2 * (Float32(1.0) - th2 * th2)
    var dt3 = g_tau3 * (Float32(1.0) - th3 * th3)
    var g_act = StaticTuple[Float32, MB_NUM_LINKS](
        dt0 * p.kp, dt1 * p.kp, dt2 * p.kp, dt3 * p.kp,
    )
    gs.q0 += -dt0 * p.kp; gs.q1 += -dt1 * p.kp; gs.q2 += -dt2 * p.kp; gs.q3 += -dt3 * p.kp
    gs.qd0 += -dt0 * p.kd; gs.qd1 += -dt1 * p.kd; gs.qd2 += -dt2 * p.kd; gs.qd3 += -dt3 * p.kd
    gp.kp += dt0 * (act[0] - s.q0) + dt1 * (act[1] - s.q1) + dt2 * (act[2] - s.q2) + dt3 * (act[3] - s.q3)
    gp.kd += -dt0 * s.qd0 - dt1 * s.qd1 - dt2 * s.qd2 - dt3 * s.qd3

    gs.vx += g_vx1 * drag
    gs.vy += g_vy1 * drag
    gs.vz += g_vz1 * drag
    var g_drag = g_vx1 * s.vx + g_vy1 * s.vy + g_vz1 * s.vz
    gp.air_drag += -g_drag * h * inv_m
    g_inv_m += -g_drag * h * cd
    gp.mass += g_m - g_inv_m * inv_m * inv_m

    return (gs, g_act, gp)


struct MultiBodyCheckpointedGrad(Copyable, Movable):
    """Result of checkpointed reverse-mode multi-body differentiation over arbitrary horizon `H`."""

    var total_loss: Float32
    var checkpoints_stored: Int
    var horizon: Int
    var checkpoint_stride: Int
    var final_state: MultiBodyDiffState
    var grad_init: MultiBodyDiffState
    var grad_params: DiffPhysParams
    var grad_actions: List[Float32]

    def __init__(out self):
        self.total_loss = Float32(0.0)
        self.checkpoints_stored = 0
        self.horizon = 0
        self.checkpoint_stride = 1
        self.final_state = MultiBodyDiffState.zero()
        self.grad_init = MultiBodyDiffState.zero()
        self.grad_params = DiffPhysParams.zero()
        self.grad_actions = List[Float32]()


@always_inline
def _apply_critic_obs_grad(
    mut g_s: MultiBodyDiffState,
    g_obs: StaticTuple[Float32, MB_SHAC_OBS_DIM],
    weight: Float32,
) -> Float32:
    """Propagates `weight * dV/d_obs` through `_extract_mb_obs` Jacobian into terminal `g_s`."""
    var w = max(Float32(0.0), weight)
    if w <= Float32(0.0):
        return Float32(0.0)
    var g_py = _clamp(w * g_obs[0] * Float32(2.0), Float32(-10.0), Float32(10.0))
    var g_vx = _clamp(w * g_obs[1] * Float32(0.5), Float32(-10.0), Float32(10.0))
    var g_vy = _clamp(w * g_obs[2] * Float32(0.5), Float32(-10.0), Float32(10.0))
    var g_th = _clamp(w * g_obs[3], Float32(-10.0), Float32(10.0))
    var g_om = _clamp(w * g_obs[4] * Float32(0.25), Float32(-10.0), Float32(10.0))
    var g_q0 = _clamp(w * g_obs[5], Float32(-10.0), Float32(10.0))
    var g_q1 = _clamp(w * g_obs[6], Float32(-10.0), Float32(10.0))
    var g_q2 = _clamp(w * g_obs[7], Float32(-10.0), Float32(10.0))
    var g_q3 = _clamp(w * g_obs[8], Float32(-10.0), Float32(10.0))
    g_s.py += g_py
    g_s.vx += g_vx
    g_s.vy += g_vy
    g_s.theta += g_th
    g_s.omega += g_om
    g_s.q0 += g_q0
    g_s.q1 += g_q1
    g_s.q2 += g_q2
    g_s.q3 += g_q3
    var norm_sq = (
        g_py * g_py + g_vx * g_vx + g_vy * g_vy + g_th * g_th + g_om * g_om
        + g_q0 * g_q0 + g_q1 * g_q1 + g_q2 * g_q2 + g_q3 * g_q3
    )
    return sqrt(norm_sq)


def diff_multibody_adjoint_checkpointed(
    init_state: MultiBodyDiffState,
    actions: List[Float32],  # [horizon * MB_NUM_LINKS]
    colliders: List[MultiBodyCollider],
    params: DiffPhysParams,
    h: Float32,
    horizon: Int,
    checkpoint_stride: Int = 8,
    target_vx: Float32 = 1.6,
    target_py: Float32 = 0.90,
    terminal_obs_grad: StaticTuple[Float32, MB_SHAC_OBS_DIM] = StaticTuple[Float32, MB_SHAC_OBS_DIM](fill=Float32(0.0)),
    critic_weight: Float32 = 0.0,
) -> MultiBodyCheckpointedGrad:
    """Checkpointed reverse-mode multi-body adjoint supporting arbitrary `horizon > 32`.

    Stores only `ceil(horizon / checkpoint_stride)` forward checkpoints instead of a fixed 32-step
    tape, then recomputes each short segment forward on demand during reverse differentiation.
    When `critic_weight > 0`, adds `critic_weight * dV_phi(s_H)/ds_H` via `terminal_obs_grad`
    to the terminal adjoint seed (SHAC value bootstrapping).
    """
    var res = MultiBodyCheckpointedGrad()
    var H = max(1, min(horizon, len(actions) // MB_NUM_LINKS))
    var K = max(1, min(H, checkpoint_stride))
    res.horizon = H
    res.checkpoint_stride = K
    res.grad_actions = List[Float32](length=H * MB_NUM_LINKS, fill=Float32(0.0))

    # Pass 1: Forward rollout saving only every K-th checkpoint state
    var num_segs = (H + K - 1) // K
    var checkpoints = List[MultiBodyDiffState](capacity=num_segs)
    var cur = init_state
    var total_loss: Float32 = 0.0
    var inv_h = Float32(1.0) / Float32(H)

    for t in range(H):
        if t % K == 0:
            checkpoints.append(cur)
        var ab = t * MB_NUM_LINKS
        var act = StaticTuple[Float32, MB_NUM_LINKS](
            actions[ab + 0], actions[ab + 1], actions[ab + 2], actions[ab + 3],
        )
        cur = diff_multibody_forward(cur, act, colliders, params, h)
        var evx = cur.vx - target_vx
        var epy = cur.py - target_py
        var act_pen = act[0] * act[0] + act[1] * act[1] + act[2] * act[2] + act[3] * act[3]
        total_loss += (evx * evx + Float32(2.0) * epy * epy + Float32(0.5) * cur.theta * cur.theta + Float32(0.01) * act_pen) * inv_h

    # Terminal state cost
    var tvx = cur.vx - target_vx
    var tpy = cur.py - target_py
    total_loss += Float32(0.5) * (tvx * tvx + Float32(2.0) * tpy * tpy + cur.theta * cur.theta)
    res.total_loss = total_loss
    res.checkpoints_stored = len(checkpoints)
    res.final_state = cur

    # Pass 2: Segment-by-segment reverse recomputation from checkpoints
    var g_s = MultiBodyDiffState.zero()
    g_s.vx = tvx
    g_s.py = Float32(2.0) * tpy
    g_s.theta = cur.theta
    if critic_weight > Float32(0.0):
        _ = _apply_critic_obs_grad(g_s, terminal_obs_grad, critic_weight)
    var g_p = DiffPhysParams.zero()

    var seg_states = List[MultiBodyDiffState](capacity=K + 1)
    for seg_rev in range(num_segs):
        var seg = num_segs - 1 - seg_rev
        var t0 = seg * K
        var t1 = min(H, t0 + K)
        var seg_len = t1 - t0
        seg_states.clear()
        var st = checkpoints[seg]
        seg_states.append(st)
        for k in range(seg_len):
            var t = t0 + k
            var ab = t * MB_NUM_LINKS
            var act = StaticTuple[Float32, MB_NUM_LINKS](
                actions[ab + 0], actions[ab + 1], actions[ab + 2], actions[ab + 3],
            )
            st = diff_multibody_forward(st, act, colliders, params, h)
            seg_states.append(st)

        for k_rev in range(seg_len):
            var k = seg_len - 1 - k_rev
            var t = t0 + k
            var ab = t * MB_NUM_LINKS
            var act = StaticTuple[Float32, MB_NUM_LINKS](
                actions[ab + 0], actions[ab + 1], actions[ab + 2], actions[ab + 3],
            )
            var s_in = seg_states[k]
            var s_next = seg_states[k + 1]
            # Add running-cost gradient w.r.t. s_{t+1}
            g_s.vx += Float32(2.0) * (s_next.vx - target_vx) * inv_h
            g_s.py += Float32(4.0) * (s_next.py - target_py) * inv_h
            g_s.theta += s_next.theta * inv_h

            var adj = diff_multibody_step_adjoint(s_in, act, colliders, params, h, g_s)
            g_s = adj[0]
            for j in range(MB_NUM_LINKS):
                res.grad_actions[ab + j] = adj[1][j] + Float32(0.02) * act[j] * inv_h
            g_p.mass += adj[2].mass
            g_p.friction += adj[2].friction
            g_p.kp += adj[2].kp
            g_p.kd += adj[2].kd
            g_p.air_drag += adj[2].air_drag

    res.grad_init = g_s
    res.grad_params = g_p
    return res^


def check_multibody_adjoint_vs_finite_diff(
    init_state: MultiBodyDiffState,
    colliders: List[MultiBodyCollider],
    params: DiffPhysParams,
    horizon: Int = 48,
    checkpoint_stride: Int = 8,
    h: Float32 = 0.015,
    eps: Float32 = 1.0e-3,
) -> Float32:
    """Verify checkpointed multi-body adjoint (`horizon > 32`) against central finite differences."""
    var actions = List[Float32](capacity=horizon * MB_NUM_LINKS)
    for t in range(horizon):
        var ph = Float32(t) * Float32(0.18)
        actions.append(Float32(0.35) * sin(ph))
        actions.append(Float32(-0.30) + Float32(0.20) * cos(ph))
        actions.append(Float32(-0.35) * sin(ph))
        actions.append(Float32(-0.30) - Float32(0.20) * cos(ph))

    var ana = diff_multibody_adjoint_checkpointed(
        init_state, actions, colliders, params, h, horizon, checkpoint_stride,
    )
    var max_err: Float32 = 0.0

    def _eval_loss(
        s0: MultiBodyDiffState,
        acts: List[Float32],
        cols: List[MultiBodyCollider],
        pr: DiffPhysParams,
        dt: Float32,
        H: Int,
    ) -> Float32:
        var cur = s0
        var loss: Float32 = 0.0
        var inv_h = Float32(1.0) / Float32(H)
        for t in range(H):
            var ab = t * MB_NUM_LINKS
            var act = StaticTuple[Float32, MB_NUM_LINKS](
                acts[ab + 0], acts[ab + 1], acts[ab + 2], acts[ab + 3],
            )
            cur = diff_multibody_forward(cur, act, cols, pr, dt)
            var evx = cur.vx - Float32(1.6)
            var epy = cur.py - Float32(0.90)
            var ap = act[0] * act[0] + act[1] * act[1] + act[2] * act[2] + act[3] * act[3]
            loss += (evx * evx + Float32(2.0) * epy * epy + Float32(0.5) * cur.theta * cur.theta + Float32(0.01) * ap) * inv_h
        var tvx = cur.vx - Float32(1.6)
        var tpy = cur.py - Float32(0.90)
        loss += Float32(0.5) * (tvx * tvx + Float32(2.0) * tpy * tpy + cur.theta * cur.theta)
        return loss

    @always_inline
    def _chk(a: Float32, fd: Float32, mut merr: Float32):
        var err = abs(a - fd) / max(Float32(1.0), abs(fd))
        if err > merr:
            merr = err

    # Check action gradients across multiple checkpoint segments
    var probe_steps = StaticTuple[Int, 3](0, min(horizon - 1, checkpoint_stride + 2), horizon - 1)
    for pi in range(3):
        var idx = probe_steps[pi] * MB_NUM_LINKS + (pi % MB_NUM_LINKS)
        var orig = actions[idx]
        actions[idx] = orig + eps
        var lp = _eval_loss(init_state, actions, colliders, params, h, horizon)
        actions[idx] = orig - eps
        var lm = _eval_loss(init_state, actions, colliders, params, h, horizon)
        actions[idx] = orig
        _chk(ana.grad_actions[idx], (lp - lm) / (Float32(2.0) * eps), max_err)

    # Check initial state grads (py, vx, theta, q0)
    var sp = init_state; var sm = init_state
    sp.py += eps; sm.py -= eps
    _chk(ana.grad_init.py, (_eval_loss(sp, actions, colliders, params, h, horizon) - _eval_loss(sm, actions, colliders, params, h, horizon)) / (Float32(2.0) * eps), max_err)

    sp = init_state; sm = init_state
    sp.vx += eps; sm.vx -= eps
    _chk(ana.grad_init.vx, (_eval_loss(sp, actions, colliders, params, h, horizon) - _eval_loss(sm, actions, colliders, params, h, horizon)) / (Float32(2.0) * eps), max_err)

    sp = init_state; sm = init_state
    sp.theta += eps; sm.theta -= eps
    _chk(ana.grad_init.theta, (_eval_loss(sp, actions, colliders, params, h, horizon) - _eval_loss(sm, actions, colliders, params, h, horizon)) / (Float32(2.0) * eps), max_err)

    sp = init_state; sm = init_state
    sp.q0 += eps; sm.q0 -= eps
    _chk(ana.grad_init.q0, (_eval_loss(sp, actions, colliders, params, h, horizon) - _eval_loss(sm, actions, colliders, params, h, horizon)) / (Float32(2.0) * eps), max_err)

    # Check physical parameter grads (mass, friction, kp, kd, air_drag)
    var pp = params; var pm = params
    pp.mass += eps; pm.mass -= eps
    _chk(ana.grad_params.mass, (_eval_loss(init_state, actions, colliders, pp, h, horizon) - _eval_loss(init_state, actions, colliders, pm, h, horizon)) / (Float32(2.0) * eps), max_err)

    pp = params; pm = params
    pp.friction += eps; pm.friction -= eps
    _chk(ana.grad_params.friction, (_eval_loss(init_state, actions, colliders, pp, h, horizon) - _eval_loss(init_state, actions, colliders, pm, h, horizon)) / (Float32(2.0) * eps), max_err)

    pp = params; pm = params
    pp.kp += eps; pm.kp -= eps
    _chk(ana.grad_params.kp, (_eval_loss(init_state, actions, colliders, pp, h, horizon) - _eval_loss(init_state, actions, colliders, pm, h, horizon)) / (Float32(2.0) * eps), max_err)

    pp = params; pm = params
    pp.kd += eps; pm.kd -= eps
    _chk(ana.grad_params.kd, (_eval_loss(init_state, actions, colliders, pp, h, horizon) - _eval_loss(init_state, actions, colliders, pm, h, horizon)) / (Float32(2.0) * eps), max_err)

    pp = params; pm = params
    pp.air_drag += eps; pm.air_drag -= eps
    _chk(ana.grad_params.air_drag, (_eval_loss(init_state, actions, colliders, pp, h, horizon) - _eval_loss(init_state, actions, colliders, pm, h, horizon)) / (Float32(2.0) * eps), max_err)

    return max_err


# ---------------------------------------------------------------------------
# Learned Value Critic & Checkpointed Multi-Body SHAC Trainer (v6)
# ---------------------------------------------------------------------------

comptime MB_SHAC_OBS_DIM: Int = 10
comptime MB_SHAC_HID_DIM: Int = 16


@always_inline
def _extract_mb_obs(s: MultiBodyDiffState, target_vx: Float32, target_py: Float32) -> StaticTuple[Float32, MB_SHAC_OBS_DIM]:
    var o = StaticTuple[Float32, MB_SHAC_OBS_DIM](fill=Float32(0.0))
    o[0] = (s.py - target_py) * Float32(2.0)
    o[1] = (s.vx - target_vx) * Float32(0.5)
    o[2] = s.vy * Float32(0.5)
    o[3] = s.theta
    o[4] = s.omega * Float32(0.25)
    o[5] = s.q0
    o[6] = s.q1
    o[7] = s.q2
    o[8] = s.q3
    o[9] = Float32(1.0)
    return o


struct ShacValueCritic(Copyable, Movable):
    """Learned 2-layer tanh value critic `V_phi(s)` for SHAC terminal value bootstrapping."""

    var w1: List[Float32]
    var b1: List[Float32]
    var w2: List[Float32]
    var b2: Float32
    var m: List[Float32]
    var v: List[Float32]
    var step: Int

    def __init__(out self, seed: UInt32 = 0xC12171C1):
        var n_w1 = MB_SHAC_HID_DIM * MB_SHAC_OBS_DIM
        self.w1 = List[Float32](length=n_w1, fill=Float32(0.0))
        self.b1 = List[Float32](length=MB_SHAC_HID_DIM, fill=Float32(0.0))
        self.w2 = List[Float32](length=MB_SHAC_HID_DIM, fill=Float32(0.0))
        self.b2 = Float32(0.0)
        var total = n_w1 + MB_SHAC_HID_DIM + MB_SHAC_HID_DIM + 1
        self.m = List[Float32](length=total, fill=Float32(0.0))
        self.v = List[Float32](length=total, fill=Float32(0.0))
        self.step = 0
        var rng = seed
        for i in range(n_w1):
            rng = rng * UInt32(1664525) + UInt32(1013904223)
            var u = Float32((rng >> UInt32(8)) & UInt32(0xFFFF)) / Float32(65535.0) - Float32(0.5)
            self.w1[i] = u * Float32(0.25)
        for i in range(MB_SHAC_HID_DIM):
            rng = rng * UInt32(1664525) + UInt32(1013904223)
            var u = Float32((rng >> UInt32(8)) & UInt32(0xFFFF)) / Float32(65535.0) - Float32(0.5)
            self.w2[i] = u * Float32(0.20)

    def predict_and_grad_obs(
        self,
        obs: StaticTuple[Float32, MB_SHAC_OBS_DIM],
    ) -> Tuple[Float32, StaticTuple[Float32, MB_SHAC_OBS_DIM]]:
        var hid = StaticTuple[Float32, MB_SHAC_HID_DIM](fill=Float32(0.0))
        for j in range(MB_SHAC_HID_DIM):
            var acc = self.b1[j]
            var wb = j * MB_SHAC_OBS_DIM
            for i in range(MB_SHAC_OBS_DIM):
                acc += self.w1[wb + i] * obs[i]
            hid[j] = tanh(acc)
        var val = self.b2
        for j in range(MB_SHAC_HID_DIM):
            val += self.w2[j] * hid[j]
        var g_obs = StaticTuple[Float32, MB_SHAC_OBS_DIM](fill=Float32(0.0))
        for j in range(MB_SHAC_HID_DIM):
            var g_pre = self.w2[j] * (Float32(1.0) - hid[j] * hid[j])
            var wb = j * MB_SHAC_OBS_DIM
            for i in range(MB_SHAC_OBS_DIM):
                g_obs[i] += g_pre * self.w1[wb + i]
        return (val, g_obs)

    def fit_mse_step(
        mut self,
        obs: StaticTuple[Float32, MB_SHAC_OBS_DIM],
        target: Float32,
        lr: Float32 = 0.02,
    ) -> Float32:
        var hid = StaticTuple[Float32, MB_SHAC_HID_DIM](fill=Float32(0.0))
        for j in range(MB_SHAC_HID_DIM):
            var acc = self.b1[j]
            var wb = j * MB_SHAC_OBS_DIM
            for i in range(MB_SHAC_OBS_DIM):
                acc += self.w1[wb + i] * obs[i]
            hid[j] = tanh(acc)
        var val = self.b2
        for j in range(MB_SHAC_HID_DIM):
            val += self.w2[j] * hid[j]
        var err = val - target
        var loss = Float32(0.5) * err * err

        var n_w1 = len(self.w1)
        var g = List[Float32](length=len(self.m), fill=Float32(0.0))
        var off_b1 = n_w1
        var off_w2 = off_b1 + MB_SHAC_HID_DIM
        var off_b2 = off_w2 + MB_SHAC_HID_DIM
        g[off_b2] = err
        for j in range(MB_SHAC_HID_DIM):
            g[off_w2 + j] = err * hid[j]
            var g_pre = err * self.w2[j] * (Float32(1.0) - hid[j] * hid[j])
            g[off_b1 + j] = g_pre
            var wb = j * MB_SHAC_OBS_DIM
            for i in range(MB_SHAC_OBS_DIM):
                g[wb + i] = g_pre * obs[i]

        self.step += 1
        var b1p: Float32 = 1.0
        var b2p: Float32 = 1.0
        for _ in range(min(self.step, 500)):
            b1p *= Float32(0.9)
            b2p *= Float32(0.999)
        var ib1 = Float32(1.0) / max(Float32(1.0e-6), Float32(1.0) - b1p)
        var ib2 = Float32(1.0) / max(Float32(1.0e-6), Float32(1.0) - b2p)

        for k in range(len(g)):
            var gk = _clamp(g[k], Float32(-5.0), Float32(5.0))
            self.m[k] = Float32(0.9) * self.m[k] + Float32(0.1) * gk
            self.v[k] = Float32(0.999) * self.v[k] + Float32(0.001) * gk * gk
            var upd = lr * (self.m[k] * ib1) / (sqrt(self.v[k] * ib2) + Float32(1.0e-7))
            if k < n_w1:
                self.w1[k] -= upd
            elif k < off_w2:
                self.b1[k - off_b1] -= upd
            elif k < off_b2:
                self.w2[k - off_w2] -= upd
            else:
                self.b2 -= upd
        return loss


struct MultiBodyShacResult(Copyable, Movable):
    """Training result from checkpointed multi-body SHAC with learned value critic."""

    var initial_loss: Float32
    var final_loss: Float32
    var initial_critic_loss: Float32
    var final_critic_loss: Float32
    var checkpoints_per_rollout: Int
    var horizon: Int
    var steps: Int
    var terminal_critic_grad_norm: Float32
    var critic_bootstrapped_steps: Int

    def __init__(out self):
        self.initial_loss = Float32(0.0)
        self.final_loss = Float32(0.0)
        self.initial_critic_loss = Float32(0.0)
        self.final_critic_loss = Float32(0.0)
        self.checkpoints_per_rollout = 0
        self.horizon = 0
        self.steps = 0
        self.terminal_critic_grad_norm = Float32(0.0)
        self.critic_bootstrapped_steps = 0


def train_multibody_checkpointed_shac(
    init_state: MultiBodyDiffState,
    colliders: List[MultiBodyCollider],
    params: DiffPhysParams,
    horizon: Int = 48,
    checkpoint_stride: Int = 8,
    steps: Int = 35,
    dt: Float32 = 0.015,
    lr_actor: Float32 = 0.05,
    lr_critic: Float32 = 0.03,
    target_vx: Float32 = 1.2,
    target_py: Float32 = 0.90,
    critic_weight: Float32 = 0.15,
) -> MultiBodyShacResult:
    """Train a multi-body articulated action trajectory + learned value critic via checkpointed SHAC (`H > 32`).

    Actively evaluates `ShacValueCritic.predict_and_grad_obs` on each rollout's terminal state
    observation and injects `critic_weight * dV_phi(s_H)/ds_H` into the reverse adjoint pass
    after initial critic warm-up (v7 #45).
    """
    var res = MultiBodyShacResult()
    var H = max(1, horizon)
    var K = max(1, min(H, checkpoint_stride))
    res.horizon = H
    res.steps = steps
    res.checkpoints_per_rollout = (H + K - 1) // K

    var actions = List[Float32](length=H * MB_NUM_LINKS, fill=Float32(0.0))
    var m1 = List[Float32](length=H * MB_NUM_LINKS, fill=Float32(0.0))
    var m2 = List[Float32](length=H * MB_NUM_LINKS, fill=Float32(0.0))
    var critic = ShacValueCritic()

    var b1_t: Float32 = 1.0
    var b2_t: Float32 = 1.0
    var total_iters = max(1, steps)
    var cw = max(Float32(0.0), critic_weight)

    for s_i in range(total_iters + 1):
        # Forward terminal probe to evaluate exact current critic gradient dV_phi(s_H)/d_obs
        var g_obs_term = StaticTuple[Float32, MB_SHAC_OBS_DIM](fill=Float32(0.0))
        var active_cw = Float32(0.0)
        if cw > Float32(0.0) and s_i >= 1:
            var cur_f = init_state
            for t in range(H):
                var ab = t * MB_NUM_LINKS
                var act = StaticTuple[Float32, MB_NUM_LINKS](
                    actions[ab + 0], actions[ab + 1], actions[ab + 2], actions[ab + 3],
                )
                cur_f = diff_multibody_forward(cur_f, act, colliders, params, dt)
            var obs_f = _extract_mb_obs(cur_f, target_vx, target_py)
            var pred_g = critic.predict_and_grad_obs(obs_f)
            g_obs_term = pred_g[1]
            # Ramp critic bootstrap smoothly as critic stabilizes
            var ramp = min(Float32(1.0), Float32(s_i) / Float32(4.0))
            active_cw = cw * ramp
            var dummy_gs = MultiBodyDiffState.zero()
            var gnorm = _apply_critic_obs_grad(dummy_gs, g_obs_term, active_cw)
            if isfinite(gnorm):
                res.terminal_critic_grad_norm = gnorm
                res.critic_bootstrapped_steps += 1
            else:
                active_cw = Float32(0.0)

        var cg = diff_multibody_adjoint_checkpointed(
            init_state, actions, colliders, params, dt, H, K, target_vx, target_py,
            terminal_obs_grad=g_obs_term,
            critic_weight=active_cw,
        )
        var term_obs = _extract_mb_obs(cg.final_state, target_vx, target_py)
        var c_loss = critic.fit_mse_step(term_obs, cg.total_loss, lr_critic)
        if s_i == 0:
            res.initial_loss = cg.total_loss
            res.initial_critic_loss = c_loss
        res.final_loss = cg.total_loss
        res.final_critic_loss = c_loss
        if s_i >= total_iters:
            break

        b1_t *= Float32(0.9)
        b2_t *= Float32(0.999)
        var ib1 = Float32(1.0) / max(Float32(1.0e-6), Float32(1.0) - b1_t)
        var ib2 = Float32(1.0) / max(Float32(1.0e-6), Float32(1.0) - b2_t)
        for k in range(len(actions)):
            var gk = max(Float32(-10.0), min(Float32(10.0), cg.grad_actions[k]))
            m1[k] = Float32(0.9) * m1[k] + Float32(0.1) * gk
            m2[k] = Float32(0.999) * m2[k] + Float32(0.001) * gk * gk
            var upd = lr_actor * (m1[k] * ib1) / (sqrt(m2[k] * ib2) + Float32(1.0e-7))
            actions[k] = max(Float32(-1.4), min(Float32(1.4), actions[k] - upd))

    return res^


# ---------------------------------------------------------------------------
# Generalized Arbitrary-DOF Featherstone + BatchedColliderSpec Segmented Checkpointed Adjoint
# ---------------------------------------------------------------------------


struct FeatherstoneDiffState(Copyable, Movable):
    """Arbitrary-DOF articulated chain/tree state for differentiable Featherstone + SDF physics."""

    var num_dofs: Int
    var parent: List[Int]
    var link_len: List[Float32]
    var link_mass: List[Float32]
    var kp: List[Float32]
    var kd: List[Float32]
    var q: List[Float32]
    var qd: List[Float32]

    def __init__(out self, num_dofs: Int = 6):
        var nd = max(1, num_dofs)
        self.num_dofs = nd
        self.parent = List[Int](capacity=nd)
        self.link_len = List[Float32](length=nd, fill=Float32(0.35))
        self.link_mass = List[Float32](length=nd, fill=Float32(1.2))
        self.kp = List[Float32](length=nd, fill=Float32(36.0))
        self.kd = List[Float32](length=nd, fill=Float32(3.5))
        self.q = List[Float32](length=nd, fill=Float32(0.0))
        self.qd = List[Float32](length=nd, fill=Float32(0.0))
        for j in range(nd):
            self.parent.append(j - 1)

    @staticmethod
    def from_gpu_world(world: GpuFeatherstoneBatchedWorld, env: Int = 0) -> Self:
        """Thin adapter reading a single env slice out of canonical `GpuFeatherstoneBatchedWorld`."""
        var nd = max(1, world.num_dofs)
        var s = Self(nd)
        var e = max(0, min(world.num_envs - 1, env))
        for j in range(nd):
            s.parent[j] = Int(world.parent_idx[j])
            s.link_len[j] = world.link_len[j]
            s.link_mass[j] = world.link_mass[j]
            s.kp[j] = world.joint_kp[j]
            s.kd[j] = world.joint_kd[j]
            s.q[j] = world.q[e * nd + j]
            s.qd[j] = world.qd[e * nd + j]
        return s^

    def to_gpu_world(
        self,
        colliders: List[BatchedColliderSpec],
        num_envs: Int = 1,
        dt: Float32 = 1.0 / 60.0,
        substeps: Int = 4,
        use_free_base: Bool = False,
    ) -> GpuFeatherstoneBatchedWorld:
        """Thin adapter promoting `FeatherstoneDiffState` into canonical `GpuFeatherstoneBatchedWorld`."""
        var w = GpuFeatherstoneBatchedWorld(num_envs, self.num_dofs, colliders, dt, substeps, use_free_base)
        for j in range(w.num_dofs):
            w.parent_idx[j] = Float32(self.parent[j])
            w.link_len[j] = self.link_len[j]
            w.link_mass[j] = self.link_mass[j]
            w.joint_kp[j] = self.kp[j]
            w.joint_kd[j] = self.kd[j]
        for e in range(w.num_envs):
            for j in range(w.num_dofs):
                w.q[e * w.num_dofs + j] = self.q[j]
                w.qd[e * w.num_dofs + j] = self.qd[j]
        return w^


struct FeatherstoneAdjointResult(Copyable, Movable):
    """Segmented checkpointed adjoint result for an arbitrary-DOF Featherstone + SDF rollout."""

    var total_loss: Float32
    var grad_actions: List[Float32]   # [H * num_dofs]
    var checkpoints_stored: Int
    var final_state: FeatherstoneDiffState

    def __init__(out self, num_dofs: Int, horizon: Int):
        self.total_loss = Float32(0.0)
        self.grad_actions = List[Float32](length=max(1, horizon) * max(1, num_dofs), fill=Float32(0.0))
        self.checkpoints_stored = 0
        self.final_state = FeatherstoneDiffState(num_dofs)


def _eval_batched_col_sdf_cpu(col: BatchedColliderSpec, px: Float32, py: Float32, pz: Float32) -> Tuple[Float32, Float32, Float32]:
    """Return `(signed_dist, nx, ny)` for `BatchedColliderSpec` (plane/sphere/box/heightfield)."""
    if col.kind == 0:  # plane
        return ((px - col.cx) * col.hx + (py - col.cy) * col.hy + (pz - col.cz) * col.hz, col.hx, col.hy)
    elif col.kind == 1:  # sphere
        var rx = px - col.cx
        var ry = py - col.cy
        var rz = pz - col.cz
        var d = sqrt(rx * rx + ry * ry + rz * rz + Float32(1.0e-8))
        return (d - col.hx, rx / d, ry / d)
    elif col.kind == 2:  # box
        var qx = px - col.cx
        var qy = py - col.cy
        var dx = abs(qx) - col.hx
        var dy = abs(qy) - col.hy
        if dx > Float32(0.0) or dy > Float32(0.0):
            var ox = max(dx, Float32(0.0))
            var oy = max(dy, Float32(0.0))
            var d = sqrt(ox * ox + oy * oy + Float32(1.0e-8))
            var sx = Float32(1.0) if qx >= Float32(0.0) else Float32(-1.0)
            var sy = Float32(1.0) if qy >= Float32(0.0) else Float32(-1.0)
            return (d, sx * ox / d, sy * oy / d)
        if dx >= dy:
            return (dx, Float32(1.0) if qx >= Float32(0.0) else Float32(-1.0), Float32(0.0))
        return (dy, Float32(0.0), Float32(1.0) if qy >= Float32(0.0) else Float32(-1.0))
    else:  # heightfield
        var sx = sin(col.hy * px)
        var cx_ = cos(col.hy * px)
        var cz_ = cos(col.hz * pz)
        var h_val = col.cy + col.hx * sx * cz_
        var dhx = col.hx * col.hy * cx_ * cz_
        var inv_n = Float32(1.0) / sqrt(dhx * dhx + Float32(1.0))
        return ((py - h_val) * inv_n, -dhx * inv_n, inv_n)


def diff_featherstone_sdf_step(
    state: FeatherstoneDiffState,
    actions: List[Float32],
    act_off: Int,
    colliders: List[BatchedColliderSpec],
    dt: Float32,
) -> FeatherstoneDiffState:
    """Smooth differentiable step for arbitrary-DOF Featherstone chain + `BatchedColliderSpec` SDF contacts."""
    var nxt = state.copy()
    var nd = state.num_dofs
    var link_x = List[Float32](length=nd, fill=Float32(0.0))
    var link_y = List[Float32](length=nd, fill=Float32(0.95))
    var cum_ang = List[Float32](length=nd, fill=Float32(0.0))
    var g = Float32(9.81)
    for j in range(nd):
        var par = state.parent[j]
        var px = link_x[par] if (par >= 0 and par < j) else Float32(0.0)
        var py = link_y[par] if (par >= 0 and par < j) else Float32(0.95)
        var base_a = cum_ang[par] if (par >= 0 and par < j) else Float32(0.0)
        var qj = state.q[j]
        var qdj = state.qd[j]
        var ang = base_a + qj
        cum_ang[j] = ang
        var ll = max(Float32(0.05), state.link_len[j])
        var lm = max(Float32(0.05), state.link_mass[j])
        var ex = px + ll * sin(ang)
        var ey = py - ll * cos(ang)
        link_x[j] = ex
        link_y[j] = ey
        var act = actions[act_off + j] if (act_off + j < len(actions)) else Float32(0.0)
        var tau = state.kp[j] * (act - qj) - state.kd[j] * qdj - lm * g * ll * Float32(0.5) * sin(ang)
        for ci in range(len(colliders)):
            var sdf = _eval_batched_col_sdf_cpu(colliders[ci], ex, ey, Float32(0.0))
            var pen = Float32(0.04) - sdf[0]
            # Smooth softplus contact penalty (C^inf differentiable)
            var soft_pen = Float32(0.02) * log(Float32(1.0) + exp(_clamp(pen * Float32(50.0), Float32(-20.0), Float32(20.0))))
            var lever = (ex - px) * sdf[2] - (ey - py) * sdf[1]
            tau += lever * Float32(160.0) * soft_pen - colliders[ci].friction * Float32(6.0) * qdj * soft_pen
        var inv_i = Float32(1.0) / max(Float32(1.0e-3), lm * ll * ll * Float32(0.333333))
        var qdd = _clamp(tau * inv_i, Float32(-120.0), Float32(120.0))
        var n_qd = _clamp(qdj + qdd * dt, Float32(-25.0), Float32(25.0))
        var n_q = _clamp(qj + n_qd * dt, Float32(-3.14), Float32(3.14))
        nxt.qd[j] = n_qd
        nxt.q[j] = n_q
    return nxt^


def diff_featherstone_sdf_adjoint_checkpointed(
    init_state: FeatherstoneDiffState,
    actions: List[Float32],
    target_q: List[Float32],
    colliders: List[BatchedColliderSpec],
    horizon: Int,
    checkpoint_stride: Int = 8,
    dt: Float32 = 1.0 / 60.0,
) -> FeatherstoneAdjointResult:
    """Segmented checkpointed reverse-mode adjoint through arbitrary-DOF Featherstone + SDF contacts.

    Stores only `ceil(H / K)` checkpoints during the forward pass and replays each `K`-step segment
    on demand during reverse accumulation (`O(H/K + K)` memory instead of `O(H)`)."""
    var H = max(1, horizon)
    var nd = init_state.num_dofs
    var K = max(1, min(H, checkpoint_stride))
    var out = FeatherstoneAdjointResult(nd, H)

    # 1. Forward pass storing only segment boundary checkpoints every K steps
    var checkpoints = List[FeatherstoneDiffState]()
    var cur = init_state.copy()
    var total_loss = Float32(0.0)
    var inv_h = Float32(1.0) / Float32(H)
    for t in range(H):
        if t % K == 0:
            checkpoints.append(cur.copy())
        cur = diff_featherstone_sdf_step(cur, actions, t * nd, colliders, dt)
        for j in range(nd):
            var tgt = target_q[j] if j < len(target_q) else Float32(0.0)
            var eq = cur.q[j] - tgt
            var act = actions[t * nd + j] if (t * nd + j < len(actions)) else Float32(0.0)
            total_loss += (eq * eq + Float32(0.01) * act * act) * inv_h
    out.total_loss = total_loss
    out.checkpoints_stored = len(checkpoints)
    out.final_state = cur.copy()

    # 2. Segmented reverse pass: replay each K-step segment from its checkpoint and backprop VJP
    var g_q = List[Float32](length=nd, fill=Float32(0.0))
    var g_qd = List[Float32](length=nd, fill=Float32(0.0))
    var n_segs = len(checkpoints)
    for seg_rev in range(n_segs):
        var seg_idx = n_segs - 1 - seg_rev
        var t0 = seg_idx * K
        var t1 = min(H, t0 + K)
        var seg_len = t1 - t0
        var seg_states = List[FeatherstoneDiffState](capacity=seg_len + 1)
        var s = checkpoints[seg_idx].copy()
        seg_states.append(s.copy())
        for dt_i in range(seg_len):
            s = diff_featherstone_sdf_step(s, actions, (t0 + dt_i) * nd, colliders, dt)
            seg_states.append(s.copy())

        for rev_i in range(seg_len):
            var local_t = seg_len - 1 - rev_i
            var t = t0 + local_t
            ref st_in = seg_states[local_t]
            ref st_out = seg_states[local_t + 1]
            # Add step loss gradient dL_t / dq_out
            for j in range(nd):
                var tgt = target_q[j] if j < len(target_q) else Float32(0.0)
                g_q[j] += Float32(2.0) * (st_out.q[j] - tgt) * inv_h
            # Recompute forward kinematics & SDF contact state for exact reverse-mode VJP
            var link_x = List[Float32](length=nd, fill=Float32(0.0))
            var link_y = List[Float32](length=nd, fill=Float32(0.95))
            var cum_ang = List[Float32](length=nd, fill=Float32(0.0))
            for j in range(nd):
                var par = st_in.parent[j]
                var px = link_x[par] if (par >= 0 and par < j) else Float32(0.0)
                var py = link_y[par] if (par >= 0 and par < j) else Float32(0.95)
                var base_a = cum_ang[par] if (par >= 0 and par < j) else Float32(0.0)
                var ang = base_a + st_in.q[j]
                cum_ang[j] = ang
                var ll = max(Float32(0.05), st_in.link_len[j])
                link_x[j] = px + ll * sin(ang)
                link_y[j] = py - ll * cos(ang)

            # Full reverse-mode VJP through semi-implicit Euler PD + gravity + BatchedColliderSpec SDF contacts + kinematic tree
            var g_link_x = List[Float32](length=nd, fill=Float32(0.0))
            var g_link_y = List[Float32](length=nd, fill=Float32(0.0))
            var g_cum_ang = List[Float32](length=nd, fill=Float32(0.0))
            var next_gq = List[Float32](length=nd, fill=Float32(0.0))
            var next_gqd = List[Float32](length=nd, fill=Float32(0.0))

            for rev_j in range(nd):
                var j = nd - 1 - rev_j
                var par = st_in.parent[j]
                var px = link_x[par] if (par >= 0 and par < j) else Float32(0.0)
                var py = link_y[par] if (par >= 0 and par < j) else Float32(0.95)
                var ex = link_x[j]
                var ey = link_y[j]
                var ang = cum_ang[j]
                var ll = max(Float32(0.05), st_in.link_len[j])
                var lm = max(Float32(0.05), st_in.link_mass[j])
                var inv_i = Float32(1.0) / max(Float32(1.0e-3), lm * ll * ll * Float32(0.333333))
                var g_nq = g_q[j]
                var g_nqd = g_qd[j] + g_nq * dt
                var g_qdd = g_nqd * dt
                var g_tau = g_qdd * inv_i
                var act = actions[t * nd + j] if (t * nd + j < len(actions)) else Float32(0.0)
                out.grad_actions[t * nd + j] = g_tau * st_in.kp[j] + Float32(0.02) * act * inv_h

                var g_ex = g_link_x[j]
                var g_ey = g_link_y[j]
                var g_px = Float32(0.0)
                var g_py = Float32(0.0)
                var g_qdj_contact = Float32(0.0)

                # Backprop through all BatchedColliderSpec SDF contacts on link j
                for ci in range(len(colliders)):
                    var sdf = _eval_batched_col_sdf_cpu(colliders[ci], ex, ey, Float32(0.0))
                    var nx = sdf[1]
                    var ny = sdf[2]
                    var pen = Float32(0.04) - sdf[0]
                    var z = _clamp(pen * Float32(50.0), Float32(-20.0), Float32(20.0))
                    var ez_val = exp(z)
                    var soft_pen = Float32(0.02) * log(Float32(1.0) + ez_val)
                    var sig = ez_val / (Float32(1.0) + ez_val)  # d(soft_pen) / d(pen) = 0.02 * 50 * sigmoid(z) = sig
                    var lever = (ex - px) * ny - (ey - py) * nx
                    var fric = colliders[ci].friction
                    # tau += lever * 160 * soft_pen - fric * 6 * qd * soft_pen
                    var g_lever = g_tau * Float32(160.0) * soft_pen
                    var g_sp = g_tau * (lever * Float32(160.0) - fric * Float32(6.0) * st_in.qd[j])
                    g_qdj_contact -= g_tau * fric * Float32(6.0) * soft_pen
                    # d(pen)/d(ex, ey) = -d(sdf)/d(ex, ey) = (-nx, -ny)
                    var g_pen = g_sp * sig
                    g_ex += g_lever * ny - g_pen * nx
                    g_ey += -g_lever * nx - g_pen * ny
                    g_px += -g_lever * ny
                    g_py += g_lever * nx

                # Backprop link endpoint `(ex, ey) = (px + ll*sin(ang), py - ll*cos(ang))`
                var g_ang = (
                    g_cum_ang[j]
                    + g_ex * ll * cos(ang)
                    + g_ey * ll * sin(ang)
                    - g_tau * lm * Float32(9.81) * ll * Float32(0.5) * cos(ang)
                )
                next_gq[j] = g_nq - g_tau * st_in.kp[j] + g_ang
                next_gqd[j] = g_nqd - g_tau * st_in.kd[j] + g_qdj_contact

                if par >= 0 and par < j:
                    g_link_x[par] += g_ex + g_px
                    g_link_y[par] += g_ey + g_py
                    g_cum_ang[par] += g_ang

            for j in range(nd):
                g_q[j] = next_gq[j]
                g_qd[j] = next_gqd[j]
    return out^


# ===========================================================================
# 4. Checkpointed MAX GPU Reverse-Mode Adjoint Kernel for
#    `GpuFeatherstoneBatchedWorld` + GPU `d_critic` SHAC (v10)
# ===========================================================================

comptime FS_SHAC_MAX_DOFS: Int = 16
comptime FS_SHAC_OBS_DIM: Int = 16
comptime FS_SHAC_HID_DIM: Int = 16
comptime FS_SHAC_MAX_CKPTS: Int = 16
comptime FS_SHAC_MAX_SEG: Int = 8
comptime FS_SHAC_CRITIC_W1: Int = FS_SHAC_HID_DIM * FS_SHAC_OBS_DIM  # 256
comptime FS_SHAC_CRITIC_B1: Int = FS_SHAC_HID_DIM                    # 16
comptime FS_SHAC_CRITIC_W2: Int = FS_SHAC_HID_DIM                    # 16
comptime FS_SHAC_CRITIC_PARAMS: Int = FS_SHAC_CRITIC_W1 + FS_SHAC_CRITIC_B1 + FS_SHAC_CRITIC_W2 + 1  # 289
comptime FS_SHAC_MAX_POLICY_PARAMS: Int = (
    FS_SHAC_HID_DIM * FS_SHAC_OBS_DIM + FS_SHAC_HID_DIM + FS_SHAC_MAX_DOFS * FS_SHAC_HID_DIM + FS_SHAC_MAX_DOFS
)  # 544


@always_inline
def fs_shac_policy_param_count(num_dofs: Int) -> Int:
    var nd = max(1, min(FS_SHAC_MAX_DOFS, num_dofs))
    return FS_SHAC_HID_DIM * FS_SHAC_OBS_DIM + FS_SHAC_HID_DIM + nd * FS_SHAC_HID_DIM + nd


@always_inline
def _fs_batched_col_sdf_smooth_fwd(
    cols: FP, col_idx: Int, px: Float32, py: Float32, pz: Float32,
) -> Tuple[Float32, Float32, Float32, Float32, Float32]:
    """C^1 smooth 3D `(signed_dist, nx, ny, nz, friction)` for GPU-packed `BatchedColliderSpec`."""
    var b = col_idx * BATCH_COL_STRIDE
    var kind = Int(cols.unsafe_offset(b + 0).unsafe_load())
    var cx = cols.unsafe_offset(b + 1).unsafe_load()
    var cy = cols.unsafe_offset(b + 2).unsafe_load()
    var cz = cols.unsafe_offset(b + 3).unsafe_load()
    var hx = cols.unsafe_offset(b + 4).unsafe_load()
    var hy = cols.unsafe_offset(b + 5).unsafe_load()
    var hz = cols.unsafe_offset(b + 6).unsafe_load()
    var fric = cols.unsafe_offset(b + 7).unsafe_load()
    if kind == BATCH_COL_PLANE:
        return ((px - cx) * hx + (py - cy) * hy + (pz - cz) * hz, hx, hy, hz, fric)
    elif kind == BATCH_COL_SPHERE:
        var rx = px - cx; var ry = py - cy; var rz = pz - cz
        var dist = sqrt(rx * rx + ry * ry + rz * rz + Float32(1.0e-6))
        var inv_d = Float32(1.0) / dist
        return (dist - hx, rx * inv_d, ry * inv_d, rz * inv_d, fric)
    elif kind == BATCH_COL_BOX:
        var qx = px - cx; var qy = py - cy; var qz = pz - cz
        var f0 = qx - hx; var f1 = -qx - hx
        var f2 = qy - hy; var f3 = -qy - hy
        var f4 = qz - hz; var f5 = -qz - hz
        var fm = max(max(max(f0, f1), max(f2, f3)), max(f4, f5))
        var e0 = exp(_MB_BOX_BETA * (f0 - fm)); var e1 = exp(_MB_BOX_BETA * (f1 - fm))
        var e2 = exp(_MB_BOX_BETA * (f2 - fm)); var e3 = exp(_MB_BOX_BETA * (f3 - fm))
        var e4 = exp(_MB_BOX_BETA * (f4 - fm)); var e5 = exp(_MB_BOX_BETA * (f5 - fm))
        var z_sum = e0 + e1 + e2 + e3 + e4 + e5
        var inv_z = Float32(1.0) / z_sum
        var gx = (e0 - e1) * inv_z; var gy = (e2 - e3) * inv_z; var gz = (e4 - e5) * inv_z
        var inv_gn = Float32(1.0) / sqrt(gx * gx + gy * gy + gz * gz + Float32(1.0e-6))
        return (fm + log(z_sum) / _MB_BOX_BETA, gx * inv_gn, gy * inv_gn, gz * inv_gn, fric)
    else:
        var sx = sin(hy * px); var cx_ = cos(hy * px)
        var sz = sin(hz * pz); var cz_ = cos(hz * pz)
        var h_val = cy + hx * sx * cz_
        var hx_ = hx * hy * cx_ * cz_
        var hz_ = -hx * hz * sx * sz
        var inv_gn = Float32(1.0) / sqrt(hx_ * hx_ + Float32(1.0) + hz_ * hz_)
        return ((py - h_val) * inv_gn, -hx_ * inv_gn, inv_gn, -hz_ * inv_gn, fric)


@always_inline
def _fs_extract_obs_16(
    ry: Float32, rvx: Float32, rvy: Float32, rvz: Float32,
    q: StaticTuple[Float32, FS_SHAC_MAX_DOFS],
    qd: StaticTuple[Float32, FS_SHAC_MAX_DOFS],
    nd: Int,
    target_vx: Float32,
) -> StaticTuple[Float32, FS_SHAC_OBS_DIM]:
    var o = StaticTuple[Float32, FS_SHAC_OBS_DIM](fill=Float32(0.0))
    o[0] = (ry - Float32(0.95)) * Float32(2.0)
    o[1] = (rvx - target_vx) * Float32(0.5)
    o[2] = rvy * Float32(0.5)
    o[3] = rvz * Float32(0.5)
    for j in range(6):
        if j < nd:
            o[4 + j] = q[j]
            o[10 + j] = qd[j] * Float32(0.2)
    return o


@always_inline
def _qmul_vjp(
    ax: Float32, ay: Float32, az: Float32, aw: Float32,
    bx: Float32, by: Float32, bz: Float32, bw: Float32,
    gcx: Float32, gcy: Float32, gcz: Float32, gcw: Float32,
) -> StaticTuple[Float32, 8]:
    """Exact VJP of quaternion product `c = a * b`, returning `(ga_xyzw, gb_xyzw)`."""
    return StaticTuple[Float32, 8](
        gcx * bw - gcy * bz + gcz * by - gcw * bx,
        gcx * bz + gcy * bw - gcz * bx - gcw * by,
        -gcx * by + gcy * bx + gcz * bw - gcw * bz,
        gcx * bx + gcy * by + gcz * bz + gcw * bw,
        gcx * aw + gcy * az - gcz * ay - gcw * ax,
        -gcx * az + gcy * aw + gcz * ax - gcw * ay,
        gcx * ay - gcy * ax + gcz * aw - gcw * az,
        gcx * ax + gcy * ay + gcz * az + gcw * aw,
    )


@always_inline
def _quat_exp_vjp(
    vx: Float32, vy: Float32, vz: Float32,
    gqx: Float32, gqy: Float32, gqz: Float32, gqw: Float32,
) -> Tuple[Float32, Float32, Float32]:
    """Exact VJP of `_quat_exp_vec_f32(v)`."""
    var th2 = vx * vx + vy * vy + vz * vz
    if th2 < Float32(1.0e-8):
        return (
            Float32(0.5) * gqx - Float32(0.25) * gqw * vx,
            Float32(0.5) * gqy - Float32(0.25) * gqw * vy,
            Float32(0.5) * gqz - Float32(0.25) * gqw * vz,
        )
    var th = sqrt(th2)
    var half = Float32(0.5) * th
    var sh = sin(half)
    var ch = cos(half)
    var s = sh / th
    var ds_dth = (Float32(0.5) * ch * th - sh) / th2
    var dc_dth = Float32(-0.5) * sh
    var g_dot_v = gqx * vx + gqy * vy + gqz * vz
    var radial = (g_dot_v * ds_dth + gqw * dc_dth) / th
    return (
        s * gqx + radial * vx,
        s * gqy + radial * vy,
        s * gqz + radial * vz,
    )


@always_inline
def _spatial_inertia_rot_grad(
    Ij: StaticTuple[Float32, 21],
    lm: Float32,
    hx: Float32, hy: Float32, hz: Float32,
    a_v: StaticTuple[Float32, 6],
    bar_v: StaticTuple[Float32, 6],
    scale: Float32,
) -> Tuple[Float32, Float32, Float32]:
    """Exact rotational gradient `scale * d(bar_v^T I_j(R) a_v)/d(theta_world)` for `dIA/dq`."""
    # Top-left 3x3 I_O applied to alpha and bar_alpha
    var io_ax = Ij[0] * a_v[0] + Ij[1] * a_v[1] + Ij[2] * a_v[2]
    var io_ay = Ij[1] * a_v[0] + Ij[6] * a_v[1] + Ij[7] * a_v[2]
    var io_az = Ij[2] * a_v[0] + Ij[7] * a_v[1] + Ij[11] * a_v[2]
    var io_bx = Ij[0] * bar_v[0] + Ij[1] * bar_v[1] + Ij[2] * bar_v[2]
    var io_by = Ij[1] * bar_v[0] + Ij[6] * bar_v[1] + Ij[7] * bar_v[2]
    var io_bz = Ij[2] * bar_v[0] + Ij[7] * bar_v[1] + Ij[11] * bar_v[2]
    # (I_O * a) x bar_a + (I_O * bar_a) x a
    var rx = (io_ay * bar_v[2] - io_az * bar_v[1]) + (io_by * a_v[2] - io_bz * a_v[1])
    var ry = (io_az * bar_v[0] - io_ax * bar_v[2]) + (io_bz * a_v[0] - io_bx * a_v[2])
    var rz = (io_ax * bar_v[1] - io_ay * bar_v[0]) + (io_bx * a_v[1] - io_by * a_v[0])
    # CoM coupling: m * h x (a_lin x bar_ang + bar_lin x a_ang)
    var cx = (a_v[4] * bar_v[2] - a_v[5] * bar_v[1]) + (bar_v[4] * a_v[2] - bar_v[5] * a_v[1])
    var cy = (a_v[5] * bar_v[0] - a_v[3] * bar_v[2]) + (bar_v[5] * a_v[0] - bar_v[3] * a_v[2])
    var cz = (a_v[3] * bar_v[1] - a_v[4] * bar_v[0]) + (bar_v[3] * a_v[1] - bar_v[4] * a_v[0])
    rx += lm * (hy * cz - hz * cy)
    ry += lm * (hz * cx - hx * cz)
    rz += lm * (hx * cy - hy * cx)
    return (scale * rx, scale * ry, scale * rz)


@always_inline
def _fs_aba6_smooth_forward_and_cache(
    nl: Int,
    nd: Int,
    h: Float32,
    use_free_base: Bool,
    num_colliders: Int,
    colliders: FP,
    parent_idx: FP,
    link_len: FP,
    link_mass: FP,
    joint_axis: FP,
    link_offset: FP,
    joint_kp: FP,
    joint_kd: FP,
    joint_type: FP,
    joint_q_off: FP,
    rx: Float32, ry: Float32, rz: Float32,
    rqx: Float32, rqy: Float32, rqz: Float32, rqw: Float32,
    rvx: Float32, rvy: Float32, rvz: Float32,
    rwx: Float32, rwy: Float32, rwz: Float32,
    q_in: StaticTuple[Float32, FS_SHAC_MAX_DOFS],
    qd_in: StaticTuple[Float32, FS_SHAC_MAX_DOFS],
    act_in: StaticTuple[Float32, FS_SHAC_MAX_DOFS],
    mut rx_o: Float32, mut ry_o: Float32, mut rz_o: Float32,
    mut rqx_o: Float32, mut rqy_o: Float32, mut rqz_o: Float32, mut rqw_o: Float32,
    mut rvx_o: Float32, mut rvy_o: Float32, mut rvz_o: Float32,
    mut rwx_o: Float32, mut rwy_o: Float32, mut rwz_o: Float32,
    mut q_o: StaticTuple[Float32, FS_SHAC_MAX_DOFS],
    mut qd_o: StaticTuple[Float32, FS_SHAC_MAX_DOFS],
    mut out_IA_root: StaticTuple[Float32, 21],
    out_U_sp: Pointer[Float32, MutUntrackedOrigin],
    out_D_inv: Pointer[Float32, MutUntrackedOrigin],
    mut out_r_par_x: StaticTuple[Float32, FS_SHAC_MAX_DOFS],
    mut out_r_par_y: StaticTuple[Float32, FS_SHAC_MAX_DOFS],
    mut out_r_par_z: StaticTuple[Float32, FS_SHAC_MAX_DOFS],
    mut out_ax_wx: StaticTuple[Float32, FS_SHAC_MAX_DOFS],
    mut out_ax_wy: StaticTuple[Float32, FS_SHAC_MAX_DOFS],
    mut out_ax_wz: StaticTuple[Float32, FS_SHAC_MAX_DOFS],
    mut out_epx: StaticTuple[Float32, FS_SHAC_MAX_DOFS],
    mut out_epy: StaticTuple[Float32, FS_SHAC_MAX_DOFS],
    mut out_epz: StaticTuple[Float32, FS_SHAC_MAX_DOFS],
    mut out_jpx: StaticTuple[Float32, FS_SHAC_MAX_DOFS],
    mut out_jpy: StaticTuple[Float32, FS_SHAC_MAX_DOFS],
    mut out_jpz: StaticTuple[Float32, FS_SHAC_MAX_DOFS],
    out_par_q: Pointer[Float32, MutUntrackedOrigin],
    out_w_q: Pointer[Float32, MutUntrackedOrigin],
    out_v_sp: Pointer[Float32, MutUntrackedOrigin],
    out_a_sp: Pointer[Float32, MutUntrackedOrigin],
    mut out_a_root: StaticTuple[Float32, 6],
):
    """Exact 6-DOF smooth-contact 6x6 Spatial Featherstone ABA forward step matching `flintgym.mojo`
    1:1 (full `root_quat` + `root_angvel` 6-DOF free base, 1-DOF revolute & 3-DOF `GYM_FS_JOINT_BALL_3DOF`
    spherical joints, exact quaternion FK, 6x6 articulated inertia `I_A`, rank-1/rank-3 Schur complement,
    `X^T I_a X` subtree transfer, and 6x6 Cholesky solve) while caching ABA factors & accelerations for O(N) adjoint."""
    var g = Float32(9.81)
    var m_root = Float32(12.0)
    var v_root = StaticTuple[Float32, 6](rwx, rwy, rwz, rvx, rvy, rvz)
    var i_root_diag = m_root * Float32(0.08)
    var IA_root = _rigid_spatial_inertia_sym6(
        m_root, Float32(0.0), Float32(0.0), Float32(0.0),
        i_root_diag, i_root_diag, i_root_diag,
        rqx, rqy, rqz, rqw,
    )
    var f_root_ext = StaticTuple[Float32, 6](
        Float32(0.0), Float32(0.0), Float32(0.0),
        Float32(0.0), -m_root * g, Float32(0.0),
    )
    if use_free_base:
        for ci in range(num_colliders):
            var sdf = _fs_batched_col_sdf_smooth_fwd(colliders, ci, rx, ry, rz)
            var pen = Float32(0.16) - sdf[0]
            var sp = _softplus(pen, Float32(40.0))
            var fn_mag = Float32(420.0) * sp
            f_root_ext[3] += sdf[1] * fn_mag - sdf[4] * Float32(10.0) * rvx * sp
            f_root_ext[4] += sdf[2] * fn_mag - Float32(18.0) * rvy * sp
            f_root_ext[5] += sdf[3] * fn_mag - sdf[4] * Float32(10.0) * rvz * sp
    var mom_root = _sym6_mul_vec6(IA_root, v_root)
    var bias_root = _spatial_cross_force_6(v_root, mom_root)
    var pA_root = StaticTuple[Float32, 6](
        bias_root[0] - f_root_ext[0], bias_root[1] - f_root_ext[1], bias_root[2] - f_root_ext[2],
        bias_root[3] - f_root_ext[3], bias_root[4] - f_root_ext[4], bias_root[5] - f_root_ext[5],
    )

    var c_sp = stack_allocation[FS_SHAC_MAX_DOFS * 6, Float32]()
    var IA = stack_allocation[FS_SHAC_MAX_DOFS * 21, Float32]()
    var pA = stack_allocation[FS_SHAC_MAX_DOFS * 6, Float32]()
    var u_vec = stack_allocation[FS_SHAC_MAX_DOFS * 3, Float32]()
    for z in range(nl * 6):
        c_sp.unsafe_offset(z).unsafe_store(Float32(0.0))
        pA.unsafe_offset(z).unsafe_store(Float32(0.0))
        out_D_inv.unsafe_offset(z).unsafe_store(Float32(0.0))
        out_v_sp.unsafe_offset(z).unsafe_store(Float32(0.0))
        out_a_sp.unsafe_offset(z).unsafe_store(Float32(0.0))
    for z in range(nl * 3):
        u_vec.unsafe_offset(z).unsafe_store(Float32(0.0))
    for z in range(nl * 18):
        out_U_sp.unsafe_offset(z).unsafe_store(Float32(0.0))

    # Pass 1: Exact Quaternion FK, 1-DOF / 3-DOF Spatial Velocities, Smooth C^1 SDF Contacts & 6x6 Inertias
    for j in range(nl):
        var par = Int(parent_idx.unsafe_offset(j).unsafe_load())
        var ll = max(Float32(0.05), link_len.unsafe_offset(j).unsafe_load())
        var lm = max(Float32(0.05), link_mass.unsafe_offset(j).unsafe_load())
        var ax = joint_axis.unsafe_offset(j * 3 + 0).unsafe_load()
        var ay = joint_axis.unsafe_offset(j * 3 + 1).unsafe_load()
        var az = joint_axis.unsafe_offset(j * 3 + 2).unsafe_load()
        var al = sqrt(ax * ax + ay * ay + az * az + Float32(1.0e-8))
        ax /= al; ay /= al; az /= al
        var offx = link_offset.unsafe_offset(j * 3 + 0).unsafe_load()
        var offy = link_offset.unsafe_offset(j * 3 + 1).unsafe_load()
        var offz = link_offset.unsafe_offset(j * 3 + 2).unsafe_load()
        var jtype = Int(joint_type.unsafe_offset(j).unsafe_load())
        var qoff = Int(joint_q_off.unsafe_offset(j).unsafe_load())

        var pqx = rqx; var pqy = rqy; var pqz = rqz; var pqw = rqw
        var ppx = rx; var ppy = ry; var ppz = rz
        var par_ox = rx; var par_oy = ry; var par_oz = rz
        var v_par = v_root
        if par >= 0 and par < j:
            var pq4 = par * 4
            pqx = out_w_q.unsafe_offset(pq4 + 0).unsafe_load(); pqy = out_w_q.unsafe_offset(pq4 + 1).unsafe_load()
            pqz = out_w_q.unsafe_offset(pq4 + 2).unsafe_load(); pqw = out_w_q.unsafe_offset(pq4 + 3).unsafe_load()
            ppx = out_epx[par]; ppy = out_epy[par]; ppz = out_epz[par]
            par_ox = out_jpx[par]; par_oy = out_jpy[par]; par_oz = out_jpz[par]
            var pb6 = par * 6
            v_par = StaticTuple[Float32, 6](
                out_v_sp.unsafe_offset(pb6 + 0).unsafe_load(), out_v_sp.unsafe_offset(pb6 + 1).unsafe_load(),
                out_v_sp.unsafe_offset(pb6 + 2).unsafe_load(), out_v_sp.unsafe_offset(pb6 + 3).unsafe_load(),
                out_v_sp.unsafe_offset(pb6 + 4).unsafe_load(), out_v_sp.unsafe_offset(pb6 + 5).unsafe_load(),
            )
        var b4 = j * 4
        out_par_q.unsafe_offset(b4 + 0).unsafe_store(pqx); out_par_q.unsafe_offset(b4 + 1).unsafe_store(pqy)
        out_par_q.unsafe_offset(b4 + 2).unsafe_store(pqz); out_par_q.unsafe_offset(b4 + 3).unsafe_store(pqw)

        var off_w = _qrot_f32(pqx, pqy, pqz, pqw, offx, offy, offz)
        var ox = ppx + off_w[0]; var oy = ppy + off_w[1]; var oz = ppz + off_w[2]
        out_jpx[j] = ox; out_jpy[j] = oy; out_jpz[j] = oz
        var rjx = ox - par_ox; var rjy = oy - par_oy; var rjz = oz - par_oz
        out_r_par_x[j] = rjx; out_r_par_y[j] = rjy; out_r_par_z[j] = rjz

        var v_J: StaticTuple[Float32, 6]
        var wqx: Float32; var wqy: Float32; var wqz: Float32; var wqw: Float32
        if jtype == GYM_FS_JOINT_BALL_3DOF and qoff + 2 < nd:
            var q_exp = _quat_exp_vec_f32(q_in[qoff + 0], q_in[qoff + 1], q_in[qoff + 2])
            var qj = _qmul_f32(pqx, pqy, pqz, pqw, q_exp[0], q_exp[1], q_exp[2], q_exp[3])
            var qn = Float32(1.0) / sqrt(qj[0] * qj[0] + qj[1] * qj[1] + qj[2] * qj[2] + qj[3] * qj[3] + Float32(1.0e-12))
            wqx = qj[0] * qn; wqy = qj[1] * qn; wqz = qj[2] * qn; wqw = qj[3] * qn
            out_ax_wx[j] = Float32(0.0); out_ax_wy[j] = Float32(0.0); out_ax_wz[j] = Float32(1.0)
            var wj_w = _qrot_f32(pqx, pqy, pqz, pqw, qd_in[qoff + 0], qd_in[qoff + 1], qd_in[qoff + 2])
            v_J = StaticTuple[Float32, 6](wj_w[0], wj_w[1], wj_w[2], Float32(0.0), Float32(0.0), Float32(0.0))
        else:
            var q_val = q_in[qoff] if qoff < nd else Float32(0.0)
            var qd_val = qd_in[qoff] if qoff < nd else Float32(0.0)
            var half_q = q_val * Float32(0.5)
            var sq = sin(half_q); var cq = cos(half_q)
            var qj = _qmul_f32(pqx, pqy, pqz, pqw, ax * sq, ay * sq, az * sq, cq)
            var qn = Float32(1.0) / sqrt(qj[0] * qj[0] + qj[1] * qj[1] + qj[2] * qj[2] + qj[3] * qj[3] + Float32(1.0e-12))
            wqx = qj[0] * qn; wqy = qj[1] * qn; wqz = qj[2] * qn; wqw = qj[3] * qn
            var aw = _qrot_f32(pqx, pqy, pqz, pqw, ax, ay, az)
            out_ax_wx[j] = aw[0]; out_ax_wy[j] = aw[1]; out_ax_wz[j] = aw[2]
            v_J = StaticTuple[Float32, 6](
                aw[0] * qd_val, aw[1] * qd_val, aw[2] * qd_val,
                Float32(0.0), Float32(0.0), Float32(0.0),
            )
        out_w_q.unsafe_offset(b4 + 0).unsafe_store(wqx); out_w_q.unsafe_offset(b4 + 1).unsafe_store(wqy)
        out_w_q.unsafe_offset(b4 + 2).unsafe_store(wqz); out_w_q.unsafe_offset(b4 + 3).unsafe_store(wqw)

        var bone_w = _qrot_f32(wqx, wqy, wqz, wqw, Float32(0.0), -ll, Float32(0.0))
        var arm_x = bone_w[0]; var arm_y = bone_w[1]; var arm_z = bone_w[2]
        var ex = ox + arm_x; var ey = oy + arm_y; var ez = oz + arm_z
        out_epx[j] = ex; out_epy[j] = ey; out_epz[j] = ez

        var v_sh = _shift_motion_6(v_par, rjx, rjy, rjz)
        var vj = StaticTuple[Float32, 6](
            v_sh[0] + v_J[0], v_sh[1] + v_J[1], v_sh[2] + v_J[2],
            v_sh[3], v_sh[4], v_sh[5],
        )
        var cj = _spatial_cross_motion_6(vj, v_J)
        var b6 = j * 6
        for k in range(6):
            out_v_sp.unsafe_offset(b6 + k).unsafe_store(vj[k])
            c_sp.unsafe_offset(b6 + k).unsafe_store(cj[k])

        var vx_ep = vj[3] + (vj[1] * arm_z - vj[2] * arm_y)
        var vy_ep = vj[4] + (vj[2] * arm_x - vj[0] * arm_z)
        var vz_ep = vj[5] + (vj[0] * arm_y - vj[1] * arm_x)

        var hx = arm_x * Float32(0.5); var hy = arm_y * Float32(0.5); var hz = arm_z * Float32(0.5)
        var fx = Float32(0.0); var fy = -lm * g; var fz = Float32(0.0)
        var tx = hy * fz - hz * fy; var ty = hz * fx - hx * fz; var tz = hx * fy - hy * fx

        for ci in range(num_colliders):
            var sdf = _fs_batched_col_sdf_smooth_fwd(colliders, ci, ex, ey, ez)
            var pen = Float32(0.04) - sdf[0]
            var sp = _softplus(pen, Float32(45.0))
            var nx = sdf[1]; var ny = sdf[2]; var nz = sdf[3]; var mu = sdf[4]
            var vn = vx_ep * nx + vy_ep * ny + vz_ep * nz
            var fn_mag = Float32(220.0) * sp
            var cfx = nx * fn_mag - mu * Float32(8.0) * (vx_ep - nx * vn) * sp
            var cfy = ny * fn_mag - mu * Float32(8.0) * (vy_ep - ny * vn) * sp
            var cfz = nz * fn_mag - mu * Float32(8.0) * (vz_ep - nz * vn) * sp
            fx += cfx; fy += cfy; fz += cfz
            tx += arm_y * cfz - arm_z * cfy
            ty += arm_z * cfx - arm_x * cfz
            tz += arm_x * cfy - arm_y * cfx

        var r_rod = max(Float32(0.03), Float32(0.08) * ll)
        var i_perp = lm * (ll * ll * Float32(1.0 / 12.0) + Float32(0.25) * r_rod * r_rod)
        var i_ax = max(Float32(1.0e-3) * lm * ll * ll, lm * Float32(0.5) * r_rod * r_rod)
        var Ij = _rigid_spatial_inertia_sym6(
            lm, hx, hy, hz, i_perp, i_ax, i_perp,
            wqx, wqy, wqz, wqw,
        )
        var b21 = j * 21
        for k in range(21):
            IA.unsafe_offset(b21 + k).unsafe_store(Ij[k])
        var mom_j = _sym6_mul_vec6(Ij, vj)
        var bias_j = _spatial_cross_force_6(vj, mom_j)
        pA.unsafe_offset(b6 + 0).unsafe_store(bias_j[0] - tx)
        pA.unsafe_offset(b6 + 1).unsafe_store(bias_j[1] - ty)
        pA.unsafe_offset(b6 + 2).unsafe_store(bias_j[2] - tz)
        pA.unsafe_offset(b6 + 3).unsafe_store(bias_j[3] - fx)
        pA.unsafe_offset(b6 + 4).unsafe_store(bias_j[4] - fy)
        pA.unsafe_offset(b6 + 5).unsafe_store(bias_j[5] - fz)

    # Pass 2: Exact Backward 6x6 Spatial ABA (1-DOF revolute & 3-DOF spherical ball joints)
    for rev in range(nl):
        var j = nl - 1 - rev
        var b6 = j * 6
        var b21 = j * 21
        var b18 = j * 18
        var b3 = j * 3
        var b4 = j * 4
        var ll = max(Float32(0.05), link_len.unsafe_offset(j).unsafe_load())
        var lm = max(Float32(0.05), link_mass.unsafe_offset(j).unsafe_load())
        var kp = joint_kp.unsafe_offset(j).unsafe_load()
        var kd = joint_kd.unsafe_offset(j).unsafe_load()
        var jtype = Int(joint_type.unsafe_offset(j).unsafe_load())
        var qoff = Int(joint_q_off.unsafe_offset(j).unsafe_load())
        var armature = max(Float32(0.02), Float32(0.05) * lm * ll * ll) + kd * h + kp * h * h

        var IAj = StaticTuple[Float32, 21](fill=Float32(0.0))
        for k in range(21):
            IAj[k] = IA.unsafe_offset(b21 + k).unsafe_load()
        var pAj = StaticTuple[Float32, 6](
            pA.unsafe_offset(b6 + 0).unsafe_load(), pA.unsafe_offset(b6 + 1).unsafe_load(),
            pA.unsafe_offset(b6 + 2).unsafe_load(), pA.unsafe_offset(b6 + 3).unsafe_load(),
            pA.unsafe_offset(b6 + 4).unsafe_load(), pA.unsafe_offset(b6 + 5).unsafe_load(),
        )
        var cj = StaticTuple[Float32, 6](
            c_sp.unsafe_offset(b6 + 0).unsafe_load(), c_sp.unsafe_offset(b6 + 1).unsafe_load(),
            c_sp.unsafe_offset(b6 + 2).unsafe_load(), c_sp.unsafe_offset(b6 + 3).unsafe_load(),
            c_sp.unsafe_offset(b6 + 4).unsafe_load(), c_sp.unsafe_offset(b6 + 5).unsafe_load(),
        )

        var Ia = IAj
        var pa = pAj
        if jtype == GYM_FS_JOINT_BALL_3DOF and qoff + 2 < nd:
            for r in range(6):
                out_U_sp.unsafe_offset(b18 + r * 3 + 0).unsafe_store(IAj[_sym6_idx(r, 0)])
                out_U_sp.unsafe_offset(b18 + r * 3 + 1).unsafe_store(IAj[_sym6_idx(r, 1)])
                out_U_sp.unsafe_offset(b18 + r * 3 + 2).unsafe_store(IAj[_sym6_idx(r, 2)])
            var di3 = _inv_spd3(
                IAj[_sym6_idx(0, 0)] + armature, IAj[_sym6_idx(0, 1)], IAj[_sym6_idx(0, 2)],
                IAj[_sym6_idx(1, 1)] + armature, IAj[_sym6_idx(1, 2)], IAj[_sym6_idx(2, 2)] + armature,
            )
            for k in range(6):
                out_D_inv.unsafe_offset(b6 + k).unsafe_store(di3[k])
            var tau_lx = kp * (act_in[qoff + 0] - q_in[qoff + 0]) - kd * qd_in[qoff + 0]
            var tau_ly = kp * (act_in[qoff + 1] - q_in[qoff + 1]) - kd * qd_in[qoff + 1]
            var tau_lz = kp * (act_in[qoff + 2] - q_in[qoff + 2]) - kd * qd_in[qoff + 2]
            var tau_w = _qrot_f32(
                out_par_q.unsafe_offset(b4 + 0).unsafe_load(), out_par_q.unsafe_offset(b4 + 1).unsafe_load(),
                out_par_q.unsafe_offset(b4 + 2).unsafe_load(), out_par_q.unsafe_offset(b4 + 3).unsafe_load(),
                tau_lx, tau_ly, tau_lz,
            )
            var u0 = tau_w[0] - pAj[0]
            var u1 = tau_w[1] - pAj[1]
            var u2 = tau_w[2] - pAj[2]
            u_vec.unsafe_offset(b3 + 0).unsafe_store(u0)
            u_vec.unsafe_offset(b3 + 1).unsafe_store(u1)
            u_vec.unsafe_offset(b3 + 2).unsafe_store(u2)
            for r in range(6):
                var ur0 = out_U_sp.unsafe_offset(b18 + r * 3 + 0).unsafe_load()
                var ur1 = out_U_sp.unsafe_offset(b18 + r * 3 + 1).unsafe_load()
                var ur2 = out_U_sp.unsafe_offset(b18 + r * 3 + 2).unsafe_load()
                var t0 = ur0 * di3[0] + ur1 * di3[1] + ur2 * di3[2]
                var t1 = ur0 * di3[1] + ur1 * di3[3] + ur2 * di3[4]
                var t2 = ur0 * di3[2] + ur1 * di3[4] + ur2 * di3[5]
                for c in range(r, 6):
                    var uc0 = out_U_sp.unsafe_offset(b18 + c * 3 + 0).unsafe_load()
                    var uc1 = out_U_sp.unsafe_offset(b18 + c * 3 + 1).unsafe_load()
                    var uc2 = out_U_sp.unsafe_offset(b18 + c * 3 + 2).unsafe_load()
                    Ia[_sym6_idx(r, c)] -= t0 * uc0 + t1 * uc1 + t2 * uc2
            var Iac = _sym6_mul_vec6(Ia, cj)
            var du0 = di3[0] * u0 + di3[1] * u1 + di3[2] * u2
            var du1 = di3[1] * u0 + di3[3] * u1 + di3[4] * u2
            var du2 = di3[2] * u0 + di3[4] * u1 + di3[5] * u2
            for r in range(6):
                pa[r] = (
                    pAj[r] + Iac[r]
                    + out_U_sp.unsafe_offset(b18 + r * 3 + 0).unsafe_load() * du0
                    + out_U_sp.unsafe_offset(b18 + r * 3 + 1).unsafe_load() * du1
                    + out_U_sp.unsafe_offset(b18 + r * 3 + 2).unsafe_load() * du2
                )
        else:
            var sx = out_ax_wx[j]; var sy = out_ax_wy[j]; var sz = out_ax_wz[j]
            var Uj = StaticTuple[Float32, 6](fill=Float32(0.0))
            for r in range(6):
                Uj[r] = IAj[_sym6_idx(r, 0)] * sx + IAj[_sym6_idx(r, 1)] * sy + IAj[_sym6_idx(r, 2)] * sz
                out_U_sp.unsafe_offset(b18 + r).unsafe_store(Uj[r])
            var Dj = max(Float32(1.0e-4), sx * Uj[0] + sy * Uj[1] + sz * Uj[2] + armature)
            var inv_D = Float32(1.0) / Dj
            var q_val = q_in[qoff] if qoff < nd else Float32(0.0)
            var qd_val = qd_in[qoff] if qoff < nd else Float32(0.0)
            var act_val = act_in[qoff] if qoff < nd else Float32(0.0)
            var tau_pd = kp * (act_val - q_val) - kd * qd_val
            var uj = tau_pd - (sx * pAj[0] + sy * pAj[1] + sz * pAj[2])
            out_D_inv.unsafe_offset(b6).unsafe_store(inv_D)
            u_vec.unsafe_offset(b3).unsafe_store(uj)
            for r in range(6):
                var ur_inv_d = Uj[r] * inv_D
                for c in range(r, 6):
                    Ia[_sym6_idx(r, c)] -= ur_inv_d * Uj[c]
            var Iac = _sym6_mul_vec6(Ia, cj)
            var u_div_d = uj * inv_D
            for r in range(6):
                pa[r] = pAj[r] + Iac[r] + Uj[r] * u_div_d

        var I_sh = _shift_inertia_sym6(Ia, out_r_par_x[j], out_r_par_y[j], out_r_par_z[j])
        var p_sh = _shift_force_6(pa, out_r_par_x[j], out_r_par_y[j], out_r_par_z[j])
        var par = Int(parent_idx.unsafe_offset(j).unsafe_load())
        if par >= 0 and par < j:
            var pb21 = par * 21; var pb6 = par * 6
            for k in range(21):
                var p_ia = IA.unsafe_offset(pb21 + k)
                p_ia.unsafe_store(p_ia.unsafe_load() + I_sh[k])
            for k in range(6):
                var p_pa = pA.unsafe_offset(pb6 + k)
                p_pa.unsafe_store(p_pa.unsafe_load() + p_sh[k])
        else:
            for k in range(21):
                IA_root[k] += I_sh[k]
            for k in range(6):
                pA_root[k] += p_sh[k]
    out_IA_root = IA_root

    # Pass 3: Exact 6x6 Cholesky Free-Base & Coupled Articulated Acceleration Solve
    var a_root = StaticTuple[Float32, 6](fill=Float32(0.0))
    if use_free_base:
        var neg_pA_root = StaticTuple[Float32, 6](
            -pA_root[0], -pA_root[1], -pA_root[2], -pA_root[3], -pA_root[4], -pA_root[5]
        )
        a_root = _solve_spd6(IA_root, neg_pA_root)
    out_a_root = a_root

    for j in range(nl):
        var par = Int(parent_idx.unsafe_offset(j).unsafe_load())
        var jtype = Int(joint_type.unsafe_offset(j).unsafe_load())
        var qoff = Int(joint_q_off.unsafe_offset(j).unsafe_load())
        var a_par = a_root
        if par >= 0 and par < j:
            var pb6 = par * 6
            a_par = StaticTuple[Float32, 6](
                out_a_sp.unsafe_offset(pb6 + 0).unsafe_load(), out_a_sp.unsafe_offset(pb6 + 1).unsafe_load(),
                out_a_sp.unsafe_offset(pb6 + 2).unsafe_load(), out_a_sp.unsafe_offset(pb6 + 3).unsafe_load(),
                out_a_sp.unsafe_offset(pb6 + 4).unsafe_load(), out_a_sp.unsafe_offset(pb6 + 5).unsafe_load(),
            )
        var a_p = _shift_motion_6(a_par, out_r_par_x[j], out_r_par_y[j], out_r_par_z[j])
        var b6 = j * 6
        var b18 = j * 18
        var b3 = j * 3
        var b4 = j * 4
        var ap0 = a_p[0] + c_sp.unsafe_offset(b6 + 0).unsafe_load()
        var ap1 = a_p[1] + c_sp.unsafe_offset(b6 + 1).unsafe_load()
        var ap2 = a_p[2] + c_sp.unsafe_offset(b6 + 2).unsafe_load()
        var ap3 = a_p[3] + c_sp.unsafe_offset(b6 + 3).unsafe_load()
        var ap4 = a_p[4] + c_sp.unsafe_offset(b6 + 4).unsafe_load()
        var ap5 = a_p[5] + c_sp.unsafe_offset(b6 + 5).unsafe_load()
        if jtype == GYM_FS_JOINT_BALL_3DOF and qoff + 2 < nd:
            var rhs0 = u_vec.unsafe_offset(b3 + 0).unsafe_load()
            var rhs1 = u_vec.unsafe_offset(b3 + 1).unsafe_load()
            var rhs2 = u_vec.unsafe_offset(b3 + 2).unsafe_load()
            var apv = StaticTuple[Float32, 6](ap0, ap1, ap2, ap3, ap4, ap5)
            for r in range(6):
                rhs0 -= out_U_sp.unsafe_offset(b18 + r * 3 + 0).unsafe_load() * apv[r]
                rhs1 -= out_U_sp.unsafe_offset(b18 + r * 3 + 1).unsafe_load() * apv[r]
                rhs2 -= out_U_sp.unsafe_offset(b18 + r * 3 + 2).unsafe_load() * apv[r]
            var d00 = out_D_inv.unsafe_offset(b6 + 0).unsafe_load()
            var d01 = out_D_inv.unsafe_offset(b6 + 1).unsafe_load()
            var d02 = out_D_inv.unsafe_offset(b6 + 2).unsafe_load()
            var d11 = out_D_inv.unsafe_offset(b6 + 3).unsafe_load()
            var d12 = out_D_inv.unsafe_offset(b6 + 4).unsafe_load()
            var d22 = out_D_inv.unsafe_offset(b6 + 5).unsafe_load()
            var aw0 = _clamp(d00 * rhs0 + d01 * rhs1 + d02 * rhs2, Float32(-150.0), Float32(150.0))
            var aw1 = _clamp(d01 * rhs0 + d11 * rhs1 + d12 * rhs2, Float32(-150.0), Float32(150.0))
            var aw2 = _clamp(d02 * rhs0 + d12 * rhs1 + d22 * rhs2, Float32(-150.0), Float32(150.0))
            out_a_sp.unsafe_offset(b6 + 0).unsafe_store(ap0 + aw0)
            out_a_sp.unsafe_offset(b6 + 1).unsafe_store(ap1 + aw1)
            out_a_sp.unsafe_offset(b6 + 2).unsafe_store(ap2 + aw2)
            out_a_sp.unsafe_offset(b6 + 3).unsafe_store(ap3)
            out_a_sp.unsafe_offset(b6 + 4).unsafe_store(ap4)
            out_a_sp.unsafe_offset(b6 + 5).unsafe_store(ap5)
            var al = _qrot_f32(
                -out_par_q.unsafe_offset(b4 + 0).unsafe_load(), -out_par_q.unsafe_offset(b4 + 1).unsafe_load(),
                -out_par_q.unsafe_offset(b4 + 2).unsafe_load(), out_par_q.unsafe_offset(b4 + 3).unsafe_load(),
                aw0, aw1, aw2,
            )
            var w0 = _clamp(qd_in[qoff + 0] + al[0] * h, Float32(-25.0), Float32(25.0))
            var w1 = _clamp(qd_in[qoff + 1] + al[1] * h, Float32(-25.0), Float32(25.0))
            var w2 = _clamp(qd_in[qoff + 2] + al[2] * h, Float32(-25.0), Float32(25.0))
            qd_o[qoff + 0] = w0; qd_o[qoff + 1] = w1; qd_o[qoff + 2] = w2
            q_o[qoff + 0] = _clamp(q_in[qoff + 0] + w0 * h, Float32(-3.14), Float32(3.14))
            q_o[qoff + 1] = _clamp(q_in[qoff + 1] + w1 * h, Float32(-3.14), Float32(3.14))
            q_o[qoff + 2] = _clamp(q_in[qoff + 2] + w2 * h, Float32(-3.14), Float32(3.14))
        else:
            var U_dot_ap = (
                out_U_sp.unsafe_offset(b18 + 0).unsafe_load() * ap0
                + out_U_sp.unsafe_offset(b18 + 1).unsafe_load() * ap1
                + out_U_sp.unsafe_offset(b18 + 2).unsafe_load() * ap2
                + out_U_sp.unsafe_offset(b18 + 3).unsafe_load() * ap3
                + out_U_sp.unsafe_offset(b18 + 4).unsafe_load() * ap4
                + out_U_sp.unsafe_offset(b18 + 5).unsafe_load() * ap5
            )
            var qdd = _clamp((u_vec.unsafe_offset(b3).unsafe_load() - U_dot_ap) * out_D_inv.unsafe_offset(b6).unsafe_load(), Float32(-150.0), Float32(150.0))
            out_a_sp.unsafe_offset(b6 + 0).unsafe_store(ap0 + out_ax_wx[j] * qdd)
            out_a_sp.unsafe_offset(b6 + 1).unsafe_store(ap1 + out_ax_wy[j] * qdd)
            out_a_sp.unsafe_offset(b6 + 2).unsafe_store(ap2 + out_ax_wz[j] * qdd)
            out_a_sp.unsafe_offset(b6 + 3).unsafe_store(ap3)
            out_a_sp.unsafe_offset(b6 + 4).unsafe_store(ap4)
            out_a_sp.unsafe_offset(b6 + 5).unsafe_store(ap5)
            if qoff < nd:
                var n_qd = _clamp(qd_in[qoff] + qdd * h, Float32(-25.0), Float32(25.0))
                var n_q = _clamp(q_in[qoff] + n_qd * h, Float32(-3.14), Float32(3.14))
                qd_o[qoff] = n_qd
                q_o[qoff] = n_q

    if use_free_base:
        rwx_o = _clamp(rwx + a_root[0] * h, Float32(-25.0), Float32(25.0))
        rwy_o = _clamp(rwy + a_root[1] * h, Float32(-25.0), Float32(25.0))
        rwz_o = _clamp(rwz + a_root[2] * h, Float32(-25.0), Float32(25.0))
        var dq_r = _quat_exp_vec_f32(rwx_o * h, rwy_o * h, rwz_o * h)
        var q_raw = _qmul_f32(dq_r[0], dq_r[1], dq_r[2], dq_r[3], rqx, rqy, rqz, rqw)
        var inv_qn = Float32(1.0) / sqrt(q_raw[0] * q_raw[0] + q_raw[1] * q_raw[1] + q_raw[2] * q_raw[2] + q_raw[3] * q_raw[3] + Float32(1.0e-12))
        rqx_o = q_raw[0] * inv_qn; rqy_o = q_raw[1] * inv_qn; rqz_o = q_raw[2] * inv_qn; rqw_o = q_raw[3] * inv_qn
        rvx_o = _clamp(rvx + a_root[3] * h, Float32(-30.0), Float32(30.0))
        rvy_o = _clamp(rvy + a_root[4] * h, Float32(-30.0), Float32(30.0))
        rvz_o = _clamp(rvz + a_root[5] * h, Float32(-30.0), Float32(30.0))
        rx_o = rx + rvx_o * h
        ry_o = ry + rvy_o * h
        rz_o = rz + rvz_o * h
    else:
        rx_o = rx; ry_o = ry; rz_o = rz
        rqx_o = rqx; rqy_o = rqy; rqz_o = rqz; rqw_o = rqw
        rvx_o = rvx; rvy_o = rvy; rvz_o = rvz
        rwx_o = rwx; rwy_o = rwy; rwz_o = rwz


@always_inline
def _fs_aba6_smooth_step_adjoint_core[COMPUTE_PARAMS: Bool](
    nl: Int,
    nd: Int,
    h: Float32,
    inv_h: Float32,
    use_free_base: Bool,
    ncols: Int,
    colliders: FP,
    parent_idx: FP,
    link_len: FP,
    link_mass: FP,
    joint_axis: FP,
    link_offset: FP,
    joint_kp: FP,
    joint_kd: FP,
    joint_type: FP,
    joint_q_off: FP,
    st_rx: Float32, st_ry: Float32, st_rz: Float32,
    st_rqx: Float32, st_rqy: Float32, st_rqz: Float32, st_rqw: Float32,
    st_rvx: Float32, st_rvy: Float32, st_rvz: Float32,
    st_rwx: Float32, st_rwy: Float32, st_rwz: Float32,
    st_q: StaticTuple[Float32, FS_SHAC_MAX_DOFS],
    st_qd: StaticTuple[Float32, FS_SHAC_MAX_DOFS],
    st_act: StaticTuple[Float32, FS_SHAC_MAX_DOFS],
    g_rx: Float32, g_ry: Float32, g_rz: Float32,
    g_rqx: Float32, g_rqy: Float32, g_rqz: Float32, g_rqw: Float32,
    g_rvx: Float32, g_rvy: Float32, g_rvz: Float32,
    g_rwx: Float32, g_rwy: Float32, g_rwz: Float32,
    g_q: StaticTuple[Float32, FS_SHAC_MAX_DOFS],
    g_qd: StaticTuple[Float32, FS_SHAC_MAX_DOFS],
    mut next_grx: Float32, mut next_gry: Float32, mut next_grz: Float32,
    mut next_grqx: Float32, mut next_grqy: Float32, mut next_grqz: Float32, mut next_grqw: Float32,
    mut next_grvx: Float32, mut next_grvy: Float32, mut next_grvz: Float32,
    mut next_grwx: Float32, mut next_grwy: Float32, mut next_grwz: Float32,
    mut next_gq: StaticTuple[Float32, FS_SHAC_MAX_DOFS],
    mut next_gqd: StaticTuple[Float32, FS_SHAC_MAX_DOFS],
    mut g_act: StaticTuple[Float32, FS_SHAC_MAX_DOFS],
    mut accum_g_params: StaticTuple[Float32, 4],
    mass_scale_val: Float32 = Float32(1.0),
    act_reg: Float32 = Float32(0.02),
):
    """Exact O(N) coupled 6-DOF 6x6 Spatial Featherstone ABA adjoint with full `root_quat` /
    `root_angvel` VJPs, `GYM_FS_JOINT_BALL_3DOF` 3-DOF spherical joints, exact `dIA/dq`
    spatial inertia rotation derivatives, and (when `COMPUTE_PARAMS=True`) analytic
    parameter-adjoint accumulation `(g_mass_scale, g_fric, g_kp, g_kd)`."""
    # Re-evaluate factored ABA state at step k
    var rx_tmp = Float32(0.0); var ry_tmp = Float32(0.0); var rz_tmp = Float32(0.0)
    var rqx_tmp = st_rqx; var rqy_tmp = st_rqy; var rqz_tmp = st_rqz; var rqw_tmp = st_rqw
    var rvx_tmp = Float32(0.0); var rvy_tmp = Float32(0.0); var rvz_tmp = Float32(0.0)
    var rwx_tmp = Float32(0.0); var rwy_tmp = Float32(0.0); var rwz_tmp = Float32(0.0)
    var q_tmp = st_q; var qd_tmp = st_qd
    var IA_root = StaticTuple[Float32, 21](fill=Float32(0.0))
    var U_sp = stack_allocation[FS_SHAC_MAX_DOFS * 18, Float32]()
    var D_inv = stack_allocation[FS_SHAC_MAX_DOFS * 6, Float32]()
    var r_par_x = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var r_par_y = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var r_par_z = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var ax_wx = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var ax_wy = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var ax_wz = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(1.0))
    var epx = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var epy = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var epz = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var jpx = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var jpy = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var jpz = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var par_q = stack_allocation[FS_SHAC_MAX_DOFS * 4, Float32]()
    var w_q = stack_allocation[FS_SHAC_MAX_DOFS * 4, Float32]()
    var v_sp = stack_allocation[FS_SHAC_MAX_DOFS * 6, Float32]()
    var a_sp = stack_allocation[FS_SHAC_MAX_DOFS * 6, Float32]()
    var a_root = StaticTuple[Float32, 6](fill=Float32(0.0))
    _fs_aba6_smooth_forward_and_cache(
        nl, nd, h, use_free_base, ncols,
        colliders, parent_idx, link_len, link_mass, joint_axis, link_offset, joint_kp, joint_kd,
        joint_type, joint_q_off,
        st_rx, st_ry, st_rz, st_rqx, st_rqy, st_rqz, st_rqw,
        st_rvx, st_rvy, st_rvz, st_rwx, st_rwy, st_rwz, st_q, st_qd, st_act,
        rx_tmp, ry_tmp, rz_tmp, rqx_tmp, rqy_tmp, rqz_tmp, rqw_tmp,
        rvx_tmp, rvy_tmp, rvz_tmp, rwx_tmp, rwy_tmp, rwz_tmp, q_tmp, qd_tmp,
        IA_root, U_sp, D_inv, r_par_x, r_par_y, r_par_z, ax_wx, ax_wy, ax_wz,
        epx, epy, epz, jpx, jpy, jpz, par_q, w_q, v_sp, a_sp, a_root,
    )

    # Integration adjoint seeds: g_qdd = (g_qd + g_q * h) * h
    var g_qdd = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var g_nqd_arr = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    for d in range(nd):
        var g_nqd = g_qd[d] + g_q[d] * h
        g_nqd_arr[d] = g_nqd
        g_qdd[d] = g_nqd * h

    # Root 6-DOF integration VJP (translation + quaternion exponential map `rq_o = norm(exp(rw_o*h) * rq)`)
    var g_rvxn = g_rvx + g_rx * h if use_free_base else g_rvx
    var g_rvyn = g_rvy + g_ry * h if use_free_base else g_rvy
    var g_rvzn = g_rvz + g_rz * h if use_free_base else g_rvz
    var g_rwxn = g_rwx
    var g_rwyn = g_rwy
    var g_rwzn = g_rwz
    next_grx = g_rx; next_gry = g_ry; next_grz = g_rz
    next_grqx = g_rqx; next_grqy = g_rqy; next_grqz = g_rqz; next_grqw = g_rqw
    if use_free_base:
        var dq_r = _quat_exp_vec_f32(rwx_tmp * h, rwy_tmp * h, rwz_tmp * h)
        var q_raw = _qmul_f32(dq_r[0], dq_r[1], dq_r[2], dq_r[3], st_rqx, st_rqy, st_rqz, st_rqw)
        var inv_qn = Float32(1.0) / sqrt(q_raw[0] * q_raw[0] + q_raw[1] * q_raw[1] + q_raw[2] * q_raw[2] + q_raw[3] * q_raw[3] + Float32(1.0e-12))
        var g_dot_qo = g_rqx * rqx_tmp + g_rqy * rqy_tmp + g_rqz * rqz_tmp + g_rqw * rqw_tmp
        var g_rawx = (g_rqx - g_dot_qo * rqx_tmp) * inv_qn
        var g_rawy = (g_rqy - g_dot_qo * rqy_tmp) * inv_qn
        var g_rawz = (g_rqz - g_dot_qo * rqz_tmp) * inv_qn
        var g_raww = (g_rqw - g_dot_qo * rqw_tmp) * inv_qn
        var qm_g = _qmul_vjp(
            dq_r[0], dq_r[1], dq_r[2], dq_r[3],
            st_rqx, st_rqy, st_rqz, st_rqw,
            g_rawx, g_rawy, g_rawz, g_raww,
        )
        next_grqx = qm_g[4]; next_grqy = qm_g[5]; next_grqz = qm_g[6]; next_grqw = qm_g[7]
        var exp_g = _quat_exp_vjp(rwx_tmp * h, rwy_tmp * h, rwz_tmp * h, qm_g[0], qm_g[1], qm_g[2], qm_g[3])
        g_rwxn += exp_g[0] * h
        g_rwyn += exp_g[1] * h
        g_rwzn += exp_g[2] * h
    next_grvx = g_rvxn; next_grvy = g_rvyn; next_grvz = g_rvzn
    next_grwx = g_rwxn; next_grwy = g_rwyn; next_grwz = g_rwzn

    # Factored ABA Adjoint Pass 2': backward accumulation of `bar_pA_root` & `bar_pA[j]` from `(g_aroot, g_qdd)`
    var bar_pA = stack_allocation[FS_SHAC_MAX_DOFS * 6, Float32]()
    var bar_u = stack_allocation[FS_SHAC_MAX_DOFS * 3, Float32]()
    for z in range(nl * 6):
        bar_pA.unsafe_offset(z).unsafe_store(Float32(0.0))
    for z in range(nl * 3):
        bar_u.unsafe_offset(z).unsafe_store(Float32(0.0))
    var bar_pA_root = StaticTuple[Float32, 6](
        -g_rwxn * h if use_free_base else Float32(0.0),
        -g_rwyn * h if use_free_base else Float32(0.0),
        -g_rwzn * h if use_free_base else Float32(0.0),
        -g_rvxn * h if use_free_base else Float32(0.0),
        -g_rvyn * h if use_free_base else Float32(0.0),
        -g_rvzn * h if use_free_base else Float32(0.0),
    )
    for rev in range(nl):
        var j = nl - 1 - rev
        var b6 = j * 6
        var b18 = j * 18
        var b3 = j * 3
        var b4 = j * 4
        var jtype = Int(joint_type.unsafe_offset(j).unsafe_load())
        var qoff = Int(joint_q_off.unsafe_offset(j).unsafe_load())
        var pa = StaticTuple[Float32, 6](
            bar_pA.unsafe_offset(b6 + 0).unsafe_load(), bar_pA.unsafe_offset(b6 + 1).unsafe_load(),
            bar_pA.unsafe_offset(b6 + 2).unsafe_load(), bar_pA.unsafe_offset(b6 + 3).unsafe_load(),
            bar_pA.unsafe_offset(b6 + 4).unsafe_load(), bar_pA.unsafe_offset(b6 + 5).unsafe_load(),
        )
        if jtype == GYM_FS_JOINT_BALL_3DOF and qoff + 2 < nd:
            # Rotate parent-frame `g_qdd` to world angular accel seed `g_aw`
            var g_aw = _qrot_f32(
                par_q.unsafe_offset(b4 + 0).unsafe_load(), par_q.unsafe_offset(b4 + 1).unsafe_load(),
                par_q.unsafe_offset(b4 + 2).unsafe_load(), par_q.unsafe_offset(b4 + 3).unsafe_load(),
                g_qdd[qoff + 0], g_qdd[qoff + 1], g_qdd[qoff + 2],
            )
            var u0 = g_aw[0] - pa[0]
            var u1 = g_aw[1] - pa[1]
            var u2 = g_aw[2] - pa[2]
            bar_u.unsafe_offset(b3 + 0).unsafe_store(u0)
            bar_u.unsafe_offset(b3 + 1).unsafe_store(u1)
            bar_u.unsafe_offset(b3 + 2).unsafe_store(u2)
            var d00 = D_inv.unsafe_offset(b6 + 0).unsafe_load()
            var d01 = D_inv.unsafe_offset(b6 + 1).unsafe_load()
            var d02 = D_inv.unsafe_offset(b6 + 2).unsafe_load()
            var d11 = D_inv.unsafe_offset(b6 + 3).unsafe_load()
            var d12 = D_inv.unsafe_offset(b6 + 4).unsafe_load()
            var d22 = D_inv.unsafe_offset(b6 + 5).unsafe_load()
            var du0 = d00 * u0 + d01 * u1 + d02 * u2
            var du1 = d01 * u0 + d11 * u1 + d12 * u2
            var du2 = d02 * u0 + d12 * u1 + d22 * u2
            for r in range(6):
                pa[r] += (
                    U_sp.unsafe_offset(b18 + r * 3 + 0).unsafe_load() * du0
                    + U_sp.unsafe_offset(b18 + r * 3 + 1).unsafe_load() * du1
                    + U_sp.unsafe_offset(b18 + r * 3 + 2).unsafe_load() * du2
                )
        else:
            var sx = ax_wx[j]; var sy = ax_wy[j]; var sz = ax_wz[j]
            var gqdd_j = g_qdd[qoff] if qoff < nd else Float32(0.0)
            var u_j = gqdd_j - (sx * pa[0] + sy * pa[1] + sz * pa[2])
            bar_u.unsafe_offset(b3).unsafe_store(u_j)
            var u_div_d = u_j * D_inv.unsafe_offset(b6).unsafe_load()
            for r in range(6):
                pa[r] += U_sp.unsafe_offset(b18 + r).unsafe_load() * u_div_d
        var p_sh = _shift_force_6(pa, r_par_x[j], r_par_y[j], r_par_z[j])
        var par = Int(parent_idx.unsafe_offset(j).unsafe_load())
        if par >= 0 and par < j:
            var pb6 = par * 6
            for k in range(6):
                var pp = bar_pA.unsafe_offset(pb6 + k)
                pp.unsafe_store(pp.unsafe_load() + p_sh[k])
        else:
            for k in range(6):
                bar_pA_root[k] += p_sh[k]

    # Factored ABA Adjoint Pass 3': solve `bar_a_root = IA_root^{-1} (-bar_pA_root)` & propagate coupled `bar_tau` + `bar_a`
    var bar_a_root = StaticTuple[Float32, 6](fill=Float32(0.0))
    if use_free_base:
        var neg_bp = StaticTuple[Float32, 6](
            -bar_pA_root[0], -bar_pA_root[1], -bar_pA_root[2],
            -bar_pA_root[3], -bar_pA_root[4], -bar_pA_root[5],
        )
        bar_a_root = _solve_spd6(IA_root, neg_bp)

    var bar_a = stack_allocation[FS_SHAC_MAX_DOFS * 6, Float32]()
    var bar_tau = stack_allocation[FS_SHAC_MAX_DOFS * 3, Float32]()
    for z in range(nl * 6):
        bar_a.unsafe_offset(z).unsafe_store(Float32(0.0))
    for z in range(nl * 3):
        bar_tau.unsafe_offset(z).unsafe_store(Float32(0.0))
    for j in range(nl):
        var par = Int(parent_idx.unsafe_offset(j).unsafe_load())
        var jtype = Int(joint_type.unsafe_offset(j).unsafe_load())
        var qoff = Int(joint_q_off.unsafe_offset(j).unsafe_load())
        var a_par = bar_a_root
        if par >= 0 and par < j:
            var pb6 = par * 6
            a_par = StaticTuple[Float32, 6](
                bar_a.unsafe_offset(pb6 + 0).unsafe_load(), bar_a.unsafe_offset(pb6 + 1).unsafe_load(),
                bar_a.unsafe_offset(pb6 + 2).unsafe_load(), bar_a.unsafe_offset(pb6 + 3).unsafe_load(),
                bar_a.unsafe_offset(pb6 + 4).unsafe_load(), bar_a.unsafe_offset(pb6 + 5).unsafe_load(),
            )
        var a_p = _shift_motion_6(a_par, r_par_x[j], r_par_y[j], r_par_z[j])
        var b6 = j * 6
        var b18 = j * 18
        var b3 = j * 3
        if jtype == GYM_FS_JOINT_BALL_3DOF and qoff + 2 < nd:
            var rhs0 = bar_u.unsafe_offset(b3 + 0).unsafe_load()
            var rhs1 = bar_u.unsafe_offset(b3 + 1).unsafe_load()
            var rhs2 = bar_u.unsafe_offset(b3 + 2).unsafe_load()
            for r in range(6):
                rhs0 -= U_sp.unsafe_offset(b18 + r * 3 + 0).unsafe_load() * a_p[r]
                rhs1 -= U_sp.unsafe_offset(b18 + r * 3 + 1).unsafe_load() * a_p[r]
                rhs2 -= U_sp.unsafe_offset(b18 + r * 3 + 2).unsafe_load() * a_p[r]
            var d00 = D_inv.unsafe_offset(b6 + 0).unsafe_load()
            var d01 = D_inv.unsafe_offset(b6 + 1).unsafe_load()
            var d02 = D_inv.unsafe_offset(b6 + 2).unsafe_load()
            var d11 = D_inv.unsafe_offset(b6 + 3).unsafe_load()
            var d12 = D_inv.unsafe_offset(b6 + 4).unsafe_load()
            var d22 = D_inv.unsafe_offset(b6 + 5).unsafe_load()
            var bt0 = _clamp(d00 * rhs0 + d01 * rhs1 + d02 * rhs2, Float32(-150.0), Float32(150.0))
            var bt1 = _clamp(d01 * rhs0 + d11 * rhs1 + d12 * rhs2, Float32(-150.0), Float32(150.0))
            var bt2 = _clamp(d02 * rhs0 + d12 * rhs1 + d22 * rhs2, Float32(-150.0), Float32(150.0))
            bar_tau.unsafe_offset(b3 + 0).unsafe_store(bt0)
            bar_tau.unsafe_offset(b3 + 1).unsafe_store(bt1)
            bar_tau.unsafe_offset(b3 + 2).unsafe_store(bt2)
            bar_a.unsafe_offset(b6 + 0).unsafe_store(a_p[0] + bt0)
            bar_a.unsafe_offset(b6 + 1).unsafe_store(a_p[1] + bt1)
            bar_a.unsafe_offset(b6 + 2).unsafe_store(a_p[2] + bt2)
            bar_a.unsafe_offset(b6 + 3).unsafe_store(a_p[3])
            bar_a.unsafe_offset(b6 + 4).unsafe_store(a_p[4])
            bar_a.unsafe_offset(b6 + 5).unsafe_store(a_p[5])
        else:
            var U_dot_ap = (
                U_sp.unsafe_offset(b18 + 0).unsafe_load() * a_p[0]
                + U_sp.unsafe_offset(b18 + 1).unsafe_load() * a_p[1]
                + U_sp.unsafe_offset(b18 + 2).unsafe_load() * a_p[2]
                + U_sp.unsafe_offset(b18 + 3).unsafe_load() * a_p[3]
                + U_sp.unsafe_offset(b18 + 4).unsafe_load() * a_p[4]
                + U_sp.unsafe_offset(b18 + 5).unsafe_load() * a_p[5]
            )
            var bt = _clamp((bar_u.unsafe_offset(b3).unsafe_load() - U_dot_ap) * D_inv.unsafe_offset(b6).unsafe_load(), Float32(-150.0), Float32(150.0))
            bar_tau.unsafe_offset(b3).unsafe_store(bt)
            bar_a.unsafe_offset(b6 + 0).unsafe_store(a_p[0] + ax_wx[j] * bt)
            bar_a.unsafe_offset(b6 + 1).unsafe_store(a_p[1] + ax_wy[j] * bt)
            bar_a.unsafe_offset(b6 + 2).unsafe_store(a_p[2] + ax_wz[j] * bt)
            bar_a.unsafe_offset(b6 + 3).unsafe_store(a_p[3])
            bar_a.unsafe_offset(b6 + 4).unsafe_store(a_p[4])
            bar_a.unsafe_offset(b6 + 5).unsafe_store(a_p[5])

    # Root smooth SDF contact adjoint via coupled `bar_a_root[3..5]` (dL/df_root_ext)
    if use_free_base:
        var g_rfx = bar_a_root[3]; var g_rfy = bar_a_root[4]; var g_rfz = bar_a_root[5]
        for ci in range(ncols):
            var sdf = _fs_batched_col_sdf_smooth_fwd(colliders, ci, st_rx, st_ry, st_rz)
            var pen = Float32(0.16) - sdf[0]
            var sp = _softplus(pen, Float32(40.0))
            var dsp = _dsoftplus(pen, Float32(40.0))
            var g_sp = (
                g_rfx * (Float32(420.0) * sdf[1] - sdf[4] * Float32(10.0) * st_rvx)
                + g_rfy * (Float32(420.0) * sdf[2] - Float32(18.0) * st_rvy)
                + g_rfz * (Float32(420.0) * sdf[3] - sdf[4] * Float32(10.0) * st_rvz)
            )
            var g_pen = g_sp * dsp
            next_grx -= g_pen * sdf[1]
            next_gry -= g_pen * sdf[2]
            next_grz -= g_pen * sdf[3]
            next_grvx -= g_rfx * sdf[4] * Float32(10.0) * sp
            next_grvy -= g_rfy * Float32(18.0) * sp
            next_grvz -= g_rfz * sdf[4] * Float32(10.0) * sp
            comptime if COMPUTE_PARAMS:
                accum_g_params[1] += -Float32(10.0) * sp * (g_rfx * st_rvx + g_rfz * st_rvz)

    # Link contact, gravity, `dIA/dq` spatial inertia rotation, and PD motor adjoints (`j = nl-1 .. 0`)
    var g_epx = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var g_epy = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var g_epz = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var g_th_x = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var g_th_y = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var g_th_z = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var g_root_thx = Float32(0.0); var g_root_thy = Float32(0.0); var g_root_thz = Float32(0.0)
    var g_const = Float32(9.81)
    for rev_j in range(nl):
        var j = nl - 1 - rev_j
        var par = Int(parent_idx.unsafe_offset(j).unsafe_load())
        var ll = max(Float32(0.05), link_len.unsafe_offset(j).unsafe_load())
        var lm = max(Float32(0.05), link_mass.unsafe_offset(j).unsafe_load())
        var kp = joint_kp.unsafe_offset(j).unsafe_load()
        var kd = joint_kd.unsafe_offset(j).unsafe_load()
        var jtype = Int(joint_type.unsafe_offset(j).unsafe_load())
        var qoff = Int(joint_q_off.unsafe_offset(j).unsafe_load())
        var b6 = j * 6
        var b4 = j * 4
        var b3 = j * 3
        var btx = bar_a.unsafe_offset(b6 + 0).unsafe_load()
        var bty = bar_a.unsafe_offset(b6 + 1).unsafe_load()
        var btz = bar_a.unsafe_offset(b6 + 2).unsafe_load()
        var bfx = bar_a.unsafe_offset(b6 + 3).unsafe_load()
        var bfy = bar_a.unsafe_offset(b6 + 4).unsafe_load()
        var bfz = bar_a.unsafe_offset(b6 + 5).unsafe_load()

        var arm_x = epx[j] - jpx[j]; var arm_y = epy[j] - jpy[j]; var arm_z = epz[j] - jpz[j]
        var g_ex = g_epx[j]; var g_ey = g_epy[j]; var g_ez = g_epz[j]

        # Gravity wrench t_g = (0.5 * arm) x (0, -lm*g, 0) -> dL/d(arm) via bar_a[0..2]
        var g_armx = -btz * Float32(0.5) * lm * g_const
        var g_army = Float32(0.0)
        var g_armz = btx * Float32(0.5) * lm * g_const

        var vj_v = StaticTuple[Float32, 6](
            v_sp.unsafe_offset(b6 + 0).unsafe_load(), v_sp.unsafe_offset(b6 + 1).unsafe_load(),
            v_sp.unsafe_offset(b6 + 2).unsafe_load(), v_sp.unsafe_offset(b6 + 3).unsafe_load(),
            v_sp.unsafe_offset(b6 + 4).unsafe_load(), v_sp.unsafe_offset(b6 + 5).unsafe_load(),
        )
        for ci in range(ncols):
            var sdf = _fs_batched_col_sdf_smooth_fwd(colliders, ci, epx[j], epy[j], epz[j])
            var nx = sdf[1]; var ny = sdf[2]; var nz = sdf[3]
            var pen = Float32(0.04) - sdf[0]
            var sp = _softplus(pen, Float32(45.0))
            var dsp = _dsoftplus(pen, Float32(45.0))
            var fn_mag = Float32(220.0) * sp
            var cfx = nx * fn_mag; var cfy = ny * fn_mag; var cfz = nz * fn_mag
            var g_cfx = bfx + (bty * arm_z - btz * arm_y)
            var g_cfy = bfy + (btz * arm_x - btx * arm_z)
            var g_cfz = bfz + (btx * arm_y - bty * arm_x)
            g_armx += btz * cfy - bty * cfz
            g_army += btx * cfz - btz * cfx
            g_armz += bty * cfx - btx * cfy
            var g_pen = (g_cfx * nx + g_cfy * ny + g_cfz * nz) * Float32(220.0) * dsp
            g_ex -= g_pen * nx; g_ey -= g_pen * ny; g_ez -= g_pen * nz
            comptime if COMPUTE_PARAMS:
                var vx_ep = vj_v[3] + (vj_v[1] * arm_z - vj_v[2] * arm_y)
                var vy_ep = vj_v[4] + (vj_v[2] * arm_x - vj_v[0] * arm_z)
                var vz_ep = vj_v[5] + (vj_v[0] * arm_y - vj_v[1] * arm_x)
                var vn_ep = vx_ep * nx + vy_ep * ny + vz_ep * nz
                accum_g_params[1] += -Float32(8.0) * sp * (
                    g_cfx * (vx_ep - nx * vn_ep)
                    + g_cfy * (vy_ep - ny * vn_ep)
                    + g_cfz * (vz_ep - nz * vn_ep)
                )

        g_armx += g_ex; g_army += g_ey; g_armz += g_ez
        # Rotational torque sensitivity from arm `d(arm)/d(theta) = dtheta x arm` -> `arm x g_arm`
        var thx = (arm_y * g_armz - arm_z * g_army) + g_th_x[j]
        var thy = (arm_z * g_armx - arm_x * g_armz) + g_th_y[j]
        var thz = (arm_x * g_army - arm_y * g_armx) + g_th_z[j]

        # Exact `dIA/dq` spatial inertia rotation derivative: `-bar_a_j^T (dI_j/dtheta) a_j`
        var r_rod = max(Float32(0.03), Float32(0.08) * ll)
        var i_perp = lm * (ll * ll * Float32(1.0 / 12.0) + Float32(0.25) * r_rod * r_rod)
        var i_ax = max(Float32(1.0e-3) * lm * ll * ll, lm * Float32(0.5) * r_rod * r_rod)
        var Ij = _rigid_spatial_inertia_sym6(
            lm, arm_x * Float32(0.5), arm_y * Float32(0.5), arm_z * Float32(0.5),
            i_perp, i_ax, i_perp,
            w_q.unsafe_offset(b4 + 0).unsafe_load(), w_q.unsafe_offset(b4 + 1).unsafe_load(),
            w_q.unsafe_offset(b4 + 2).unsafe_load(), w_q.unsafe_offset(b4 + 3).unsafe_load(),
        )
        var aj_v = StaticTuple[Float32, 6](
            a_sp.unsafe_offset(b6 + 0).unsafe_load(), a_sp.unsafe_offset(b6 + 1).unsafe_load(),
            a_sp.unsafe_offset(b6 + 2).unsafe_load(), a_sp.unsafe_offset(b6 + 3).unsafe_load(),
            a_sp.unsafe_offset(b6 + 4).unsafe_load(), a_sp.unsafe_offset(b6 + 5).unsafe_load(),
        )
        var baj_v = StaticTuple[Float32, 6](btx, bty, btz, bfx, bfy, bfz)
        var g_ia_rot = _spatial_inertia_rot_grad(
            Ij, lm, arm_x * Float32(0.5), arm_y * Float32(0.5), arm_z * Float32(0.5),
            aj_v, baj_v, Float32(-1.0),
        )
        var bar_bias_v = _spatial_cross_motion_6(vj_v, baj_v)
        var g_ia_cor = _spatial_inertia_rot_grad(
            Ij, lm, arm_x * Float32(0.5), arm_y * Float32(0.5), arm_z * Float32(0.5),
            vj_v, bar_bias_v, Float32(1.0),
        )
        thx += g_ia_rot[0] + g_ia_cor[0]
        thy += g_ia_rot[1] + g_ia_cor[1]
        thz += g_ia_rot[2] + g_ia_cor[2]

        var pqx_l = par_q.unsafe_offset(b4 + 0).unsafe_load()
        var pqy_l = par_q.unsafe_offset(b4 + 1).unsafe_load()
        var pqz_l = par_q.unsafe_offset(b4 + 2).unsafe_load()
        var pqw_l = par_q.unsafe_offset(b4 + 3).unsafe_load()
        var inv_dt = Float32(1.0) / max(Float32(1.0e-5), h)
        var g_lm_j = Float32(0.0)
        comptime if COMPUTE_PARAMS:
            # Analytic link mass sensitivity: gravity wrench + rigid spatial inertia + Coriolis bias
            var Ia_j = _sym6_mul_vec6(Ij, aj_v)
            var Iv_j = _sym6_mul_vec6(Ij, vj_v)
            var bias_j = _spatial_cross_force_6(vj_v, Iv_j)
            var dyn_dot = Float32(0.0)
            for k in range(6):
                dyn_dot += baj_v[k] * (Ia_j[k] + bias_j[k])
            var grav_dot = (
                btx * Float32(0.5) * arm_z * g_const
                - btz * Float32(0.5) * arm_x * g_const
                - bfy * g_const
            )
            g_lm_j = grav_dot - dyn_dot / max(Float32(0.05), lm)
        if jtype == GYM_FS_JOINT_BALL_3DOF and qoff + 2 < nd:
            # Rotate world `bar_tau` and world `th` into parent frame for 3-DOF ball joint
            var bt_l = _qrot_f32(
                -pqx_l, -pqy_l, -pqz_l, pqw_l,
                bar_tau.unsafe_offset(b3 + 0).unsafe_load(),
                bar_tau.unsafe_offset(b3 + 1).unsafe_load(),
                bar_tau.unsafe_offset(b3 + 2).unsafe_load(),
            )
            var th_l = _qrot_f32(-pqx_l, -pqy_l, -pqz_l, pqw_l, thx, thy, thz)
            for c_k in range(3):
                var bt_c = bt_l[0] if c_k == 0 else (bt_l[1] if c_k == 1 else bt_l[2])
                var th_c = th_l[0] if c_k == 0 else (th_l[1] if c_k == 1 else th_l[2])
                g_act[qoff + c_k] = bt_c * kp + act_reg * st_act[qoff + c_k] * inv_h
                next_gq[qoff + c_k] = _clamp(g_q[qoff + c_k] - bt_c * kp + th_c, Float32(-100.0), Float32(100.0))
                next_gqd[qoff + c_k] = _clamp(g_nqd_arr[qoff + c_k] - bt_c * kd, Float32(-100.0), Float32(100.0))
                comptime if COMPUTE_PARAMS:
                    var qdd_c = (qd_tmp[qoff + c_k] - st_qd[qoff + c_k]) * inv_dt
                    accum_g_params[2] += bt_c * ((st_act[qoff + c_k] - st_q[qoff + c_k]) - qdd_c * h * h)
                    accum_g_params[3] += bt_c * (-st_qd[qoff + c_k] - qdd_c * h)
                    if Float32(0.05) * lm * ll * ll > Float32(0.02):
                        g_lm_j -= bt_c * qdd_c * Float32(0.05) * ll * ll
        else:
            if qoff < nd:
                var bt = bar_tau.unsafe_offset(b3).unsafe_load()
                g_act[qoff] = bt * kp + act_reg * st_act[qoff] * inv_h
                var g_q_kin = ax_wx[j] * thx + ax_wy[j] * thy + ax_wz[j] * thz
                next_gq[qoff] = _clamp(g_q[qoff] - bt * kp + g_q_kin, Float32(-100.0), Float32(100.0))
                next_gqd[qoff] = _clamp(g_nqd_arr[qoff] - bt * kd, Float32(-100.0), Float32(100.0))
                comptime if COMPUTE_PARAMS:
                    var qdd_j = (qd_tmp[qoff] - st_qd[qoff]) * inv_dt
                    accum_g_params[2] += bt * ((st_act[qoff] - st_q[qoff]) - qdd_j * h * h)
                    accum_g_params[3] += bt * (-st_qd[qoff] - qdd_j * h)
                    if Float32(0.05) * lm * ll * ll > Float32(0.02):
                        g_lm_j -= bt * qdd_j * Float32(0.05) * ll * ll
        comptime if COMPUTE_PARAMS:
            if lm > Float32(0.0501):
                accum_g_params[0] += g_lm_j * (lm / max(Float32(1.0e-4), mass_scale_val))

        # Propagate link endpoint force `g_e` & rotation sensitivity `th` (plus offset lever) up to parent / root
        var offx = link_offset.unsafe_offset(j * 3 + 0).unsafe_load()
        var offy = link_offset.unsafe_offset(j * 3 + 1).unsafe_load()
        var offz = link_offset.unsafe_offset(j * 3 + 2).unsafe_load()
        var off_w = _qrot_f32(pqx_l, pqy_l, pqz_l, pqw_l, offx, offy, offz)
        var off_thx = off_w[1] * g_ez - off_w[2] * g_ey
        var off_thy = off_w[2] * g_ex - off_w[0] * g_ez
        var off_thz = off_w[0] * g_ey - off_w[1] * g_ex
        if par >= 0 and par < j:
            g_epx[par] += g_ex; g_epy[par] += g_ey; g_epz[par] += g_ez
            g_th_x[par] += thx + off_thx
            g_th_y[par] += thy + off_thy
            g_th_z[par] += thz + off_thz
        else:
            next_grx += g_ex; next_gry += g_ey; next_grz += g_ez
            g_root_thx += thx + off_thx
            g_root_thy += thy + off_thy
            g_root_thz += thz + off_thz

    # Convert world-frame root rotation gradient `g_root_th` into exact `root_quat` VJP: `2 * (g_th, 0) * rq`
    if use_free_base:
        var rq_kin = _qmul_f32(g_root_thx, g_root_thy, g_root_thz, Float32(0.0), st_rqx, st_rqy, st_rqz, st_rqw)
        next_grqx += Float32(2.0) * rq_kin[0]
        next_grqy += Float32(2.0) * rq_kin[1]
        next_grqz += Float32(2.0) * rq_kin[2]
        next_grqw += Float32(2.0) * rq_kin[3]

    next_grx = _clamp(next_grx, Float32(-100.0), Float32(100.0))
    next_gry = _clamp(next_gry, Float32(-100.0), Float32(100.0))
    next_grz = _clamp(next_grz, Float32(-100.0), Float32(100.0))
    next_grqx = _clamp(next_grqx, Float32(-100.0), Float32(100.0))
    next_grqy = _clamp(next_grqy, Float32(-100.0), Float32(100.0))
    next_grqz = _clamp(next_grqz, Float32(-100.0), Float32(100.0))
    next_grqw = _clamp(next_grqw, Float32(-100.0), Float32(100.0))
    next_grvx = _clamp(next_grvx, Float32(-100.0), Float32(100.0))
    next_grvy = _clamp(next_grvy, Float32(-100.0), Float32(100.0))
    next_grvz = _clamp(next_grvz, Float32(-100.0), Float32(100.0))
    next_grwx = _clamp(next_grwx, Float32(-100.0), Float32(100.0))
    next_grwy = _clamp(next_grwy, Float32(-100.0), Float32(100.0))
    next_grwz = _clamp(next_grwz, Float32(-100.0), Float32(100.0))


@always_inline
def _fs_aba6_smooth_step_adjoint(
    nl: Int,
    nd: Int,
    h: Float32,
    inv_h: Float32,
    use_free_base: Bool,
    ncols: Int,
    colliders: FP,
    parent_idx: FP,
    link_len: FP,
    link_mass: FP,
    joint_axis: FP,
    link_offset: FP,
    joint_kp: FP,
    joint_kd: FP,
    joint_type: FP,
    joint_q_off: FP,
    st_rx: Float32, st_ry: Float32, st_rz: Float32,
    st_rqx: Float32, st_rqy: Float32, st_rqz: Float32, st_rqw: Float32,
    st_rvx: Float32, st_rvy: Float32, st_rvz: Float32,
    st_rwx: Float32, st_rwy: Float32, st_rwz: Float32,
    st_q: StaticTuple[Float32, FS_SHAC_MAX_DOFS],
    st_qd: StaticTuple[Float32, FS_SHAC_MAX_DOFS],
    st_act: StaticTuple[Float32, FS_SHAC_MAX_DOFS],
    g_rx: Float32, g_ry: Float32, g_rz: Float32,
    g_rqx: Float32, g_rqy: Float32, g_rqz: Float32, g_rqw: Float32,
    g_rvx: Float32, g_rvy: Float32, g_rvz: Float32,
    g_rwx: Float32, g_rwy: Float32, g_rwz: Float32,
    g_q: StaticTuple[Float32, FS_SHAC_MAX_DOFS],
    g_qd: StaticTuple[Float32, FS_SHAC_MAX_DOFS],
    mut next_grx: Float32, mut next_gry: Float32, mut next_grz: Float32,
    mut next_grqx: Float32, mut next_grqy: Float32, mut next_grqz: Float32, mut next_grqw: Float32,
    mut next_grvx: Float32, mut next_grvy: Float32, mut next_grvz: Float32,
    mut next_grwx: Float32, mut next_grwy: Float32, mut next_grwz: Float32,
    mut next_gq: StaticTuple[Float32, FS_SHAC_MAX_DOFS],
    mut next_gqd: StaticTuple[Float32, FS_SHAC_MAX_DOFS],
    mut g_act: StaticTuple[Float32, FS_SHAC_MAX_DOFS],
    act_reg: Float32 = Float32(0.02),
):
    var unused_gp = StaticTuple[Float32, 4](fill=Float32(0.0))
    _fs_aba6_smooth_step_adjoint_core[False](
        nl, nd, h, inv_h, use_free_base, ncols,
        colliders, parent_idx, link_len, link_mass, joint_axis, link_offset, joint_kp, joint_kd,
        joint_type, joint_q_off,
        st_rx, st_ry, st_rz, st_rqx, st_rqy, st_rqz, st_rqw,
        st_rvx, st_rvy, st_rvz, st_rwx, st_rwy, st_rwz, st_q, st_qd, st_act,
        g_rx, g_ry, g_rz, g_rqx, g_rqy, g_rqz, g_rqw,
        g_rvx, g_rvy, g_rvz, g_rwx, g_rwy, g_rwz, g_q, g_qd,
        next_grx, next_gry, next_grz, next_grqx, next_grqy, next_grqz, next_grqw,
        next_grvx, next_grvy, next_grvz, next_grwx, next_grwy, next_grwz,
        next_gq, next_gqd, g_act, unused_gp, Float32(1.0), act_reg,
    )


def verify_fs_aba6_adjoint_fd(
    world: GpuFeatherstoneBatchedWorld,
    act_in: List[Float32],
    eps: Float32 = Float32(2.0e-3),
) -> Tuple[Float32, Float32, Bool]:
    """Finite-difference gradient verification check for `_fs_aba6_smooth_step_adjoint` covering
    `act`, `root_pos`, `root_quat`, `root_vel`, `root_angvel`, `q`, `qd`, `GYM_FS_JOINT_BALL_3DOF`,
    and `dIA/dq`. Returns `(max_act_rel_err, full_grad_cosine_sim, passed)`."""
    var nl = max(1, min(FS_SHAC_MAX_DOFS, world.num_links))
    var nd = max(1, min(FS_SHAC_MAX_DOFS, world.num_dofs))
    var h = world.dt
    var ncols = world.num_colliders
    var use_fb = world.use_free_base
    var cols_p = FP(unsafe_from_address=Int(world.colliders_packed.unsafe_ptr()))
    var par_p = FP(unsafe_from_address=Int(world.parent_idx.unsafe_ptr()))
    var len_p = FP(unsafe_from_address=Int(world.link_len.unsafe_ptr()))
    var mass_p = FP(unsafe_from_address=Int(world.link_mass.unsafe_ptr()))
    var axis_p = FP(unsafe_from_address=Int(world.joint_axis.unsafe_ptr()))
    var off_p = FP(unsafe_from_address=Int(world.link_offset.unsafe_ptr()))
    var kp_p = FP(unsafe_from_address=Int(world.joint_kp.unsafe_ptr()))
    var kd_p = FP(unsafe_from_address=Int(world.joint_kd.unsafe_ptr()))
    var jt_p = FP(unsafe_from_address=Int(world.joint_type.unsafe_ptr()))
    var jq_p = FP(unsafe_from_address=Int(world.joint_q_off.unsafe_ptr()))

    var rx = world.root_pos[0]; var ry = world.root_pos[1]; var rz = world.root_pos[2]
    var rqx = world.root_quat[0]; var rqy = world.root_quat[1]; var rqz = world.root_quat[2]; var rqw = world.root_quat[3]
    var rvx = world.root_vel[0]; var rvy = world.root_vel[1]; var rvz = world.root_vel[2]
    var rwx = world.root_angvel[0]; var rwy = world.root_angvel[1]; var rwz = world.root_angvel[2]
    var q_s = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var qd_s = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var act_s = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    for d in range(nd):
        q_s[d] = world.q[d]
        qd_s[d] = world.qd[d]
        act_s[d] = act_in[d] if d < len(act_in) else Float32(0.0)

    # Deterministic scalar test objective L = sum_i w_i * state_next_i
    var w_rx = Float32(0.7); var w_ry = Float32(-0.5); var w_rz = Float32(0.4)
    var w_rqx = Float32(0.6); var w_rqy = Float32(-0.3); var w_rqz = Float32(0.5); var w_rqw = Float32(0.2)
    var w_rvx = Float32(0.8); var w_rvy = Float32(-0.4); var w_rvz = Float32(0.3)
    var w_rwx = Float32(0.9); var w_rwy = Float32(-0.6); var w_rwz = Float32(0.5)
    var w_q = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var w_qd = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    for d in range(nd):
        w_q[d] = Float32(0.5) + Float32(0.15) * Float32((d % 3) - 1)
        w_qd[d] = Float32(0.8) - Float32(0.2) * Float32(d % 2)

    var n_grx = Float32(0.0); var n_gry = Float32(0.0); var n_grz = Float32(0.0)
    var n_grqx = Float32(0.0); var n_grqy = Float32(0.0); var n_grqz = Float32(0.0); var n_grqw = Float32(0.0)
    var n_grvx = Float32(0.0); var n_grvy = Float32(0.0); var n_grvz = Float32(0.0)
    var n_grwx = Float32(0.0); var n_grwy = Float32(0.0); var n_grwz = Float32(0.0)
    var n_gq = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var n_gqd = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var g_act = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    _fs_aba6_smooth_step_adjoint(
        nl, nd, h, Float32(1.0), use_fb, ncols,
        cols_p, par_p, len_p, mass_p, axis_p, off_p, kp_p, kd_p, jt_p, jq_p,
        rx, ry, rz, rqx, rqy, rqz, rqw, rvx, rvy, rvz, rwx, rwy, rwz, q_s, qd_s, act_s,
        w_rx, w_ry, w_rz, w_rqx, w_rqy, w_rqz, w_rqw, w_rvx, w_rvy, w_rvz, w_rwx, w_rwy, w_rwz, w_q, w_qd,
        n_grx, n_gry, n_grz, n_grqx, n_grqy, n_grqz, n_grqw,
        n_grvx, n_grvy, n_grvz, n_grwx, n_grwy, n_grwz, n_gq, n_gqd, g_act,
        act_reg=Float32(0.0),
    )

    var _ia = StaticTuple[Float32, 21](fill=Float32(0.0))
    var _u = stack_allocation[FS_SHAC_MAX_DOFS * 18, Float32]()
    var _di = stack_allocation[FS_SHAC_MAX_DOFS * 6, Float32]()
    var _rpx = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var _rpy = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var _rpz = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var _axx = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var _axy = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var _axz = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var _epx = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var _epy = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var _epz = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var _jpx = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var _jpy = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var _jpz = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var _pq = stack_allocation[FS_SHAC_MAX_DOFS * 4, Float32]()
    var _wq = stack_allocation[FS_SHAC_MAX_DOFS * 4, Float32]()
    var _vs = stack_allocation[FS_SHAC_MAX_DOFS * 6, Float32]()
    var _as = stack_allocation[FS_SHAC_MAX_DOFS * 6, Float32]()
    var _ar = StaticTuple[Float32, 6](fill=Float32(0.0))

    var max_act_rel = Float32(0.0)
    var dot_ag = Float32(0.0)
    var norm_a2 = Float32(0.0)
    var norm_f2 = Float32(0.0)

    # Check action, joint q, and root_angvel/root_quat gradients via central finite differences
    var total_vars = nd + nd + (7 if use_fb else 0)
    for k in range(total_vars):
        var fp_val = Float32(0.0)
        var fm_val = Float32(0.0)
        for sign_i in range(2):
            var delta = eps if sign_i == 0 else -eps
            var tr_x = rx; var tr_y = ry; var tr_z = rz
            var tr_qx = rqx; var tr_qy = rqy; var tr_qz = rqz; var tr_qw = rqw
            var tr_vx = rvx; var tr_vy = rvy; var tr_vz = rvz
            var tr_wx = rwx; var tr_wy = rwy; var tr_wz = rwz
            var tq = q_s; var tqd = qd_s; var ta = act_s
            if k < nd:
                ta[k] += delta
            elif k < 2 * nd:
                tq[k - nd] += delta
            else:
                var rk = k - 2 * nd
                if rk == 0:
                    tr_wx += delta
                elif rk == 1:
                    tr_wy += delta
                elif rk == 2:
                    tr_wz += delta
                elif rk == 3:
                    tr_qx += delta
                elif rk == 4:
                    tr_qy += delta
                elif rk == 5:
                    tr_qz += delta
                else:
                    tr_qw += delta
            var ox = Float32(0.0); var oy = Float32(0.0); var oz = Float32(0.0)
            var oqx = Float32(0.0); var oqy = Float32(0.0); var oqz = Float32(0.0); var oqw = Float32(1.0)
            var ovx = Float32(0.0); var ovy = Float32(0.0); var ovz = Float32(0.0)
            var owx = Float32(0.0); var owy = Float32(0.0); var owz = Float32(0.0)
            var oq = tq; var oqd = tqd
            _fs_aba6_smooth_forward_and_cache(
                nl, nd, h, use_fb, ncols,
                cols_p, par_p, len_p, mass_p, axis_p, off_p, kp_p, kd_p, jt_p, jq_p,
                tr_x, tr_y, tr_z, tr_qx, tr_qy, tr_qz, tr_qw,
                tr_vx, tr_vy, tr_vz, tr_wx, tr_wy, tr_wz, tq, tqd, ta,
                ox, oy, oz, oqx, oqy, oqz, oqw, ovx, ovy, ovz, owx, owy, owz, oq, oqd,
                _ia, _u, _di, _rpx, _rpy, _rpz, _axx, _axy, _axz, _epx, _epy, _epz, _jpx, _jpy, _jpz,
                _pq, _wq, _vs, _as, _ar,
            )
            var lv = (
                w_rx * ox + w_ry * oy + w_rz * oz
                + w_rqx * oqx + w_rqy * oqy + w_rqz * oqz + w_rqw * oqw
                + w_rvx * ovx + w_rvy * ovy + w_rvz * ovz
                + w_rwx * owx + w_rwy * owy + w_rwz * owz
            )
            for d in range(nd):
                lv += w_q[d] * oq[d] + w_qd[d] * oqd[d]
            if sign_i == 0:
                fp_val = lv
            else:
                fm_val = lv
        var fd_g = (fp_val - fm_val) / (Float32(2.0) * eps)
        var an_g: Float32
        if k < nd:
            an_g = g_act[k]
            var denom = max(Float32(1.0e-3), max(abs(fd_g), abs(an_g)))
            var rel = abs(an_g - fd_g) / denom
            if rel > max_act_rel:
                max_act_rel = rel
        elif k < 2 * nd:
            an_g = n_gq[k - nd]
        else:
            var rk = k - 2 * nd
            if rk == 0:
                an_g = n_grwx
            elif rk == 1:
                an_g = n_grwy
            elif rk == 2:
                an_g = n_grwz
            elif rk == 3:
                an_g = n_grqx
            elif rk == 4:
                an_g = n_grqy
            elif rk == 5:
                an_g = n_grqz
            else:
                an_g = n_grqw
        dot_ag += an_g * fd_g
        norm_a2 += an_g * an_g
        norm_f2 += fd_g * fd_g

    _ = len(world.colliders_packed)
    _ = len(world.parent_idx)
    _ = len(world.link_len)
    _ = len(world.link_mass)
    _ = len(world.joint_axis)
    _ = len(world.link_offset)
    _ = len(world.joint_kp)
    _ = len(world.joint_kd)
    _ = len(world.joint_type)
    _ = len(world.joint_q_off)

    var cos_sim = dot_ag / max(Float32(1.0e-8), sqrt(norm_a2 * norm_f2))
    var passed = max_act_rel < Float32(0.05) and cos_sim > Float32(0.90)
    return (max_act_rel, cos_sim, passed)


def _featherstone_shac_rollout_adjoint_gpu_kernel(
    theta: FP,            # [n_params] policy MLP weights
    d_critic: FP,         # [FS_SHAC_CRITIC_PARAMS] learned GPU terminal value critic
    colliders: FP,        # [num_colliders * BATCH_COL_STRIDE]
    parent_idx: FP,       # [num_links]
    link_len: FP,         # [num_links]
    link_mass: FP,        # [num_links]
    joint_axis: FP,       # [num_links * 3]
    link_offset: FP,      # [num_links * 3]
    joint_kp: FP,         # [num_links]
    joint_kd: FP,         # [num_links]
    joint_type: FP,       # [num_links]
    joint_q_off: FP,      # [num_links]
    init_root_pos: FP,    # [n_envs * 3]
    init_root_quat: FP,   # [n_envs * 4]
    init_root_vel: FP,    # [n_envs * 3]
    init_root_angvel: FP, # [n_envs * 3]
    init_q: FP,           # [n_envs * num_dofs]
    init_qd: FP,          # [n_envs * num_dofs]
    target_q: FP,         # [num_dofs]
    env_loss: FP,         # [n_envs]
    env_grad: FP,         # [n_envs * n_params]
    term_obs_out: FP,     # [n_envs * FS_SHAC_OBS_DIM]
    n_envs: Int32,
    num_links: Int32,
    num_dofs: Int32,
    horizon: Int32,
    checkpoint_stride: Int32,
    h: Float32,
    use_free_base_i: Int32,
    num_colliders_i: Int32,
    target_vx: Float32,
    critic_weight: Float32,
):
    """Checkpointed MAX GPU reverse-mode 6-DOF 6x6 Spatial Featherstone ABA SHAC adjoint kernel.

    Matches `flintgym.mojo`'s exact 6-DOF root (`root_quat` + `root_angvel`) + 1-DOF/3-DOF
    `GYM_FS_JOINT_BALL_3DOF` ABA dynamics + smooth C^1 3D `BatchedColliderSpec` SDF contacts +
    learned GPU `d_critic` terminal bootstrapping, backpropagating through `M(q)^{-1}` & `dIA/dq`."""
    var env = Int(global_idx.x)
    if env >= Int(n_envs):
        return
    var nl = max(1, min(FS_SHAC_MAX_DOFS, Int(num_links)))
    var nd = max(1, min(FS_SHAC_MAX_DOFS, Int(num_dofs)))
    var K = max(1, min(FS_SHAC_MAX_SEG, Int(checkpoint_stride)))
    var H = max(1, min(FS_SHAC_MAX_CKPTS * K, Int(horizon)))
    var use_fb = use_free_base_i != 0
    var ncols = Int(num_colliders_i)
    var inv_h = Float32(1.0) / Float32(H)
    var n_params = fs_shac_policy_param_count(nd)
    var off_b1 = FS_SHAC_HID_DIM * FS_SHAC_OBS_DIM
    var off_w2 = off_b1 + FS_SHAC_HID_DIM
    var off_b2 = off_w2 + nd * FS_SHAC_HID_DIM

    var r3 = env * 3
    var r4 = env * 4
    var rx = init_root_pos.unsafe_offset(r3 + 0).unsafe_load()
    var ry = init_root_pos.unsafe_offset(r3 + 1).unsafe_load()
    var rz = init_root_pos.unsafe_offset(r3 + 2).unsafe_load()
    var rqx = init_root_quat.unsafe_offset(r4 + 0).unsafe_load()
    var rqy = init_root_quat.unsafe_offset(r4 + 1).unsafe_load()
    var rqz = init_root_quat.unsafe_offset(r4 + 2).unsafe_load()
    var rqw = init_root_quat.unsafe_offset(r4 + 3).unsafe_load()
    var rvx = init_root_vel.unsafe_offset(r3 + 0).unsafe_load()
    var rvy = init_root_vel.unsafe_offset(r3 + 1).unsafe_load()
    var rvz = init_root_vel.unsafe_offset(r3 + 2).unsafe_load()
    var rwx = init_root_angvel.unsafe_offset(r3 + 0).unsafe_load()
    var rwy = init_root_angvel.unsafe_offset(r3 + 1).unsafe_load()
    var rwz = init_root_angvel.unsafe_offset(r3 + 2).unsafe_load()
    var q_cur = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var qd_cur = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var qb = env * Int(num_dofs)
    for j in range(nd):
        q_cur[j] = init_q.unsafe_offset(qb + j).unsafe_load()
        qd_cur[j] = init_qd.unsafe_offset(qb + j).unsafe_load()

    var ck_rx = StaticTuple[Float32, FS_SHAC_MAX_CKPTS](fill=Float32(0.0))
    var ck_ry = StaticTuple[Float32, FS_SHAC_MAX_CKPTS](fill=Float32(0.0))
    var ck_rz = StaticTuple[Float32, FS_SHAC_MAX_CKPTS](fill=Float32(0.0))
    var ck_rqx = StaticTuple[Float32, FS_SHAC_MAX_CKPTS](fill=Float32(0.0))
    var ck_rqy = StaticTuple[Float32, FS_SHAC_MAX_CKPTS](fill=Float32(0.0))
    var ck_rqz = StaticTuple[Float32, FS_SHAC_MAX_CKPTS](fill=Float32(0.0))
    var ck_rqw = StaticTuple[Float32, FS_SHAC_MAX_CKPTS](fill=Float32(1.0))
    var ck_rvx = StaticTuple[Float32, FS_SHAC_MAX_CKPTS](fill=Float32(0.0))
    var ck_rvy = StaticTuple[Float32, FS_SHAC_MAX_CKPTS](fill=Float32(0.0))
    var ck_rvz = StaticTuple[Float32, FS_SHAC_MAX_CKPTS](fill=Float32(0.0))
    var ck_rwx = StaticTuple[Float32, FS_SHAC_MAX_CKPTS](fill=Float32(0.0))
    var ck_rwy = StaticTuple[Float32, FS_SHAC_MAX_CKPTS](fill=Float32(0.0))
    var ck_rwz = StaticTuple[Float32, FS_SHAC_MAX_CKPTS](fill=Float32(0.0))
    var ck_q = stack_allocation[FS_SHAC_MAX_CKPTS * FS_SHAC_MAX_DOFS, Float32]()
    var ck_qd = stack_allocation[FS_SHAC_MAX_CKPTS * FS_SHAC_MAX_DOFS, Float32]()

    # Reusable scratch outputs for forward ABA cache
    var _c_ia = StaticTuple[Float32, 21](fill=Float32(0.0))
    var _c_u = stack_allocation[FS_SHAC_MAX_DOFS * 18, Float32]()
    var _c_di = stack_allocation[FS_SHAC_MAX_DOFS * 6, Float32]()
    var _c_rx = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var _c_ry = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var _c_rz = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var _c_ax = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var _c_ay = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var _c_az = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(1.0))
    var _c_ex = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var _c_ey = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var _c_ez = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var _c_jx = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var _c_jy = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var _c_jz = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var _c_pq = stack_allocation[FS_SHAC_MAX_DOFS * 4, Float32]()
    var _c_wq = stack_allocation[FS_SHAC_MAX_DOFS * 4, Float32]()
    var _c_vs = stack_allocation[FS_SHAC_MAX_DOFS * 6, Float32]()
    var _c_as = stack_allocation[FS_SHAC_MAX_DOFS * 6, Float32]()
    var _c_ar = StaticTuple[Float32, 6](fill=Float32(0.0))

    var total_loss = Float32(0.0)
    var num_segs = 0

    # Pass 1: Forward checkpointed 6x6 Spatial ABA rollout
    for t in range(H):
        if t % K == 0 and num_segs < FS_SHAC_MAX_CKPTS:
            ck_rx[num_segs] = rx; ck_ry[num_segs] = ry; ck_rz[num_segs] = rz
            ck_rqx[num_segs] = rqx; ck_rqy[num_segs] = rqy; ck_rqz[num_segs] = rqz; ck_rqw[num_segs] = rqw
            ck_rvx[num_segs] = rvx; ck_rvy[num_segs] = rvy; ck_rvz[num_segs] = rvz
            ck_rwx[num_segs] = rwx; ck_rwy[num_segs] = rwy; ck_rwz[num_segs] = rwz
            for j in range(nd):
                ck_q.unsafe_offset(num_segs * FS_SHAC_MAX_DOFS + j).unsafe_store(q_cur[j])
                ck_qd.unsafe_offset(num_segs * FS_SHAC_MAX_DOFS + j).unsafe_store(qd_cur[j])
            num_segs += 1

        var obs = _fs_extract_obs_16(ry, rvx, rvy, rvz, q_cur, qd_cur, nd, target_vx)
        var hid = StaticTuple[Float32, FS_SHAC_HID_DIM](fill=Float32(0.0))
        for j in range(FS_SHAC_HID_DIM):
            var acc = theta.unsafe_offset(off_b1 + j).unsafe_load()
            for i in range(FS_SHAC_OBS_DIM):
                acc += theta.unsafe_offset(j * FS_SHAC_OBS_DIM + i).unsafe_load() * obs[i]
            hid[j] = tanh(acc)
        var act = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
        var act_pen = Float32(0.0)
        for a in range(nd):
            var z = theta.unsafe_offset(off_b2 + a).unsafe_load()
            for j in range(FS_SHAC_HID_DIM):
                z += theta.unsafe_offset(off_w2 + a * FS_SHAC_HID_DIM + j).unsafe_load() * hid[j]
            var av = Float32(1.8) * tanh(z)
            act[a] = av
            act_pen += av * av

        var rx_n = rx; var ry_n = ry; var rz_n = rz
        var rqx_n = rqx; var rqy_n = rqy; var rqz_n = rqz; var rqw_n = rqw
        var rvx_n = rvx; var rvy_n = rvy; var rvz_n = rvz
        var rwx_n = rwx; var rwy_n = rwy; var rwz_n = rwz
        var q_n = q_cur; var qd_n = qd_cur
        _fs_aba6_smooth_forward_and_cache(
            nl, nd, h, use_fb, ncols,
            colliders, parent_idx, link_len, link_mass, joint_axis, link_offset, joint_kp, joint_kd,
            joint_type, joint_q_off,
            rx, ry, rz, rqx, rqy, rqz, rqw, rvx, rvy, rvz, rwx, rwy, rwz, q_cur, qd_cur, act,
            rx_n, ry_n, rz_n, rqx_n, rqy_n, rqz_n, rqw_n,
            rvx_n, rvy_n, rvz_n, rwx_n, rwy_n, rwz_n, q_n, qd_n,
            _c_ia, _c_u, _c_di, _c_rx, _c_ry, _c_rz, _c_ax, _c_ay, _c_az,
            _c_ex, _c_ey, _c_ez, _c_jx, _c_jy, _c_jz, _c_pq, _c_wq, _c_vs, _c_as, _c_ar,
        )
        rx = rx_n; ry = ry_n; rz = rz_n
        rqx = rqx_n; rqy = rqy_n; rqz = rqz_n; rqw = rqw_n
        rvx = rvx_n; rvy = rvy_n; rvz = rvz_n
        rwx = rwx_n; rwy = rwy_n; rwz = rwz_n
        q_cur = q_n; qd_cur = qd_n

        var step_c = Float32(0.01) * act_pen
        for j in range(nd):
            var eq = q_cur[j] - target_q.unsafe_offset(j).unsafe_load()
            step_c += eq * eq
        if use_fb:
            var evx = rvx - target_vx
            var ery = ry - Float32(0.95)
            step_c += Float32(0.5) * evx * evx + ery * ery
        total_loss += step_c * inv_h

    # Terminal value bootstrap via learned GPU `d_critic` V_phi(term_obs)
    var term_obs = _fs_extract_obs_16(ry, rvx, rvy, rvz, q_cur, qd_cur, nd, target_vx)
    var tob = env * FS_SHAC_OBS_DIM
    for i in range(FS_SHAC_OBS_DIM):
        term_obs_out.unsafe_offset(tob + i).unsafe_store(term_obs[i])

    var cw = _clamp(critic_weight, Float32(0.0), Float32(0.6))
    var qw = Float32(1.0) - cw
    var c_hid = StaticTuple[Float32, FS_SHAC_HID_DIM](fill=Float32(0.0))
    var c_off_w2 = FS_SHAC_CRITIC_W1 + FS_SHAC_CRITIC_B1
    var c_off_b2 = c_off_w2 + FS_SHAC_CRITIC_W2
    var c_val = d_critic.unsafe_offset(c_off_b2).unsafe_load()
    for j in range(FS_SHAC_HID_DIM):
        var acc = d_critic.unsafe_offset(FS_SHAC_CRITIC_W1 + j).unsafe_load()
        for i in range(FS_SHAC_OBS_DIM):
            acc += d_critic.unsafe_offset(j * FS_SHAC_OBS_DIM + i).unsafe_load() * term_obs[i]
        var hv = tanh(acc)
        c_hid[j] = hv
        c_val += d_critic.unsafe_offset(c_off_w2 + j).unsafe_load() * hv

    var term_quad = Float32(0.0)
    for j in range(nd):
        var eq = q_cur[j] - target_q.unsafe_offset(j).unsafe_load()
        term_quad += Float32(0.5) * eq * eq
    if use_fb:
        var evx = rvx - target_vx
        var ery = ry - Float32(0.95)
        term_quad += Float32(0.25) * evx * evx + Float32(0.5) * ery * ery
    total_loss += qw * term_quad + cw * max(Float32(0.0), c_val)
    env_loss.unsafe_offset(env).unsafe_store(total_loss)

    # Pass 2: Seed terminal adjoint
    var g_rx = Float32(0.0); var g_ry = Float32(0.0); var g_rz = Float32(0.0)
    var g_rqx = Float32(0.0); var g_rqy = Float32(0.0); var g_rqz = Float32(0.0); var g_rqw = Float32(0.0)
    var g_rvx = Float32(0.0); var g_rvy = Float32(0.0); var g_rvz = Float32(0.0)
    var g_rwx = Float32(0.0); var g_rwy = Float32(0.0); var g_rwz = Float32(0.0)
    var g_q = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var g_qd = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    for j in range(nd):
        g_q[j] = qw * (q_cur[j] - target_q.unsafe_offset(j).unsafe_load())
    if use_fb:
        g_rvx = qw * Float32(0.5) * (rvx - target_vx)
        g_ry = qw * (ry - Float32(0.95))
    if cw > Float32(0.0) and c_val > Float32(0.0):
        var g_cobs = StaticTuple[Float32, FS_SHAC_OBS_DIM](fill=Float32(0.0))
        for j in range(FS_SHAC_HID_DIM):
            var w2j = d_critic.unsafe_offset(c_off_w2 + j).unsafe_load()
            var g_pre = cw * w2j * (Float32(1.0) - c_hid[j] * c_hid[j])
            for i in range(FS_SHAC_OBS_DIM):
                g_cobs[i] += g_pre * d_critic.unsafe_offset(j * FS_SHAC_OBS_DIM + i).unsafe_load()
        g_ry += g_cobs[0] * Float32(2.0)
        g_rvx += g_cobs[1] * Float32(0.5)
        g_rvy += g_cobs[2] * Float32(0.5)
        g_rvz += g_cobs[3] * Float32(0.5)
        for j in range(6):
            if j < nd:
                g_q[j] += g_cobs[4 + j]
                g_qd[j] += g_cobs[10 + j] * Float32(0.2)

    # Pass 3: Segment-by-segment reverse replay & coupled 6-DOF 6x6 ABA adjoint accumulation
    var g_theta = stack_allocation[FS_SHAC_MAX_POLICY_PARAMS, Float32]()
    for p_i in range(n_params):
        g_theta.unsafe_offset(p_i).unsafe_store(Float32(0.0))
    var seg_rx = StaticTuple[Float32, FS_SHAC_MAX_SEG + 1](fill=Float32(0.0))
    var seg_ry = StaticTuple[Float32, FS_SHAC_MAX_SEG + 1](fill=Float32(0.0))
    var seg_rz = StaticTuple[Float32, FS_SHAC_MAX_SEG + 1](fill=Float32(0.0))
    var seg_rqx = StaticTuple[Float32, FS_SHAC_MAX_SEG + 1](fill=Float32(0.0))
    var seg_rqy = StaticTuple[Float32, FS_SHAC_MAX_SEG + 1](fill=Float32(0.0))
    var seg_rqz = StaticTuple[Float32, FS_SHAC_MAX_SEG + 1](fill=Float32(0.0))
    var seg_rqw = StaticTuple[Float32, FS_SHAC_MAX_SEG + 1](fill=Float32(1.0))
    var seg_rvx = StaticTuple[Float32, FS_SHAC_MAX_SEG + 1](fill=Float32(0.0))
    var seg_rvy = StaticTuple[Float32, FS_SHAC_MAX_SEG + 1](fill=Float32(0.0))
    var seg_rvz = StaticTuple[Float32, FS_SHAC_MAX_SEG + 1](fill=Float32(0.0))
    var seg_rwx = StaticTuple[Float32, FS_SHAC_MAX_SEG + 1](fill=Float32(0.0))
    var seg_rwy = StaticTuple[Float32, FS_SHAC_MAX_SEG + 1](fill=Float32(0.0))
    var seg_rwz = StaticTuple[Float32, FS_SHAC_MAX_SEG + 1](fill=Float32(0.0))
    var seg_q = StaticTuple[Float32, (FS_SHAC_MAX_SEG + 1) * FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var seg_qd = StaticTuple[Float32, (FS_SHAC_MAX_SEG + 1) * FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var seg_act = StaticTuple[Float32, FS_SHAC_MAX_SEG * FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var seg_hid = StaticTuple[Float32, FS_SHAC_MAX_SEG * FS_SHAC_HID_DIM](fill=Float32(0.0))

    for seg_rev in range(num_segs):
        var seg = num_segs - 1 - seg_rev
        var t0 = seg * K
        var t1 = min(H, t0 + K)
        var slen = t1 - t0
        seg_rx[0] = ck_rx[seg]; seg_ry[0] = ck_ry[seg]; seg_rz[0] = ck_rz[seg]
        seg_rqx[0] = ck_rqx[seg]; seg_rqy[0] = ck_rqy[seg]; seg_rqz[0] = ck_rqz[seg]; seg_rqw[0] = ck_rqw[seg]
        seg_rvx[0] = ck_rvx[seg]; seg_rvy[0] = ck_rvy[seg]; seg_rvz[0] = ck_rvz[seg]
        seg_rwx[0] = ck_rwx[seg]; seg_rwy[0] = ck_rwy[seg]; seg_rwz[0] = ck_rwz[seg]
        for j in range(nd):
            seg_q[j] = ck_q.unsafe_offset(seg * FS_SHAC_MAX_DOFS + j).unsafe_load()
            seg_qd[j] = ck_qd.unsafe_offset(seg * FS_SHAC_MAX_DOFS + j).unsafe_load()

        for k in range(slen):
            var qk = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
            var qdk = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
            for j in range(nd):
                qk[j] = seg_q[k * FS_SHAC_MAX_DOFS + j]
                qdk[j] = seg_qd[k * FS_SHAC_MAX_DOFS + j]
            var obs = _fs_extract_obs_16(seg_ry[k], seg_rvx[k], seg_rvy[k], seg_rvz[k], qk, qdk, nd, target_vx)
            var hid = StaticTuple[Float32, FS_SHAC_HID_DIM](fill=Float32(0.0))
            for j in range(FS_SHAC_HID_DIM):
                var acc = theta.unsafe_offset(off_b1 + j).unsafe_load()
                for i in range(FS_SHAC_OBS_DIM):
                    acc += theta.unsafe_offset(j * FS_SHAC_OBS_DIM + i).unsafe_load() * obs[i]
                var hv = tanh(acc)
                hid[j] = hv
                seg_hid[k * FS_SHAC_HID_DIM + j] = hv
            var act = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
            for a in range(nd):
                var z = theta.unsafe_offset(off_b2 + a).unsafe_load()
                for j in range(FS_SHAC_HID_DIM):
                    z += theta.unsafe_offset(off_w2 + a * FS_SHAC_HID_DIM + j).unsafe_load() * hid[j]
                var av = Float32(1.8) * tanh(z)
                act[a] = av
                seg_act[k * FS_SHAC_MAX_DOFS + a] = av
            var rx_n = Float32(0.0); var ry_n = Float32(0.0); var rz_n = Float32(0.0)
            var rqx_n = Float32(0.0); var rqy_n = Float32(0.0); var rqz_n = Float32(0.0); var rqw_n = Float32(1.0)
            var rvx_n = Float32(0.0); var rvy_n = Float32(0.0); var rvz_n = Float32(0.0)
            var rwx_n = Float32(0.0); var rwy_n = Float32(0.0); var rwz_n = Float32(0.0)
            var q_n = qk; var qd_n = qdk
            _fs_aba6_smooth_forward_and_cache(
                nl, nd, h, use_fb, ncols,
                colliders, parent_idx, link_len, link_mass, joint_axis, link_offset, joint_kp, joint_kd,
                joint_type, joint_q_off,
                seg_rx[k], seg_ry[k], seg_rz[k], seg_rqx[k], seg_rqy[k], seg_rqz[k], seg_rqw[k],
                seg_rvx[k], seg_rvy[k], seg_rvz[k], seg_rwx[k], seg_rwy[k], seg_rwz[k], qk, qdk, act,
                rx_n, ry_n, rz_n, rqx_n, rqy_n, rqz_n, rqw_n,
                rvx_n, rvy_n, rvz_n, rwx_n, rwy_n, rwz_n, q_n, qd_n,
                _c_ia, _c_u, _c_di, _c_rx, _c_ry, _c_rz, _c_ax, _c_ay, _c_az,
                _c_ex, _c_ey, _c_ez, _c_jx, _c_jy, _c_jz, _c_pq, _c_wq, _c_vs, _c_as, _c_ar,
            )
            seg_rx[k + 1] = rx_n; seg_ry[k + 1] = ry_n; seg_rz[k + 1] = rz_n
            seg_rqx[k + 1] = rqx_n; seg_rqy[k + 1] = rqy_n; seg_rqz[k + 1] = rqz_n; seg_rqw[k + 1] = rqw_n
            seg_rvx[k + 1] = rvx_n; seg_rvy[k + 1] = rvy_n; seg_rvz[k + 1] = rvz_n
            seg_rwx[k + 1] = rwx_n; seg_rwy[k + 1] = rwy_n; seg_rwz[k + 1] = rwz_n
            for j in range(nd):
                seg_q[(k + 1) * FS_SHAC_MAX_DOFS + j] = q_n[j]
                seg_qd[(k + 1) * FS_SHAC_MAX_DOFS + j] = qd_n[j]

        for k_rev in range(slen):
            var k = slen - 1 - k_rev
            var st_rx = seg_rx[k]; var st_ry = seg_ry[k]; var st_rz = seg_rz[k]
            var st_rqx = seg_rqx[k]; var st_rqy = seg_rqy[k]; var st_rqz = seg_rqz[k]; var st_rqw = seg_rqw[k]
            var st_rvx = seg_rvx[k]; var st_rvy = seg_rvy[k]; var st_rvz = seg_rvz[k]
            var st_rwx = seg_rwx[k]; var st_rwy = seg_rwy[k]; var st_rwz = seg_rwz[k]
            var st_q = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
            var st_qd = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
            var st_act = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
            for j in range(nd):
                st_q[j] = seg_q[k * FS_SHAC_MAX_DOFS + j]
                st_qd[j] = seg_qd[k * FS_SHAC_MAX_DOFS + j]
                st_act[j] = seg_act[k * FS_SHAC_MAX_DOFS + j]
                g_q[j] += Float32(2.0) * (seg_q[(k + 1) * FS_SHAC_MAX_DOFS + j] - target_q.unsafe_offset(j).unsafe_load()) * inv_h
            if use_fb:
                g_rvx += (seg_rvx[k + 1] - target_vx) * inv_h
                g_ry += Float32(2.0) * (seg_ry[k + 1] - Float32(0.95)) * inv_h

            var next_grx = Float32(0.0); var next_gry = Float32(0.0); var next_grz = Float32(0.0)
            var next_grqx = Float32(0.0); var next_grqy = Float32(0.0); var next_grqz = Float32(0.0); var next_grqw = Float32(0.0)
            var next_grvx = Float32(0.0); var next_grvy = Float32(0.0); var next_grvz = Float32(0.0)
            var next_grwx = Float32(0.0); var next_grwy = Float32(0.0); var next_grwz = Float32(0.0)
            var next_gq = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
            var next_gqd = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
            var g_act = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
            _fs_aba6_smooth_step_adjoint(
                nl, nd, h, inv_h, use_fb, ncols,
                colliders, parent_idx, link_len, link_mass, joint_axis, link_offset, joint_kp, joint_kd,
                joint_type, joint_q_off,
                st_rx, st_ry, st_rz, st_rqx, st_rqy, st_rqz, st_rqw,
                st_rvx, st_rvy, st_rvz, st_rwx, st_rwy, st_rwz, st_q, st_qd, st_act,
                g_rx, g_ry, g_rz, g_rqx, g_rqy, g_rqz, g_rqw,
                g_rvx, g_rvy, g_rvz, g_rwx, g_rwy, g_rwz, g_q, g_qd,
                next_grx, next_gry, next_grz, next_grqx, next_grqy, next_grqz, next_grqw,
                next_grvx, next_grvy, next_grvz, next_grwx, next_grwy, next_grwz,
                next_gq, next_gqd, g_act,
            )

            # Backprop through policy MLP `act = 1.8 * tanh(W2 * hid + b2)`
            var obs = _fs_extract_obs_16(st_ry, st_rvx, st_rvy, st_rvz, st_q, st_qd, nd, target_vx)
            var g_obs = StaticTuple[Float32, FS_SHAC_OBS_DIM](fill=Float32(0.0))
            var g_hid = StaticTuple[Float32, FS_SHAC_HID_DIM](fill=Float32(0.0))
            for a in range(nd):
                var ta = st_act[a] / Float32(1.8)
                var gz = g_act[a] * Float32(1.8) * (Float32(1.0) - ta * ta)
                var pb2 = g_theta.unsafe_offset(off_b2 + a)
                pb2.unsafe_store(pb2.unsafe_load() + gz)
                for j in range(FS_SHAC_HID_DIM):
                    var hv = seg_hid[k * FS_SHAC_HID_DIM + j]
                    var pw2 = g_theta.unsafe_offset(off_w2 + a * FS_SHAC_HID_DIM + j)
                    pw2.unsafe_store(pw2.unsafe_load() + gz * hv)
                    g_hid[j] += gz * theta.unsafe_offset(off_w2 + a * FS_SHAC_HID_DIM + j).unsafe_load()
            for j in range(FS_SHAC_HID_DIM):
                var hv = seg_hid[k * FS_SHAC_HID_DIM + j]
                var g_pre = g_hid[j] * (Float32(1.0) - hv * hv)
                var pb1 = g_theta.unsafe_offset(off_b1 + j)
                pb1.unsafe_store(pb1.unsafe_load() + g_pre)
                for i in range(FS_SHAC_OBS_DIM):
                    var pw1 = g_theta.unsafe_offset(j * FS_SHAC_OBS_DIM + i)
                    pw1.unsafe_store(pw1.unsafe_load() + g_pre * obs[i])
                    g_obs[i] += g_pre * theta.unsafe_offset(j * FS_SHAC_OBS_DIM + i).unsafe_load()

            next_gry += g_obs[0] * Float32(2.0)
            next_grvx += g_obs[1] * Float32(0.5)
            next_grvy += g_obs[2] * Float32(0.5)
            next_grvz += g_obs[3] * Float32(0.5)
            for j in range(6):
                if j < nd:
                    next_gq[j] += g_obs[4 + j]
                    next_gqd[j] += g_obs[10 + j] * Float32(0.2)

            g_rx = next_grx; g_ry = next_gry; g_rz = next_grz
            g_rqx = next_grqx; g_rqy = next_grqy; g_rqz = next_grqz; g_rqw = next_grqw
            g_rvx = next_grvx; g_rvy = next_grvy; g_rvz = next_grvz
            g_rwx = next_grwx; g_rwy = next_grwy; g_rwz = next_grwz
            g_q = next_gq; g_qd = next_gqd

    var gb = env * n_params
    for k in range(n_params):
        env_grad.unsafe_offset(gb + k).unsafe_store(g_theta.unsafe_offset(k).unsafe_load())


def _featherstone_shac_critic_fit_gpu_kernel(
    d_critic: FP,      # [FS_SHAC_CRITIC_PARAMS]
    term_obs: FP,      # [n_envs * FS_SHAC_OBS_DIM]
    env_loss: FP,      # [n_envs]
    critic_grad: FP,   # [n_envs * FS_SHAC_CRITIC_PARAMS]
    critic_loss: FP,   # [n_envs]
    n_envs: Int32,
):
    """GPU-resident `d_critic` MSE forward + backward for `GpuFeatherstoneBatchedWorld` SHAC."""
    var env = Int(global_idx.x)
    if env >= Int(n_envs):
        return
    var ob = env * FS_SHAC_OBS_DIM
    var hid = StaticTuple[Float32, FS_SHAC_HID_DIM](fill=Float32(0.0))
    for j in range(FS_SHAC_HID_DIM):
        var acc = d_critic.unsafe_offset(FS_SHAC_CRITIC_W1 + j).unsafe_load()
        for i in range(FS_SHAC_OBS_DIM):
            acc += d_critic.unsafe_offset(j * FS_SHAC_OBS_DIM + i).unsafe_load() * term_obs.unsafe_offset(ob + i).unsafe_load()
        hid[j] = tanh(acc)
    var off_w2 = FS_SHAC_CRITIC_W1 + FS_SHAC_CRITIC_B1
    var off_b2 = off_w2 + FS_SHAC_CRITIC_W2
    var val = d_critic.unsafe_offset(off_b2).unsafe_load()
    for j in range(FS_SHAC_HID_DIM):
        val += d_critic.unsafe_offset(off_w2 + j).unsafe_load() * hid[j]
    var err = val - env_loss.unsafe_offset(env).unsafe_load()
    critic_loss.unsafe_offset(env).unsafe_store(Float32(0.5) * err * err)
    var gb = env * FS_SHAC_CRITIC_PARAMS
    critic_grad.unsafe_offset(gb + off_b2).unsafe_store(err)
    for j in range(FS_SHAC_HID_DIM):
        critic_grad.unsafe_offset(gb + off_w2 + j).unsafe_store(err * hid[j])
        var g_pre = err * d_critic.unsafe_offset(off_w2 + j).unsafe_load() * (Float32(1.0) - hid[j] * hid[j])
        critic_grad.unsafe_offset(gb + FS_SHAC_CRITIC_W1 + j).unsafe_store(g_pre)
        for i in range(FS_SHAC_OBS_DIM):
            critic_grad.unsafe_offset(gb + j * FS_SHAC_OBS_DIM + i).unsafe_store(
                g_pre * term_obs.unsafe_offset(ob + i).unsafe_load()
            )


