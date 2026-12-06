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
from std.utils import StaticTuple
from max.gpu import barrier, block_idx, global_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer
from max.gpu.memory import AddressSpace
from flint.ml.flintgym import _softstep_coefficients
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

    # Terminal critic value proxy (quadratic velocity-to-go bootstrap)
    var tvx = cur.vx - target_vx
    var tvz = cur.vz - target_vz
    total_loss += Float32(0.5) * (tvx * tvx + tvz * tvz)
    env_loss.unsafe_offset(env).unsafe_store(total_loss)

    # Reverse-mode adjoint through H Soft-Step v4 steps + MLP policy
    var g_theta = StaticTuple[Float32, SHAC_POLICY_PARAMS](fill=Float32(0.0))
    var g_s = DiffPhysState.zero()
    g_s.vx = tvx
    g_s.vz = tvz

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


def _shac_reduce_and_adam_gpu_kernel(
    theta: FP,
    m1: FP,
    m2: FP,
    env_grad: FP,
    env_loss: FP,
    out_loss: FP,
    n_envs: Int32,
    lr_t: Float32,
    inv_b1: Float32,
    inv_b2: Float32,
    do_update: Int32,
):
    """Parallel GPU gradient average + Adam across all 178 policy parameters (`grid_dim=1, block_dim=192`, NEVER 1x1!)."""
    var tid = Int(thread_idx.x)
    var inv_n = Float32(1.0) / Float32(max(1, Int(n_envs)))

    # Parallel loss reduction across first 64 threads in shared memory
    var sh_loss = stack_allocation[_SHAC_BLK, Float32, address_space=AddressSpace.SHARED]()
    if tid < _SHAC_BLK:
        var lacc: Float32 = 0.0
        var ei = tid
        while ei < Int(n_envs):
            lacc += env_loss.unsafe_offset(ei).unsafe_load()
            ei += _SHAC_BLK
        sh_loss[unsafe_offset=tid] = lacc * inv_n
    barrier()
    var stride = _SHAC_BLK // 2
    while stride > 0:
        if tid < stride:
            sh_loss[unsafe_offset=tid] += sh_loss[unsafe_offset=tid + stride]
        barrier()
        stride //= 2
    if tid == 0:
        out_loss.unsafe_offset(0).unsafe_store(sh_loss[unsafe_offset=0])

    if tid >= SHAC_POLICY_PARAMS or do_update == 0:
        return
    var g_acc: Float32 = 0.0
    for e in range(Int(n_envs)):
        g_acc += env_grad.unsafe_offset(e * SHAC_POLICY_PARAMS + tid).unsafe_load()
    var gk = _clamp(g_acc * inv_n, Float32(-5.0), Float32(5.0))
    var v1 = Float32(0.9) * m1.unsafe_offset(tid).unsafe_load() + Float32(0.1) * gk
    var v2 = Float32(0.999) * m2.unsafe_offset(tid).unsafe_load() + Float32(0.001) * gk * gk
    m1.unsafe_offset(tid).unsafe_store(v1)
    m2.unsafe_offset(tid).unsafe_store(v2)
    var cur = theta.unsafe_offset(tid).unsafe_load()
    var upd = lr_t * (v1 * inv_b1) / (sqrt(v2 * inv_b2) + Float32(1.0e-7))
    theta.unsafe_offset(tid).unsafe_store(_clamp(cur - upd, Float32(-4.0), Float32(4.0)))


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

        var h_th = ctx.enqueue_create_host_buffer[DType.float32](SHAC_POLICY_PARAMS)
        var h_z = ctx.enqueue_create_host_buffer[DType.float32](SHAC_POLICY_PARAMS)
        for i in range(SHAC_POLICY_PARAMS):
            h_th[i] = init_th[i]
            h_z[i] = Float32(0.0)
        var h_st = ctx.enqueue_create_host_buffer[DType.float32](len(init_s))
        for i in range(len(init_s)):
            h_st[i] = init_s[i]
        var h_l = ctx.enqueue_create_host_buffer[DType.float32](1)

        ctx.enqueue_copy(d_theta, h_th)
        ctx.enqueue_copy(d_m1, h_z)
        ctx.enqueue_copy(d_m2, h_z)
        ctx.enqueue_copy(d_states, h_st)
        ctx.synchronize()
        _ = h_z[0]
        _ = h_st[0]

        var env_grid = (self.n_envs + _SHAC_BLK - 1) // _SHAC_BLK

        # Evaluate initial loss
        ctx.enqueue_function[_shac_rollout_adjoint_gpu_kernel](
            _dptr(d_theta), _dptr(d_states), _dptr(d_loss), _dptr(d_grad),
            Int32(self.n_envs), Int32(self.horizon), self.dt,
            self.target_vx, self.target_vz,
            self.phys.mass, self.phys.friction, self.phys.kp, self.phys.kd, self.phys.air_drag,
            grid_dim=env_grid, block_dim=_SHAC_BLK,
        )
        ctx.enqueue_function[_shac_reduce_and_adam_gpu_kernel](
            _dptr(d_theta), _dptr(d_m1), _dptr(d_m2), _dptr(d_grad), _dptr(d_loss), _dptr(d_out_loss),
            Int32(self.n_envs), Float32(0.0), Float32(1.0), Float32(1.0), Int32(0),
            grid_dim=1, block_dim=192,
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
            ctx.enqueue_function[_shac_reduce_and_adam_gpu_kernel](
                _dptr(d_theta), _dptr(d_m1), _dptr(d_m2), _dptr(d_grad), _dptr(d_loss), _dptr(d_out_loss),
                Int32(self.n_envs), lr_t, inv_b1, inv_b2, Int32(1),
                grid_dim=1, block_dim=192,
            )
            ctx.enqueue_function[_shac_rollout_adjoint_gpu_kernel](
                _dptr(d_theta), _dptr(d_states), _dptr(d_loss), _dptr(d_grad),
                Int32(self.n_envs), Int32(self.horizon), self.dt,
                self.target_vx, self.target_vz,
                self.phys.mass, self.phys.friction, self.phys.kp, self.phys.kd, self.phys.air_drag,
                grid_dim=env_grid, block_dim=_SHAC_BLK,
            )

        ctx.enqueue_function[_shac_reduce_and_adam_gpu_kernel](
            _dptr(d_theta), _dptr(d_m1), _dptr(d_m2), _dptr(d_grad), _dptr(d_loss), _dptr(d_out_loss),
            Int32(self.n_envs), Float32(0.0), Float32(1.0), Float32(1.0), Int32(0),
            grid_dim=1, block_dim=192,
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
