"""FlintGym: Single-Source Batched Soft-Step v4 Physics + PPO/AMP Trainer (`flint.ml.flintgym`).

Pure-Mojo 1.2 Physical-AI training and deployment core:
- `BatchedRigidWorld`: single-source SoA multi-env physics aligned with Flint's Soft-Step v4
  rigid-body dynamics (multiplicative delta-quaternion integration, implicit angular damping,
  Soft-Step v4 compliant ground contacts + Coulomb friction, and active-PD articulated joint
  motors). Runs the exact same `@always_inline` physics equations on both MAX GPU (`step_gpu`)
  and CPU (`step_cpu`) for zero sim-to-game domain gap.
- `RolloutBuffer`: vectorized `[horizon, num_envs]` rollout storage + normalized GAE advantages.
- `PpoAmpTrainer`: clipped PPO actor-critic + Adversarial Motion Prior (AMP) LSGAN style
  discriminator (`(s_t, s_{t+1})` transition classifier) with analytic backward + Adam updates.
- `NeuralPolicyComponent` (`SerializableComponent`): compact exported actor MLP supporting
  `.safetensors` export/load (100% compatible with `flint.ml.safetensors.SafeTensorWeights`)
  and deterministic CPU inference in `<0.1 ms`.
"""

from std.collections import List
from std.ffi import external_call
from std.math import abs, atan2, cos, exp, isfinite, log, max, min, sin, sqrt, tanh
from std.memory import bitcast
from std.utils import StaticTuple
from max.gpu import block_idx, global_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer
from flint.platform.max_context import open_max_context
from flint.app.engine_app import (
    EngineApp,
    EnginePlugin,
    FixedTime,
    FrameTime,
    Resources,
    STAGE_FIXED_UPDATE,
)
from flint.assets.json import JsonDocument, parse_json
from flint.ai.agent_env import (
    ACTION_SPACE_CONTINUOUS,
    ACTION_SPACE_DISCRETE,
    ACTION_SPACE_HYBRID,
    ActionSpec,
    AgentEnv,
    MultiAgentEnv,
    MultiAgentStepResult,
)
from flint.ai.arena import SelfPlayLeague, VecAgentEnv
from flint.core.jobs import JobPool, run_parallel_ctx
from flint.core.math import Quat, Vec3
from flint.core.serial import BlobReader, BlobWriter, fourcc
from flint.ecs.world import STORAGE_TABLE, ParallelCommands, World, comp_hash64
from flint.physics.articulation import ARTIC_JOINT_FREE, FeatherstoneArticulation
from flint.physics.plugin import RigidBodyComponent
from flint.physics.world import (
    BODY_MOTION_DYNAMIC,
    BODY_SHAPE_BOX,
    BODY_SHAPE_SPHERE,
    PhysicsWorld,
)
from flint.ml.gpu import (
    FP,
    REDUCE_BLOCK,
    TC_ACT_NONE,
    TC_ACT_TANH,
    _atomic_add_f32,
    _block_reduce_sum_128,
    _dptr,
    launch_reduce_bias_dev,
    launch_reduce_sum_dev,
    launch_tc_grad_w_dev,
    launch_tc_matmul_dev,
    launch_zero_f32_dev,
    max_stream_handle,
)
from flint.ml.safetensors import SafeTensorWeights
from flint.ml.vk_interop import SharedGpuBuffer, SharedGpuTimeline
from flint.platform.os import write_bytes
from flint.scene.scene import ComponentRegistry
from flint.scene.transform_hierarchy import LocalTransform, SerializableComponent

# ---------------------------------------------------------------------------
# Environment & Policy Constants
# ---------------------------------------------------------------------------

comptime GYM_NUM_JOINTS: Int = 4
comptime GYM_OBS_DIM: Int = 16   # h, vx, vy, vz, qx, qy, wx, wy, 4*j_ang, 4*j_vel
comptime GYM_ACT_DIM: Int = 4    # 4 active-PD target joint angles
comptime GYM_DEFAULT_HIDDEN: Int = 32
comptime _TWO_PI: Float32 = 6.28318530
comptime _LOG_SQRT_2PI: Float32 = 0.91893853


@always_inline
def _clamp(v: Float32, lo: Float32, hi: Float32) -> Float32:
    if not isfinite(v):
        return lo
    return max(lo, min(hi, v))


@always_inline
def _xorshift32(mut state: UInt32) -> Float32:
    var x = state
    x ^= x << UInt32(13)
    x ^= x >> UInt32(17)
    x ^= x << UInt32(5)
    state = x
    return Float32(x & UInt32(0x00FFFFFF)) / Float32(16777216.0)


@always_inline
def _rand_normal(mut state: UInt32) -> Float32:
    var u1 = max(Float32(1.0e-6), _xorshift32(state))
    var u2 = _xorshift32(state)
    return sqrt(Float32(-2.0) * log(u1)) * cos(_TWO_PI * u2)


# ---------------------------------------------------------------------------
# Single-Source Soft-Step v4 Rigid-Body + Active-PD Physics Step (CPU & MAX GPU)
# ---------------------------------------------------------------------------


@always_inline
def _softstep_coefficients(hertz: Float32, damping_ratio: Float32, h: Float32) -> Tuple[Float32, Float32, Float32]:
    """Soft-Step v4 contact softness coefficients matching `flint.physics.solver.Softness`."""
    var omega = _TWO_PI * hertz
    var a1 = Float32(2.0) * damping_ratio + h * omega
    var a2 = h * omega * a1
    var a3 = Float32(1.0) / (Float32(1.0) + a2)
    var bias_rate = omega / a1
    var mass_coeff = a2 * a3
    var impulse_coeff = a3
    return bias_rate, mass_coeff, impulse_coeff


# ============================================================================
# Unified 3D Spatial 6x6 Featherstone GPU ABA + `BatchedColliderSpec` SDF
# ============================================================================

comptime GYM_V2_NUM_LIMBS: Int = 15   # Pelvis, Spine, Chest, Head, L/R Arm+ForeArm, L/R Thigh+Shin+Foot, Guide
comptime GYM_V2_ACT_DIM: Int = 15     # 15 active-PD articulated joint motors
comptime GYM_V2_OBS_DIM: Int = 48     # h, vel3, quat4, angvel3, 15*j_ang, 15*j_vel, 4*contacts, 3*target = 48
comptime GYM_V2_3DOF_OBS_DIM: Int = 11 + GYM_V2_NUM_LIMBS * 6 + 7  # 11 root + 45 rotvec + 45 angvel + 7 aux = 108 (1:1 AmpSomaBridge)
comptime GYM_V2_HIDDEN: Int = 64      # Tensor-Core `mma` 16x8x16 aligned
comptime GYM_V2_AAA_INSTANCE_WORDS: Int = 40  # Exact `BIND_AAA_INSTANCES` 160-byte stride

comptime BATCH_COL_PLANE: Int = 0
comptime BATCH_COL_SPHERE: Int = 1
comptime BATCH_COL_BOX: Int = 2
comptime BATCH_COL_HEIGHTFIELD: Int = 3
comptime BATCH_COL_STRIDE: Int = 8  # kind, cx, cy, cz, hx, hy, hz, friction
comptime BATCH_MB_LIMBS: Int = 4    # L_Upper, L_Lower, R_Upper, R_Lower
comptime BATCH_MB_OBS_DIM: Int = 24
comptime GYM_FS_MAX_LINKS: Int = 32
comptime GYM_FS_MAX_DOFS: Int = 48
comptime GYM_FS_ABA_SCRATCH_PER_LINK: Int = 92  # wq(4)+par_q(4)+jp(3)+r_par(3)+ep(3)+ax_w(3)+v(6)+c(6)+IA(21)+pA(6)+U(18)+D_inv(6)+u(3)+a(6)


@always_inline
def gym_fs_aba_scratch_stride(num_links: Int, num_dofs: Int) -> Int:
    """Per-environment Float32 stride in persistent `d_aba_scratch` / `aba_scratch` (#045)."""
    var nl = min(GYM_FS_MAX_LINKS, max(1, num_links))
    var nd = min(GYM_FS_MAX_DOFS, max(1, num_dofs))
    return nd * 3 + nl * GYM_FS_ABA_SCRATCH_PER_LINK
comptime GYM_FS_JOINT_REVOLUTE: Int = 0
comptime GYM_FS_JOINT_BALL_3DOF: Int = 1


@fieldwise_init
struct BatchedColliderSpec(Copyable, ImplicitlyCopyable, Movable):
    """Scene collider mirrored into `GpuFeatherstoneBatchedWorld` (plane, sphere, box, or heightfield)."""

    var kind: Int
    var cx: Float32
    var cy: Float32
    var cz: Float32
    var hx: Float32
    var hy: Float32
    var hz: Float32
    var friction: Float32

    @staticmethod
    def ground_plane(y: Float32 = 0.0, friction: Float32 = 0.85) -> Self:
        return Self(BATCH_COL_PLANE, Float32(0.0), y, Float32(0.0), Float32(0.0), Float32(1.0), Float32(0.0), friction)

    @staticmethod
    def sphere(cx: Float32, cy: Float32, cz: Float32, radius: Float32, friction: Float32 = 0.8) -> Self:
        return Self(BATCH_COL_SPHERE, cx, cy, cz, max(Float32(0.02), radius), Float32(0.0), Float32(0.0), friction)

    @staticmethod
    def box(cx: Float32, cy: Float32, cz: Float32, hx: Float32, hy: Float32, hz: Float32, friction: Float32 = 0.85) -> Self:
        return Self(BATCH_COL_BOX, cx, cy, cz, max(Float32(0.02), hx), max(Float32(0.02), hy), max(Float32(0.02), hz), friction)

    @staticmethod
    def heightfield(base_y: Float32, amp: Float32, freq_x: Float32, freq_z: Float32, friction: Float32 = 0.85) -> Self:
        return Self(BATCH_COL_HEIGHTFIELD, Float32(0.0), base_y, Float32(0.0), amp, freq_x, freq_z, friction)


def _batched_collider_sdf(
    cols: FP,
    col_idx: Int,
    px: Float32,
    py: Float32,
    pz: Float32,
) -> Tuple[Float32, Float32, Float32, Float32, Float32]:
    """Return `(signed_dist, nx, ny, nz, friction)` for packed collider `col_idx`."""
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
        var d = (px - cx) * hx + (py - cy) * hy + (pz - cz) * hz
        return (d, hx, hy, hz, fric)
    elif kind == BATCH_COL_SPHERE:
        var rx = px - cx
        var ry = py - cy
        var rz = pz - cz
        var dist = sqrt(rx * rx + ry * ry + rz * rz + Float32(1.0e-8))
        var inv_d = Float32(1.0) / dist
        return (dist - hx, rx * inv_d, ry * inv_d, rz * inv_d, fric)
    elif kind == BATCH_COL_BOX:
        var qx = px - cx
        var qy = py - cy
        var qz = pz - cz
        var dx = abs(qx) - hx
        var dy = abs(qy) - hy
        var dz = abs(qz) - hz
        if dx > Float32(0.0) or dy > Float32(0.0) or dz > Float32(0.0):
            var ox = max(dx, Float32(0.0))
            var oy = max(dy, Float32(0.0))
            var oz = max(dz, Float32(0.0))
            var dist = sqrt(ox * ox + oy * oy + oz * oz + Float32(1.0e-8))
            var sx = Float32(1.0) if qx >= Float32(0.0) else Float32(-1.0)
            var sy = Float32(1.0) if qy >= Float32(0.0) else Float32(-1.0)
            var sz = Float32(1.0) if qz >= Float32(0.0) else Float32(-1.0)
            var inv_d = Float32(1.0) / dist
            return (dist, sx * ox * inv_d, sy * oy * inv_d, sz * oz * inv_d, fric)
        if dx >= dy and dx >= dz:
            return (dx, Float32(1.0) if qx >= Float32(0.0) else Float32(-1.0), Float32(0.0), Float32(0.0), fric)
        elif dy >= dz:
            return (dy, Float32(0.0), Float32(1.0) if qy >= Float32(0.0) else Float32(-1.0), Float32(0.0), fric)
        else:
            return (dz, Float32(0.0), Float32(0.0), Float32(1.0) if qz >= Float32(0.0) else Float32(-1.0), fric)
    else:
        var sx = sin(hy * px)
        var cx_ = cos(hy * px)
        var sz = sin(hz * pz)
        var cz_ = cos(hz * pz)
        var h_val = cy + hx * sx * cz_
        var dhx = hx * hy * cx_ * cz_
        var dhz = -hx * hz * sx * sz
        var inv_n = Float32(1.0) / sqrt(dhx * dhx + Float32(1.0) + dhz * dhz)
        return ((py - h_val) * inv_n, -dhx * inv_n, inv_n, -dhz * inv_n, fric)


@always_inline
def _qmul_f32(
    ax: Float32, ay: Float32, az: Float32, aw: Float32,
    bx: Float32, by: Float32, bz: Float32, bw: Float32,
) -> Tuple[Float32, Float32, Float32, Float32]:
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


@always_inline
def _qrot_f32(
    qx: Float32, qy: Float32, qz: Float32, qw: Float32,
    vx: Float32, vy: Float32, vz: Float32,
) -> Tuple[Float32, Float32, Float32]:
    var tx = Float32(2.0) * (qy * vz - qz * vy)
    var ty = Float32(2.0) * (qz * vx - qx * vz)
    var tz = Float32(2.0) * (qx * vy - qy * vx)
    return (
        vx + qw * tx + (qy * tz - qz * ty),
        vy + qw * ty + (qz * tx - qx * tz),
        vz + qw * tz + (qx * ty - qy * tx),
    )


# ---------------------------------------------------------------------------
# Exact 3D Spatial 6x6 Algebra Helpers (Symmetric 6x6 packed in 21 Float32s)
# ---------------------------------------------------------------------------

@always_inline
def _sym6_idx(r: Int, c: Int) -> Int:
    var a = r if r <= c else c
    var b = c if r <= c else r
    return (a * (11 - a)) // 2 + b


@always_inline
def _rigid_spatial_inertia_sym6(
    m: Float32,
    cx: Float32, cy: Float32, cz: Float32,
    ixx: Float32, iyy: Float32, izz: Float32,
    qx: Float32, qy: Float32, qz: Float32, qw: Float32,
) -> StaticTuple[Float32, 21]:
    """Exact 6x6 rigid-body spatial inertia at joint origin O with CoM offset `c = com - O`
    and world-frame rotational inertia `I_O = R * diag(ixx, iyy, izz) * R^T + m * (||c||^2 I - c c^T)`."""
    var xx = qx * qx; var yy = qy * qy; var zz = qz * qz
    var xy = qx * qy; var xz = qx * qz; var yz = qy * qz
    var wx = qw * qx; var wy = qw * qy; var wz = qw * qz
    var r00 = Float32(1.0) - Float32(2.0) * (yy + zz)
    var r01 = Float32(2.0) * (xy - wz)
    var r02 = Float32(2.0) * (xz + wy)
    var r10 = Float32(2.0) * (xy + wz)
    var r11 = Float32(1.0) - Float32(2.0) * (xx + zz)
    var r12 = Float32(2.0) * (yz - wx)
    var r20 = Float32(2.0) * (xz - wy)
    var r21 = Float32(2.0) * (yz + wx)
    var r22 = Float32(1.0) - Float32(2.0) * (xx + yy)

    var c2 = cx * cx + cy * cy + cz * cz
    var a00 = r00 * r00 * ixx + r01 * r01 * iyy + r02 * r02 * izz + m * (c2 - cx * cx)
    var a01 = r00 * r10 * ixx + r01 * r11 * iyy + r02 * r12 * izz - m * cx * cy
    var a02 = r00 * r20 * ixx + r01 * r21 * iyy + r02 * r22 * izz - m * cx * cz
    var a11 = r10 * r10 * ixx + r11 * r11 * iyy + r12 * r12 * izz + m * (c2 - cy * cy)
    var a12 = r10 * r20 * ixx + r11 * r21 * iyy + r12 * r22 * izz - m * cy * cz
    var a22 = r20 * r20 * ixx + r21 * r21 * iyy + r22 * r22 * izz + m * (c2 - cz * cz)

    var res = StaticTuple[Float32, 21](fill=Float32(0.0))
    # Top-left 3x3: I_O
    res[0] = a00; res[1] = a01; res[2] = a02
    res[6] = a11; res[7] = a12
    res[11] = a22
    # Top-right 3x3: +m * [c]_x
    res[3] = Float32(0.0); res[4] = -m * cz; res[5] = m * cy
    res[8] = m * cz; res[9] = Float32(0.0); res[10] = -m * cx
    res[12] = -m * cy; res[13] = m * cx; res[14] = Float32(0.0)
    # Bottom-right 3x3: m * I_3
    res[15] = m; res[18] = m; res[20] = m
    return res


@always_inline
def _sym6_mul_vec6(
    I_s: StaticTuple[Float32, 21],
    v: StaticTuple[Float32, 6],
) -> StaticTuple[Float32, 6]:
    var out = StaticTuple[Float32, 6](fill=Float32(0.0))
    for r in range(6):
        var acc = Float32(0.0)
        for c in range(6):
            acc += I_s[_sym6_idx(r, c)] * v[c]
        out[r] = acc
    return out


@always_inline
def _spatial_cross_motion_6(
    a: StaticTuple[Float32, 6],
    b: StaticTuple[Float32, 6],
) -> StaticTuple[Float32, 6]:
    """Spatial motion cross product `a x b = [w_a x w_b ; w_a x v_b + v_a x w_b]`."""
    var out = StaticTuple[Float32, 6](fill=Float32(0.0))
    out[0] = a[1] * b[2] - a[2] * b[1]
    out[1] = a[2] * b[0] - a[0] * b[2]
    out[2] = a[0] * b[1] - a[1] * b[0]
    out[3] = (a[1] * b[5] - a[2] * b[4]) + (a[4] * b[2] - a[5] * b[1])
    out[4] = (a[2] * b[3] - a[0] * b[5]) + (a[5] * b[0] - a[3] * b[2])
    out[5] = (a[0] * b[4] - a[1] * b[3]) + (a[3] * b[1] - a[4] * b[0])
    return out


@always_inline
def _spatial_cross_force_6(
    v: StaticTuple[Float32, 6],
    f: StaticTuple[Float32, 6],
) -> StaticTuple[Float32, 6]:
    """Dual spatial force cross product `v x* f = [w x n + v_lin x f_lin ; w x f_lin]`."""
    var out = StaticTuple[Float32, 6](fill=Float32(0.0))
    out[0] = (v[1] * f[2] - v[2] * f[1]) + (v[4] * f[5] - v[5] * f[4])
    out[1] = (v[2] * f[0] - v[0] * f[2]) + (v[5] * f[3] - v[3] * f[5])
    out[2] = (v[0] * f[1] - v[1] * f[0]) + (v[3] * f[4] - v[4] * f[3])
    out[3] = v[1] * f[5] - v[2] * f[4]
    out[4] = v[2] * f[3] - v[0] * f[5]
    out[5] = v[0] * f[4] - v[1] * f[3]
    return out


@always_inline
def _shift_motion_6(
    v_par: StaticTuple[Float32, 6],
    rx: Float32, ry: Float32, rz: Float32,
) -> StaticTuple[Float32, 6]:
    """Exact spatial motion shift `X(r) * v_par = [w ; v + w x r]` for `r = O_child - O_par`."""
    var out = StaticTuple[Float32, 6](fill=Float32(0.0))
    out[0] = v_par[0]; out[1] = v_par[1]; out[2] = v_par[2]
    out[3] = v_par[3] + (v_par[1] * rz - v_par[2] * ry)
    out[4] = v_par[4] + (v_par[2] * rx - v_par[0] * rz)
    out[5] = v_par[5] + (v_par[0] * ry - v_par[1] * rx)
    return out


@always_inline
def _shift_force_6(
    f_child: StaticTuple[Float32, 6],
    rx: Float32, ry: Float32, rz: Float32,
) -> StaticTuple[Float32, 6]:
    """Exact spatial force shift `X(r)^T * f_child = [n + r x f ; f]` for `r = O_child - O_par`."""
    var out = StaticTuple[Float32, 6](fill=Float32(0.0))
    out[0] = f_child[0] + (ry * f_child[5] - rz * f_child[4])
    out[1] = f_child[1] + (rz * f_child[3] - rx * f_child[5])
    out[2] = f_child[2] + (rx * f_child[4] - ry * f_child[3])
    out[3] = f_child[3]; out[4] = f_child[4]; out[5] = f_child[5]
    return out


@always_inline
def _shift_inertia_sym6(
    Ia: StaticTuple[Float32, 21],
    rx: Float32, ry: Float32, rz: Float32,
) -> StaticTuple[Float32, 21]:
    """Exact articulated spatial inertia shift `X(r)^T * I_a * X(r)` for `r = O_child - O_par`."""
    # Blocks: A = Ia[0..2, 0..2] (sym), B = Ia[0..2, 3..5] (3x3), C = Ia[3..5, 3..5] (sym)
    var c00 = Ia[15]; var c01 = Ia[16]; var c02 = Ia[17]
    var c11 = Ia[18]; var c12 = Ia[19]; var c22 = Ia[20]
    var b00 = Ia[3]; var b01 = Ia[4]; var b02 = Ia[5]
    var b10 = Ia[8]; var b11 = Ia[9]; var b12 = Ia[10]
    var b20 = Ia[12]; var b21 = Ia[13]; var b22 = Ia[14]

    # M = [r]_x * C
    var m00 = -rz * c01 + ry * c02
    var m01 = -rz * c11 + ry * c12
    var m02 = -rz * c12 + ry * c22
    var m10 = rz * c00 - rx * c02
    var m11 = rz * c01 - rx * c12
    var m12 = rz * c02 - rx * c22
    var m20 = -ry * c00 + rx * c01
    var m21 = -ry * c01 + rx * c11
    var m22 = -ry * c02 + rx * c12

    # P = [r]_x * B^T (row i of [r]_x dot col j of B^T = row j of B)
    var p00 = -rz * b01 + ry * b02
    var p01 = -rz * b11 + ry * b12
    var p02 = -rz * b21 + ry * b22
    var p10 = rz * b00 - rx * b02
    var p11 = rz * b10 - rx * b12
    var p12 = rz * b20 - rx * b22
    var p20 = -ry * b00 + rx * b01
    var p21 = -ry * b10 + rx * b11
    var p22 = -ry * b20 + rx * b21

    # Q = -M * [r]_x (symmetric 3x3: Q_ij = -(M_i0*[r]_0j + M_i1*[r]_1j + M_i2*[r]_2j))
    var q00 = -(m01 * rz - m02 * ry)
    var q01 = -(-m00 * rz + m02 * rx)
    var q02 = -(m00 * ry - m01 * rx)
    var q11 = -(-m10 * rz + m12 * rx)
    var q12 = -(m10 * ry - m11 * rx)
    var q22 = -(m20 * ry - m21 * rx)

    var out = StaticTuple[Float32, 21](fill=Float32(0.0))
    # A' = A + P + P^T + Q
    out[0] = Ia[0] + Float32(2.0) * p00 + q00
    out[1] = Ia[1] + (p01 + p10) + q01
    out[2] = Ia[2] + (p02 + p20) + q02
    out[6] = Ia[6] + Float32(2.0) * p11 + q11
    out[7] = Ia[7] + (p12 + p21) + q12
    out[11] = Ia[11] + Float32(2.0) * p22 + q22
    # B' = B + M
    out[3] = b00 + m00; out[4] = b01 + m01; out[5] = b02 + m02
    out[8] = b10 + m10; out[9] = b11 + m11; out[10] = b12 + m12
    out[12] = b20 + m20; out[13] = b21 + m21; out[14] = b22 + m22
    # C' = C
    out[15] = c00; out[16] = c01; out[17] = c02
    out[18] = c11; out[19] = c12; out[20] = c22
    return out


@always_inline
def _solve_spd6(
    A_sym: StaticTuple[Float32, 21],
    rhs: StaticTuple[Float32, 6],
) -> StaticTuple[Float32, 6]:
    """Exact 6x6 Cholesky solver `A_sym * x = rhs` for symmetric positive-definite spatial inertia."""
    var L = StaticTuple[Float32, 36](fill=Float32(0.0))
    for i in range(6):
        for j in range(i + 1):
            var s = A_sym[_sym6_idx(i, j)]
            for k in range(j):
                s -= L[i * 6 + k] * L[j * 6 + k]
            if i == j:
                L[i * 6 + j] = sqrt(max(Float32(1.0e-6), s + Float32(1.0e-6)))
            else:
                L[i * 6 + j] = s / max(Float32(1.0e-6), L[j * 6 + j])
    var y = StaticTuple[Float32, 6](fill=Float32(0.0))
    for i in range(6):
        var s = rhs[i]
        for k in range(i):
            s -= L[i * 6 + k] * y[k]
        y[i] = s / max(Float32(1.0e-6), L[i * 6 + i])
    var x = StaticTuple[Float32, 6](fill=Float32(0.0))
    for rev in range(6):
        var i = 5 - rev
        var s = y[i]
        for k in range(i + 1, 6):
            s -= L[k * 6 + i] * x[k]
        x[i] = s / max(Float32(1.0e-6), L[i * 6 + i])
    return x


@always_inline
def _quat_log_vec_f32(qx_in: Float32, qy_in: Float32, qz_in: Float32, qw_in: Float32) -> Tuple[Float32, Float32, Float32]:
    """Exact hemisphere-canonical quaternion logarithm `2 * atan2(|v|, max(0, w)) * v / |v|`
    matching `AmpSomaBridge._quat_log_vec` 1:1."""
    var n = sqrt(qx_in * qx_in + qy_in * qy_in + qz_in * qz_in + qw_in * qw_in + Float32(1.0e-12))
    var inv_n = Float32(1.0) / n
    var qx = qx_in * inv_n
    var qy = qy_in * inv_n
    var qz = qz_in * inv_n
    var qw = qw_in * inv_n
    if qw < Float32(0.0):
        qx = -qx; qy = -qy; qz = -qz; qw = -qw
    var vmag = sqrt(qx * qx + qy * qy + qz * qz)
    if vmag < Float32(1.0e-6):
        return (qx * Float32(2.0), qy * Float32(2.0), qz * Float32(2.0))
    var ang = Float32(2.0) * atan2(vmag, max(Float32(0.0), qw))
    var s = ang / vmag
    return (qx * s, qy * s, qz * s)


@always_inline
def _quat_exp_vec_f32(rx: Float32, ry: Float32, rz: Float32) -> Tuple[Float32, Float32, Float32, Float32]:
    """Exact quaternion exponential map `exp(0.5 * r)` returning unit `(qx, qy, qz, qw)`."""
    var mag = sqrt(rx * rx + ry * ry + rz * rz)
    if mag < Float32(1.0e-6):
        var h = Float32(0.5)
        var qx = rx * h; var qy = ry * h; var qz = rz * h; var qw = Float32(1.0)
        var inv_n = Float32(1.0) / sqrt(qx * qx + qy * qy + qz * qz + qw * qw + Float32(1.0e-12))
        return (qx * inv_n, qy * inv_n, qz * inv_n, qw * inv_n)
    var half = Float32(0.5) * mag
    var s = sin(half) / mag
    return (rx * s, ry * s, rz * s, cos(half))


@always_inline
def _inv_spd3(
    a00: Float32, a01: Float32, a02: Float32, a11: Float32, a12: Float32, a22: Float32
) -> StaticTuple[Float32, 6]:
    """Closed-form inverse of a symmetric 3x3 SPD matrix returning upper-triangle `(i00,i01,i02,i11,i12,i22)`."""
    var d00 = max(Float32(1.0e-5), a00)
    var d11 = max(Float32(1.0e-5), a11)
    var d22 = max(Float32(1.0e-5), a22)
    var c00 = d11 * d22 - a12 * a12
    var c01 = -(a01 * d22 - a12 * a02)
    var c02 = a01 * a12 - d11 * a02
    var c11 = d00 * d22 - a02 * a02
    var c12 = -(d00 * a12 - a01 * a02)
    var c22 = d00 * d11 - a01 * a01
    var det = d00 * c00 + a01 * c01 + a02 * c02
    if det <= Float32(1.0e-8):
        return StaticTuple[Float32, 6](
            Float32(1.0) / d00, Float32(0.0), Float32(0.0),
            Float32(1.0) / d11, Float32(0.0), Float32(1.0) / d22,
        )
    var inv_d = Float32(1.0) / det
    return StaticTuple[Float32, 6](
        c00 * inv_d, c01 * inv_d, c02 * inv_d,
        c11 * inv_d, c12 * inv_d, c22 * inv_d,
    )


def _step_gpu_featherstone_3dof_env(
    env: Int,
    num_links: Int,
    num_dofs: Int,
    dt: Float32,
    substeps: Int,
    target_vx: Float32,
    max_ep_steps: Int,
    use_free_base: Bool,
    num_colliders: Int,
    colliders: FP,      # [num_colliders * BATCH_COL_STRIDE]
    parent_idx: FP,     # [num_links]
    link_len: FP,       # [num_links]
    link_mass: FP,      # [num_links]
    joint_axis: FP,     # [num_links * 3]
    link_offset: FP,    # [num_links * 3]
    joint_kp: FP,       # [num_links]
    joint_kd: FP,       # [num_links]
    joint_type: FP,     # [num_links] (0=1-DOF revolute, 1=3-DOF ball joint)
    joint_q_off: FP,    # [num_links] starting DOF index in q/qd/actions
    contact_slot: FP,   # [num_links] real contact sensor index 0..3 or -1
    root_pos: FP,       # [N_ENVS * 3]
    root_quat: FP,      # [N_ENVS * 4]
    root_vel: FP,       # [N_ENVS * 3]
    root_angvel: FP,    # [N_ENVS * 3]
    q: FP,              # [N_ENVS * num_dofs]
    qd: FP,             # [N_ENVS * num_dofs]
    actions: FP,        # [N_ENVS * num_dofs]
    link_pos: FP,       # [N_ENVS * num_links * 3]
    contact_cnt: FP,    # [N_ENVS]
    obs_out: FP,        # [N_ENVS * GYM_V2_3DOF_OBS_DIM] (108-dim heading-local 1:1 AmpSomaBridge)
    rew_out: FP,        # [N_ENVS]
    done_out: FP,       # [N_ENVS]
    step_cnt: FP,       # [N_ENVS]
    aba_scratch: FP,    # [N_ENVS * gym_fs_aba_scratch_stride(num_links, num_dofs)] persistent scratch (#045)
):
    """Exact 3D Spatial 6x6 Featherstone Articulated-Body Algorithm (ABA) supporting both
    1-DOF revolute and 3-DOF quaternion/angvel spherical ball joints + `BatchedColliderSpec` SDF solver.

    Uses persistent per-env global `aba_scratch` buffer (zero `stack_allocation` / large `StaticTuple`
    local-memory spills, #045), computing exact 6x6 spatial articulated inertia `I_A`, bias wrench `p_A`,
    rank-1 (1-DOF) or rank-3 (3-DOF ball joint) Schur complement `I_a = I_A - U D^{-1} U^T`, exact
    `X^T I_a X` subtree transfer, exact 6x6 Cholesky floating-base solve, exact `_quat_log_vec_f32` +
    `rq.rotate(Vec3(0,0,1))` yaw canonicalization, and real `contact_slot` body contact flags.
    """
    var nl = min(GYM_FS_MAX_LINKS, max(1, num_links))
    var nd = min(GYM_FS_MAX_DOFS, max(1, num_dofs))
    var sub_dt = dt / Float32(max(1, substeps))
    var base = env * num_dofs
    var pbase = env * num_links * 3
    var r3 = env * 3
    var r4 = env * 4
    var g = Float32(9.81)
    var m_root = Float32(12.0)

    var rx = root_pos.unsafe_offset(r3 + 0).unsafe_load()
    var ry = root_pos.unsafe_offset(r3 + 1).unsafe_load()
    var rz = root_pos.unsafe_offset(r3 + 2).unsafe_load()
    var rqx = root_quat.unsafe_offset(r4 + 0).unsafe_load()
    var rqy = root_quat.unsafe_offset(r4 + 1).unsafe_load()
    var rqz = root_quat.unsafe_offset(r4 + 2).unsafe_load()
    var rqw = root_quat.unsafe_offset(r4 + 3).unsafe_load()
    var rvx = root_vel.unsafe_offset(r3 + 0).unsafe_load()
    var rvy = root_vel.unsafe_offset(r3 + 1).unsafe_load()
    var rvz = root_vel.unsafe_offset(r3 + 2).unsafe_load()
    var rwx = root_angvel.unsafe_offset(r3 + 0).unsafe_load()
    var rwy = root_angvel.unsafe_offset(r3 + 1).unsafe_load()
    var rwz = root_angvel.unsafe_offset(r3 + 2).unsafe_load()

    # Slice persistent global ABA scratch for this env (zero per-thread stack spills, #045)
    var s_stride = nd * 3 + nl * GYM_FS_ABA_SCRATCH_PER_LINK
    var s_env = aba_scratch.unsafe_offset(env * s_stride)
    var q_loc = s_env
    var qd_loc = q_loc.unsafe_offset(nd)
    var act_loc = qd_loc.unsafe_offset(nd)
    var wq = act_loc.unsafe_offset(nd)
    var par_q = wq.unsafe_offset(nl * 4)
    var jp = par_q.unsafe_offset(nl * 4)
    var r_par = jp.unsafe_offset(nl * 3)
    var ep = r_par.unsafe_offset(nl * 3)
    var ax_w = ep.unsafe_offset(nl * 3)
    var v_sp = ax_w.unsafe_offset(nl * 3)
    var c_sp = v_sp.unsafe_offset(nl * 6)
    var IA = c_sp.unsafe_offset(nl * 6)
    var pA = IA.unsafe_offset(nl * 21)
    var U_sp = pA.unsafe_offset(nl * 6)
    var D_inv = U_sp.unsafe_offset(nl * 18)
    var u_vec = D_inv.unsafe_offset(nl * 6)
    var a_sp = u_vec.unsafe_offset(nl * 3)

    for d in range(nd):
        q_loc.unsafe_offset(d).unsafe_store(q.unsafe_offset(base + d).unsafe_load())
        qd_loc.unsafe_offset(d).unsafe_store(qd.unsafe_offset(base + d).unsafe_load())
        act_loc.unsafe_offset(d).unsafe_store(
            _clamp(actions.unsafe_offset(base + d).unsafe_load(), Float32(-2.0), Float32(2.0))
        )

    var contacts = Float32(0.0)
    var contact_flags = StaticTuple[Float32, 4](fill=Float32(0.0))

    for _ in range(max(1, substeps)):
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
                var sdf = _batched_collider_sdf(colliders, ci, rx, ry, rz)
                var pen = Float32(0.16) - sdf[0]
                if pen > Float32(0.0):
                    contacts += Float32(1.0)
                    var nx = sdf[1]; var ny = sdf[2]; var nz = sdf[3]; var mu = sdf[4]
                    var vn = rvx * nx + rvy * ny + rvz * nz
                    var fn_mag = max(Float32(0.0), Float32(520.0) * pen - Float32(36.0) * vn)
                    f_root_ext[3] += nx * fn_mag
                    f_root_ext[4] += ny * fn_mag
                    f_root_ext[5] += nz * fn_mag
                    var vtx = rvx - nx * vn; var vty = rvy - ny * vn; var vtz = rvz - nz * vn
                    var vtl = sqrt(vtx * vtx + vty * vty + vtz * vtz + Float32(1.0e-8))
                    if vtl > Float32(1.0e-4) and mu > Float32(0.0):
                        var ft = min(mu * fn_mag, Float32(22.0) * m_root * vtl)
                        f_root_ext[3] -= (vtx / vtl) * ft
                        f_root_ext[4] -= (vty / vtl) * ft
                        f_root_ext[5] -= (vtz / vtl) * ft
        var mom_root = _sym6_mul_vec6(IA_root, v_root)
        var bias_root = _spatial_cross_force_6(v_root, mom_root)
        var pA_root = StaticTuple[Float32, 6](
            bias_root[0] - f_root_ext[0], bias_root[1] - f_root_ext[1], bias_root[2] - f_root_ext[2],
            bias_root[3] - f_root_ext[3], bias_root[4] - f_root_ext[4], bias_root[5] - f_root_ext[5],
        )

        # Pass 1: Exact 3D Forward Kinematics (1-DOF revolute & 3-DOF quaternion ball joints) + 3D SDF Contacts
        for j in range(nl):
            var par = Int(parent_idx.unsafe_offset(j).unsafe_load())
            var ll = max(Float32(0.05), link_len.unsafe_offset(j).unsafe_load())
            var lm = max(Float32(0.05), link_mass.unsafe_offset(j).unsafe_load())
            var jtype = Int(joint_type.unsafe_offset(j).unsafe_load())
            var qoff = Int(joint_q_off.unsafe_offset(j).unsafe_load())
            var ax = joint_axis.unsafe_offset(j * 3 + 0).unsafe_load()
            var ay = joint_axis.unsafe_offset(j * 3 + 1).unsafe_load()
            var az = joint_axis.unsafe_offset(j * 3 + 2).unsafe_load()
            var ax_l = sqrt(ax * ax + ay * ay + az * az + Float32(1.0e-8))
            ax /= ax_l; ay /= ax_l; az /= ax_l

            var offx = link_offset.unsafe_offset(j * 3 + 0).unsafe_load()
            var offy = link_offset.unsafe_offset(j * 3 + 1).unsafe_load()
            var offz = link_offset.unsafe_offset(j * 3 + 2).unsafe_load()

            var pqx = rqx; var pqy = rqy; var pqz = rqz; var pqw = rqw
            var ppx = rx; var ppy = ry; var ppz = rz
            var par_ox = rx; var par_oy = ry; var par_oz = rz
            var v_par = v_root
            if par >= 0 and par < j:
                var par4 = par * 4
                var par3 = par * 3
                pqx = wq.unsafe_offset(par4 + 0).unsafe_load()
                pqy = wq.unsafe_offset(par4 + 1).unsafe_load()
                pqz = wq.unsafe_offset(par4 + 2).unsafe_load()
                pqw = wq.unsafe_offset(par4 + 3).unsafe_load()
                ppx = ep.unsafe_offset(par3 + 0).unsafe_load()
                ppy = ep.unsafe_offset(par3 + 1).unsafe_load()
                ppz = ep.unsafe_offset(par3 + 2).unsafe_load()
                par_ox = jp.unsafe_offset(par3 + 0).unsafe_load()
                par_oy = jp.unsafe_offset(par3 + 1).unsafe_load()
                par_oz = jp.unsafe_offset(par3 + 2).unsafe_load()
                var pb6 = par * 6
                v_par = StaticTuple[Float32, 6](
                    v_sp.unsafe_offset(pb6 + 0).unsafe_load(),
                    v_sp.unsafe_offset(pb6 + 1).unsafe_load(),
                    v_sp.unsafe_offset(pb6 + 2).unsafe_load(),
                    v_sp.unsafe_offset(pb6 + 3).unsafe_load(),
                    v_sp.unsafe_offset(pb6 + 4).unsafe_load(),
                    v_sp.unsafe_offset(pb6 + 5).unsafe_load(),
                )
            var j4 = j * 4
            var j3 = j * 3
            par_q.unsafe_offset(j4 + 0).unsafe_store(pqx)
            par_q.unsafe_offset(j4 + 1).unsafe_store(pqy)
            par_q.unsafe_offset(j4 + 2).unsafe_store(pqz)
            par_q.unsafe_offset(j4 + 3).unsafe_store(pqw)

            var off_w = _qrot_f32(pqx, pqy, pqz, pqw, offx, offy, offz)
            var ox = ppx + off_w[0]
            var oy = ppy + off_w[1]
            var oz = ppz + off_w[2]
            jp.unsafe_offset(j3 + 0).unsafe_store(ox)
            jp.unsafe_offset(j3 + 1).unsafe_store(oy)
            jp.unsafe_offset(j3 + 2).unsafe_store(oz)
            var rjx = ox - par_ox; var rjy = oy - par_oy; var rjz = oz - par_oz
            r_par.unsafe_offset(j3 + 0).unsafe_store(rjx)
            r_par.unsafe_offset(j3 + 1).unsafe_store(rjy)
            r_par.unsafe_offset(j3 + 2).unsafe_store(rjz)

            var wqx_j: Float32; var wqy_j: Float32; var wqz_j: Float32; var wqw_j: Float32
            var v_J: StaticTuple[Float32, 6]
            if jtype == GYM_FS_JOINT_BALL_3DOF and qoff + 2 < nd:
                var q_exp = _quat_exp_vec_f32(
                    q_loc.unsafe_offset(qoff + 0).unsafe_load(),
                    q_loc.unsafe_offset(qoff + 1).unsafe_load(),
                    q_loc.unsafe_offset(qoff + 2).unsafe_load(),
                )
                var qj = _qmul_f32(pqx, pqy, pqz, pqw, q_exp[0], q_exp[1], q_exp[2], q_exp[3])
                var qn = Float32(1.0) / sqrt(qj[0] * qj[0] + qj[1] * qj[1] + qj[2] * qj[2] + qj[3] * qj[3] + Float32(1.0e-12))
                wqx_j = qj[0] * qn; wqy_j = qj[1] * qn; wqz_j = qj[2] * qn; wqw_j = qj[3] * qn
                var wj_w = _qrot_f32(
                    pqx, pqy, pqz, pqw,
                    qd_loc.unsafe_offset(qoff + 0).unsafe_load(),
                    qd_loc.unsafe_offset(qoff + 1).unsafe_load(),
                    qd_loc.unsafe_offset(qoff + 2).unsafe_load(),
                )
                v_J = StaticTuple[Float32, 6](wj_w[0], wj_w[1], wj_w[2], Float32(0.0), Float32(0.0), Float32(0.0))
            else:
                var q_val = q_loc.unsafe_offset(qoff).unsafe_load() if qoff < nd else Float32(0.0)
                var qd_val = qd_loc.unsafe_offset(qoff).unsafe_load() if qoff < nd else Float32(0.0)
                var half_q = q_val * Float32(0.5)
                var sq = sin(half_q); var cq = cos(half_q)
                var qj = _qmul_f32(pqx, pqy, pqz, pqw, ax * sq, ay * sq, az * sq, cq)
                var qn = Float32(1.0) / sqrt(qj[0] * qj[0] + qj[1] * qj[1] + qj[2] * qj[2] + qj[3] * qj[3] + Float32(1.0e-12))
                wqx_j = qj[0] * qn; wqy_j = qj[1] * qn; wqz_j = qj[2] * qn; wqw_j = qj[3] * qn
                var aw = _qrot_f32(pqx, pqy, pqz, pqw, ax, ay, az)
                ax_w.unsafe_offset(j3 + 0).unsafe_store(aw[0])
                ax_w.unsafe_offset(j3 + 1).unsafe_store(aw[1])
                ax_w.unsafe_offset(j3 + 2).unsafe_store(aw[2])
                v_J = StaticTuple[Float32, 6](
                    aw[0] * qd_val, aw[1] * qd_val, aw[2] * qd_val,
                    Float32(0.0), Float32(0.0), Float32(0.0),
                )
            wq.unsafe_offset(j4 + 0).unsafe_store(wqx_j)
            wq.unsafe_offset(j4 + 1).unsafe_store(wqy_j)
            wq.unsafe_offset(j4 + 2).unsafe_store(wqz_j)
            wq.unsafe_offset(j4 + 3).unsafe_store(wqw_j)

            var bone_w = _qrot_f32(wqx_j, wqy_j, wqz_j, wqw_j, Float32(0.0), -ll, Float32(0.0))
            var arm_x = bone_w[0]; var arm_y = bone_w[1]; var arm_z = bone_w[2]
            var ex = ox + arm_x; var ey = oy + arm_y; var ez = oz + arm_z
            ep.unsafe_offset(j3 + 0).unsafe_store(ex)
            ep.unsafe_offset(j3 + 1).unsafe_store(ey)
            ep.unsafe_offset(j3 + 2).unsafe_store(ez)

            var v_sh = _shift_motion_6(v_par, rjx, rjy, rjz)
            var vj = StaticTuple[Float32, 6](
                v_sh[0] + v_J[0], v_sh[1] + v_J[1], v_sh[2] + v_J[2],
                v_sh[3], v_sh[4], v_sh[5],
            )
            var cj = _spatial_cross_motion_6(vj, v_J)
            var b6 = j * 6
            for k in range(6):
                v_sp.unsafe_offset(b6 + k).unsafe_store(vj[k])
                c_sp.unsafe_offset(b6 + k).unsafe_store(cj[k])

            var vx_ep = vj[3] + (vj[1] * arm_z - vj[2] * arm_y)
            var vy_ep = vj[4] + (vj[2] * arm_x - vj[0] * arm_z)
            var vz_ep = vj[5] + (vj[0] * arm_y - vj[1] * arm_x)

            var hx = arm_x * Float32(0.5); var hy = arm_y * Float32(0.5); var hz = arm_z * Float32(0.5)
            var fx = Float32(0.0); var fy = -lm * g; var fz = Float32(0.0)
            var tx = hy * fz - hz * fy
            var ty = hz * fx - hx * fz
            var tz = hx * fy - hy * fx

            var cslot = Int(contact_slot.unsafe_offset(j).unsafe_load())
            for ci in range(num_colliders):
                var sdf = _batched_collider_sdf(colliders, ci, ex, ey, ez)
                var pen = Float32(0.04) - sdf[0]
                if pen > Float32(0.0):
                    contacts += Float32(1.0)
                    if cslot >= 0 and cslot < 4:
                        contact_flags[cslot] = Float32(1.0)
                    var nx = sdf[1]; var ny = sdf[2]; var nz = sdf[3]; var mu = sdf[4]
                    var vn = vx_ep * nx + vy_ep * ny + vz_ep * nz
                    var fn_mag = max(Float32(0.0), Float32(280.0) * pen - Float32(22.0) * vn)
                    var cfx = nx * fn_mag
                    var cfy = ny * fn_mag
                    var cfz = nz * fn_mag
                    var vtx = vx_ep - nx * vn
                    var vty = vy_ep - ny * vn
                    var vtz = vz_ep - nz * vn
                    var vt_len = sqrt(vtx * vtx + vty * vty + vtz * vtz + Float32(1.0e-8))
                    if vt_len > Float32(1.0e-4) and mu > Float32(0.0):
                        var ft_mag = min(mu * fn_mag, Float32(24.0) * lm * vt_len)
                        cfx -= (vtx / vt_len) * ft_mag
                        cfy -= (vty / vt_len) * ft_mag
                        cfz -= (vtz / vt_len) * ft_mag
                    fx += cfx; fy += cfy; fz += cfz
                    tx += arm_y * cfz - arm_z * cfy
                    ty += arm_z * cfx - arm_x * cfz
                    tz += arm_x * cfy - arm_y * cfx

            var r_rod = max(Float32(0.03), Float32(0.08) * ll)
            var i_perp = lm * (ll * ll * Float32(1.0 / 12.0) + Float32(0.25) * r_rod * r_rod)
            var i_ax = max(Float32(1.0e-3) * lm * ll * ll, lm * Float32(0.5) * r_rod * r_rod)
            var Ij = _rigid_spatial_inertia_sym6(
                lm, hx, hy, hz, i_perp, i_ax, i_perp,
                wqx_j, wqy_j, wqz_j, wqw_j,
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

        # Pass 2: Exact Backward ABA (rank-1 1-DOF revolute & rank-3 3-DOF spherical ball joints)
        for rev in range(nl):
            var j = nl - 1 - rev
            var b6 = j * 6
            var b21 = j * 21
            var b18 = j * 18
            var b3 = j * 3
            var j4 = j * 4
            var ll = max(Float32(0.05), link_len.unsafe_offset(j).unsafe_load())
            var lm = max(Float32(0.05), link_mass.unsafe_offset(j).unsafe_load())
            var kp = joint_kp.unsafe_offset(j).unsafe_load()
            var kd = joint_kd.unsafe_offset(j).unsafe_load()
            var jtype = Int(joint_type.unsafe_offset(j).unsafe_load())
            var qoff = Int(joint_q_off.unsafe_offset(j).unsafe_load())
            var armature = max(Float32(0.02), Float32(0.05) * lm * ll * ll)

            var IAj = StaticTuple[Float32, 21](fill=Float32(0.0))
            for k in range(21):
                IAj[k] = IA.unsafe_offset(b21 + k).unsafe_load()
            var pAj = StaticTuple[Float32, 6](
                pA.unsafe_offset(b6 + 0).unsafe_load(),
                pA.unsafe_offset(b6 + 1).unsafe_load(),
                pA.unsafe_offset(b6 + 2).unsafe_load(),
                pA.unsafe_offset(b6 + 3).unsafe_load(),
                pA.unsafe_offset(b6 + 4).unsafe_load(),
                pA.unsafe_offset(b6 + 5).unsafe_load(),
            )
            var cj = StaticTuple[Float32, 6](
                c_sp.unsafe_offset(b6 + 0).unsafe_load(),
                c_sp.unsafe_offset(b6 + 1).unsafe_load(),
                c_sp.unsafe_offset(b6 + 2).unsafe_load(),
                c_sp.unsafe_offset(b6 + 3).unsafe_load(),
                c_sp.unsafe_offset(b6 + 4).unsafe_load(),
                c_sp.unsafe_offset(b6 + 5).unsafe_load(),
            )

            var Ia = IAj
            var pa = pAj
            if jtype == GYM_FS_JOINT_BALL_3DOF and qoff + 2 < nd:
                # 3-DOF ball joint: S = [I_3; 0_3] in world-aligned coordinates -> U = IA[:, 0:3] (6x3)
                for r in range(6):
                    U_sp.unsafe_offset(b18 + r * 3 + 0).unsafe_store(IAj[_sym6_idx(r, 0)])
                    U_sp.unsafe_offset(b18 + r * 3 + 1).unsafe_store(IAj[_sym6_idx(r, 1)])
                    U_sp.unsafe_offset(b18 + r * 3 + 2).unsafe_store(IAj[_sym6_idx(r, 2)])
                var di3 = _inv_spd3(
                    IAj[_sym6_idx(0, 0)] + armature, IAj[_sym6_idx(0, 1)], IAj[_sym6_idx(0, 2)],
                    IAj[_sym6_idx(1, 1)] + armature, IAj[_sym6_idx(1, 2)], IAj[_sym6_idx(2, 2)] + armature,
                )
                for k in range(6):
                    D_inv.unsafe_offset(b6 + k).unsafe_store(di3[k])
                # Exact quaternion PD error: log(q_target * q_cur^-1)
                var qt = _quat_exp_vec_f32(
                    act_loc.unsafe_offset(qoff + 0).unsafe_load(),
                    act_loc.unsafe_offset(qoff + 1).unsafe_load(),
                    act_loc.unsafe_offset(qoff + 2).unsafe_load(),
                )
                var qc = _quat_exp_vec_f32(
                    q_loc.unsafe_offset(qoff + 0).unsafe_load(),
                    q_loc.unsafe_offset(qoff + 1).unsafe_load(),
                    q_loc.unsafe_offset(qoff + 2).unsafe_load(),
                )
                var qerr = _qmul_f32(qt[0], qt[1], qt[2], qt[3], -qc[0], -qc[1], -qc[2], qc[3])
                var err_v = _quat_log_vec_f32(qerr[0], qerr[1], qerr[2], qerr[3])
                var tau_lx = kp * err_v[0] - kd * qd_loc.unsafe_offset(qoff + 0).unsafe_load()
                var tau_ly = kp * err_v[1] - kd * qd_loc.unsafe_offset(qoff + 1).unsafe_load()
                var tau_lz = kp * err_v[2] - kd * qd_loc.unsafe_offset(qoff + 2).unsafe_load()
                var tau_w = _qrot_f32(
                    par_q.unsafe_offset(j4 + 0).unsafe_load(),
                    par_q.unsafe_offset(j4 + 1).unsafe_load(),
                    par_q.unsafe_offset(j4 + 2).unsafe_load(),
                    par_q.unsafe_offset(j4 + 3).unsafe_load(),
                    tau_lx, tau_ly, tau_lz,
                )
                var u0 = tau_w[0] - pAj[0]
                var u1 = tau_w[1] - pAj[1]
                var u2 = tau_w[2] - pAj[2]
                u_vec.unsafe_offset(b3 + 0).unsafe_store(u0)
                u_vec.unsafe_offset(b3 + 1).unsafe_store(u1)
                u_vec.unsafe_offset(b3 + 2).unsafe_store(u2)
                # Rank-3 Schur complement: Ia = IAj - U * D^{-1} * U^T
                for r in range(6):
                    var ur0 = U_sp.unsafe_offset(b18 + r * 3 + 0).unsafe_load()
                    var ur1 = U_sp.unsafe_offset(b18 + r * 3 + 1).unsafe_load()
                    var ur2 = U_sp.unsafe_offset(b18 + r * 3 + 2).unsafe_load()
                    var t0 = ur0 * di3[0] + ur1 * di3[1] + ur2 * di3[2]
                    var t1 = ur0 * di3[1] + ur1 * di3[3] + ur2 * di3[4]
                    var t2 = ur0 * di3[2] + ur1 * di3[4] + ur2 * di3[5]
                    for c in range(r, 6):
                        var uc0 = U_sp.unsafe_offset(b18 + c * 3 + 0).unsafe_load()
                        var uc1 = U_sp.unsafe_offset(b18 + c * 3 + 1).unsafe_load()
                        var uc2 = U_sp.unsafe_offset(b18 + c * 3 + 2).unsafe_load()
                        Ia[_sym6_idx(r, c)] -= t0 * uc0 + t1 * uc1 + t2 * uc2
                var Iac = _sym6_mul_vec6(Ia, cj)
                var du0 = di3[0] * u0 + di3[1] * u1 + di3[2] * u2
                var du1 = di3[1] * u0 + di3[3] * u1 + di3[4] * u2
                var du2 = di3[2] * u0 + di3[4] * u1 + di3[5] * u2
                for r in range(6):
                    var ur0 = U_sp.unsafe_offset(b18 + r * 3 + 0).unsafe_load()
                    var ur1 = U_sp.unsafe_offset(b18 + r * 3 + 1).unsafe_load()
                    var ur2 = U_sp.unsafe_offset(b18 + r * 3 + 2).unsafe_load()
                    pa[r] = pAj[r] + Iac[r] + ur0 * du0 + ur1 * du1 + ur2 * du2
            else:
                var sx = ax_w.unsafe_offset(b3 + 0).unsafe_load()
                var sy = ax_w.unsafe_offset(b3 + 1).unsafe_load()
                var sz = ax_w.unsafe_offset(b3 + 2).unsafe_load()
                var Uj = StaticTuple[Float32, 6](fill=Float32(0.0))
                for r in range(6):
                    Uj[r] = IAj[_sym6_idx(r, 0)] * sx + IAj[_sym6_idx(r, 1)] * sy + IAj[_sym6_idx(r, 2)] * sz
                    U_sp.unsafe_offset(b18 + r).unsafe_store(Uj[r])
                var Dj = max(Float32(1.0e-4), sx * Uj[0] + sy * Uj[1] + sz * Uj[2] + armature)
                var inv_D = Float32(1.0) / Dj
                var q_val = q_loc.unsafe_offset(qoff).unsafe_load() if qoff < nd else Float32(0.0)
                var qd_val = qd_loc.unsafe_offset(qoff).unsafe_load() if qoff < nd else Float32(0.0)
                var act_val = act_loc.unsafe_offset(qoff).unsafe_load() if qoff < nd else Float32(0.0)
                var tau_pd = kp * (act_val - q_val) - kd * qd_val
                var uj = tau_pd - (sx * pAj[0] + sy * pAj[1] + sz * pAj[2])
                D_inv.unsafe_offset(b6).unsafe_store(inv_D)
                u_vec.unsafe_offset(b3).unsafe_store(uj)
                for r in range(6):
                    var ur_inv_d = Uj[r] * inv_D
                    for c in range(r, 6):
                        Ia[_sym6_idx(r, c)] -= ur_inv_d * Uj[c]
                var Iac = _sym6_mul_vec6(Ia, cj)
                var u_div_d = uj * inv_D
                for r in range(6):
                    pa[r] = pAj[r] + Iac[r] + Uj[r] * u_div_d

            var rpx = r_par.unsafe_offset(b3 + 0).unsafe_load()
            var rpy = r_par.unsafe_offset(b3 + 1).unsafe_load()
            var rpz = r_par.unsafe_offset(b3 + 2).unsafe_load()
            var I_sh = _shift_inertia_sym6(Ia, rpx, rpy, rpz)
            var p_sh = _shift_force_6(pa, rpx, rpy, rpz)
            var par = Int(parent_idx.unsafe_offset(j).unsafe_load())
            if par >= 0 and par < j:
                var pb21 = par * 21
                var pb6 = par * 6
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

        # Pass 3: Exact Forward ABA Acceleration Solve (6x6 Cholesky free-base + 1-DOF / 3-DOF ball joints)
        var a_root = StaticTuple[Float32, 6](fill=Float32(0.0))
        if use_free_base:
            var neg_pA_root = StaticTuple[Float32, 6](
                -pA_root[0], -pA_root[1], -pA_root[2],
                -pA_root[3], -pA_root[4], -pA_root[5],
            )
            a_root = _solve_spd6(IA_root, neg_pA_root)

        for j in range(nl):
            var par = Int(parent_idx.unsafe_offset(j).unsafe_load())
            var jtype = Int(joint_type.unsafe_offset(j).unsafe_load())
            var qoff = Int(joint_q_off.unsafe_offset(j).unsafe_load())
            var a_par = a_root
            if par >= 0 and par < j:
                var pb6 = par * 6
                a_par = StaticTuple[Float32, 6](
                    a_sp.unsafe_offset(pb6 + 0).unsafe_load(),
                    a_sp.unsafe_offset(pb6 + 1).unsafe_load(),
                    a_sp.unsafe_offset(pb6 + 2).unsafe_load(),
                    a_sp.unsafe_offset(pb6 + 3).unsafe_load(),
                    a_sp.unsafe_offset(pb6 + 4).unsafe_load(),
                    a_sp.unsafe_offset(pb6 + 5).unsafe_load(),
                )
            var b6 = j * 6
            var b18 = j * 18
            var b3 = j * 3
            var j4 = j * 4
            var a_p = _shift_motion_6(
                a_par,
                r_par.unsafe_offset(b3 + 0).unsafe_load(),
                r_par.unsafe_offset(b3 + 1).unsafe_load(),
                r_par.unsafe_offset(b3 + 2).unsafe_load(),
            )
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
                    rhs0 -= U_sp.unsafe_offset(b18 + r * 3 + 0).unsafe_load() * apv[r]
                    rhs1 -= U_sp.unsafe_offset(b18 + r * 3 + 1).unsafe_load() * apv[r]
                    rhs2 -= U_sp.unsafe_offset(b18 + r * 3 + 2).unsafe_load() * apv[r]
                var d00 = D_inv.unsafe_offset(b6 + 0).unsafe_load()
                var d01 = D_inv.unsafe_offset(b6 + 1).unsafe_load()
                var d02 = D_inv.unsafe_offset(b6 + 2).unsafe_load()
                var d11 = D_inv.unsafe_offset(b6 + 3).unsafe_load()
                var d12 = D_inv.unsafe_offset(b6 + 4).unsafe_load()
                var d22 = D_inv.unsafe_offset(b6 + 5).unsafe_load()
                var aw0 = _clamp(d00 * rhs0 + d01 * rhs1 + d02 * rhs2, Float32(-150.0), Float32(150.0))
                var aw1 = _clamp(d01 * rhs0 + d11 * rhs1 + d12 * rhs2, Float32(-150.0), Float32(150.0))
                var aw2 = _clamp(d02 * rhs0 + d12 * rhs1 + d22 * rhs2, Float32(-150.0), Float32(150.0))
                a_sp.unsafe_offset(b6 + 0).unsafe_store(ap0 + aw0)
                a_sp.unsafe_offset(b6 + 1).unsafe_store(ap1 + aw1)
                a_sp.unsafe_offset(b6 + 2).unsafe_store(ap2 + aw2)
                a_sp.unsafe_offset(b6 + 3).unsafe_store(ap3)
                a_sp.unsafe_offset(b6 + 4).unsafe_store(ap4)
                a_sp.unsafe_offset(b6 + 5).unsafe_store(ap5)
                # Rotate world angular accel into parent frame and integrate quaternion via exponential map
                var al = _qrot_f32(
                    -par_q.unsafe_offset(j4 + 0).unsafe_load(),
                    -par_q.unsafe_offset(j4 + 1).unsafe_load(),
                    -par_q.unsafe_offset(j4 + 2).unsafe_load(),
                    par_q.unsafe_offset(j4 + 3).unsafe_load(),
                    aw0, aw1, aw2,
                )
                var w0 = _clamp(qd_loc.unsafe_offset(qoff + 0).unsafe_load() + al[0] * sub_dt, Float32(-25.0), Float32(25.0))
                var w1 = _clamp(qd_loc.unsafe_offset(qoff + 1).unsafe_load() + al[1] * sub_dt, Float32(-25.0), Float32(25.0))
                var w2 = _clamp(qd_loc.unsafe_offset(qoff + 2).unsafe_load() + al[2] * sub_dt, Float32(-25.0), Float32(25.0))
                qd_loc.unsafe_offset(qoff + 0).unsafe_store(w0)
                qd_loc.unsafe_offset(qoff + 1).unsafe_store(w1)
                qd_loc.unsafe_offset(qoff + 2).unsafe_store(w2)
                var q_cur = _quat_exp_vec_f32(
                    q_loc.unsafe_offset(qoff + 0).unsafe_load(),
                    q_loc.unsafe_offset(qoff + 1).unsafe_load(),
                    q_loc.unsafe_offset(qoff + 2).unsafe_load(),
                )
                var dq = _quat_exp_vec_f32(w0 * sub_dt, w1 * sub_dt, w2 * sub_dt)
                var q_nxt = _qmul_f32(dq[0], dq[1], dq[2], dq[3], q_cur[0], q_cur[1], q_cur[2], q_cur[3])
                var log_nxt = _quat_log_vec_f32(q_nxt[0], q_nxt[1], q_nxt[2], q_nxt[3])
                q_loc.unsafe_offset(qoff + 0).unsafe_store(_clamp(log_nxt[0], Float32(-3.14), Float32(3.14)))
                q_loc.unsafe_offset(qoff + 1).unsafe_store(_clamp(log_nxt[1], Float32(-3.14), Float32(3.14)))
                q_loc.unsafe_offset(qoff + 2).unsafe_store(_clamp(log_nxt[2], Float32(-3.14), Float32(3.14)))
            else:
                var U_dot_ap = (
                    U_sp.unsafe_offset(b18 + 0).unsafe_load() * ap0
                    + U_sp.unsafe_offset(b18 + 1).unsafe_load() * ap1
                    + U_sp.unsafe_offset(b18 + 2).unsafe_load() * ap2
                    + U_sp.unsafe_offset(b18 + 3).unsafe_load() * ap3
                    + U_sp.unsafe_offset(b18 + 4).unsafe_load() * ap4
                    + U_sp.unsafe_offset(b18 + 5).unsafe_load() * ap5
                )
                var inv_D = D_inv.unsafe_offset(b6).unsafe_load()
                var qdd = _clamp((u_vec.unsafe_offset(b3).unsafe_load() - U_dot_ap) * inv_D, Float32(-150.0), Float32(150.0))
                a_sp.unsafe_offset(b6 + 0).unsafe_store(ap0 + ax_w.unsafe_offset(b3 + 0).unsafe_load() * qdd)
                a_sp.unsafe_offset(b6 + 1).unsafe_store(ap1 + ax_w.unsafe_offset(b3 + 1).unsafe_load() * qdd)
                a_sp.unsafe_offset(b6 + 2).unsafe_store(ap2 + ax_w.unsafe_offset(b3 + 2).unsafe_load() * qdd)
                a_sp.unsafe_offset(b6 + 3).unsafe_store(ap3)
                a_sp.unsafe_offset(b6 + 4).unsafe_store(ap4)
                a_sp.unsafe_offset(b6 + 5).unsafe_store(ap5)
                if qoff < nd:
                    var qd_next = _clamp(qd_loc.unsafe_offset(qoff).unsafe_load() + qdd * sub_dt, Float32(-25.0), Float32(25.0))
                    qd_loc.unsafe_offset(qoff).unsafe_store(qd_next)
                    q_loc.unsafe_offset(qoff).unsafe_store(
                        _clamp(q_loc.unsafe_offset(qoff).unsafe_load() + qd_next * sub_dt, Float32(-3.14), Float32(3.14))
                    )

        if use_free_base:
            var a_lin_x = a_root[3] + (rwy * rvz - rwz * rvy)
            var a_lin_y = a_root[4] + (rwz * rvx - rwx * rvz)
            var a_lin_z = a_root[5] + (rwx * rvy - rwy * rvx)
            rvx = _clamp(rvx + a_lin_x * sub_dt, Float32(-30.0), Float32(30.0))
            rvy = _clamp(rvy + a_lin_y * sub_dt, Float32(-30.0), Float32(30.0))
            rvz = _clamp(rvz + a_lin_z * sub_dt, Float32(-30.0), Float32(30.0))
            rx += rvx * sub_dt; ry += rvy * sub_dt; rz += rvz * sub_dt
            rwx = _clamp((rwx + a_root[0] * sub_dt) * Float32(0.995), Float32(-20.0), Float32(20.0))
            rwy = _clamp((rwy + a_root[1] * sub_dt) * Float32(0.995), Float32(-20.0), Float32(20.0))
            rwz = _clamp((rwz + a_root[2] * sub_dt) * Float32(0.995), Float32(-20.0), Float32(20.0))
            var wmag = sqrt(rwx * rwx + rwy * rwy + rwz * rwz)
            if wmag > Float32(1.0e-6):
                var ha = Float32(0.5) * wmag * sub_dt
                var sh = sin(ha) / wmag
                var dq = _qmul_f32(rwx * sh, rwy * sh, rwz * sh, cos(ha), rqx, rqy, rqz, rqw)
                var qn = Float32(1.0) / sqrt(dq[0] * dq[0] + dq[1] * dq[1] + dq[2] * dq[2] + dq[3] * dq[3] + Float32(1.0e-12))
                rqx = dq[0] * qn; rqy = dq[1] * qn; rqz = dq[2] * qn; rqw = dq[3] * qn

    # Write back state & world link positions
    for d in range(nd):
        q.unsafe_offset(base + d).unsafe_store(q_loc.unsafe_offset(d).unsafe_load())
        qd.unsafe_offset(base + d).unsafe_store(qd_loc.unsafe_offset(d).unsafe_load())
    for j in range(nl):
        var j3 = j * 3
        link_pos.unsafe_offset(pbase + j3 + 0).unsafe_store(ep.unsafe_offset(j3 + 0).unsafe_load())
        link_pos.unsafe_offset(pbase + j3 + 1).unsafe_store(ep.unsafe_offset(j3 + 1).unsafe_load())
        link_pos.unsafe_offset(pbase + j3 + 2).unsafe_store(ep.unsafe_offset(j3 + 2).unsafe_load())
    root_pos.unsafe_offset(r3 + 0).unsafe_store(rx)
    root_pos.unsafe_offset(r3 + 1).unsafe_store(ry)
    root_pos.unsafe_offset(r3 + 2).unsafe_store(rz)
    root_quat.unsafe_offset(r4 + 0).unsafe_store(rqx)
    root_quat.unsafe_offset(r4 + 1).unsafe_store(rqy)
    root_quat.unsafe_offset(r4 + 2).unsafe_store(rqz)
    root_quat.unsafe_offset(r4 + 3).unsafe_store(rqw)
    root_vel.unsafe_offset(r3 + 0).unsafe_store(rvx)
    root_vel.unsafe_offset(r3 + 1).unsafe_store(rvy)
    root_vel.unsafe_offset(r3 + 2).unsafe_store(rvz)
    root_angvel.unsafe_offset(r3 + 0).unsafe_store(rwx)
    root_angvel.unsafe_offset(r3 + 1).unsafe_store(rwy)
    root_angvel.unsafe_offset(r3 + 2).unsafe_store(rwz)
    contact_cnt.unsafe_offset(env).unsafe_store(contacts)

    # Reward, termination & episode step count
    var sc = step_cnt.unsafe_offset(env).unsafe_load() + Float32(1.0)
    var upright = _clamp(Float32(1.0) - Float32(2.0) * (rqx * rqx + rqz * rqz), Float32(0.0), Float32(1.0))
    var fwd_err = rvx - target_vx
    var rew = exp(-Float32(0.5) * fwd_err * fwd_err) * Float32(0.7) + upright * Float32(0.3)
    var done = Float32(0.0)
    if (use_free_base and ry < Float32(0.28)) or (max_ep_steps > 0 and Int(sc) >= max_ep_steps):
        done = Float32(1.0)
        sc = Float32(0.0)
    step_cnt.unsafe_offset(env).unsafe_store(sc)
    rew_out.unsafe_offset(env).unsafe_store(rew)
    done_out.unsafe_offset(env).unsafe_store(done)

    # Emit native 108-dim `GYM_V2_3DOF_OBS_DIM` heading-local observation matching `AmpSomaBridge` 1:1
    # Exact `rq.rotate(Vec3(0,0,1))` yaw canonicalization (no Euler pitch/roll gimbal corruption!)
    var ob = env * GYM_V2_3DOF_OBS_DIM
    var fwd = _qrot_f32(rqx, rqy, rqz, rqw, Float32(0.0), Float32(0.0), Float32(1.0))
    var fx_h = fwd[0]; var fz_h = fwd[2]
    if fx_h * fx_h + fz_h * fz_h < Float32(1.0e-6):
        var right = _qrot_f32(rqx, rqy, rqz, rqw, Float32(1.0), Float32(0.0), Float32(0.0))
        fx_h = -right[2]; fz_h = right[0]
    var yaw = atan2(fx_h, fz_h)
    var cy = cos(-yaw * Float32(0.5)); var sy = sin(-yaw * Float32(0.5))
    var v_loc = _qrot_f32(Float32(0.0), sy, Float32(0.0), cy, rvx, rvy, rvz)
    var w_loc = _qrot_f32(Float32(0.0), sy, Float32(0.0), cy, rwx, rwy, rwz)
    var q_loc_r = _qmul_f32(Float32(0.0), sy, Float32(0.0), cy, rqx, rqy, rqz, rqw)
    var ql_x = q_loc_r[0]; var ql_y = q_loc_r[1]; var ql_z = q_loc_r[2]; var ql_w = q_loc_r[3]
    if ql_w < Float32(0.0):
        ql_x = -ql_x; ql_y = -ql_y; ql_z = -ql_z; ql_w = -ql_w
    var root_log = _quat_log_vec_f32(ql_x, ql_y, ql_z, ql_w)
    obs_out.unsafe_offset(ob + 0).unsafe_store(_clamp(ry, Float32(-2.0), Float32(4.0)))
    obs_out.unsafe_offset(ob + 1).unsafe_store(_clamp(v_loc[0] * Float32(0.25), Float32(-4.0), Float32(4.0)))
    obs_out.unsafe_offset(ob + 2).unsafe_store(_clamp(v_loc[1] * Float32(0.25), Float32(-4.0), Float32(4.0)))
    obs_out.unsafe_offset(ob + 3).unsafe_store(_clamp(v_loc[2] * Float32(0.25), Float32(-4.0), Float32(4.0)))
    obs_out.unsafe_offset(ob + 4).unsafe_store(ql_x)
    obs_out.unsafe_offset(ob + 5).unsafe_store(ql_y)
    obs_out.unsafe_offset(ob + 6).unsafe_store(ql_z)
    obs_out.unsafe_offset(ob + 7).unsafe_store(ql_w)
    obs_out.unsafe_offset(ob + 8).unsafe_store(_clamp(w_loc[0] * Float32(0.2), Float32(-4.0), Float32(4.0)))
    obs_out.unsafe_offset(ob + 9).unsafe_store(_clamp(w_loc[1] * Float32(0.2), Float32(-4.0), Float32(4.0)))
    obs_out.unsafe_offset(ob + 10).unsafe_store(_clamp(w_loc[2] * Float32(0.2), Float32(-4.0), Float32(4.0)))

    var base_q = 11
    var base_w = 11 + GYM_V2_NUM_LIMBS * 3
    for j in range(GYM_V2_NUM_LIMBS):
        if j == 0:
            obs_out.unsafe_offset(ob + base_q + 0).unsafe_store(_clamp(root_log[0], Float32(-3.15), Float32(3.15)))
            obs_out.unsafe_offset(ob + base_q + 1).unsafe_store(_clamp(root_log[1], Float32(-3.15), Float32(3.15)))
            obs_out.unsafe_offset(ob + base_q + 2).unsafe_store(_clamp(root_log[2], Float32(-3.15), Float32(3.15)))
            obs_out.unsafe_offset(ob + base_w + 0).unsafe_store(_clamp(w_loc[0] * Float32(0.1), Float32(-4.0), Float32(4.0)))
            obs_out.unsafe_offset(ob + base_w + 1).unsafe_store(_clamp(w_loc[1] * Float32(0.1), Float32(-4.0), Float32(4.0)))
            obs_out.unsafe_offset(ob + base_w + 2).unsafe_store(_clamp(w_loc[2] * Float32(0.1), Float32(-4.0), Float32(4.0)))
        else:
            var src = j - 1
            if src < nl:
                var jt = Int(joint_type.unsafe_offset(src).unsafe_load())
                var qoff = Int(joint_q_off.unsafe_offset(src).unsafe_load())
                if jt == GYM_FS_JOINT_BALL_3DOF and qoff + 2 < nd:
                    obs_out.unsafe_offset(ob + base_q + j * 3 + 0).unsafe_store(_clamp(q_loc.unsafe_offset(qoff + 0).unsafe_load(), Float32(-3.15), Float32(3.15)))
                    obs_out.unsafe_offset(ob + base_q + j * 3 + 1).unsafe_store(_clamp(q_loc.unsafe_offset(qoff + 1).unsafe_load(), Float32(-3.15), Float32(3.15)))
                    obs_out.unsafe_offset(ob + base_q + j * 3 + 2).unsafe_store(_clamp(q_loc.unsafe_offset(qoff + 2).unsafe_load(), Float32(-3.15), Float32(3.15)))
                    obs_out.unsafe_offset(ob + base_w + j * 3 + 0).unsafe_store(_clamp(qd_loc.unsafe_offset(qoff + 0).unsafe_load() * Float32(0.1), Float32(-4.0), Float32(4.0)))
                    obs_out.unsafe_offset(ob + base_w + j * 3 + 1).unsafe_store(_clamp(qd_loc.unsafe_offset(qoff + 1).unsafe_load() * Float32(0.1), Float32(-4.0), Float32(4.0)))
                    obs_out.unsafe_offset(ob + base_w + j * 3 + 2).unsafe_store(_clamp(qd_loc.unsafe_offset(qoff + 2).unsafe_load() * Float32(0.1), Float32(-4.0), Float32(4.0)))
                elif qoff < nd:
                    var ax = joint_axis.unsafe_offset(src * 3 + 0).unsafe_load()
                    var ay = joint_axis.unsafe_offset(src * 3 + 1).unsafe_load()
                    var az = joint_axis.unsafe_offset(src * 3 + 2).unsafe_load()
                    var qv = _clamp(q_loc.unsafe_offset(qoff).unsafe_load(), Float32(-3.15), Float32(3.15))
                    var wv = _clamp(qd_loc.unsafe_offset(qoff).unsafe_load() * Float32(0.1), Float32(-4.0), Float32(4.0))
                    obs_out.unsafe_offset(ob + base_q + j * 3 + 0).unsafe_store(ax * qv)
                    obs_out.unsafe_offset(ob + base_q + j * 3 + 1).unsafe_store(ay * qv)
                    obs_out.unsafe_offset(ob + base_q + j * 3 + 2).unsafe_store(az * qv)
                    obs_out.unsafe_offset(ob + base_w + j * 3 + 0).unsafe_store(ax * wv)
                    obs_out.unsafe_offset(ob + base_w + j * 3 + 1).unsafe_store(ay * wv)
                    obs_out.unsafe_offset(ob + base_w + j * 3 + 2).unsafe_store(az * wv)
            else:
                obs_out.unsafe_offset(ob + base_q + j * 3 + 0).unsafe_store(Float32(0.0))
                obs_out.unsafe_offset(ob + base_q + j * 3 + 1).unsafe_store(Float32(0.0))
                obs_out.unsafe_offset(ob + base_q + j * 3 + 2).unsafe_store(Float32(0.0))
                obs_out.unsafe_offset(ob + base_w + j * 3 + 0).unsafe_store(Float32(0.0))
                obs_out.unsafe_offset(ob + base_w + j * 3 + 1).unsafe_store(Float32(0.0))
                obs_out.unsafe_offset(ob + base_w + j * 3 + 2).unsafe_store(Float32(0.0))

    var tail = 11 + GYM_V2_NUM_LIMBS * 6
    obs_out.unsafe_offset(ob + tail + 0).unsafe_store(contact_flags[0])
    obs_out.unsafe_offset(ob + tail + 1).unsafe_store(contact_flags[1])
    obs_out.unsafe_offset(ob + tail + 2).unsafe_store(contact_flags[2])
    obs_out.unsafe_offset(ob + tail + 3).unsafe_store(contact_flags[3])
    var fwd_spd = sqrt(rvx * rvx + rvz * rvz)
    obs_out.unsafe_offset(ob + tail + 4).unsafe_store(_clamp(fwd_spd * Float32(0.25), Float32(0.0), Float32(4.0)))
    obs_out.unsafe_offset(ob + tail + 5).unsafe_store(upright)
    obs_out.unsafe_offset(ob + tail + 6).unsafe_store(Float32(1.0))


def _flintgym_v2_3dof_step_gpu_kernel(
    dimensions: SIMD[DType.int32, 4],
    episode: SIMD[DType.int32, 4],
    dt: Float32,
    target_vx: Float32,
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
    contact_slot: FP,
    root_pos: FP,
    root_quat: FP,
    root_vel: FP,
    root_angvel: FP,
    q: FP,
    qd: FP,
    actions: FP,
    link_pos: FP,
    contact_cnt: FP,
    obs_out: FP,
    rew_out: FP,
    done_out: FP,
    step_cnt: FP,
    aba_scratch: FP,
):
    """Single canonical 3D Spatial 6x6 Featherstone ABA (1-DOF revolute + 3-DOF ball joints) GPU RL kernel."""
    var env = Int(global_idx.x)
    if env >= Int(dimensions[0]):
        return
    _step_gpu_featherstone_3dof_env(
        env, Int(dimensions[1]), Int(dimensions[2]), dt, Int(episode[0]), target_vx,
        Int(episode[1]), episode[2] != 0, Int(dimensions[3]),
        colliders, parent_idx, link_len, link_mass, joint_axis, link_offset, joint_kp, joint_kd,
        joint_type, joint_q_off, contact_slot,
        root_pos, root_quat, root_vel, root_angvel, q, qd, actions, link_pos, contact_cnt,
        obs_out, rew_out, done_out, step_cnt, aba_scratch,
    )


struct GpuFeatherstoneBatchedWorld(Movable):
    """Unified 3D Spatial 6x6 ABA + `BatchedColliderSpec` SDF GPU `FeatherstoneArticulation` RL world
    emitting native 108-dim `GYM_V2_3DOF_OBS_DIM` heading-local observations (`AmpSomaBridge` 1:1)."""

    var num_envs: Int
    var num_links: Int
    var num_dofs: Int
    var dt: Float32
    var substeps: Int
    var target_vx: Float32
    var max_episode_steps: Int
    var use_free_base: Bool
    var num_colliders: Int
    var colliders_packed: List[Float32]
    var parent_idx: List[Float32]
    var link_len: List[Float32]
    var link_mass: List[Float32]
    var joint_axis: List[Float32]
    var link_offset: List[Float32]
    var joint_kp: List[Float32]
    var joint_kd: List[Float32]
    var joint_type: List[Float32]
    var joint_q_off: List[Float32]
    var contact_slot: List[Float32]
    var root_pos: List[Float32]
    var root_quat: List[Float32]
    var root_vel: List[Float32]
    var root_angvel: List[Float32]
    var q: List[Float32]
    var qd: List[Float32]
    var link_pos: List[Float32]
    var contact_cnt: List[Float32]
    var obs: List[Float32]
    var rew: List[Float32]
    var done: List[Float32]
    var step_cnt: List[Float32]
    var aba_scratch: List[Float32]
    var gpu_ctx: Optional[DeviceContext[]]
    var gpu_stream: Int
    var gpu_ctx_creations: Int
    var gpu_ready: Bool
    var d_cols: Optional[DeviceBuffer[DType.float32]]
    var d_par: Optional[DeviceBuffer[DType.float32]]
    var d_len: Optional[DeviceBuffer[DType.float32]]
    var d_mass: Optional[DeviceBuffer[DType.float32]]
    var d_axis: Optional[DeviceBuffer[DType.float32]]
    var d_off: Optional[DeviceBuffer[DType.float32]]
    var d_kp: Optional[DeviceBuffer[DType.float32]]
    var d_kd: Optional[DeviceBuffer[DType.float32]]
    var d_jtype: Optional[DeviceBuffer[DType.float32]]
    var d_jqoff: Optional[DeviceBuffer[DType.float32]]
    var d_cslot: Optional[DeviceBuffer[DType.float32]]
    var d_rpos: Optional[DeviceBuffer[DType.float32]]
    var d_rquat: Optional[DeviceBuffer[DType.float32]]
    var d_rvel: Optional[DeviceBuffer[DType.float32]]
    var d_rangvel: Optional[DeviceBuffer[DType.float32]]
    var d_q: Optional[DeviceBuffer[DType.float32]]
    var d_qd: Optional[DeviceBuffer[DType.float32]]
    var d_lpos: Optional[DeviceBuffer[DType.float32]]
    var d_cc: Optional[DeviceBuffer[DType.float32]]
    var d_obs: Optional[DeviceBuffer[DType.float32]]
    var d_rew: Optional[DeviceBuffer[DType.float32]]
    var d_done: Optional[DeviceBuffer[DType.float32]]
    var d_sc: Optional[DeviceBuffer[DType.float32]]
    var d_aba_scratch: Optional[DeviceBuffer[DType.float32]]
    var total_env_steps: Int
    var gpu_step_dispatches: Int

    def __init__(
        out self,
        num_envs: Int,
        num_dofs: Int,
        colliders: List[BatchedColliderSpec],
        dt: Float32 = 1.0 / 60.0,
        substeps: Int = 4,
        use_free_base: Bool = False,
        target_vx: Float32 = 2.0,
        max_episode_steps: Int = 512,
        ball_joints: Bool = False,
    ):
        var ne = max(1, num_envs)
        var nl = max(1, min(GYM_FS_MAX_LINKS, num_dofs))
        var nd = min(GYM_FS_MAX_DOFS, nl * 3) if ball_joints else max(1, min(GYM_FS_MAX_DOFS, num_dofs))
        if ball_joints:
            nl = min(nl, nd // 3)
            nd = nl * 3
        self.num_envs = ne
        self.num_links = nl
        self.num_dofs = nd
        self.dt = dt
        self.substeps = max(1, substeps)
        self.target_vx = target_vx
        self.max_episode_steps = max_episode_steps
        self.use_free_base = use_free_base
        self.num_colliders = len(colliders)
        self.colliders_packed = List[Float32](capacity=max(1, len(colliders)) * BATCH_COL_STRIDE)
        if len(colliders) == 0:
            self.colliders_packed.extend([Float32(0.0), 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.85])
            self.num_colliders = 1
        else:
            for ci in range(len(colliders)):
                ref c = colliders[ci]
                self.colliders_packed.extend([Float32(c.kind), c.cx, c.cy, c.cz, c.hx, c.hy, c.hz, c.friction])
        self.parent_idx = List[Float32](capacity=nl)
        self.link_len = List[Float32](length=nl, fill=Float32(0.35))
        self.link_mass = List[Float32](length=nl, fill=Float32(1.5))
        self.joint_axis = List[Float32](capacity=nl * 3)
        self.link_offset = List[Float32](length=nl * 3, fill=Float32(0.0))
        self.joint_kp = List[Float32](length=nl, fill=Float32(40.0))
        self.joint_kd = List[Float32](length=nl, fill=Float32(4.0))
        self.joint_type = List[Float32](capacity=nl)
        self.joint_q_off = List[Float32](capacity=nl)
        self.contact_slot = List[Float32](length=nl, fill=Float32(-1.0))
        for j in range(nl):
            self.parent_idx.append(Float32(j - 1))
            self.joint_axis.append(Float32(0.0))
            self.joint_axis.append(Float32(0.0))
            self.joint_axis.append(Float32(1.0))
            self.joint_type.append(Float32(GYM_FS_JOINT_BALL_3DOF if ball_joints else GYM_FS_JOINT_REVOLUTE))
            self.joint_q_off.append(Float32(j * 3 if ball_joints else j))
        # Assign real end-effector contact sensor slot 0 to the terminal chain link
        if nl > 0:
            self.contact_slot[nl - 1] = Float32(0.0)
        self.root_pos = List[Float32](capacity=ne * 3)
        self.root_quat = List[Float32](capacity=ne * 4)
        for _ in range(ne):
            self.root_pos.extend([Float32(0.0), Float32(0.95), Float32(0.0)])
            self.root_quat.extend([Float32(0.0), Float32(0.0), Float32(0.0), Float32(1.0)])
        self.root_vel = List[Float32](length=ne * 3, fill=Float32(0.0))
        self.root_angvel = List[Float32](length=ne * 3, fill=Float32(0.0))
        self.q = List[Float32](length=ne * nd, fill=Float32(0.0))
        self.qd = List[Float32](length=ne * nd, fill=Float32(0.0))
        self.link_pos = List[Float32](length=ne * nl * 3, fill=Float32(0.0))
        self.contact_cnt = List[Float32](length=ne, fill=Float32(0.0))
        self.obs = List[Float32](length=ne * GYM_V2_3DOF_OBS_DIM, fill=Float32(0.0))
        self.rew = List[Float32](length=ne, fill=Float32(0.0))
        self.done = List[Float32](length=ne, fill=Float32(0.0))
        self.step_cnt = List[Float32](length=ne, fill=Float32(0.0))
        self.aba_scratch = List[Float32](length=ne * gym_fs_aba_scratch_stride(nl, nd), fill=Float32(0.0))
        self.gpu_ctx = None
        self.gpu_stream = 0
        self.gpu_ctx_creations = 0
        self.gpu_ready = False
        self.d_cols = None; self.d_par = None; self.d_len = None; self.d_mass = None
        self.d_axis = None; self.d_off = None; self.d_kp = None; self.d_kd = None
        self.d_jtype = None; self.d_jqoff = None; self.d_cslot = None
        self.d_rpos = None; self.d_rquat = None; self.d_rvel = None; self.d_rangvel = None
        self.d_q = None; self.d_qd = None; self.d_lpos = None; self.d_cc = None
        self.d_obs = None; self.d_rew = None; self.d_done = None; self.d_sc = None
        self.d_aba_scratch = None
        self.total_env_steps = 0
        self.gpu_step_dispatches = 0

    def aba_scratch_stride(self) -> Int:
        return gym_fs_aba_scratch_stride(self.num_links, self.num_dofs)

    def set_contact_slot(mut self, link_idx: Int, slot: Int):
        """Maps a physical link index to one of the 4 AMP contact flags (`0..3`, or `-1` to disable)."""
        if link_idx >= 0 and link_idx < len(self.contact_slot):
            self.contact_slot[link_idx] = Float32(slot if (slot >= 0 and slot < 4) else -1)
            self.gpu_ready = False

    def auto_assign_leaf_contact_slots(mut self):
        """Assigns contact sensor slots `0..3` to leaf links (links with no children)."""
        var has_child = List[Bool](length=self.num_links, fill=False)
        for j in range(self.num_links):
            var p = Int(self.parent_idx[j])
            if p >= 0 and p < self.num_links:
                has_child[p] = True
            self.contact_slot[j] = Float32(-1.0)
        var slot = 0
        for j in range(self.num_links):
            if not has_child[j] and slot < 4:
                self.contact_slot[j] = Float32(slot)
                slot += 1
        self.gpu_ready = False

    @staticmethod
    def from_featherstone(
        art: FeatherstoneArticulation,
        colliders: List[BatchedColliderSpec],
        num_envs: Int = 64,
        dt: Float32 = 1.0 / 60.0,
        substeps: Int = 4,
    ) -> GpuFeatherstoneBatchedWorld:
        """Compiles any arbitrary-DOF `FeatherstoneArticulation` (1-DOF revolute and 3-DOF spherical
        ball joints) + `BatchedColliderSpec`s into a 3D ABA GPU world."""
        var nl = max(1, min(GYM_FS_MAX_LINKS, len(art.links)))
        var free_b = len(art.links) > 0 and art.links[0].dof == 6
        var w = GpuFeatherstoneBatchedWorld(num_envs, nl, colliders, dt, substeps, free_b)
        var dof_cursor = 0
        for j in range(min(nl, len(art.links))):
            ref lk = art.links[j]
            w.parent_idx[j] = Float32(lk.parent)
            var r_off = lk.parent_to_joint.r
            var l_off = r_off.length()
            w.link_len[j] = Float32(l_off) if l_off > 0.05 else Float32(0.35)
            w.link_offset[j * 3 + 0] = Float32(r_off.x)
            w.link_offset[j * 3 + 1] = Float32(r_off.y)
            w.link_offset[j * 3 + 2] = Float32(r_off.z)
            w.joint_axis[j * 3 + 0] = Float32(lk.axis.x)
            w.joint_axis[j * 3 + 1] = Float32(lk.axis.y)
            w.joint_axis[j * 3 + 2] = Float32(lk.axis.z)
            w.link_mass[j] = Float32(max(0.1, lk.inertia.mass))
            w.joint_kp[j] = Float32(lk.kp if lk.kp > 0.0 else 40.0)
            w.joint_kd[j] = Float32(lk.kd if lk.kd > 0.0 else 4.0)
            var is_ball = lk.dof == 3 and (dof_cursor + 3 <= GYM_FS_MAX_DOFS)
            w.joint_type[j] = Float32(GYM_FS_JOINT_BALL_3DOF if is_ball else GYM_FS_JOINT_REVOLUTE)
            w.joint_q_off[j] = Float32(dof_cursor)
            dof_cursor += 3 if is_ball else 1
        w.num_dofs = max(1, min(GYM_FS_MAX_DOFS, dof_cursor))
        if len(w.q) != w.num_envs * w.num_dofs:
            w.q = List[Float32](length=w.num_envs * w.num_dofs, fill=Float32(0.0))
            w.qd = List[Float32](length=w.num_envs * w.num_dofs, fill=Float32(0.0))
        var req_scratch = w.num_envs * w.aba_scratch_stride()
        if len(w.aba_scratch) < req_scratch:
            w.aba_scratch.resize(req_scratch, Float32(0.0))
        w.auto_assign_leaf_contact_slots()
        return w^

    def clear_colliders(mut self):
        self.colliders_packed.clear()
        self.num_colliders = 0
        self.gpu_ready = False

    def add_collider(mut self, spec: BatchedColliderSpec):
        self.colliders_packed.append(Float32(spec.kind))
        self.colliders_packed.append(spec.cx)
        self.colliders_packed.append(spec.cy)
        self.colliders_packed.append(spec.cz)
        self.colliders_packed.append(spec.hx)
        self.colliders_packed.append(spec.hy)
        self.colliders_packed.append(spec.hz)
        self.colliders_packed.append(spec.friction)
        self.num_colliders += 1
        self.gpu_ready = False

    def sync_static_colliders_from_physics_world(mut self, phys: PhysicsWorld) -> Int:
        var added = 0
        for i in range(len(phys.bodies)):
            ref b = phys.bodies[i]
            if not b.active or not b.is_static:
                continue
            if b.shape == BODY_SHAPE_SPHERE:
                self.add_collider(BatchedColliderSpec.sphere(b.pos.x, b.pos.y, b.pos.z, b.radius, b.friction))
                added += 1
            elif b.shape == BODY_SHAPE_BOX:
                self.add_collider(BatchedColliderSpec.box(
                    b.pos.x, b.pos.y, b.pos.z,
                    b.half_extents.x, b.half_extents.y, b.half_extents.z,
                    b.friction,
                ))
                added += 1
        return added

    def attach_gpu_context(mut self, ctx: DeviceContext[]):
        self.gpu_ctx = ctx
        self.gpu_stream = max_stream_handle(ctx)
        self.gpu_ready = False

    def obs_device_ptr(self) -> FP:
        return _dptr(self.d_obs.value())

    def rew_device_ptr(self) -> FP:
        return _dptr(self.d_rew.value())

    def done_device_ptr(self) -> FP:
        return _dptr(self.d_done.value())

    def extract_obs_3dof(self, env: Int) -> List[Float32]:
        var out = List[Float32](length=GYM_V2_3DOF_OBS_DIM, fill=Float32(0.0))
        if env < 0 or env >= self.num_envs:
            return out^
        var ob = env * GYM_V2_3DOF_OBS_DIM
        for k in range(GYM_V2_3DOF_OBS_DIM):
            out[k] = self.obs[ob + k]
        return out^

    def step_cpu(mut self, actions: List[Float32]):
        var p_cols = FP(unsafe_from_address=Int(self.colliders_packed.unsafe_ptr()))
        var p_par = FP(unsafe_from_address=Int(self.parent_idx.unsafe_ptr()))
        var p_len = FP(unsafe_from_address=Int(self.link_len.unsafe_ptr()))
        var p_mass = FP(unsafe_from_address=Int(self.link_mass.unsafe_ptr()))
        var p_axis = FP(unsafe_from_address=Int(self.joint_axis.unsafe_ptr()))
        var p_off = FP(unsafe_from_address=Int(self.link_offset.unsafe_ptr()))
        var p_kp = FP(unsafe_from_address=Int(self.joint_kp.unsafe_ptr()))
        var p_kd = FP(unsafe_from_address=Int(self.joint_kd.unsafe_ptr()))
        var p_jtype = FP(unsafe_from_address=Int(self.joint_type.unsafe_ptr()))
        var p_jqoff = FP(unsafe_from_address=Int(self.joint_q_off.unsafe_ptr()))
        var p_cslot = FP(unsafe_from_address=Int(self.contact_slot.unsafe_ptr()))
        var p_rp = FP(unsafe_from_address=Int(self.root_pos.unsafe_ptr()))
        var p_rq = FP(unsafe_from_address=Int(self.root_quat.unsafe_ptr()))
        var p_rv = FP(unsafe_from_address=Int(self.root_vel.unsafe_ptr()))
        var p_rw = FP(unsafe_from_address=Int(self.root_angvel.unsafe_ptr()))
        var p_q = FP(unsafe_from_address=Int(self.q.unsafe_ptr()))
        var p_qd = FP(unsafe_from_address=Int(self.qd.unsafe_ptr()))
        var p_act = FP(unsafe_from_address=Int(actions.unsafe_ptr()))
        var p_lp = FP(unsafe_from_address=Int(self.link_pos.unsafe_ptr()))
        var p_cc = FP(unsafe_from_address=Int(self.contact_cnt.unsafe_ptr()))
        var req_scratch = self.num_envs * self.aba_scratch_stride()
        if len(self.aba_scratch) < req_scratch:
            self.aba_scratch.resize(req_scratch, Float32(0.0))
        var p_scratch = FP(unsafe_from_address=Int(self.aba_scratch.unsafe_ptr()))
        var p_obs = FP(unsafe_from_address=Int(self.obs.unsafe_ptr()))
        var p_rew = FP(unsafe_from_address=Int(self.rew.unsafe_ptr()))
        var p_done = FP(unsafe_from_address=Int(self.done.unsafe_ptr()))
        var p_sc = FP(unsafe_from_address=Int(self.step_cnt.unsafe_ptr()))
        for e in range(self.num_envs):
            _step_gpu_featherstone_3dof_env(
                e, self.num_links, self.num_dofs, self.dt, self.substeps, self.target_vx, self.max_episode_steps,
                self.use_free_base, self.num_colliders,
                p_cols, p_par, p_len, p_mass, p_axis, p_off, p_kp, p_kd,
                p_jtype, p_jqoff, p_cslot,
                p_rp, p_rq, p_rv, p_rw, p_q, p_qd, p_act, p_lp, p_cc,
                p_obs, p_rew, p_done, p_sc, p_scratch,
            )
        var _ka = Int(Pointer(to=actions))
        _ = _ka
        self.total_env_steps += self.num_envs

    def ensure_gpu_resident(mut self) raises:
        if not self.gpu_ctx:
            var ctx = open_max_context()
            self.gpu_stream = max_stream_handle(ctx)
            self.gpu_ctx = ctx^
            self.gpu_ctx_creations += 1
        if self.gpu_ready:
            return
        ref ctx = self.gpu_ctx.value()
        def _up(c: DeviceContext[], src: List[Float32]) raises -> DeviceBuffer[DType.float32]:
            var db = c.enqueue_create_buffer[DType.float32](max(1, len(src)))
            if len(src) > 0:
                with db.map_to_host() as hb:
                    _ = external_call["memcpy", Int](Int(hb.unsafe_ptr()), Int(src.unsafe_ptr()), len(src) * 4)
            return db^
        self.d_cols = _up(ctx, self.colliders_packed)
        self.d_par = _up(ctx, self.parent_idx)
        self.d_len = _up(ctx, self.link_len)
        self.d_mass = _up(ctx, self.link_mass)
        self.d_axis = _up(ctx, self.joint_axis)
        self.d_off = _up(ctx, self.link_offset)
        self.d_kp = _up(ctx, self.joint_kp)
        self.d_kd = _up(ctx, self.joint_kd)
        self.d_jtype = _up(ctx, self.joint_type)
        self.d_jqoff = _up(ctx, self.joint_q_off)
        self.d_cslot = _up(ctx, self.contact_slot)
        self.d_rpos = _up(ctx, self.root_pos)
        self.d_rquat = _up(ctx, self.root_quat)
        self.d_rvel = _up(ctx, self.root_vel)
        self.d_rangvel = _up(ctx, self.root_angvel)
        self.d_q = _up(ctx, self.q)
        self.d_qd = _up(ctx, self.qd)
        self.d_lpos = _up(ctx, self.link_pos)
        self.d_cc = _up(ctx, self.contact_cnt)
        self.d_obs = _up(ctx, self.obs)
        self.d_rew = _up(ctx, self.rew)
        self.d_done = _up(ctx, self.done)
        self.d_sc = _up(ctx, self.step_cnt)
        self.d_aba_scratch = ctx.enqueue_create_buffer[DType.float32](
            max(1, self.num_envs * self.aba_scratch_stride())
        )
        ctx.synchronize()
        self.gpu_ready = True

    def sync_host_from_gpu(mut self) raises:
        if not self.gpu_ready:
            return
        def _dl(db: DeviceBuffer[DType.float32], mut dst: List[Float32]) raises:
            if len(dst) > 0:
                with db.map_to_host() as hb:
                    _ = external_call["memcpy", Int](Int(dst.unsafe_ptr()), Int(hb.unsafe_ptr()), len(dst) * 4)
        _dl(self.d_rpos.value(), self.root_pos)
        _dl(self.d_rquat.value(), self.root_quat)
        _dl(self.d_rvel.value(), self.root_vel)
        _dl(self.d_rangvel.value(), self.root_angvel)
        _dl(self.d_q.value(), self.q)
        _dl(self.d_qd.value(), self.qd)
        _dl(self.d_lpos.value(), self.link_pos)
        _dl(self.d_cc.value(), self.contact_cnt)
        _dl(self.d_obs.value(), self.obs)
        _dl(self.d_rew.value(), self.rew)
        _dl(self.d_done.value(), self.done)
        _dl(self.d_sc.value(), self.step_cnt)

    def step_gpu_resident(mut self, d_actions: FP, sync: Bool = False) raises:
        self.ensure_gpu_resident()
        ref ctx = self.gpu_ctx.value()
        var blk = 128
        # Group the integer settings so the kernel fits Metal's 31 buffer argument slots.
        var dimensions = SIMD[DType.int32, 4](
            Int32(self.num_envs), Int32(self.num_links), Int32(self.num_dofs), Int32(self.num_colliders),
        )
        var episode = SIMD[DType.int32, 4](
            Int32(self.substeps), Int32(self.max_episode_steps), Int32(self.use_free_base), 0,
        )
        ctx.enqueue_function[_flintgym_v2_3dof_step_gpu_kernel](
            dimensions, episode, self.dt, self.target_vx,
            _dptr(self.d_cols.value()), _dptr(self.d_par.value()), _dptr(self.d_len.value()),
            _dptr(self.d_mass.value()), _dptr(self.d_axis.value()), _dptr(self.d_off.value()),
            _dptr(self.d_kp.value()), _dptr(self.d_kd.value()),
            _dptr(self.d_jtype.value()), _dptr(self.d_jqoff.value()), _dptr(self.d_cslot.value()),
            _dptr(self.d_rpos.value()), _dptr(self.d_rquat.value()),
            _dptr(self.d_rvel.value()), _dptr(self.d_rangvel.value()),
            _dptr(self.d_q.value()), _dptr(self.d_qd.value()), d_actions,
            _dptr(self.d_lpos.value()), _dptr(self.d_cc.value()),
            _dptr(self.d_obs.value()), _dptr(self.d_rew.value()),
            _dptr(self.d_done.value()), _dptr(self.d_sc.value()),
            _dptr(self.d_aba_scratch.value()),
            grid_dim=(self.num_envs + blk - 1) // blk,
            block_dim=blk,
        )
        if sync:
            ctx.synchronize()
        self.total_env_steps += self.num_envs
        self.gpu_step_dispatches += 1


# Consolidated unified GPU RL world alias onto `GpuFeatherstoneBatchedWorld`
comptime UnifiedGpuRlWorld = GpuFeatherstoneBatchedWorld


# ---------------------------------------------------------------------------
# BatchedRigidWorld: Compatibility Adapter over `GpuFeatherstoneBatchedWorld`
# ---------------------------------------------------------------------------


struct BatchedRigidWorld(Movable):
    """Thin compatibility adapter delegating all CPU & MAX GPU physics directly to
    `GpuFeatherstoneBatchedWorld` (zero duplicate physics kernels)."""

    var num_envs: Int
    var dt: Float32
    var substeps: Int
    var target_vx: Float32
    var max_episode_steps: Int
    var total_env_steps: Int

    var px: List[Float32]
    var py: List[Float32]
    var pz: List[Float32]
    var vx: List[Float32]
    var vy: List[Float32]
    var vz: List[Float32]
    var qx: List[Float32]
    var qy: List[Float32]
    var qz: List[Float32]
    var qw: List[Float32]
    var wx: List[Float32]
    var wy: List[Float32]
    var wz: List[Float32]
    var j_ang: List[Float32]
    var j_vel: List[Float32]
    var step_cnt: List[Float32]

    var obs: List[Float32]
    var rewards: List[Float32]
    var dones: List[Float32]

    var _fs: GpuFeatherstoneBatchedWorld
    var gpu_stream: Int
    var gpu_ctx_creations: Int
    var d_act: Optional[DeviceBuffer[DType.float32]]

    def __init__(
        out self,
        num_envs: Int = 64,
        dt: Float32 = 1.0 / 60.0,
        substeps: Int = 2,
        target_vx: Float32 = 1.5,
        max_episode_steps: Int = 240,
    ):
        var ne = max(1, num_envs)
        self.num_envs = ne
        self.dt = dt
        self.substeps = max(1, substeps)
        self.target_vx = target_vx
        self.max_episode_steps = max(16, max_episode_steps)
        self.total_env_steps = 0

        self.px = List[Float32](length=ne, fill=Float32(0.0))
        self.py = List[Float32](length=ne, fill=Float32(0.95))
        self.pz = List[Float32](length=ne, fill=Float32(0.0))
        self.vx = List[Float32](length=ne, fill=Float32(0.2))
        self.vy = List[Float32](length=ne, fill=Float32(0.0))
        self.vz = List[Float32](length=ne, fill=Float32(0.0))
        self.qx = List[Float32](length=ne, fill=Float32(0.0))
        self.qy = List[Float32](length=ne, fill=Float32(0.0))
        self.qz = List[Float32](length=ne, fill=Float32(0.0))
        self.qw = List[Float32](length=ne, fill=Float32(1.0))
        self.wx = List[Float32](length=ne, fill=Float32(0.0))
        self.wy = List[Float32](length=ne, fill=Float32(0.0))
        self.wz = List[Float32](length=ne, fill=Float32(0.0))
        self.j_ang = List[Float32](length=ne * GYM_NUM_JOINTS, fill=Float32(0.0))
        self.j_vel = List[Float32](length=ne * GYM_NUM_JOINTS, fill=Float32(0.0))
        self.step_cnt = List[Float32](length=ne, fill=Float32(0.0))
        self.obs = List[Float32](length=ne * GYM_OBS_DIM, fill=Float32(0.0))
        self.rewards = List[Float32](length=ne, fill=Float32(0.0))
        self.dones = List[Float32](length=ne, fill=Float32(0.0))

        var cols = List[BatchedColliderSpec]()
        cols.append(BatchedColliderSpec.ground_plane(Float32(0.0), Float32(0.85)))
        var fs = GpuFeatherstoneBatchedWorld(
            ne, GYM_NUM_JOINTS, cols, dt, max(1, substeps),
            use_free_base=True, target_vx=target_vx, max_episode_steps=max(16, max_episode_steps),
        )
        # 2-leg 4-DOF biped tree: L_hip(-1) -> L_knee(0), R_hip(-1) -> R_knee(2)
        fs.parent_idx[0] = Float32(-1.0); fs.parent_idx[1] = Float32(0.0)
        fs.parent_idx[2] = Float32(-1.0); fs.parent_idx[3] = Float32(2.0)
        fs.link_len[0] = Float32(0.42); fs.link_len[1] = Float32(0.42)
        fs.link_len[2] = Float32(0.42); fs.link_len[3] = Float32(0.42)
        fs.link_offset[0 * 3 + 2] = Float32(-0.14)
        fs.link_offset[2 * 3 + 2] = Float32(0.14)
        for j in range(GYM_NUM_JOINTS):
            fs.joint_kp[j] = Float32(80.0)
            fs.joint_kd[j] = Float32(8.0)
        self._fs = fs^
        self.gpu_stream = 0
        self.gpu_ctx_creations = 0
        self.d_act = None
        self.reset_all()

    def attach_gpu_context(mut self, ctx: DeviceContext[]):
        self._fs.attach_gpu_context(ctx)
        self.gpu_stream = self._fs.gpu_stream
        self.d_act = None

    def stream_handle(self) -> Int:
        return self.gpu_stream

    def _sync_from_fs(mut self):
        for e in range(self.num_envs):
            var r3 = e * 3
            var r4 = e * 4
            self.px[e] = self._fs.root_pos[r3 + 0]
            self.py[e] = self._fs.root_pos[r3 + 1]
            self.pz[e] = self._fs.root_pos[r3 + 2]
            self.vx[e] = self._fs.root_vel[r3 + 0]
            self.vy[e] = self._fs.root_vel[r3 + 1]
            self.vz[e] = self._fs.root_vel[r3 + 2]
            self.qx[e] = self._fs.root_quat[r4 + 0]
            self.qy[e] = self._fs.root_quat[r4 + 1]
            self.qz[e] = self._fs.root_quat[r4 + 2]
            self.qw[e] = self._fs.root_quat[r4 + 3]
            self.wx[e] = self._fs.root_angvel[r3 + 0]
            self.wy[e] = self._fs.root_angvel[r3 + 1]
            self.wz[e] = self._fs.root_angvel[r3 + 2]
            var jb = e * GYM_NUM_JOINTS
            for j in range(GYM_NUM_JOINTS):
                self.j_ang[jb + j] = self._fs.q[jb + j]
                self.j_vel[jb + j] = self._fs.qd[jb + j]
            self.step_cnt[e] = self._fs.step_cnt[e]
            self.rewards[e] = self._fs.rew[e]
            self.dones[e] = self._fs.done[e]
            var ob = e * GYM_OBS_DIM
            self.obs[ob + 0] = self.py[e]
            self.obs[ob + 1] = self.vx[e] * Float32(0.25)
            self.obs[ob + 2] = self.vy[e] * Float32(0.25)
            self.obs[ob + 3] = self.vz[e] * Float32(0.25)
            self.obs[ob + 4] = self.qx[e]
            self.obs[ob + 5] = self.qz[e]
            self.obs[ob + 6] = self.wx[e] * Float32(0.2)
            self.obs[ob + 7] = self.wz[e] * Float32(0.2)
            for j in range(GYM_NUM_JOINTS):
                self.obs[ob + 8 + j] = self.j_ang[jb + j]
                self.obs[ob + 12 + j] = self.j_vel[jb + j] * Float32(0.1)

    def reset_all(mut self):
        for e in range(self.num_envs):
            var phase = Float32((e * 17) % 31) * Float32(0.01)
            var r3 = e * 3
            var r4 = e * 4
            self._fs.root_pos[r3 + 0] = Float32(0.0)
            self._fs.root_pos[r3 + 1] = Float32(0.95)
            self._fs.root_pos[r3 + 2] = Float32(0.0)
            self._fs.root_vel[r3 + 0] = Float32(0.2) + phase
            self._fs.root_vel[r3 + 1] = Float32(0.0)
            self._fs.root_vel[r3 + 2] = Float32(0.0)
            self._fs.root_quat[r4 + 0] = Float32(0.0)
            self._fs.root_quat[r4 + 1] = Float32(0.0)
            self._fs.root_quat[r4 + 2] = Float32(0.0)
            self._fs.root_quat[r4 + 3] = Float32(1.0)
            self._fs.root_angvel[r3 + 0] = Float32(0.0)
            self._fs.root_angvel[r3 + 1] = Float32(0.0)
            self._fs.root_angvel[r3 + 2] = Float32(0.0)
            var jb = e * GYM_NUM_JOINTS
            self._fs.q[jb + 0] = phase
            self._fs.q[jb + 1] = -phase
            self._fs.q[jb + 2] = -phase
            self._fs.q[jb + 3] = phase
            for k in range(GYM_NUM_JOINTS):
                self._fs.qd[jb + k] = Float32(0.0)
            self._fs.step_cnt[e] = Float32(0.0)
            self._fs.rew[e] = Float32(0.0)
            self._fs.done[e] = Float32(0.0)
        self._fs.gpu_ready = False
        self._sync_from_fs()

    def step_cpu(mut self, actions: List[Float32]):
        """Delegate directly to `GpuFeatherstoneBatchedWorld.step_cpu`."""
        self._fs.step_cpu(actions)
        self._sync_from_fs()
        self.total_env_steps = self._fs.total_env_steps

    def step_gpu(mut self, actions: List[Float32]) raises:
        """Delegate directly to `GpuFeatherstoneBatchedWorld.step_gpu_resident`."""
        self._fs.ensure_gpu_resident()
        self.gpu_stream = self._fs.gpu_stream
        self.gpu_ctx_creations = self._fs.gpu_ctx_creations
        ref ctx = self._fs.gpu_ctx.value()
        if not self.d_act:
            self.d_act = ctx.enqueue_create_buffer[DType.float32](self.num_envs * GYM_ACT_DIM)
        with self.d_act.value().map_to_host() as hb:
            _ = external_call["memcpy", Int](Int(hb.unsafe_ptr()), Int(actions.unsafe_ptr()), len(actions) * 4)
        self._fs.step_gpu_resident(_dptr(self.d_act.value()), sync=True)
        self._fs.sync_host_from_gpu()
        self._sync_from_fs()
        self.total_env_steps = self._fs.total_env_steps


# ---------------------------------------------------------------------------
# Compact 3-Layer Tanh MLP Helper (Actor, Critic, AMP Discriminator)
# ---------------------------------------------------------------------------


struct _Mlp3(Copyable, Movable):
    """3-layer MLP (`in -> h -> h -> out`, tanh hidden activations) with analytic Adam."""

    var in_dim: Int
    var hid_dim: Int
    var out_dim: Int
    var w0: List[Float32]
    var b0: List[Float32]
    var w1: List[Float32]
    var b1: List[Float32]
    var w2: List[Float32]
    var b2: List[Float32]
    # Adam moments
    var m_all: List[Float32]
    var v_all: List[Float32]
    var adam_step: Int

    def __init__(out self, in_dim: Int, hid_dim: Int, out_dim: Int, seed: UInt32 = 12345):
        self.in_dim = in_dim
        self.hid_dim = hid_dim
        self.out_dim = out_dim
        self.w0 = List[Float32](length=hid_dim * in_dim, fill=Float32(0.0))
        self.b0 = List[Float32](length=hid_dim, fill=Float32(0.0))
        self.w1 = List[Float32](length=hid_dim * hid_dim, fill=Float32(0.0))
        self.b1 = List[Float32](length=hid_dim, fill=Float32(0.0))
        self.w2 = List[Float32](length=out_dim * hid_dim, fill=Float32(0.0))
        self.b2 = List[Float32](length=out_dim, fill=Float32(0.0))
        var total = len(self.w0) + len(self.b0) + len(self.w1) + len(self.b1) + len(self.w2) + len(self.b2)
        self.m_all = List[Float32](length=total, fill=Float32(0.0))
        self.v_all = List[Float32](length=total, fill=Float32(0.0))
        self.adam_step = 0

        var rng = seed if seed != 0 else UInt32(0xCAFEBABE)
        var s0 = sqrt(Float32(1.0) / Float32(max(1, in_dim)))
        var s1 = sqrt(Float32(1.0) / Float32(max(1, hid_dim)))
        var s2 = Float32(0.1) * s1
        for i in range(len(self.w0)):
            self.w0[i] = (_xorshift32(rng) * Float32(2.0) - Float32(1.0)) * s0
        for i in range(len(self.w1)):
            self.w1[i] = (_xorshift32(rng) * Float32(2.0) - Float32(1.0)) * s1
        for i in range(len(self.w2)):
            self.w2[i] = (_xorshift32(rng) * Float32(2.0) - Float32(1.0)) * s2

    def total_params(self) -> Int:
        return len(self.w0) + len(self.b0) + len(self.w1) + len(self.b1) + len(self.w2) + len(self.b2)

    def forward_into(
        self,
        x_ptr: FP,
        mut h0: List[Float32],
        mut h1: List[Float32],
        mut out: List[Float32],
    ):
        for o in range(self.hid_dim):
            var acc = self.b0[o]
            var wb = o * self.in_dim
            for i in range(self.in_dim):
                acc += self.w0[wb + i] * x_ptr.unsafe_offset(i).unsafe_load()
            h0[o] = tanh(acc)
        for o in range(self.hid_dim):
            var acc = self.b1[o]
            var wb = o * self.hid_dim
            for i in range(self.hid_dim):
                acc += self.w1[wb + i] * h0[i]
            h1[o] = tanh(acc)
        for o in range(self.out_dim):
            var acc = self.b2[o]
            var wb = o * self.hid_dim
            for i in range(self.hid_dim):
                acc += self.w2[wb + i] * h1[i]
            out[o] = acc

    def backward_accum(
        self,
        x_ptr: FP,
        h0: List[Float32],
        h1: List[Float32],
        d_out: List[Float32],
        mut g_all: List[Float32],
    ):
        var off_w0 = 0
        var off_b0 = off_w0 + len(self.w0)
        var off_w1 = off_b0 + len(self.b0)
        var off_b1 = off_w1 + len(self.w1)
        var off_w2 = off_b1 + len(self.b1)
        var off_b2 = off_w2 + len(self.w2)

        var d_h1 = List[Float32](length=self.hid_dim, fill=Float32(0.0))
        for o in range(self.out_dim):
            var go = d_out[o]
            g_all[off_b2 + o] += go
            var wb = o * self.hid_dim
            for i in range(self.hid_dim):
                g_all[off_w2 + wb + i] += go * h1[i]
                d_h1[i] += go * self.w2[wb + i]

        var d_h0 = List[Float32](length=self.hid_dim, fill=Float32(0.0))
        for o in range(self.hid_dim):
            var go = d_h1[o] * (Float32(1.0) - h1[o] * h1[o])
            g_all[off_b1 + o] += go
            var wb = o * self.hid_dim
            for i in range(self.hid_dim):
                g_all[off_w1 + wb + i] += go * h0[i]
                d_h0[i] += go * self.w1[wb + i]

        for o in range(self.hid_dim):
            var go = d_h0[o] * (Float32(1.0) - h0[o] * h0[o])
            g_all[off_b0 + o] += go
            var wb = o * self.in_dim
            for i in range(self.in_dim):
                g_all[off_w0 + wb + i] += go * x_ptr.unsafe_offset(i).unsafe_load()

    def forward_batch_range(
        self,
        x_batch_addr: Int,
        h0_batch_addr: Int,
        h1_batch_addr: Int,
        out_batch_addr: Int,
        m_start: Int,
        m_end: Int,
    ):
        """Zero-alloc SIMD8 batched forward pass over contiguous `[mb_len, dim]` slice `[m_start, m_end)` (`#088`)."""
        var idim = self.in_dim
        var hdim = self.hid_dim
        var odim = self.out_dim
        var w0_p = Pointer[Float32, ImmAnyOrigin](unsafe_from_address=Int(self.w0.unsafe_ptr()))
        var w1_p = Pointer[Float32, ImmAnyOrigin](unsafe_from_address=Int(self.w1.unsafe_ptr()))
        var w2_p = Pointer[Float32, ImmAnyOrigin](unsafe_from_address=Int(self.w2.unsafe_ptr()))
        var x_base = Pointer[Float32, ImmAnyOrigin](unsafe_from_address=x_batch_addr)
        var h0_base = Pointer[Float32, MutAnyOrigin](unsafe_from_address=h0_batch_addr)
        var h1_base = Pointer[Float32, MutAnyOrigin](unsafe_from_address=h1_batch_addr)
        var out_base = Pointer[Float32, MutAnyOrigin](unsafe_from_address=out_batch_addr)
        for m in range(m_start, m_end):
            var xp = x_base.unsafe_offset(m * idim)
            var h0p = h0_base.unsafe_offset(m * hdim)
            var h1p = h1_base.unsafe_offset(m * hdim)
            var op = out_base.unsafe_offset(m * odim)
            for o in range(hdim):
                var acc8 = SIMD[DType.float32, 8](0.0)
                var wp = w0_p.unsafe_offset(o * idim)
                var i = 0
                while i + 8 <= idim:
                    acc8 += wp.unsafe_offset(i).unsafe_load[width=8, alignment=1]() * xp.unsafe_offset(i).unsafe_load[width=8, alignment=1]()
                    i += 8
                var acc = self.b0[o] + acc8.reduce_add()
                while i < idim:
                    acc += wp.unsafe_offset(i).unsafe_load() * xp.unsafe_offset(i).unsafe_load()
                    i += 1
                h0p.unsafe_offset(o).unsafe_store(tanh(acc))
            for o in range(hdim):
                var acc8 = SIMD[DType.float32, 8](0.0)
                var wp = w1_p.unsafe_offset(o * hdim)
                var i = 0
                while i + 8 <= hdim:
                    acc8 += wp.unsafe_offset(i).unsafe_load[width=8, alignment=1]() * h0p.unsafe_offset(i).unsafe_load[width=8, alignment=1]()
                    i += 8
                var acc = self.b1[o] + acc8.reduce_add()
                while i < hdim:
                    acc += wp.unsafe_offset(i).unsafe_load() * h0p.unsafe_offset(i).unsafe_load()
                    i += 1
                h1p.unsafe_offset(o).unsafe_store(tanh(acc))
            for o in range(odim):
                var acc8 = SIMD[DType.float32, 8](0.0)
                var wp = w2_p.unsafe_offset(o * hdim)
                var i = 0
                while i + 8 <= hdim:
                    acc8 += wp.unsafe_offset(i).unsafe_load[width=8, alignment=1]() * h1p.unsafe_offset(i).unsafe_load[width=8, alignment=1]()
                    i += 8
                var acc = self.b2[o] + acc8.reduce_add()
                while i < hdim:
                    acc += wp.unsafe_offset(i).unsafe_load() * h1p.unsafe_offset(i).unsafe_load()
                    i += 1
                op.unsafe_offset(o).unsafe_store(acc)

    def backward_batch_range(
        self,
        x_batch_addr: Int,
        h0_batch_addr: Int,
        h1_batch_addr: Int,
        d_out_batch_addr: Int,
        g_all_addr: Int,
        d_h1_addr: Int,
        d_h0_addr: Int,
        m_start: Int,
        m_end: Int,
    ):
        """Zero-alloc SIMD8 batched backward pass accumulating `[m_start, m_end)` gradients into
        `g_all_addr` using caller-owned per-worker `d_h1_addr`/`d_h0_addr` scratch (`#088`)."""
        var idim = self.in_dim
        var hdim = self.hid_dim
        var odim = self.out_dim
        var off_w0 = 0
        var off_b0 = off_w0 + len(self.w0)
        var off_w1 = off_b0 + len(self.b0)
        var off_b1 = off_w1 + len(self.w1)
        var off_w2 = off_b1 + len(self.b1)
        var off_b2 = off_w2 + len(self.w2)

        var w1_p = Pointer[Float32, ImmAnyOrigin](unsafe_from_address=Int(self.w1.unsafe_ptr()))
        var w2_p = Pointer[Float32, ImmAnyOrigin](unsafe_from_address=Int(self.w2.unsafe_ptr()))
        var x_base = Pointer[Float32, ImmAnyOrigin](unsafe_from_address=x_batch_addr)
        var h0_base = Pointer[Float32, ImmAnyOrigin](unsafe_from_address=h0_batch_addr)
        var h1_base = Pointer[Float32, ImmAnyOrigin](unsafe_from_address=h1_batch_addr)
        var dout_base = Pointer[Float32, ImmAnyOrigin](unsafe_from_address=d_out_batch_addr)
        var g_p = Pointer[Float32, MutAnyOrigin](unsafe_from_address=g_all_addr)
        var dh1 = Pointer[Float32, MutAnyOrigin](unsafe_from_address=d_h1_addr)
        var dh0 = Pointer[Float32, MutAnyOrigin](unsafe_from_address=d_h0_addr)
        var z8 = SIMD[DType.float32, 8](0.0)

        for m in range(m_start, m_end):
            var xp = x_base.unsafe_offset(m * idim)
            var h0p = h0_base.unsafe_offset(m * hdim)
            var h1p = h1_base.unsafe_offset(m * hdim)
            var dop = dout_base.unsafe_offset(m * odim)

            var zi = 0
            while zi + 8 <= hdim:
                dh1.unsafe_offset(zi).unsafe_store[width=8, alignment=1](z8)
                dh0.unsafe_offset(zi).unsafe_store[width=8, alignment=1](z8)
                zi += 8
            while zi < hdim:
                dh1.unsafe_offset(zi).unsafe_store(Float32(0.0))
                dh0.unsafe_offset(zi).unsafe_store(Float32(0.0))
                zi += 1

            for o in range(odim):
                var go = dop.unsafe_offset(o).unsafe_load()
                var go8 = SIMD[DType.float32, 8](go)
                g_p.unsafe_offset(off_b2 + o).unsafe_store(g_p.unsafe_offset(off_b2 + o).unsafe_load() + go)
                var wb = o * hdim
                var gw = g_p.unsafe_offset(off_w2 + wb)
                var wp = w2_p.unsafe_offset(wb)
                var i = 0
                while i + 8 <= hdim:
                    var h1v = h1p.unsafe_offset(i).unsafe_load[width=8, alignment=1]()
                    var gwv = gw.unsafe_offset(i).unsafe_load[width=8, alignment=1]() + go8 * h1v
                    gw.unsafe_offset(i).unsafe_store[width=8, alignment=1](gwv)
                    var dhv = dh1.unsafe_offset(i).unsafe_load[width=8, alignment=1]() + go8 * wp.unsafe_offset(i).unsafe_load[width=8, alignment=1]()
                    dh1.unsafe_offset(i).unsafe_store[width=8, alignment=1](dhv)
                    i += 8
                while i < hdim:
                    gw.unsafe_offset(i).unsafe_store(gw.unsafe_offset(i).unsafe_load() + go * h1p.unsafe_offset(i).unsafe_load())
                    dh1.unsafe_offset(i).unsafe_store(dh1.unsafe_offset(i).unsafe_load() + go * wp.unsafe_offset(i).unsafe_load())
                    i += 1

            for o in range(hdim):
                var h1o = h1p.unsafe_offset(o).unsafe_load()
                var go = dh1.unsafe_offset(o).unsafe_load() * (Float32(1.0) - h1o * h1o)
                var go8 = SIMD[DType.float32, 8](go)
                g_p.unsafe_offset(off_b1 + o).unsafe_store(g_p.unsafe_offset(off_b1 + o).unsafe_load() + go)
                var wb = o * hdim
                var gw = g_p.unsafe_offset(off_w1 + wb)
                var wp = w1_p.unsafe_offset(wb)
                var i = 0
                while i + 8 <= hdim:
                    var h0v = h0p.unsafe_offset(i).unsafe_load[width=8, alignment=1]()
                    var gwv = gw.unsafe_offset(i).unsafe_load[width=8, alignment=1]() + go8 * h0v
                    gw.unsafe_offset(i).unsafe_store[width=8, alignment=1](gwv)
                    var dhv = dh0.unsafe_offset(i).unsafe_load[width=8, alignment=1]() + go8 * wp.unsafe_offset(i).unsafe_load[width=8, alignment=1]()
                    dh0.unsafe_offset(i).unsafe_store[width=8, alignment=1](dhv)
                    i += 8
                while i < hdim:
                    gw.unsafe_offset(i).unsafe_store(gw.unsafe_offset(i).unsafe_load() + go * h0p.unsafe_offset(i).unsafe_load())
                    dh0.unsafe_offset(i).unsafe_store(dh0.unsafe_offset(i).unsafe_load() + go * wp.unsafe_offset(i).unsafe_load())
                    i += 1

            for o in range(hdim):
                var h0o = h0p.unsafe_offset(o).unsafe_load()
                var go = dh0.unsafe_offset(o).unsafe_load() * (Float32(1.0) - h0o * h0o)
                var go8 = SIMD[DType.float32, 8](go)
                g_p.unsafe_offset(off_b0 + o).unsafe_store(g_p.unsafe_offset(off_b0 + o).unsafe_load() + go)
                var wb = o * idim
                var gw = g_p.unsafe_offset(off_w0 + wb)
                var i = 0
                while i + 8 <= idim:
                    var xv = xp.unsafe_offset(i).unsafe_load[width=8, alignment=1]()
                    var gwv = gw.unsafe_offset(i).unsafe_load[width=8, alignment=1]() + go8 * xv
                    gw.unsafe_offset(i).unsafe_store[width=8, alignment=1](gwv)
                    i += 8
                while i < idim:
                    gw.unsafe_offset(i).unsafe_store(gw.unsafe_offset(i).unsafe_load() + go * xp.unsafe_offset(i).unsafe_load())
                    i += 1

    def adam_update(mut self, g_all: List[Float32], lr: Float32, weight_decay: Float32 = 0.0):
        self.adam_step += 1
        var b1: Float32 = 0.9
        var b2: Float32 = 0.999
        var eps: Float32 = 1.0e-8
        var b1p: Float32 = 1.0
        var b2p: Float32 = 1.0
        for _ in range(min(self.adam_step, 500)):
            b1p *= b1
            b2p *= b2
        var ib1 = Float32(1.0) / max(Float32(1.0e-6), Float32(1.0) - b1p)
        var ib2 = Float32(1.0) / max(Float32(1.0e-6), Float32(1.0) - b2p)

        var off = 0
        for i in range(len(self.w0)):
            var g = _clamp(g_all[off], Float32(-5.0), Float32(5.0)) + weight_decay * self.w0[i]
            self.m_all[off] = b1 * self.m_all[off] + (Float32(1.0) - b1) * g
            self.v_all[off] = b2 * self.v_all[off] + (Float32(1.0) - b2) * g * g
            self.w0[i] -= lr * (self.m_all[off] * ib1) / (sqrt(self.v_all[off] * ib2) + eps)
            off += 1
        for i in range(len(self.b0)):
            var g = _clamp(g_all[off], Float32(-5.0), Float32(5.0))
            self.m_all[off] = b1 * self.m_all[off] + (Float32(1.0) - b1) * g
            self.v_all[off] = b2 * self.v_all[off] + (Float32(1.0) - b2) * g * g
            self.b0[i] -= lr * (self.m_all[off] * ib1) / (sqrt(self.v_all[off] * ib2) + eps)
            off += 1
        for i in range(len(self.w1)):
            var g = _clamp(g_all[off], Float32(-5.0), Float32(5.0)) + weight_decay * self.w1[i]
            self.m_all[off] = b1 * self.m_all[off] + (Float32(1.0) - b1) * g
            self.v_all[off] = b2 * self.v_all[off] + (Float32(1.0) - b2) * g * g
            self.w1[i] -= lr * (self.m_all[off] * ib1) / (sqrt(self.v_all[off] * ib2) + eps)
            off += 1
        for i in range(len(self.b1)):
            var g = _clamp(g_all[off], Float32(-5.0), Float32(5.0))
            self.m_all[off] = b1 * self.m_all[off] + (Float32(1.0) - b1) * g
            self.v_all[off] = b2 * self.v_all[off] + (Float32(1.0) - b2) * g * g
            self.b1[i] -= lr * (self.m_all[off] * ib1) / (sqrt(self.v_all[off] * ib2) + eps)
            off += 1
        for i in range(len(self.w2)):
            var g = _clamp(g_all[off], Float32(-5.0), Float32(5.0)) + weight_decay * self.w2[i]
            self.m_all[off] = b1 * self.m_all[off] + (Float32(1.0) - b1) * g
            self.v_all[off] = b2 * self.v_all[off] + (Float32(1.0) - b2) * g * g
            self.w2[i] -= lr * (self.m_all[off] * ib1) / (sqrt(self.v_all[off] * ib2) + eps)
            off += 1
        for i in range(len(self.b2)):
            var g = _clamp(g_all[off], Float32(-5.0), Float32(5.0))
            self.m_all[off] = b1 * self.m_all[off] + (Float32(1.0) - b1) * g
            self.v_all[off] = b2 * self.v_all[off] + (Float32(1.0) - b2) * g * g
            self.b2[i] -= lr * (self.m_all[off] * ib1) / (sqrt(self.v_all[off] * ib2) + eps)
            off += 1


# ---------------------------------------------------------------------------
# RolloutBuffer & Generalized Advantage Estimation (GAE)
# ---------------------------------------------------------------------------


struct RolloutBuffer(Movable):
    """Vectorized `[horizon, num_envs]` rollout storage for PPO + AMP."""

    var horizon: Int
    var num_envs: Int
    var obs_dim: Int
    var act_dim: Int
    var obs: List[Float32]
    var next_obs: List[Float32]
    var actions: List[Float32]
    var log_probs: List[Float32]
    var task_rewards: List[Float32]
    var amp_rewards: List[Float32]
    var dones: List[Float32]
    var values: List[Float32]
    var advantages: List[Float32]
    var returns: List[Float32]

    def __init__(out self, horizon: Int, num_envs: Int, obs_dim: Int = GYM_OBS_DIM, act_dim: Int = GYM_ACT_DIM):
        self.horizon = max(1, horizon)
        self.num_envs = max(1, num_envs)
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        var n = self.horizon * self.num_envs
        self.obs = List[Float32](length=n * obs_dim, fill=Float32(0.0))
        self.next_obs = List[Float32](length=n * obs_dim, fill=Float32(0.0))
        self.actions = List[Float32](length=n * act_dim, fill=Float32(0.0))
        self.log_probs = List[Float32](length=n, fill=Float32(0.0))
        self.task_rewards = List[Float32](length=n, fill=Float32(0.0))
        self.amp_rewards = List[Float32](length=n, fill=Float32(0.0))
        self.dones = List[Float32](length=n, fill=Float32(0.0))
        self.values = List[Float32](length=n, fill=Float32(0.0))
        self.advantages = List[Float32](length=n, fill=Float32(0.0))
        self.returns = List[Float32](length=n, fill=Float32(0.0))

    def compute_gae(
        mut self,
        last_values: List[Float32],
        gamma: Float32 = 0.99,
        gae_lambda: Float32 = 0.95,
        task_weight: Float32 = 0.7,
        amp_weight: Float32 = 0.3,
    ):
        """Compute blended task+AMP GAE advantages and normalized returns."""
        var ne = self.num_envs
        var gae = List[Float32](length=ne, fill=Float32(0.0))

        for step_rev in range(self.horizon):
            var t = self.horizon - 1 - step_rev
            var base = t * ne
            for e in range(ne):
                var idx = base + e
                var not_done = Float32(1.0) - self.dones[idx]
                var next_v = last_values[e] if t == self.horizon - 1 else self.values[(t + 1) * ne + e]
                var r = task_weight * self.task_rewards[idx] + amp_weight * self.amp_rewards[idx]
                var delta = r + gamma * next_v * not_done - self.values[idx]
                gae[e] = delta + gamma * gae_lambda * not_done * gae[e]
                self.advantages[idx] = gae[e]
                self.returns[idx] = gae[e] + self.values[idx]

        # Normalize advantages for stable PPO updates
        var total = self.horizon * ne
        var mean_a: Float32 = 0.0
        for i in range(total):
            mean_a += self.advantages[i]
        mean_a /= Float32(max(1, total))
        var var_a: Float32 = 0.0
        for i in range(total):
            var d = self.advantages[i] - mean_a
            var_a += d * d
        var inv_std = Float32(1.0) / sqrt(var_a / Float32(max(1, total)) + Float32(1.0e-6))
        for i in range(total):
            self.advantages[i] = (self.advantages[i] - mean_a) * inv_std


# ---------------------------------------------------------------------------
# NeuralPolicyComponent (ECS SerializableComponent + .safetensors Export/Load)
# ---------------------------------------------------------------------------


def _append_u64_le(mut out: List[UInt8], v: UInt64):
    for i in range(8):
        out.append(UInt8((v >> UInt64(8 * i)) & UInt64(0xFF)))


def _append_f32_le(mut out: List[UInt8], v: Float32):
    var bits = bitcast[DType.uint32](v)
    out.append(UInt8(bits & UInt32(0xFF)))
    out.append(UInt8((bits >> UInt32(8)) & UInt32(0xFF)))
    out.append(UInt8((bits >> UInt32(16)) & UInt32(0xFF)))
    out.append(UInt8((bits >> UInt32(24)) & UInt32(0xFF)))


def _read_f32_le(data: List[UInt8], off: Int) -> Float32:
    var b0 = UInt32(data[off])
    var b1 = UInt32(data[off + 1]) << UInt32(8)
    var b2 = UInt32(data[off + 2]) << UInt32(16)
    var b3 = UInt32(data[off + 3]) << UInt32(24)
    return bitcast[DType.float32](b0 | b1 | b2 | b3)


struct NeuralPolicyComponent(SerializableComponent):
    """Compact deterministic actor policy component (<100 KB `.safetensors`, `<0.1 ms` CPU eval).

    Drives `RigidBodyComponent`, `SixDofMotorJoint`, `Joint`, and `FeatherstoneArticulation`
    motors in `PhysicsWorld` via `NeuralPolicyPlugin` (`update_neural_policies`).
    """

    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.ml.NeuralPolicyComponent")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    comptime SCHEMA_NAME: StaticString = "NeuralPolicyComponent"
    comptime SCHEMA_FOURCC: UInt32 = fourcc("NPOL")
    comptime SCHEMA_VERSION: Int = 2

    var obs_dim: Int
    var hid_dim: Int
    var act_dim: Int
    var w0: List[Float32]
    var b0: List[Float32]
    var w1: List[Float32]
    var b1: List[Float32]
    var w2: List[Float32]
    var b2: List[Float32]
    var enabled: Bool
    var last_obs: List[Float32]
    var last_actions: List[Float32]
    var tick_count: Int
    var manual_obs: Bool
    var apply_physics_actuation: Bool
    var force_gain: Float32
    var torque_gain: Float32
    var actuation_count: Int
    var articulation_slot: Int          # >= 0: drives PhysicsWorld.articulations[slot] motors
    var six_dof_joint_ids: List[Int]    # indices/ids in PhysicsWorld.six_dof_joints
    var motor_joint_ids: List[Int]      # indices in PhysicsWorld.joints
    var motor_target_scale: Float32     # action-to-radian target scale for joint/articulation PD motors
    var articulation_actuations: Int
    var six_dof_actuations: Int

    def __init__(
        out self,
        obs_dim: Int = GYM_OBS_DIM,
        hid_dim: Int = GYM_DEFAULT_HIDDEN,
        act_dim: Int = GYM_ACT_DIM,
    ):
        self.obs_dim = obs_dim
        self.hid_dim = hid_dim
        self.act_dim = act_dim
        self.w0 = List[Float32](length=hid_dim * obs_dim, fill=Float32(0.0))
        self.b0 = List[Float32](length=hid_dim, fill=Float32(0.0))
        self.w1 = List[Float32](length=hid_dim * hid_dim, fill=Float32(0.0))
        self.b1 = List[Float32](length=hid_dim, fill=Float32(0.0))
        self.w2 = List[Float32](length=act_dim * hid_dim, fill=Float32(0.0))
        self.b2 = List[Float32](length=act_dim, fill=Float32(0.0))
        self.enabled = True
        self.last_obs = List[Float32](length=obs_dim, fill=Float32(0.0))
        self.last_actions = List[Float32](length=act_dim, fill=Float32(0.0))
        self.tick_count = 0
        self.manual_obs = False
        self.apply_physics_actuation = True
        self.force_gain = Float32(25.0)
        self.torque_gain = Float32(8.0)
        self.actuation_count = 0
        self.articulation_slot = -1
        self.six_dof_joint_ids = List[Int]()
        self.motor_joint_ids = List[Int]()
        self.motor_target_scale = Float32(1.0)
        self.articulation_actuations = 0
        self.six_dof_actuations = 0

    def bind_articulation(mut self, slot: Int, target_scale: Float32 = 1.0):
        """Bind this policy to drive `PhysicsWorld.articulations[slot]` reduced-coordinate motors."""
        self.articulation_slot = slot
        self.motor_target_scale = target_scale

    def bind_six_dof_joint(mut self, joint_id: Int):
        """Append a `SixDofMotorJoint` id/slot to be driven by this policy's actions."""
        self.six_dof_joint_ids.append(joint_id)

    def bind_motor_joint(mut self, joint_idx: Int):
        """Append a standard `PhysicsWorld.joints` index to be driven by this policy's actions."""
        self.motor_joint_ids.append(joint_idx)

    def set_observation(mut self, obs: List[Float32]):
        """Feed an external observation vector for the next `NeuralPolicyPlugin` tick."""
        if len(self.last_obs) != self.obs_dim:
            self.last_obs = List[Float32](length=self.obs_dim, fill=Float32(0.0))
        var n = min(self.obs_dim, len(obs))
        for i in range(n):
            self.last_obs[i] = obs[i]
        for i in range(n, self.obs_dim):
            self.last_obs[i] = Float32(0.0)
        self.manual_obs = True

    def param_count(self) -> Int:
        return len(self.w0) + len(self.b0) + len(self.w1) + len(self.b1) + len(self.w2) + len(self.b2)

    def evaluate_into(self, obs: List[Float32], mut out_actions: List[Float32]):
        """Deterministic CPU forward pass (`<0.1 ms`); writes clamped actions into `out_actions`."""
        var hd = self.hid_dim
        var od = min(self.obs_dim, len(obs))
        var h0 = List[Float32](length=hd, fill=Float32(0.0))
        var h1 = List[Float32](length=hd, fill=Float32(0.0))
        for o in range(hd):
            var acc = self.b0[o]
            var wb = o * self.obs_dim
            for i in range(od):
                acc += self.w0[wb + i] * obs[i]
            h0[o] = tanh(acc)
        for o in range(hd):
            var acc = self.b1[o]
            var wb = o * hd
            for i in range(hd):
                acc += self.w1[wb + i] * h0[i]
            h1[o] = tanh(acc)
        if len(out_actions) != self.act_dim:
            out_actions = List[Float32](length=self.act_dim, fill=Float32(0.0))
        for o in range(self.act_dim):
            var acc = self.b2[o]
            var wb = o * hd
            for i in range(hd):
                acc += self.w2[wb + i] * h1[i]
            out_actions[o] = _clamp(acc, Float32(-1.2), Float32(1.2))

    def evaluate(self, obs: List[Float32]) -> List[Float32]:
        var acts = List[Float32](length=self.act_dim, fill=Float32(0.0))
        self.evaluate_into(obs, acts)
        return acts^

    def export_safetensors_bytes(self) -> List[UInt8]:
        """Serialize weights into a spec-compliant `.safetensors` binary archive."""
        var b_w0 = len(self.w0) * 4
        var b_b0 = len(self.b0) * 4
        var b_w1 = len(self.w1) * 4
        var b_b1 = len(self.b1) * 4
        var b_w2 = len(self.w2) * 4
        var b_b2 = len(self.b2) * 4

        var o0 = 0
        var o1 = o0 + b_w0
        var o2 = o1 + b_b0
        var o3 = o2 + b_w1
        var o4 = o3 + b_b1
        var o5 = o4 + b_w2
        var o6 = o5 + b_b2

        var hdr = (
            "{\"w0\":{\"dtype\":\"F32\",\"shape\":["
            + String(self.hid_dim) + "," + String(self.obs_dim)
            + "],\"data_offsets\":[" + String(o0) + "," + String(o1) + "]}"
            + ",\"b0\":{\"dtype\":\"F32\",\"shape\":[" + String(self.hid_dim)
            + "],\"data_offsets\":[" + String(o1) + "," + String(o2) + "]}"
            + ",\"w1\":{\"dtype\":\"F32\",\"shape\":[" + String(self.hid_dim) + "," + String(self.hid_dim)
            + "],\"data_offsets\":[" + String(o2) + "," + String(o3) + "]}"
            + ",\"b1\":{\"dtype\":\"F32\",\"shape\":[" + String(self.hid_dim)
            + "],\"data_offsets\":[" + String(o3) + "," + String(o4) + "]}"
            + ",\"w2\":{\"dtype\":\"F32\",\"shape\":[" + String(self.act_dim) + "," + String(self.hid_dim)
            + "],\"data_offsets\":[" + String(o4) + "," + String(o5) + "]}"
            + ",\"b2\":{\"dtype\":\"F32\",\"shape\":[" + String(self.act_dim)
            + "],\"data_offsets\":[" + String(o5) + "," + String(o6) + "]}}"
        )
        var hdr_bytes = hdr.as_bytes()
        var out = List[UInt8](capacity=8 + len(hdr_bytes) + o6)
        _append_u64_le(out, UInt64(len(hdr_bytes)))
        for i in range(len(hdr_bytes)):
            out.append(hdr_bytes[i])
        for i in range(len(self.w0)):
            _append_f32_le(out, self.w0[i])
        for i in range(len(self.b0)):
            _append_f32_le(out, self.b0[i])
        for i in range(len(self.w1)):
            _append_f32_le(out, self.w1[i])
        for i in range(len(self.b1)):
            _append_f32_le(out, self.b1[i])
        for i in range(len(self.w2)):
            _append_f32_le(out, self.w2[i])
        for i in range(len(self.b2)):
            _append_f32_le(out, self.b2[i])
        return out^

    def save_safetensors(self, path: String) raises:
        """Write policy weights to `path` as a `.safetensors` file."""
        var bytes = self.export_safetensors_bytes()
        if not write_bytes(path, bytes):
            raise Error("NeuralPolicyComponent.save_safetensors: failed to write " + path)

    @staticmethod
    def load_safetensors(path: String, max_bytes: Int = 4 * 1024 * 1024) raises -> NeuralPolicyComponent:
        """Load policy weights from a `.safetensors` file using Flint's `SafeTensorWeights`."""
        var st = SafeTensorWeights(path, max_bytes, private_mapping=False)
        var w0_node = st.header.object_get(st.header.root, "w0")
        var w0_shape = st.header.object_get(w0_node, "shape")
        var w2_node = st.header.object_get(st.header.root, "w2")
        var w2_shape = st.header.object_get(w2_node, "shape")
        var hid_dim = st.header.integer(st.header.at(w0_shape, 0))
        var obs_dim = st.header.integer(st.header.at(w0_shape, 1))
        var act_dim = st.header.integer(st.header.at(w2_shape, 0))

        var comp = NeuralPolicyComponent(obs_dim, hid_dim, act_dim)
        var t_w0 = st.tensor("w0", [hid_dim, obs_dim])
        var t_b0 = st.tensor("b0", [hid_dim])
        var t_w1 = st.tensor("w1", [hid_dim, hid_dim])
        var t_b1 = st.tensor("b1", [hid_dim])
        var t_w2 = st.tensor("w2", [act_dim, hid_dim])
        var t_b2 = st.tensor("b2", [act_dim])
        comp.w0 = t_w0.f.copy()
        comp.b0 = t_b0.f.copy()
        comp.w1 = t_w1.f.copy()
        comp.b1 = t_b1.f.copy()
        comp.w2 = t_w2.f.copy()
        comp.b2 = t_b2.f.copy()
        return comp^

    @staticmethod
    def from_safetensors_bytes(data: List[UInt8]) raises -> NeuralPolicyComponent:
        """Load policy weights directly from in-memory `.safetensors` bytes."""
        if len(data) < 10:
            raise Error("NeuralPolicyComponent.from_safetensors_bytes: buffer too small")
        var hdr_len = 0
        for i in range(4):
            hdr_len |= Int(data[i]) << (8 * i)
        if hdr_len < 2 or 8 + hdr_len > len(data):
            raise Error("NeuralPolicyComponent.from_safetensors_bytes: invalid header length")
        var hdr_bytes = List[UInt8](capacity=hdr_len)
        for i in range(hdr_len):
            hdr_bytes.append(data[8 + i])
        var doc = parse_json(hdr_bytes)
        if not doc.valid:
            raise Error("NeuralPolicyComponent.from_safetensors_bytes: invalid JSON header")
        var w0_node = doc.object_get(doc.root, "w0")
        var w0_shape = doc.object_get(w0_node, "shape")
        var w2_node = doc.object_get(doc.root, "w2")
        var w2_shape = doc.object_get(w2_node, "shape")
        var hid_dim = doc.integer(doc.at(w0_shape, 0))
        var obs_dim = doc.integer(doc.at(w0_shape, 1))
        var act_dim = doc.integer(doc.at(w2_shape, 0))
        var comp = NeuralPolicyComponent(obs_dim, hid_dim, act_dim)
        var base = 8 + hdr_len

        def _load_vec(d: JsonDocument, key: String, count: Int, raw: List[UInt8], b: Int) raises -> List[Float32]:
            var n = d.object_get(d.root, key)
            var offs = d.object_get(n, "data_offsets")
            var s = d.integer(d.at(offs, 0))
            var e = d.integer(d.at(offs, 1))
            if e - s != count * 4 or b + e > len(raw):
                raise Error("NeuralPolicyComponent: bad offset for " + key)
            var out = List[Float32](capacity=count)
            for i in range(count):
                out.append(_read_f32_le(raw, b + s + i * 4))
            return out^

        comp.w0 = _load_vec(doc, "w0", hid_dim * obs_dim, data, base)
        comp.b0 = _load_vec(doc, "b0", hid_dim, data, base)
        comp.w1 = _load_vec(doc, "w1", hid_dim * hid_dim, data, base)
        comp.b1 = _load_vec(doc, "b1", hid_dim, data, base)
        comp.w2 = _load_vec(doc, "w2", act_dim * hid_dim, data, base)
        comp.b2 = _load_vec(doc, "b2", act_dim, data, base)
        return comp^

    # --- SerializableComponent Codec ---

    def write_bin(self, mut out: BlobWriter):
        out.boolean(self.enabled)
        out.integer(self.obs_dim)
        out.integer(self.hid_dim)
        out.integer(self.act_dim)
        for i in range(len(self.w0)):
            out.f32(self.w0[i])
        for i in range(len(self.b0)):
            out.f32(self.b0[i])
        for i in range(len(self.w1)):
            out.f32(self.w1[i])
        for i in range(len(self.b1)):
            out.f32(self.b1[i])
        for i in range(len(self.w2)):
            out.f32(self.w2[i])
        for i in range(len(self.b2)):
            out.f32(self.b2[i])
        # v2: articulation, SixDofMotorJoint & Joint motor bindings
        out.boolean(self.apply_physics_actuation)
        out.f32(self.force_gain)
        out.f32(self.torque_gain)
        out.f32(self.motor_target_scale)
        out.integer(self.articulation_slot)
        out.integer(len(self.six_dof_joint_ids))
        for i in range(len(self.six_dof_joint_ids)):
            out.integer(self.six_dof_joint_ids[i])
        out.integer(len(self.motor_joint_ids))
        for i in range(len(self.motor_joint_ids)):
            out.integer(self.motor_joint_ids[i])

    @staticmethod
    def read_bin(mut reader: BlobReader, version: Int) raises -> Self:
        var en = reader.boolean()
        var od = reader.integer()
        var hd = reader.integer()
        var ad = reader.integer()
        if reader.failed or od <= 0 or hd <= 0 or ad <= 0 or od > 512 or hd > 512 or ad > 128:
            raise Error("NeuralPolicyComponent: invalid dimensions")
        var comp = Self(od, hd, ad)
        comp.enabled = en
        for i in range(len(comp.w0)):
            comp.w0[i] = reader.f32()
        for i in range(len(comp.b0)):
            comp.b0[i] = reader.f32()
        for i in range(len(comp.w1)):
            comp.w1[i] = reader.f32()
        for i in range(len(comp.b1)):
            comp.b1[i] = reader.f32()
        for i in range(len(comp.w2)):
            comp.w2[i] = reader.f32()
        for i in range(len(comp.b2)):
            comp.b2[i] = reader.f32()
        if version >= 2:
            comp.apply_physics_actuation = reader.boolean()
            comp.force_gain = reader.f32()
            comp.torque_gain = reader.f32()
            comp.motor_target_scale = reader.f32()
            comp.articulation_slot = reader.integer()
            var n6 = max(0, min(256, reader.integer()))
            for _ in range(n6):
                comp.six_dof_joint_ids.append(reader.integer())
            var nm = max(0, min(256, reader.integer()))
            for _ in range(nm):
                comp.motor_joint_ids.append(reader.integer())
        if reader.failed:
            raise Error("NeuralPolicyComponent: truncated blob")
        return comp^

    def write_json(self) -> String:
        def _f32_arr(xs: List[Float32]) -> String:
            var out = String("[")
            for i in range(len(xs)):
                if i > 0:
                    out += ","
                out += String(Float64(xs[i]))
            out += "]"
            return out^

        def _i_arr(xs: List[Int]) -> String:
            var out = String("[")
            for i in range(len(xs)):
                if i > 0:
                    out += ","
                out += String(xs[i])
            out += "]"
            return out^

        return (
            "{\"enabled\":"
            + ("true" if self.enabled else "false")
            + ",\"obs_dim\":" + String(self.obs_dim)
            + ",\"hid_dim\":" + String(self.hid_dim)
            + ",\"act_dim\":" + String(self.act_dim)
            + ",\"params\":" + String(self.param_count())
            + ",\"articulation_slot\":" + String(self.articulation_slot)
            + ",\"motor_target_scale\":" + String(Float64(self.motor_target_scale))
            + ",\"six_dof_joint_ids\":" + _i_arr(self.six_dof_joint_ids)
            + ",\"motor_joint_ids\":" + _i_arr(self.motor_joint_ids)
            + ",\"w0\":" + _f32_arr(self.w0)
            + ",\"b0\":" + _f32_arr(self.b0)
            + ",\"w1\":" + _f32_arr(self.w1)
            + ",\"b1\":" + _f32_arr(self.b1)
            + ",\"w2\":" + _f32_arr(self.w2)
            + ",\"b2\":" + _f32_arr(self.b2)
            + "}"
        )

    @staticmethod
    def read_json(doc: JsonDocument, node: Int) raises -> Self:
        var od = doc.integer(doc.object_get(node, "obs_dim"), GYM_OBS_DIM)
        var hd = doc.integer(doc.object_get(node, "hid_dim"), GYM_DEFAULT_HIDDEN)
        var ad = doc.integer(doc.object_get(node, "act_dim"), GYM_ACT_DIM)
        var en = doc.boolean(doc.object_get(node, "enabled"), True)
        if od <= 0 or hd <= 0 or ad <= 0 or od > 512 or hd > 512 or ad > 128:
            raise Error("NeuralPolicyComponent.read_json: invalid dimensions")
        var comp = Self(od, hd, ad)
        comp.enabled = en
        comp.articulation_slot = doc.integer(doc.object_get(node, "articulation_slot"), -1)
        comp.motor_target_scale = Float32(doc.number(doc.object_get(node, "motor_target_scale"), 1.0))

        def _read_i_arr(d: JsonDocument, parent: Int, key: String, mut dst: List[Int]):
            var arr_n = d.object_get(parent, key)
            if arr_n < 0:
                return
            var n = min(256, d.array_size(arr_n))
            for i in range(n):
                dst.append(d.integer(d.at(arr_n, i), -1))

        def _read_arr(d: JsonDocument, parent: Int, key: String, mut dst: List[Float32]):
            var arr_n = d.object_get(parent, key)
            if arr_n < 0:
                return
            var n = min(len(dst), d.array_size(arr_n))
            for i in range(n):
                dst[i] = Float32(d.number(d.at(arr_n, i), 0.0))

        _read_i_arr(doc, node, "six_dof_joint_ids", comp.six_dof_joint_ids)
        _read_i_arr(doc, node, "motor_joint_ids", comp.motor_joint_ids)
        _read_arr(doc, node, "w0", comp.w0)
        _read_arr(doc, node, "b0", comp.b0)
        _read_arr(doc, node, "w1", comp.w1)
        _read_arr(doc, node, "b1", comp.b1)
        _read_arr(doc, node, "w2", comp.w2)
        _read_arr(doc, node, "b2", comp.b2)
        return comp^


# ---------------------------------------------------------------------------
# ECS Component & ComponentRegistry Registration (W8)
# ---------------------------------------------------------------------------


def _policy_bin_write(comp_addr: Int, writer_addr: Int):
    ref comp = Pointer[NeuralPolicyComponent, ImmAnyOrigin](unsafe_from_address=comp_addr)[unsafe_offset=0]
    ref out = Pointer[BlobWriter, MutAnyOrigin](unsafe_from_address=writer_addr)[unsafe_offset=0]
    out.begin(NeuralPolicyComponent.SCHEMA_FOURCC, NeuralPolicyComponent.SCHEMA_VERSION)
    comp.write_bin(out)
    out.end()


def _policy_bin_read(comp_addr: Int, reader_addr: Int) -> Bool:
    ref reader = Pointer[BlobReader, MutAnyOrigin](unsafe_from_address=reader_addr)[unsafe_offset=0]
    try:
        var ver = reader.enter(NeuralPolicyComponent.SCHEMA_FOURCC, NeuralPolicyComponent.SCHEMA_VERSION)
        var val = NeuralPolicyComponent.read_bin(reader, ver)
        reader.leave()
        var dst = Pointer[NeuralPolicyComponent, MutAnyOrigin](unsafe_from_address=comp_addr)
        dst.unsafe_write(val^)
        return True
    except:
        return False


def register_neural_policy_component(mut world: World):
    """Idempotently register `NeuralPolicyComponent` and its custom binary snapshot hooks on `world`."""
    var tid = world.register_component[NeuralPolicyComponent]()
    if tid >= 0 and not world.components[tid].has_custom_bin:
        world.set_component_binary_hooks(tid, _policy_bin_write, _policy_bin_read)


def register_neural_policy_codec(mut reg: ComponentRegistry):
    """Register `NeuralPolicyComponent`'s binary & JSON serialization codecs on `ComponentRegistry`."""
    reg.register[NeuralPolicyComponent]()


def register_flintgym_components(mut world: World, mut reg: ComponentRegistry):
    """Register `NeuralPolicyComponent` in both ECS `World` and `ComponentRegistry`."""
    register_neural_policy_component(world)
    register_neural_policy_codec(reg)


def update_neural_policies(mut world: World, mut resources: Resources, dt: Float32) -> Int:
    """Evaluate every active `NeuralPolicyComponent` in `world`, reading live pose & rigid-body
    velocities and applying closed-loop actuation forces/impulses back onto `RigidBodyComponent`
    and `PhysicsWorld`."""
    var phys_opt = resources.get_ptr_mut[PhysicsWorld]()
    var mask = world.bit_for[NeuralPolicyComponent]()
    var entities = world.query_entities(mask)
    var evaluated = 0
    for i in range(len(entities)):
        var e = entities[i]
        if not world.is_alive(e):
            continue
        var np_opt = world.get_ptr_mut[NeuralPolicyComponent](e)
        if not np_opt:
            continue
        ref comp = np_opt.value()[unsafe_offset=0]
        if not comp.enabled:
            continue
        if len(comp.last_obs) != comp.obs_dim:
            comp.last_obs = List[Float32](length=comp.obs_dim, fill=Float32(0.0))
        var rb_opt = world.get_ptr_mut[RigidBodyComponent](e)
        if not comp.manual_obs:
            var lt_opt = world.get_ptr[LocalTransform](e)
            if lt_opt:
                ref lt = lt_opt.value()[unsafe_offset=0]
                if comp.obs_dim >= 1:
                    comp.last_obs[0] = lt.translation.y
                if comp.obs_dim >= GYM_V2_OBS_DIM:
                    comp.last_obs[4] = lt.rotation.x
                    comp.last_obs[5] = lt.rotation.y
                    comp.last_obs[6] = lt.rotation.z
                    comp.last_obs[7] = lt.rotation.w
                elif comp.obs_dim >= 6:
                    comp.last_obs[4] = lt.rotation.x
                    comp.last_obs[5] = lt.rotation.z
            if rb_opt:
                ref rb = rb_opt.value()[unsafe_offset=0]
                var lv = rb.linear_vel
                var av = rb.angular_vel
                if phys_opt and rb.body_id >= 0:
                    ref phys = phys_opt.value()[unsafe_offset=0]
                    if rb.body_id < len(phys.bodies):
                        lv = phys.bodies[rb.body_id].linear_vel
                        av = phys.bodies[rb.body_id].angular_vel
                if comp.obs_dim >= 4:
                    comp.last_obs[1] = lv.x * Float32(0.25)
                    comp.last_obs[2] = lv.y * Float32(0.25)
                    comp.last_obs[3] = lv.z * Float32(0.25)
                if comp.obs_dim >= GYM_V2_OBS_DIM:
                    comp.last_obs[8] = av.x * Float32(0.2)
                    comp.last_obs[9] = av.y * Float32(0.2)
                    comp.last_obs[10] = av.z * Float32(0.2)
                elif comp.obs_dim >= 8:
                    comp.last_obs[6] = av.x * Float32(0.2)
                    comp.last_obs[7] = av.z * Float32(0.2)
            # Populate live Featherstone articulation joint positions & velocities into obs
            if phys_opt and comp.articulation_slot >= 0:
                ref phys = phys_opt.value()[unsafe_offset=0]
                if comp.articulation_slot < len(phys.articulations):
                    ref art = phys.articulations[comp.articulation_slot]
                    var base_off = 11 if comp.obs_dim >= GYM_V2_OBS_DIM else (8 if comp.obs_dim >= 12 else 0)
                    var dof_n = min(art.total_dof, max(0, (comp.obs_dim - base_off) // 2))
                    for d in range(dof_n):
                        comp.last_obs[base_off + d] = Float32(art.q[d])
                        comp.last_obs[base_off + dof_n + d] = Float32(art.qd[d]) * Float32(0.1)

        comp.evaluate_into(comp.last_obs, comp.last_actions)

        # Closed-loop actuation writeback into PhysicsWorld (`FeatherstoneArticulation`,
        # `SixDofMotorJoint`, `Joint`, and dynamic `RigidBodyComponent`)
        if comp.apply_physics_actuation and len(comp.last_actions) > 0:
            var acted_any = False

            # 1. FeatherstoneArticulation reduced-coordinate PD / torque motors
            if phys_opt and comp.articulation_slot >= 0:
                ref phys = phys_opt.value()[unsafe_offset=0]
                if comp.articulation_slot < len(phys.articulations):
                    ref art = phys.articulations[comp.articulation_slot]
                    var a_cursor = 0
                    for li in range(len(art.links)):
                        if a_cursor >= len(comp.last_actions):
                            break
                        if art.links[li].dof == 0 or art.links[li].joint_type == ARTIC_JOINT_FREE:
                            continue
                        var a_val = _clamp(comp.last_actions[a_cursor], Float32(-2.0), Float32(2.0))
                        var tgt = Float64(a_val * comp.motor_target_scale)
                        if art.links[li].has_limits:
                            tgt = max(art.links[li].q_min, min(art.links[li].q_max, tgt))
                        art.links[li].q_target = tgt
                        if art.links[li].kp <= 0.0 and art.links[li].q_offset < len(art.tau):
                            art.tau[art.links[li].q_offset] = Float64(a_val * comp.torque_gain)
                        a_cursor += 1
                    if a_cursor > 0:
                        comp.articulation_actuations += 1
                        acted_any = True

            # 2. SixDofMotorJoint angular PD drives
            if phys_opt and len(comp.six_dof_joint_ids) > 0:
                ref phys = phys_opt.value()[unsafe_offset=0]
                var n6 = len(phys.six_dof_joints)
                var drove_6dof = False
                for ji in range(len(comp.six_dof_joint_ids)):
                    var want = comp.six_dof_joint_ids[ji]
                    var slot = -1
                    if want >= 0 and want < n6 and phys.six_dof_joints[want].id == want:
                        slot = want
                    else:
                        for s in range(n6):
                            if phys.six_dof_joints[s].id == want:
                                slot = s
                                break
                        if slot < 0 and want >= 0 and want < n6:
                            slot = want
                    if slot < 0 or phys.six_dof_joints[slot].broken:
                        continue
                    var b_idx = ji * 3
                    var ax = _clamp(comp.last_actions[b_idx % len(comp.last_actions)], Float32(-2.0), Float32(2.0)) * comp.motor_target_scale
                    var ay = _clamp(comp.last_actions[(b_idx + 1) % len(comp.last_actions)], Float32(-2.0), Float32(2.0)) * comp.motor_target_scale if len(comp.last_actions) > 1 else Float32(0.0)
                    var az = _clamp(comp.last_actions[(b_idx + 2) % len(comp.last_actions)], Float32(-2.0), Float32(2.0)) * comp.motor_target_scale if len(comp.last_actions) > 2 else Float32(0.0)
                    phys.six_dof_joints[slot].enable_angular_drive = True
                    phys.six_dof_joints[slot].angular_target = Quat.from_scaled_angle(Vec3(ax, ay, az))
                    if phys.six_dof_joints[slot].body_a >= 0:
                        phys.wake(phys.six_dof_joints[slot].body_a)
                    if phys.six_dof_joints[slot].body_b >= 0:
                        phys.wake(phys.six_dof_joints[slot].body_b)
                    drove_6dof = True
                if drove_6dof:
                    comp.six_dof_actuations += 1
                    acted_any = True

            # 3. Standard Joint motor/PD targets
            if phys_opt and len(comp.motor_joint_ids) > 0:
                ref phys = phys_opt.value()[unsafe_offset=0]
                for ji in range(len(comp.motor_joint_ids)):
                    var jidx = comp.motor_joint_ids[ji]
                    if jidx < 0 or jidx >= len(phys.joints) or phys.joints[jidx].broken:
                        continue
                    var a_val = _clamp(comp.last_actions[ji % len(comp.last_actions)], Float32(-2.0), Float32(2.0))
                    var tgt = a_val * comp.motor_target_scale
                    phys.joints[jidx].enable_motor = True
                    phys.joints[jidx].motor_target = tgt
                    if phys.joints[jidx].body_a >= 0:
                        phys.wake(phys.joints[jidx].body_a)
                    if phys.joints[jidx].body_b >= 0:
                        phys.wake(phys.joints[jidx].body_b)
                    acted_any = True

            # 4. Dynamic RigidBodyComponent force/torque actuation
            if rb_opt:
                ref rb = rb_opt.value()[unsafe_offset=0]
                if rb.active and rb.motion_mode == BODY_MOTION_DYNAMIC:
                    var a0 = _clamp(comp.last_actions[0], Float32(-2.0), Float32(2.0))
                    var a1 = _clamp(comp.last_actions[1], Float32(-2.0), Float32(2.0)) if len(comp.last_actions) > 1 else Float32(0.0)
                    var a2 = _clamp(comp.last_actions[2], Float32(-2.0), Float32(2.0)) if len(comp.last_actions) > 2 else Float32(0.0)
                    var a3 = _clamp(comp.last_actions[3], Float32(-2.0), Float32(2.0)) if len(comp.last_actions) > 3 else Float32(0.0)
                    var force = Vec3(a0 * comp.force_gain, a1 * comp.force_gain * Float32(0.5), a2 * comp.force_gain)
                    var inv_m = Float32(1.0) / max(Float32(0.1), rb.mass)
                    var step_dt = max(Float32(1.0e-5), dt)
                    var dv = force * (inv_m * step_dt)
                    var dw = Vec3(Float32(0.0), a3 * comp.torque_gain * inv_m * step_dt, Float32(0.0))
                    rb.linear_vel = rb.linear_vel + dv
                    rb.angular_vel = rb.angular_vel + dw
                    if phys_opt and rb.body_id >= 0:
                        ref phys = phys_opt.value()[unsafe_offset=0]
                        if rb.body_id < len(phys.bodies) and not phys.bodies[rb.body_id].is_static:
                            phys.apply_force(rb.body_id, force)
                            phys.bodies[rb.body_id].angular_vel = phys.bodies[rb.body_id].angular_vel + dw
                            phys.wake(rb.body_id)
                    acted_any = True

            if acted_any:
                comp.actuation_count += 1

        comp.tick_count += 1
        evaluated += 1
    return evaluated


def _sys_neural_policy_update(
    world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    ref world = world_ptr[unsafe_offset=0]
    ref resources = res_ptr[unsafe_offset=0]
    var dt = Float32(1.0 / 60.0)
    var fix_opt = resources.get_ptr[FixedTime]()
    if fix_opt:
        dt = max(Float32(1.0e-5), fix_opt.value()[unsafe_offset=0].dt)
    else:
        var ft_opt = resources.get_ptr[FrameTime]()
        if ft_opt:
            dt = max(Float32(1.0e-5), ft_opt.value()[unsafe_offset=0].delta_seconds)
    _ = update_neural_policies(world, resources, dt)


def _has_policy_system(app: EngineApp, stage: Int, name: String) -> Bool:
    if stage < 0 or stage >= len(app.schedule.stages):
        return False
    ref sys = app.schedule.stages[stage].systems
    for i in range(len(sys)):
        if sys[i].name == name:
            return True
    return False


struct NeuralPolicyPlugin(EnginePlugin, Copyable, ImplicitlyCopyable, Movable):
    """Opt-in `EnginePlugin` registering `NeuralPolicyComponent` and its live `STAGE_FIXED_UPDATE` tick system."""

    def __init__(out self):
        pass

    def build(self, mut app: EngineApp):
        register_neural_policy_component(app.world)
        if _has_policy_system(app, STAGE_FIXED_UPDATE, "flint.ml.neural_policy_update"):
            return
        var b_pol = app.world.bit_for[NeuralPolicyComponent]()
        var b_lt = app.world.bit_for[LocalTransform]()
        _ = app.add_system(
            STAGE_FIXED_UPDATE,
            "flint.ml.neural_policy_update",
            _sys_neural_policy_update,
            reads=b_pol.union(b_lt),
            writes=b_pol,
            exclusive=True,
        )


# ---------------------------------------------------------------------------
# PPO + AMP Trainer Core
# ---------------------------------------------------------------------------


@fieldwise_init
struct GymTrainMetrics(Copyable, ImplicitlyCopyable, Movable):
    var iteration: Int
    var mean_task_reward: Float32
    var mean_amp_reward: Float32
    var policy_loss: Float32
    var value_loss: Float32
    var disc_loss: Float32
    var approx_kl: Float32
    var total_env_steps: Int


def generate_synthetic_amp_reference(num_transitions: Int = 128, seed: UInt32 = 0xA1B2C3D4) -> List[Float32]:
    """Generate synthetic reference gait transitions `(s_t, s_{t+1})` `[num_transitions * 2 * GYM_OBS_DIM]`."""
    var out = List[Float32](length=num_transitions * 2 * GYM_OBS_DIM, fill=Float32(0.0))
    var rng = seed
    for i in range(num_transitions):
        var t0 = Float32(i) * Float32(0.15)
        var t1 = t0 + Float32(0.15)
        var base = i * 2 * GYM_OBS_DIM
        # State s_t: upright ~0.95m, forward vx ~1.5 m/s, cyclic hip/knee gait
        out[base + 0] = Float32(0.95) + Float32(0.03) * sin(t0)
        out[base + 1] = Float32(1.5) * Float32(0.25)
        out[base + 8] = Float32(0.45) * sin(t0)
        out[base + 9] = Float32(0.35) * cos(t0)
        out[base + 10] = -Float32(0.45) * sin(t0)
        out[base + 11] = -Float32(0.35) * cos(t0)
        out[base + 12] = Float32(0.2) * cos(t0)
        out[base + 14] = -Float32(0.2) * cos(t0)
        # State s_{t+1}
        var b1 = base + GYM_OBS_DIM
        out[b1 + 0] = Float32(0.95) + Float32(0.03) * sin(t1)
        out[b1 + 1] = Float32(1.5) * Float32(0.25) + (_xorshift32(rng) - Float32(0.5)) * Float32(0.02)
        out[b1 + 8] = Float32(0.45) * sin(t1)
        out[b1 + 9] = Float32(0.35) * cos(t1)
        out[b1 + 10] = -Float32(0.45) * sin(t1)
        out[b1 + 11] = -Float32(0.35) * cos(t1)
        out[b1 + 12] = Float32(0.2) * cos(t1)
        out[b1 + 14] = -Float32(0.2) * cos(t1)
    return out^


struct PpoAmpTrainer(Movable):
    """Clipped PPO Actor-Critic + AMP Style Discriminator trainer in pure Mojo."""

    var obs_dim: Int
    var act_dim: Int
    var hid_dim: Int
    var actor: _Mlp3
    var critic: _Mlp3
    var amp_disc: _Mlp3
    var log_std: List[Float32]
    var log_std_m: List[Float32]
    var log_std_v: List[Float32]
    var clip_eps: Float32
    var entropy_coef: Float32
    var lr_actor: Float32
    var lr_critic: Float32
    var lr_disc: Float32
    var rng_state: UInt32
    var iteration: Int

    def __init__(
        out self,
        obs_dim: Int = GYM_OBS_DIM,
        act_dim: Int = GYM_ACT_DIM,
        hid_dim: Int = GYM_DEFAULT_HIDDEN,
        lr_actor: Float32 = 3.0e-3,
        lr_critic: Float32 = 5.0e-3,
        lr_disc: Float32 = 3.0e-3,
        clip_eps: Float32 = 0.2,
        entropy_coef: Float32 = 0.005,
        seed: UInt32 = 0xF1176701,
    ):
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.hid_dim = hid_dim
        self.actor = _Mlp3(obs_dim, hid_dim, act_dim, seed)
        self.critic = _Mlp3(obs_dim, hid_dim, 1, seed ^ UInt32(0x1111))
        self.amp_disc = _Mlp3(obs_dim * 2, hid_dim, 1, seed ^ UInt32(0x2222))
        self.log_std = List[Float32](length=act_dim, fill=Float32(-0.5))
        self.log_std_m = List[Float32](length=act_dim, fill=Float32(0.0))
        self.log_std_v = List[Float32](length=act_dim, fill=Float32(0.0))
        self.clip_eps = clip_eps
        self.entropy_coef = entropy_coef
        self.lr_actor = lr_actor
        self.lr_critic = lr_critic
        self.lr_disc = lr_disc
        self.rng_state = seed if seed != 0 else UInt32(1)
        self.iteration = 0

    def _amp_score(self, s0_ptr: FP, s1_ptr: FP) -> Float32:
        """Evaluate AMP discriminator logit `D(s_t, s_{t+1})`."""
        var inp = List[Float32](length=self.obs_dim * 2, fill=Float32(0.0))
        for i in range(self.obs_dim):
            inp[i] = s0_ptr.unsafe_offset(i).unsafe_load()
            inp[self.obs_dim + i] = s1_ptr.unsafe_offset(i).unsafe_load()
        var h0 = List[Float32](length=self.hid_dim, fill=Float32(0.0))
        var h1 = List[Float32](length=self.hid_dim, fill=Float32(0.0))
        var out = List[Float32](length=1, fill=Float32(0.0))
        self.amp_disc.forward_into(FP(unsafe_from_address=Int(inp.unsafe_ptr())), h0, h1, out)
        var _ka_inp = Int(Pointer(to=inp))
        _ = _ka_inp
        return out[0]

    def collect_rollout(
        mut self,
        mut world: BatchedRigidWorld,
        mut buf: RolloutBuffer,
        use_gpu: Bool = False,
    ) -> Tuple[Float32, Float32]:
        """Collect `buf.horizon` vectorized transitions across `world.num_envs` environments."""
        var ne = world.num_envs
        var od = self.obs_dim
        var ad = self.act_dim
        var h0 = List[Float32](length=self.hid_dim, fill=Float32(0.0))
        var h1 = List[Float32](length=self.hid_dim, fill=Float32(0.0))
        var mean_a = List[Float32](length=ad, fill=Float32(0.0))
        var val_out = List[Float32](length=1, fill=Float32(0.0))
        var step_actions = List[Float32](length=ne * ad, fill=Float32(0.0))

        var sum_task_r: Float32 = 0.0
        var sum_amp_r: Float32 = 0.0

        for t in range(buf.horizon):
            var obs_ptr = FP(unsafe_from_address=Int(world.obs.unsafe_ptr()))
            var row_base = t * ne
            # Sample stochastic Gaussian actions & critic values for every env
            for e in range(ne):
                var e_obs = obs_ptr.unsafe_offset(e * od)
                var dst_obs = (row_base + e) * od
                for k in range(od):
                    buf.obs[dst_obs + k] = e_obs.unsafe_offset(k).unsafe_load()

                self.actor.forward_into(e_obs, h0, h1, mean_a)
                self.critic.forward_into(e_obs, h0, h1, val_out)
                buf.values[row_base + e] = val_out[0]

                var lp: Float32 = 0.0
                for a in range(ad):
                    var ls = _clamp(self.log_std[a], Float32(-2.0), Float32(0.5))
                    var std = exp(ls)
                    var eps = _rand_normal(self.rng_state)
                    var act = _clamp(mean_a[a] + std * eps, Float32(-1.2), Float32(1.2))
                    step_actions[e * ad + a] = act
                    buf.actions[(row_base + e) * ad + a] = act
                    var diff = (act - mean_a[a]) / std
                    lp += Float32(-0.5) * diff * diff - ls - _LOG_SQRT_2PI
                buf.log_probs[row_base + e] = lp

            # Step batched physics (MAX GPU if requested and available, else exact same CPU step)
            if use_gpu:
                try:
                    world.step_gpu(step_actions)
                except:
                    world.step_cpu(step_actions)
            else:
                world.step_cpu(step_actions)

            var next_obs_ptr = FP(unsafe_from_address=Int(world.obs.unsafe_ptr()))
            for e in range(ne):
                var idx = row_base + e
                var dst_n = idx * od
                for k in range(od):
                    buf.next_obs[dst_n + k] = world.obs[e * od + k]
                buf.task_rewards[idx] = world.rewards[e]
                buf.dones[idx] = world.dones[e]
                # AMP style reward: r_amp = max(0, 1 - 0.25 * (D(s, s') - 1)^2)
                var s0p = FP(unsafe_from_address=Int(buf.obs.unsafe_ptr())).unsafe_offset(dst_n)
                var s1p = next_obs_ptr.unsafe_offset(e * od)
                var d_logit = self._amp_score(s0p, s1p)
                var r_amp = max(Float32(0.0), Float32(1.0) - Float32(0.25) * (d_logit - Float32(1.0)) * (d_logit - Float32(1.0)))
                buf.amp_rewards[idx] = r_amp
                sum_task_r += world.rewards[e]
                sum_amp_r += r_amp

        # Bootstrap last values & compute GAE
        var last_vals = List[Float32](length=ne, fill=Float32(0.0))
        var final_obs_ptr = FP(unsafe_from_address=Int(world.obs.unsafe_ptr()))
        for e in range(ne):
            self.critic.forward_into(final_obs_ptr.unsafe_offset(e * od), h0, h1, val_out)
            last_vals[e] = val_out[0]
        buf.compute_gae(last_vals)

        var inv_tot = Float32(1.0) / Float32(max(1, buf.horizon * ne))
        return sum_task_r * inv_tot, sum_amp_r * inv_tot

    def update_ppo_amp(
        mut self,
        buf: RolloutBuffer,
        amp_ref_transitions: List[Float32],
        epochs: Int = 3,
    ) -> Tuple[Float32, Float32, Float32, Float32]:
        """Run clipped PPO actor-critic + AMP LSGAN discriminator updates.

        Returns `(policy_loss, value_loss, disc_loss, approx_kl)`.
        """
        var total = buf.horizon * buf.num_envs
        var inv_tot = Float32(1.0) / Float32(max(1, total))
        var od = self.obs_dim
        var ad = self.act_dim
        var h0 = List[Float32](length=self.hid_dim, fill=Float32(0.0))
        var h1 = List[Float32](length=self.hid_dim, fill=Float32(0.0))
        var mean_a = List[Float32](length=ad, fill=Float32(0.0))
        var val_out = List[Float32](length=1, fill=Float32(0.0))
        var d_out_a = List[Float32](length=ad, fill=Float32(0.0))
        var d_out_v = List[Float32](length=1, fill=Float32(0.0))

        var last_p_loss: Float32 = 0.0
        var last_v_loss: Float32 = 0.0
        var last_kl: Float32 = 0.0
        var obs_ptr = FP(unsafe_from_address=Int(buf.obs.unsafe_ptr()))

        for _ in range(max(1, epochs)):
            var g_actor = List[Float32](length=self.actor.total_params(), fill=Float32(0.0))
            var g_critic = List[Float32](length=self.critic.total_params(), fill=Float32(0.0))
            var g_lstd = List[Float32](length=ad, fill=Float32(0.0))
            var p_loss_acc: Float32 = 0.0
            var v_loss_acc: Float32 = 0.0
            var kl_acc: Float32 = 0.0

            for idx in range(total):
                var xp = obs_ptr.unsafe_offset(idx * od)
                # Actor forward
                self.actor.forward_into(xp, h0, h1, mean_a)
                var new_lp: Float32 = 0.0
                for a in range(ad):
                    var ls = _clamp(self.log_std[a], Float32(-2.0), Float32(0.5))
                    var std = exp(ls)
                    var diff = (buf.actions[idx * ad + a] - mean_a[a]) / std
                    new_lp += Float32(-0.5) * diff * diff - ls - _LOG_SQRT_2PI
                var old_lp = buf.log_probs[idx]
                var log_ratio = _clamp(new_lp - old_lp, Float32(-6.0), Float32(6.0))
                var ratio = exp(log_ratio)
                var adv = buf.advantages[idx]
                var surr1 = ratio * adv
                var clipped_r = _clamp(ratio, Float32(1.0) - self.clip_eps, Float32(1.0) + self.clip_eps)
                var surr2 = clipped_r * adv
                p_loss_acc += -min(surr1, surr2)
                kl_acc += (ratio - Float32(1.0)) - log_ratio

                # Active gradient only when unclipped objective dominates
                var active_grad = Float32(1.0) if (surr1 <= surr2) else Float32(0.0)
                var d_lp = -active_grad * ratio * adv * inv_tot
                for a in range(ad):
                    var ls = _clamp(self.log_std[a], Float32(-2.0), Float32(0.5))
                    var inv_var = exp(Float32(-2.0) * ls)
                    var act_diff = buf.actions[idx * ad + a] - mean_a[a]
                    d_out_a[a] = d_lp * act_diff * inv_var
                    var d_lp_dls = act_diff * act_diff * inv_var - Float32(1.0)
                    g_lstd[a] += d_lp * d_lp_dls - self.entropy_coef * inv_tot
                self.actor.backward_accum(xp, h0, h1, d_out_a, g_actor)

                # Critic forward + MSE backward
                self.critic.forward_into(xp, h0, h1, val_out)
                var v_err = val_out[0] - buf.returns[idx]
                v_loss_acc += Float32(0.5) * v_err * v_err
                d_out_v[0] = v_err * inv_tot
                self.critic.backward_accum(xp, h0, h1, d_out_v, g_critic)

            self.actor.adam_update(g_actor, self.lr_actor)
            self.critic.adam_update(g_critic, self.lr_critic)
            for a in range(ad):
                self.log_std[a] = _clamp(self.log_std[a] - self.lr_actor * _clamp(g_lstd[a], Float32(-1.0), Float32(1.0)), Float32(-2.0), Float32(0.2))

            last_p_loss = p_loss_acc * inv_tot
            last_v_loss = v_loss_acc * inv_tot
            last_kl = kl_acc * inv_tot

        # AMP Style Discriminator LSGAN update (expert target +1, policy target -1)
        var disc_loss: Float32 = 0.0
        var n_ref = len(amp_ref_transitions) // (od * 2)
        if n_ref > 0:
            var batch_d = min(total, max(16, n_ref))
            var inv_bd = Float32(1.0) / Float32(batch_d)
            var g_disc = List[Float32](length=self.amp_disc.total_params(), fill=Float32(0.0))
            var pair = List[Float32](length=od * 2, fill=Float32(0.0))
            var d_out = List[Float32](length=1, fill=Float32(0.0))
            var d_grad = List[Float32](length=1, fill=Float32(0.0))
            var ref_ptr = FP(unsafe_from_address=Int(amp_ref_transitions.unsafe_ptr()))

            for i in range(batch_d):
                # Expert reference transition -> target +1.0
                var ridx = i % n_ref
                var rp = ref_ptr.unsafe_offset(ridx * od * 2)
                self.amp_disc.forward_into(rp, h0, h1, d_out)
                var e_ref = d_out[0] - Float32(1.0)
                disc_loss += Float32(0.5) * e_ref * e_ref
                d_grad[0] = e_ref * inv_bd
                self.amp_disc.backward_accum(rp, h0, h1, d_grad, g_disc)

                # Policy rollout transition -> target -1.0
                var pidx = i % total
                for k in range(od):
                    pair[k] = buf.obs[pidx * od + k]
                    pair[od + k] = buf.next_obs[pidx * od + k]
                var pp = FP(unsafe_from_address=Int(pair.unsafe_ptr()))
                self.amp_disc.forward_into(pp, h0, h1, d_out)
                var e_pol = d_out[0] + Float32(1.0)
                disc_loss += Float32(0.5) * e_pol * e_pol
                d_grad[0] = e_pol * inv_bd
                self.amp_disc.backward_accum(pp, h0, h1, d_grad, g_disc)
                var _ka_pair = Int(Pointer(to=pair))
                _ = _ka_pair

            self.amp_disc.adam_update(g_disc, self.lr_disc, weight_decay=Float32(1.0e-3))
            disc_loss *= inv_bd

        return last_p_loss, last_v_loss, disc_loss, last_kl

    def train_iteration(
        mut self,
        mut world: BatchedRigidWorld,
        mut buf: RolloutBuffer,
        amp_ref_transitions: List[Float32],
        epochs: Int = 3,
        use_gpu: Bool = False,
    ) -> GymTrainMetrics:
        """Execute one complete rollout + GAE + PPO + AMP discriminator training iteration."""
        self.iteration += 1
        var mean_task, mean_amp = self.collect_rollout(world, buf, use_gpu=use_gpu)
        var p_loss, v_loss, d_loss, kl = self.update_ppo_amp(buf, amp_ref_transitions, epochs=epochs)
        return GymTrainMetrics(
            self.iteration,
            mean_task,
            mean_amp,
            p_loss,
            v_loss,
            d_loss,
            kl,
            world.total_env_steps,
        )

    def export_policy_component(self) -> NeuralPolicyComponent:
        """Snapshot the trained actor MLP into a compact `NeuralPolicyComponent`."""
        var comp = NeuralPolicyComponent(self.obs_dim, self.hid_dim, self.act_dim)
        comp.w0 = self.actor.w0.copy()
        comp.b0 = self.actor.b0.copy()
        comp.w1 = self.actor.w1.copy()
        comp.b1 = self.actor.b1.copy()
        comp.w2 = self.actor.w2.copy()
        comp.b2 = self.actor.b2.copy()
        return comp^


# ============================================================================
# FlintGym v2: GPU-Resident `BIND_AAA_INSTANCES` Scatter + `BatchedArticulatedWorld`
# Compatibility Adapter over `GpuFeatherstoneBatchedWorld`
# ============================================================================


def _flintgym_v2_snapshot_prev_gpu_kernel(
    num_envs: Int32,
    rpos: FP, rquat: FP, q: FP,
    prev_px: FP, prev_py: FP, prev_pz: FP,
    prev_qx: FP, prev_qy: FP, prev_qz: FP, prev_qw: FP,
    prev_j_ang: FP,
):
    """Snapshot previous-frame root & 15-DOF joint pose for TSR/SVGF motion vectors."""
    var env = Int(global_idx.x)
    if env >= Int(num_envs):
        return
    var r3 = env * 3
    var r4 = env * 4
    prev_px.unsafe_offset(env).unsafe_store(rpos.unsafe_offset(r3 + 0).unsafe_load())
    prev_py.unsafe_offset(env).unsafe_store(rpos.unsafe_offset(r3 + 1).unsafe_load())
    prev_pz.unsafe_offset(env).unsafe_store(rpos.unsafe_offset(r3 + 2).unsafe_load())
    prev_qx.unsafe_offset(env).unsafe_store(rquat.unsafe_offset(r4 + 0).unsafe_load())
    prev_qy.unsafe_offset(env).unsafe_store(rquat.unsafe_offset(r4 + 1).unsafe_load())
    prev_qz.unsafe_offset(env).unsafe_store(rquat.unsafe_offset(r4 + 2).unsafe_load())
    prev_qw.unsafe_offset(env).unsafe_store(rquat.unsafe_offset(r4 + 3).unsafe_load())
    var jb = env * GYM_V2_NUM_LIMBS
    for j in range(GYM_V2_NUM_LIMBS):
        prev_j_ang.unsafe_offset(jb + j).unsafe_store(q.unsafe_offset(jb + j).unsafe_load())


def _flintgym_fs_sync_v2_adapter_gpu_kernel(
    num_envs: Int32,
    target_vx: Float32,
    rpos: FP, rquat: FP, rvel: FP, rangvel: FP, q: FP, qd: FP, fs_obs108: FP,
    px: FP, py: FP, pz: FP,
    qx: FP, qy: FP, qz: FP, qw: FP,
    j_ang: FP,
    obs48_out: FP,
):
    """Zero-copy GPU adapter syncing `GpuFeatherstoneBatchedWorld` -> 48-dim v2 obs & AAA instance inputs."""
    var env = Int(global_idx.x)
    if env >= Int(num_envs):
        return
    var r3 = env * 3
    var r4 = env * 4
    var rx = rpos.unsafe_offset(r3 + 0).unsafe_load()
    var ry = rpos.unsafe_offset(r3 + 1).unsafe_load()
    var rz = rpos.unsafe_offset(r3 + 2).unsafe_load()
    var rvx = rvel.unsafe_offset(r3 + 0).unsafe_load()
    var rvy = rvel.unsafe_offset(r3 + 1).unsafe_load()
    var rvz = rvel.unsafe_offset(r3 + 2).unsafe_load()
    var rqx = rquat.unsafe_offset(r4 + 0).unsafe_load()
    var rqy = rquat.unsafe_offset(r4 + 1).unsafe_load()
    var rqz = rquat.unsafe_offset(r4 + 2).unsafe_load()
    var rqw = rquat.unsafe_offset(r4 + 3).unsafe_load()
    var rwx = rangvel.unsafe_offset(r3 + 0).unsafe_load()
    var rwy = rangvel.unsafe_offset(r3 + 1).unsafe_load()
    var rwz = rangvel.unsafe_offset(r3 + 2).unsafe_load()

    px.unsafe_offset(env).unsafe_store(rx)
    py.unsafe_offset(env).unsafe_store(ry)
    pz.unsafe_offset(env).unsafe_store(rz)
    qx.unsafe_offset(env).unsafe_store(rqx)
    qy.unsafe_offset(env).unsafe_store(rqy)
    qz.unsafe_offset(env).unsafe_store(rqz)
    qw.unsafe_offset(env).unsafe_store(rqw)

    var jb = env * GYM_V2_NUM_LIMBS
    var ob = env * GYM_V2_OBS_DIM
    obs48_out.unsafe_offset(ob + 0).unsafe_store(ry)
    obs48_out.unsafe_offset(ob + 1).unsafe_store(rvx * Float32(0.25))
    obs48_out.unsafe_offset(ob + 2).unsafe_store(rvy * Float32(0.25))
    obs48_out.unsafe_offset(ob + 3).unsafe_store(rvz * Float32(0.25))
    obs48_out.unsafe_offset(ob + 4).unsafe_store(rqx)
    obs48_out.unsafe_offset(ob + 5).unsafe_store(rqy)
    obs48_out.unsafe_offset(ob + 6).unsafe_store(rqz)
    obs48_out.unsafe_offset(ob + 7).unsafe_store(rqw)
    obs48_out.unsafe_offset(ob + 8).unsafe_store(rwx * Float32(0.2))
    obs48_out.unsafe_offset(ob + 9).unsafe_store(rwy * Float32(0.2))
    obs48_out.unsafe_offset(ob + 10).unsafe_store(rwz * Float32(0.2))
    for j in range(GYM_V2_NUM_LIMBS):
        var qv = q.unsafe_offset(jb + j).unsafe_load()
        var qdv = qd.unsafe_offset(jb + j).unsafe_load()
        j_ang.unsafe_offset(jb + j).unsafe_store(qv)
        obs48_out.unsafe_offset(ob + 11 + j).unsafe_store(qv)
        obs48_out.unsafe_offset(ob + 26 + j).unsafe_store(qdv * Float32(0.1))
    var ob108 = env * GYM_V2_3DOF_OBS_DIM
    var tail108 = 11 + GYM_V2_NUM_LIMBS * 6
    obs48_out.unsafe_offset(ob + 41).unsafe_store(fs_obs108.unsafe_offset(ob108 + tail108 + 0).unsafe_load())
    obs48_out.unsafe_offset(ob + 42).unsafe_store(fs_obs108.unsafe_offset(ob108 + tail108 + 1).unsafe_load())
    obs48_out.unsafe_offset(ob + 43).unsafe_store(fs_obs108.unsafe_offset(ob108 + tail108 + 2).unsafe_load())
    obs48_out.unsafe_offset(ob + 44).unsafe_store(fs_obs108.unsafe_offset(ob108 + tail108 + 3).unsafe_load())
    obs48_out.unsafe_offset(ob + 45).unsafe_store(target_vx * Float32(0.25))
    obs48_out.unsafe_offset(ob + 46).unsafe_store(fs_obs108.unsafe_offset(ob108 + tail108 + 5).unsafe_load())
    obs48_out.unsafe_offset(ob + 47).unsafe_store(Float32(1.0))


@always_inline
def _write_limb_mat4(
    dst: FP,
    base_word: Int,
    tx: Float32, ty: Float32, tz: Float32,
    qx: Float32, qy: Float32, qz: Float32, qw: Float32,
    sx: Float32, sy: Float32, sz: Float32,
):
    """Write column-major 4x4 TRS matrix matching `BIND_AAA_INSTANCES[0..15]` / `[16..31]`."""
    var xx = qx * qx
    var yy = qy * qy
    var zz = qz * qz
    var xy = qx * qy
    var xz = qx * qz
    var yz = qy * qz
    var wx = qw * qx
    var wy = qw * qy
    var wz = qw * qz
    # Col 0
    dst.unsafe_offset(base_word + 0).unsafe_store((Float32(1.0) - Float32(2.0) * (yy + zz)) * sx)
    dst.unsafe_offset(base_word + 1).unsafe_store((Float32(2.0) * (xy + wz)) * sx)
    dst.unsafe_offset(base_word + 2).unsafe_store((Float32(2.0) * (xz - wy)) * sx)
    dst.unsafe_offset(base_word + 3).unsafe_store(Float32(0.0))
    # Col 1
    dst.unsafe_offset(base_word + 4).unsafe_store((Float32(2.0) * (xy - wz)) * sy)
    dst.unsafe_offset(base_word + 5).unsafe_store((Float32(1.0) - Float32(2.0) * (xx + zz)) * sy)
    dst.unsafe_offset(base_word + 6).unsafe_store((Float32(2.0) * (yz + wx)) * sy)
    dst.unsafe_offset(base_word + 7).unsafe_store(Float32(0.0))
    # Col 2
    dst.unsafe_offset(base_word + 8).unsafe_store((Float32(2.0) * (xz + wy)) * sz)
    dst.unsafe_offset(base_word + 9).unsafe_store((Float32(2.0) * (yz - wx)) * sz)
    dst.unsafe_offset(base_word + 10).unsafe_store((Float32(1.0) - Float32(2.0) * (xx + yy)) * sz)
    dst.unsafe_offset(base_word + 11).unsafe_store(Float32(0.0))
    # Col 3 (translation)
    dst.unsafe_offset(base_word + 12).unsafe_store(tx)
    dst.unsafe_offset(base_word + 13).unsafe_store(ty)
    dst.unsafe_offset(base_word + 14).unsafe_store(tz)
    dst.unsafe_offset(base_word + 15).unsafe_store(Float32(1.0))


@always_inline
def _limb_local_offset(limb: Int, ang: Float32) -> Tuple[Float32, Float32, Float32, Float32, Float32, Float32]:
    """Return `(ox, oy, oz, sx, sy, sz)` anatomical capsule offset & scale for articulated limb `0..14`."""
    if limb == 0:
        return (Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.18), Float32(0.14), Float32(0.14))
    if limb == 1:
        return (Float32(0.0), Float32(0.20), Float32(0.0), Float32(0.16), Float32(0.18), Float32(0.13))
    if limb == 2:
        return (Float32(0.0), Float32(0.42), Float32(0.0), Float32(0.20), Float32(0.20), Float32(0.15))
    if limb == 3:
        return (Float32(0.0), Float32(0.68), Float32(0.0), Float32(0.12), Float32(0.13), Float32(0.12))
    if limb == 4:
        return (Float32(-0.24) + Float32(0.08) * sin(ang), Float32(0.38), Float32(0.0), Float32(0.07), Float32(0.18), Float32(0.07))
    if limb == 5:
        return (Float32(-0.26) + Float32(0.14) * sin(ang), Float32(0.14), Float32(0.06), Float32(0.06), Float32(0.16), Float32(0.06))
    if limb == 6:
        return (Float32(0.24) + Float32(0.08) * sin(ang), Float32(0.38), Float32(0.0), Float32(0.07), Float32(0.18), Float32(0.07))
    if limb == 7:
        return (Float32(0.26) + Float32(0.14) * sin(ang), Float32(0.14), Float32(0.06), Float32(0.06), Float32(0.16), Float32(0.06))
    if limb == 8:
        return (Float32(-0.11), Float32(-0.24), Float32(0.18) * sin(ang), Float32(0.09), Float32(0.22), Float32(0.09))
    if limb == 9:
        return (Float32(-0.11), Float32(-0.62), Float32(0.24) * sin(ang), Float32(0.07), Float32(0.21), Float32(0.07))
    if limb == 10:
        return (Float32(-0.11), Float32(-0.88), Float32(0.08) + Float32(0.24) * sin(ang), Float32(0.07), Float32(0.05), Float32(0.13))
    if limb == 11:
        return (Float32(0.11), Float32(-0.24), Float32(0.18) * sin(ang), Float32(0.09), Float32(0.22), Float32(0.09))
    if limb == 12:
        return (Float32(0.11), Float32(-0.62), Float32(0.24) * sin(ang), Float32(0.07), Float32(0.21), Float32(0.07))
    if limb == 13:
        return (Float32(0.11), Float32(-0.88), Float32(0.08) + Float32(0.24) * sin(ang), Float32(0.07), Float32(0.05), Float32(0.13))
    return (Float32(0.0), Float32(0.86), Float32(0.0), Float32(0.05), Float32(0.05), Float32(0.05))


@always_inline
def _quat_mul_xyzw(
    ax: Float32, ay: Float32, az: Float32, aw: Float32,
    bx: Float32, by: Float32, bz: Float32, bw: Float32,
) -> Tuple[Float32, Float32, Float32, Float32]:
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


@always_inline
def _quat_rotate_vec(
    qx: Float32, qy: Float32, qz: Float32, qw: Float32,
    vx: Float32, vy: Float32, vz: Float32,
) -> Tuple[Float32, Float32, Float32]:
    var tx = Float32(2.0) * (qy * vz - qz * vy)
    var ty = Float32(2.0) * (qz * vx - qx * vz)
    var tz = Float32(2.0) * (qx * vy - qy * vx)
    return (
        vx + qw * tx + (qy * tz - qz * ty),
        vy + qw * ty + (qz * tx - qx * tz),
        vz + qw * tz + (qx * ty - qy * tx),
    )


@always_inline
def _limb_joint_quat(limb: Int, ang: Float32) -> Tuple[Float32, Float32, Float32, Float32]:
    """Local hinge quaternion for articulated limb `0..14`."""
    var half = Float32(0.5) * ang
    var s = sin(half)
    var c = cos(half)
    if limb == 4 or limb == 5 or limb == 6 or limb == 7:
        # Arm abduction / elbow flex around local Z
        return (Float32(0.0), Float32(0.0), s, c)
    # Spine / hip / knee / ankle pitch around local X
    return (s, Float32(0.0), Float32(0.0), c)


def _flintgym_pack_aaa_instances_gpu_kernel(
    num_envs: Int32,
    arena_cols: Int32,
    arena_spacing: Float32,
    first_meshlet: UInt32,
    meshlet_count: UInt32,
    material_id: UInt32,
    mesh_first_vertex: UInt32,
    first_index: UInt32,
    px: FP, py: FP, pz: FP,
    qx: FP, qy: FP, qz: FP, qw: FP,
    prev_px: FP, prev_py: FP, prev_pz: FP,
    prev_qx: FP, prev_qy: FP, prev_qz: FP, prev_qw: FP,
    j_ang: FP, prev_j_ang: FP,
    instances_out: FP,  # [num_envs * 15 * 40] exact `BIND_AAA_INSTANCES` layout
):
    """Zero-copy MAX GPU scatter writing `[num_envs * 15, 40]` `AaaInstance` words directly to Vulkan VRAM
    with hierarchical root*joint world rotations and rotated limb offsets."""
    var idx = Int(global_idx.x)
    var total = Int(num_envs) * GYM_V2_NUM_LIMBS
    if idx >= total:
        return
    var env = idx // GYM_V2_NUM_LIMBS
    var limb = idx % GYM_V2_NUM_LIMBS
    var cols = max(1, Int(arena_cols))
    var gx = Float32(env % cols) * arena_spacing
    var gz = Float32(env // cols) * arena_spacing

    var ja = j_ang.unsafe_offset(env * GYM_V2_NUM_LIMBS + limb).unsafe_load()
    var pja = prev_j_ang.unsafe_offset(env * GYM_V2_NUM_LIMBS + limb).unsafe_load()
    var cur_l = _limb_local_offset(limb, ja)
    var prev_l = _limb_local_offset(limb, pja)

    var rqx = qx.unsafe_offset(env).unsafe_load()
    var rqy = qy.unsafe_offset(env).unsafe_load()
    var rqz = qz.unsafe_offset(env).unsafe_load()
    var rqw = qw.unsafe_offset(env).unsafe_load()
    var prqx = prev_qx.unsafe_offset(env).unsafe_load()
    var prqy = prev_qy.unsafe_offset(env).unsafe_load()
    var prqz = prev_qz.unsafe_offset(env).unsafe_load()
    var prqw = prev_qw.unsafe_offset(env).unsafe_load()

    var c_off = _quat_rotate_vec(rqx, rqy, rqz, rqw, cur_l[0], cur_l[1], cur_l[2])
    var p_off = _quat_rotate_vec(prqx, prqy, prqz, prqw, prev_l[0], prev_l[1], prev_l[2])
    var lj = _limb_joint_quat(limb, ja)
    var plj = _limb_joint_quat(limb, pja)
    var cq = _quat_mul_xyzw(rqx, rqy, rqz, rqw, lj[0], lj[1], lj[2], lj[3])
    var pq = _quat_mul_xyzw(prqx, prqy, prqz, prqw, plj[0], plj[1], plj[2], plj[3])

    var base = idx * GYM_V2_AAA_INSTANCE_WORDS
    _write_limb_mat4(
        instances_out, base,
        gx + px.unsafe_offset(env).unsafe_load() + c_off[0],
        py.unsafe_offset(env).unsafe_load() + c_off[1],
        gz + pz.unsafe_offset(env).unsafe_load() + c_off[2],
        cq[0], cq[1], cq[2], cq[3],
        cur_l[3], cur_l[4], cur_l[5],
    )
    _write_limb_mat4(
        instances_out, base + 16,
        gx + prev_px.unsafe_offset(env).unsafe_load() + p_off[0],
        prev_py.unsafe_offset(env).unsafe_load() + p_off[1],
        gz + prev_pz.unsafe_offset(env).unsafe_load() + p_off[2],
        pq[0], pq[1], pq[2], pq[3],
        prev_l[3], prev_l[4], prev_l[5],
    )
    var u_out = Pointer[UInt32, MutAnyOrigin](unsafe_from_address=Int(instances_out))
    u_out.unsafe_offset(base + 32).unsafe_store(first_meshlet)
    u_out.unsafe_offset(base + 33).unsafe_store(meshlet_count)
    u_out.unsafe_offset(base + 34).unsafe_store(material_id & UInt32(0xFFFF))
    var max_s = max(cur_l[3], max(cur_l[4], cur_l[5]))
    instances_out.unsafe_offset(base + 35).unsafe_store(max_s)
    u_out.unsafe_offset(base + 36).unsafe_store(UInt32(0))
    u_out.unsafe_offset(base + 37).unsafe_store(mesh_first_vertex)
    u_out.unsafe_offset(base + 38).unsafe_store(first_index)
    u_out.unsafe_offset(base + 39).unsafe_store(material_id & UInt32(0xFFFF))


struct BatchedArticulatedWorld(Movable):
    """FlintGym v2 Compatibility Adapter delegating 15-DOF articulated GPU physics directly to
    `GpuFeatherstoneBatchedWorld` while preserving 48-dim `obs_device_ptr` & zero-copy
    `BIND_AAA_INSTANCES` export."""
    var num_envs: Int
    var dt: Float32
    var substeps: Int
    var target_vx: Float32
    var max_episode_steps: Int
    var total_env_steps: Int
    var gpu_step_dispatches: Int
    var instance_export_count: Int

    # Host mirrors (initialized once, synced on demand)
    var px: List[Float32]; var py: List[Float32]; var pz: List[Float32]
    var vx: List[Float32]; var vy: List[Float32]; var vz: List[Float32]
    var qx: List[Float32]; var qy: List[Float32]; var qz: List[Float32]; var qw: List[Float32]
    var wx: List[Float32]; var wy: List[Float32]; var wz: List[Float32]
    var prev_px: List[Float32]; var prev_py: List[Float32]; var prev_pz: List[Float32]
    var prev_qx: List[Float32]; var prev_qy: List[Float32]; var prev_qz: List[Float32]; var prev_qw: List[Float32]
    var j_ang: List[Float32]; var j_vel: List[Float32]; var prev_j_ang: List[Float32]
    var dr_mass: List[Float32]; var dr_fric: List[Float32]
    var step_cnt: List[Float32]
    var obs: List[Float32]; var rewards: List[Float32]; var dones: List[Float32]

    # Single canonical 3D Featherstone GPU physics world + lightweight v2 adapter device buffers
    var _fs: GpuFeatherstoneBatchedWorld
    var gpu_stream: Int
    var gpu_ready: Bool
    var d_px: Optional[DeviceBuffer[DType.float32]]; var d_py: Optional[DeviceBuffer[DType.float32]]; var d_pz: Optional[DeviceBuffer[DType.float32]]
    var d_qx: Optional[DeviceBuffer[DType.float32]]; var d_qy: Optional[DeviceBuffer[DType.float32]]; var d_qz: Optional[DeviceBuffer[DType.float32]]; var d_qw: Optional[DeviceBuffer[DType.float32]]
    var d_ppx: Optional[DeviceBuffer[DType.float32]]; var d_ppy: Optional[DeviceBuffer[DType.float32]]; var d_ppz: Optional[DeviceBuffer[DType.float32]]
    var d_pqx: Optional[DeviceBuffer[DType.float32]]; var d_pqy: Optional[DeviceBuffer[DType.float32]]; var d_pqz: Optional[DeviceBuffer[DType.float32]]; var d_pqw: Optional[DeviceBuffer[DType.float32]]
    var d_ja: Optional[DeviceBuffer[DType.float32]]; var d_pja: Optional[DeviceBuffer[DType.float32]]
    var d_obs: Optional[DeviceBuffer[DType.float32]]

    def __init__(
        out self,
        num_envs: Int = 4096,
        dt: Float32 = 1.0 / 60.0,
        substeps: Int = 2,
        target_vx: Float32 = 1.8,
        max_episode_steps: Int = 300,
    ):
        var ne = max(1, num_envs)
        self.num_envs = ne
        self.dt = dt
        self.substeps = max(1, substeps)
        self.target_vx = target_vx
        self.max_episode_steps = max(16, max_episode_steps)
        self.total_env_steps = 0
        self.gpu_step_dispatches = 0
        self.instance_export_count = 0

        self.px = List[Float32](length=ne, fill=Float32(0.0))
        self.py = List[Float32](length=ne, fill=Float32(0.94))
        self.pz = List[Float32](length=ne, fill=Float32(0.0))
        self.vx = List[Float32](length=ne, fill=Float32(0.25))
        self.vy = List[Float32](length=ne, fill=Float32(0.0))
        self.vz = List[Float32](length=ne, fill=Float32(0.0))
        self.qx = List[Float32](length=ne, fill=Float32(0.0))
        self.qy = List[Float32](length=ne, fill=Float32(0.0))
        self.qz = List[Float32](length=ne, fill=Float32(0.0))
        self.qw = List[Float32](length=ne, fill=Float32(1.0))
        self.wx = List[Float32](length=ne, fill=Float32(0.0))
        self.wy = List[Float32](length=ne, fill=Float32(0.0))
        self.wz = List[Float32](length=ne, fill=Float32(0.0))
        self.prev_px = List[Float32](length=ne, fill=Float32(0.0))
        self.prev_py = List[Float32](length=ne, fill=Float32(0.94))
        self.prev_pz = List[Float32](length=ne, fill=Float32(0.0))
        self.prev_qx = List[Float32](length=ne, fill=Float32(0.0))
        self.prev_qy = List[Float32](length=ne, fill=Float32(0.0))
        self.prev_qz = List[Float32](length=ne, fill=Float32(0.0))
        self.prev_qw = List[Float32](length=ne, fill=Float32(1.0))
        self.j_ang = List[Float32](length=ne * GYM_V2_NUM_LIMBS, fill=Float32(0.0))
        self.j_vel = List[Float32](length=ne * GYM_V2_NUM_LIMBS, fill=Float32(0.0))
        self.prev_j_ang = List[Float32](length=ne * GYM_V2_NUM_LIMBS, fill=Float32(0.0))
        self.dr_mass = List[Float32](length=ne, fill=Float32(1.0))
        self.dr_fric = List[Float32](length=ne, fill=Float32(0.85))
        self.step_cnt = List[Float32](length=ne, fill=Float32(0.0))
        self.obs = List[Float32](length=ne * GYM_V2_OBS_DIM, fill=Float32(0.0))
        self.rewards = List[Float32](length=ne, fill=Float32(0.0))
        self.dones = List[Float32](length=ne, fill=Float32(0.0))

        var cols = List[BatchedColliderSpec]()
        cols.append(BatchedColliderSpec.ground_plane(Float32(0.0), Float32(0.85)))
        var fs = GpuFeatherstoneBatchedWorld(
            ne, GYM_V2_NUM_LIMBS, cols, dt, max(1, substeps),
            use_free_base=True, target_vx=target_vx, max_episode_steps=max(16, max_episode_steps),
        )
        # 15-DOF humanoid kinematic tree mapped onto GpuFeatherstoneBatchedWorld
        var pars = StaticTuple[Int, GYM_V2_NUM_LIMBS](-1, 0, 1, 2, 2, 4, 2, 6, 0, 8, 9, 0, 11, 12, 3)
        for j in range(GYM_V2_NUM_LIMBS):
            fs.parent_idx[j] = Float32(pars[j])
            fs.joint_kp[j] = Float32(120.0)
            fs.joint_kd[j] = Float32(12.0)
            fs.joint_axis[j * 3 + 0] = Float32(1.0)
            fs.joint_axis[j * 3 + 1] = Float32(0.0)
            fs.joint_axis[j * 3 + 2] = Float32(0.0)
        self._fs = fs^
        self.gpu_stream = 0
        self.gpu_ready = False
        self.d_px = None; self.d_py = None; self.d_pz = None
        self.d_qx = None; self.d_qy = None; self.d_qz = None; self.d_qw = None
        self.d_ppx = None; self.d_ppy = None; self.d_ppz = None
        self.d_pqx = None; self.d_pqy = None; self.d_pqz = None; self.d_pqw = None
        self.d_ja = None; self.d_pja = None
        self.d_obs = None
        self.reset_all()

    def attach_gpu_context(mut self, ctx: DeviceContext[]):
        self._fs.attach_gpu_context(ctx)
        self.gpu_stream = self._fs.gpu_stream
        self.gpu_ready = False

    def reset_all(mut self, seed: UInt32 = 0x5EED4096):
        var rng = seed if seed != 0 else UInt32(1)
        for e in range(self.num_envs):
            var phase = Float32((e * 29) % 37) * Float32(0.01)
            self.px[e] = Float32(0.0); self.py[e] = Float32(0.94); self.pz[e] = Float32(0.0)
            self.prev_px[e] = Float32(0.0); self.prev_py[e] = Float32(0.94); self.prev_pz[e] = Float32(0.0)
            self.vx[e] = Float32(0.25) + phase; self.vy[e] = Float32(0.0); self.vz[e] = Float32(0.0)
            self.qx[e] = Float32(0.0); self.qy[e] = Float32(0.0); self.qz[e] = Float32(0.0); self.qw[e] = Float32(1.0)
            self.prev_qx[e] = Float32(0.0); self.prev_qy[e] = Float32(0.0); self.prev_qz[e] = Float32(0.0); self.prev_qw[e] = Float32(1.0)
            self.wx[e] = Float32(0.0); self.wy[e] = Float32(0.0); self.wz[e] = Float32(0.0)
            self.dr_mass[e] = Float32(0.85) + Float32(0.30) * _xorshift32(rng)
            self.dr_fric[e] = Float32(0.65) + Float32(0.50) * _xorshift32(rng)
            self.step_cnt[e] = Float32(0.0)
            var r3 = e * 3
            var r4 = e * 4
            self._fs.root_pos[r3 + 0] = self.px[e]; self._fs.root_pos[r3 + 1] = self.py[e]; self._fs.root_pos[r3 + 2] = self.pz[e]
            self._fs.root_vel[r3 + 0] = self.vx[e]; self._fs.root_vel[r3 + 1] = Float32(0.0); self._fs.root_vel[r3 + 2] = Float32(0.0)
            self._fs.root_quat[r4 + 0] = Float32(0.0); self._fs.root_quat[r4 + 1] = Float32(0.0); self._fs.root_quat[r4 + 2] = Float32(0.0); self._fs.root_quat[r4 + 3] = Float32(1.0)
            self._fs.root_angvel[r3 + 0] = Float32(0.0); self._fs.root_angvel[r3 + 1] = Float32(0.0); self._fs.root_angvel[r3 + 2] = Float32(0.0)
            self._fs.step_cnt[e] = Float32(0.0)
            var jb = e * GYM_V2_NUM_LIMBS
            for j in range(GYM_V2_NUM_LIMBS):
                var a = phase if (j % 2 == 0) else -phase
                self.j_ang[jb + j] = a
                self.prev_j_ang[jb + j] = a
                self.j_vel[jb + j] = Float32(0.0)
                self._fs.q[jb + j] = a
                self._fs.qd[jb + j] = Float32(0.0)
            var ob = e * GYM_V2_OBS_DIM
            for k in range(GYM_V2_OBS_DIM):
                self.obs[ob + k] = Float32(0.0)
            self.obs[ob + 0] = self.py[e]
            self.obs[ob + 1] = self.vx[e] * Float32(0.25)
            self.obs[ob + 7] = Float32(1.0)
            self.obs[ob + 45] = self.target_vx * Float32(0.25)
            self.obs[ob + 46] = Float32(1.0)
            self.obs[ob + 47] = Float32(1.0)
            var fs_ob = e * GYM_V2_3DOF_OBS_DIM
            for k in range(GYM_V2_3DOF_OBS_DIM):
                self._fs.obs[fs_ob + k] = Float32(0.0)
            self._fs.obs[fs_ob + 0] = self.py[e]
            self._fs.obs[fs_ob + 1] = self.vx[e] * Float32(0.25)
            self._fs.obs[fs_ob + 7] = Float32(1.0)
            var fs_tail = 11 + GYM_V2_NUM_LIMBS * 6
            self._fs.obs[fs_ob + fs_tail + 4] = self.vx[e] * Float32(0.25)
            self._fs.obs[fs_ob + fs_tail + 5] = Float32(1.0)
            self._fs.obs[fs_ob + fs_tail + 6] = Float32(1.0)
        self._fs.gpu_ready = False
        self.gpu_ready = False

    def ensure_gpu_resident(mut self) raises:
        """Allocate and upload persistent MAX GPU buffers for `self._fs` and v2 adapter views."""
        self._fs.ensure_gpu_resident()
        self.gpu_stream = self._fs.gpu_stream
        if self.gpu_ready:
            return
        ref ctx = self._fs.gpu_ctx.value()
        def _up(c: DeviceContext[], src: List[Float32]) raises -> DeviceBuffer[DType.float32]:
            var db = c.enqueue_create_buffer[DType.float32](len(src))
            with db.map_to_host() as hb:
                _ = external_call["memcpy", Int](Int(hb.unsafe_ptr()), Int(src.unsafe_ptr()), len(src) * 4)
            return db^
        self.d_px = _up(ctx, self.px); self.d_py = _up(ctx, self.py); self.d_pz = _up(ctx, self.pz)
        self.d_qx = _up(ctx, self.qx); self.d_qy = _up(ctx, self.qy); self.d_qz = _up(ctx, self.qz); self.d_qw = _up(ctx, self.qw)
        self.d_ppx = _up(ctx, self.prev_px); self.d_ppy = _up(ctx, self.prev_py); self.d_ppz = _up(ctx, self.prev_pz)
        self.d_pqx = _up(ctx, self.prev_qx); self.d_pqy = _up(ctx, self.prev_qy); self.d_pqz = _up(ctx, self.prev_qz); self.d_pqw = _up(ctx, self.prev_qw)
        self.d_ja = _up(ctx, self.j_ang); self.d_pja = _up(ctx, self.prev_j_ang)
        self.d_obs = _up(ctx, self.obs)
        ctx.synchronize()
        self.gpu_ready = True

    def obs_device_ptr(self) -> FP:
        return _dptr(self.d_obs.value())

    def rew_device_ptr(self) -> FP:
        return self._fs.rew_device_ptr()

    def done_device_ptr(self) -> FP:
        return self._fs.done_device_ptr()

    def extract_obs_3dof(self, env: Int) -> List[Float32]:
        """Delegates directly to `GpuFeatherstoneBatchedWorld.extract_obs_3dof` (real 108-dim 3-DOF obs, #054)."""
        return self._fs.extract_obs_3dof(env)

    def extract_all_obs_3dof(self) -> List[Float32]:
        var out = List[Float32](capacity=self.num_envs * GYM_V2_3DOF_OBS_DIM)
        for e in range(self.num_envs):
            var o = self.extract_obs_3dof(e)
            for k in range(GYM_V2_3DOF_OBS_DIM):
                out.append(o[k])
        return out^

    def step_gpu_resident(mut self, d_actions: FP, sync: Bool = False) raises:
        """Delegate GPU physics step directly to `GpuFeatherstoneBatchedWorld` with zero host round-trips!"""
        self.ensure_gpu_resident()
        var ne = self.num_envs
        var blk = 128
        var grid = (ne + blk - 1) // blk
        self._fs.gpu_ctx.value().enqueue_function[_flintgym_v2_snapshot_prev_gpu_kernel](
            Int32(ne),
            _dptr(self._fs.d_rpos.value()), _dptr(self._fs.d_rquat.value()), _dptr(self._fs.d_q.value()),
            _dptr(self.d_ppx.value()), _dptr(self.d_ppy.value()), _dptr(self.d_ppz.value()),
            _dptr(self.d_pqx.value()), _dptr(self.d_pqy.value()), _dptr(self.d_pqz.value()), _dptr(self.d_pqw.value()),
            _dptr(self.d_pja.value()),
            grid_dim=grid, block_dim=blk,
        )
        self._fs.step_gpu_resident(d_actions, sync=False)
        self._fs.gpu_ctx.value().enqueue_function[_flintgym_fs_sync_v2_adapter_gpu_kernel](
            Int32(ne), self.target_vx,
            _dptr(self._fs.d_rpos.value()), _dptr(self._fs.d_rquat.value()),
            _dptr(self._fs.d_rvel.value()), _dptr(self._fs.d_rangvel.value()),
            _dptr(self._fs.d_q.value()), _dptr(self._fs.d_qd.value()), _dptr(self._fs.d_obs.value()),
            _dptr(self.d_px.value()), _dptr(self.d_py.value()), _dptr(self.d_pz.value()),
            _dptr(self.d_qx.value()), _dptr(self.d_qy.value()), _dptr(self.d_qz.value()), _dptr(self.d_qw.value()),
            _dptr(self.d_ja.value()), _dptr(self.d_obs.value()),
            grid_dim=grid, block_dim=blk,
        )
        if sync:
            self._fs.gpu_ctx.value().synchronize()
        self.total_env_steps = self._fs.total_env_steps
        self.gpu_step_dispatches = self._fs.gpu_step_dispatches

    def export_aaa_instances_gpu(
        mut self,
        instances_buf: SharedGpuBuffer,
        arena_cols: Int = 64,
        arena_spacing: Float32 = 3.0,
        first_meshlet: UInt32 = 0,
        meshlet_count: UInt32 = 1,
        material_id: UInt32 = 0,
        mesh_first_vertex: UInt32 = 0,
        first_index: UInt32 = 0,
        sync: Bool = False,
    ) raises -> Int:
        """Zero-copy GPU scatter of `[num_envs * 15, 40]` `AaaInstance` words directly into `SharedGpuBuffer`."""
        self.ensure_gpu_resident()
        var max_inst = instances_buf.num_floats // GYM_V2_AAA_INSTANCE_WORDS
        var envs_fit = min(self.num_envs, max_inst // GYM_V2_NUM_LIMBS)
        if envs_fit <= 0:
            return 0
        ref ctx = self._fs.gpu_ctx.value()
        var total_inst = envs_fit * GYM_V2_NUM_LIMBS
        var blk = 128
        ctx.enqueue_function[_flintgym_pack_aaa_instances_gpu_kernel](
            Int32(envs_fit), Int32(max(1, arena_cols)), arena_spacing,
            first_meshlet, meshlet_count, material_id, mesh_first_vertex, first_index,
            _dptr(self.d_px.value()), _dptr(self.d_py.value()), _dptr(self.d_pz.value()),
            _dptr(self.d_qx.value()), _dptr(self.d_qy.value()), _dptr(self.d_qz.value()), _dptr(self.d_qw.value()),
            _dptr(self.d_ppx.value()), _dptr(self.d_ppy.value()), _dptr(self.d_ppz.value()),
            _dptr(self.d_pqx.value()), _dptr(self.d_pqy.value()), _dptr(self.d_pqz.value()), _dptr(self.d_pqw.value()),
            _dptr(self.d_ja.value()), _dptr(self.d_pja.value()),
            instances_buf.max_device_ptr(),
            grid_dim=(total_inst + blk - 1) // blk,
            block_dim=blk,
        )
        if sync:
            ctx.synchronize()
        self.instance_export_count = total_inst
        return total_inst


# ---------------------------------------------------------------------------
# FlintGym v2 GPU-Resident Tensor-Core PPO + AMP Kernels & Trainer
# ---------------------------------------------------------------------------


def _gym_v2_sample_actions_gpu_kernel(
    mean_act: FP,   # [NE, ACT]
    log_std: FP,    # [ACT]
    out_act: FP,    # [NE, ACT]
    out_lp: FP,     # [NE]
    num_envs: Int32,
    act_dim: Int32,
    seed: UInt32,
):
    var e = Int(global_idx.x)
    if e >= Int(num_envs):
        return
    var ad = Int(act_dim)
    var rng = seed ^ UInt32(e * 747796405 + 2891336453)
    var lp: Float32 = 0.0
    var base = e * ad
    for a in range(ad):
        var ls = _clamp(log_std.unsafe_offset(a).unsafe_load(), Float32(-3.0), Float32(0.5))
        var std = exp(ls)
        var mu = mean_act.unsafe_offset(base + a).unsafe_load()
        var eps = _rand_normal(rng)
        var act = _clamp(mu + std * eps, Float32(-1.4), Float32(1.4))
        out_act.unsafe_offset(base + a).unsafe_store(act)
        var diff = (act - mu) / std
        lp += Float32(-0.5) * diff * diff - ls - _LOG_SQRT_2PI
    out_lp.unsafe_offset(e).unsafe_store(lp)


def _gym_v2_copy_slice_gpu_kernel(src: FP, dst: FP, n: Int32):
    var i = Int(global_idx.x)
    if i < Int(n):
        dst.unsafe_offset(i).unsafe_store(src.unsafe_offset(i).unsafe_load())


def _gym_v2_pack_amp_pairs_gpu_kernel(obs0: FP, obs1: FP, pairs_out: FP, n_rows: Int32, obs_dim: Int32):
    var r = Int(global_idx.x)
    if r >= Int(n_rows):
        return
    var od = Int(obs_dim)
    var dst = r * od * 2
    var src = r * od
    for k in range(od):
        pairs_out.unsafe_offset(dst + k).unsafe_store(obs0.unsafe_offset(src + k).unsafe_load())
        pairs_out.unsafe_offset(dst + od + k).unsafe_store(obs1.unsafe_offset(src + k).unsafe_load())


def _gym_v2_pack_amp_joint_gpu_kernel(
    amp_ref: FP,
    obs0: FP,
    obs1: FP,
    pairs_out: FP,
    half_b_i: Int32,
    ref_count_i: Int32,
    total_pol_i: Int32,
    obs_dim_i: Int32,
):
    """Pack a balanced joint AMP discriminator batch: `[0..half_b)` Expert (+1) + `[half_b..2*half_b)` Policy (-1)."""
    var r = Int(global_idx.x)
    var half_b = Int(half_b_i)
    if r >= half_b * 2:
        return
    var od = Int(obs_dim_i)
    var pair_dim = od * 2
    var dst = r * pair_dim
    if r < half_b:
        var ridx = r % max(1, Int(ref_count_i))
        var src = ridx * pair_dim
        for k in range(pair_dim):
            pairs_out.unsafe_offset(dst + k).unsafe_store(amp_ref.unsafe_offset(src + k).unsafe_load())
    else:
        var pidx = (r - half_b) % max(1, Int(total_pol_i))
        var src = pidx * od
        for k in range(od):
            pairs_out.unsafe_offset(dst + k).unsafe_store(obs0.unsafe_offset(src + k).unsafe_load())
            pairs_out.unsafe_offset(dst + od + k).unsafe_store(obs1.unsafe_offset(src + k).unsafe_load())


def _gym_v2_amp_reward_gpu_kernel(disc_logits: FP, amp_rew_out: FP, n: Int32):
    var i = Int(global_idx.x)
    if i >= Int(n):
        return
    var d = disc_logits.unsafe_offset(i).unsafe_load() - Float32(1.0)
    amp_rew_out.unsafe_offset(i).unsafe_store(max(Float32(0.0), Float32(1.0) - Float32(0.25) * d * d))


def _gym_v2_gae_gpu_kernel(
    task_r: FP, amp_r: FP, dones: FP, vals: FP, last_vals: FP,
    adv_out: FP, ret_out: FP,
    horizon: Int32, num_envs: Int32,
    gamma: Float32, lam: Float32, task_w: Float32, amp_w: Float32,
):
    var e = Int(global_idx.x)
    var ne = Int(num_envs)
    if e >= ne:
        return
    var h = Int(horizon)
    var gae: Float32 = 0.0
    for step_rev in range(h):
        var t = h - 1 - step_rev
        var idx = t * ne + e
        var not_done = Float32(1.0) - dones.unsafe_offset(idx).unsafe_load()
        var next_v = last_vals.unsafe_offset(e).unsafe_load() if t == h - 1 else vals.unsafe_offset((t + 1) * ne + e).unsafe_load()
        var r = task_w * task_r.unsafe_offset(idx).unsafe_load() + amp_w * amp_r.unsafe_offset(idx).unsafe_load()
        var v = vals.unsafe_offset(idx).unsafe_load()
        var delta = r + gamma * next_v * not_done - v
        gae = delta + gamma * lam * not_done * gae
        adv_out.unsafe_offset(idx).unsafe_store(gae)
        ret_out.unsafe_offset(idx).unsafe_store(gae + v)


def _gym_v2_reduce_var_gpu_kernel(
    vec: FP,
    stats: FP,        # [0] = mean (input), [1] = variance (output)
    n_i: Int32,
    inv_n: Float32,
    grid_blocks: Int32,
):
    """Multi-block warp-shuffle + shared-memory parallel variance reduction around `stats[0]`."""
    var tid = Int(thread_idx.x)
    var bid = Int(block_idx.x)
    var n = Int(n_i)
    var stride = Int(grid_blocks) * REDUCE_BLOCK
    var mean = stats.unsafe_offset(0).unsafe_load()
    var acc: Float32 = 0.0
    var i = bid * REDUCE_BLOCK + tid
    while i < n:
        var d = vec.unsafe_offset(i).unsafe_load() - mean
        acc += d * d
        i += stride
    var bsum = _block_reduce_sum_128(tid, acc)
    if tid == 0:
        if Int(grid_blocks) == 1:
            stats.unsafe_offset(1).unsafe_store(bsum * inv_n)
        else:
            _atomic_add_f32(stats.unsafe_offset(1), bsum * inv_n)


def _gym_v2_normalize_adv_gpu_kernel(adv: FP, stats: FP, n_i: Int32):
    """Normalize PPO advantages in-place on GPU: `(adv - mean) / (std + 1e-8)`."""
    var i = Int(global_idx.x)
    if i >= Int(n_i):
        return
    var mean = stats.unsafe_offset(0).unsafe_load()
    var var_a = max(Float32(0.0), stats.unsafe_offset(1).unsafe_load())
    var inv_std = Float32(1.0) / (sqrt(var_a) + Float32(1.0e-8))
    adv.unsafe_offset(i).unsafe_store((adv.unsafe_offset(i).unsafe_load() - mean) * inv_std)


def _gym_v2_ppo_bwd_gpu_kernel(
    mean_act: FP,        # [N, ACT]
    actions: FP,         # [N, ACT]
    old_lp: FP,          # [N]
    adv: FP,             # [N]
    log_std: FP,         # [ACT]
    vals: FP,            # [N]
    returns: FP,         # [N]
    d_act_out: FP,       # [N, ACT]
    d_lstd_step_out: FP, # [N, ACT] per-sample d_log_std gradient
    d_val_out: FP,       # [N]
    p_loss_vec: FP,      # [N]
    v_loss_vec: FP,      # [N]
    n_i: Int32,
    act_dim: Int32,
    clip_eps: Float32,
    entropy_coef: Float32,
):
    var idx = Int(global_idx.x)
    var n = Int(n_i)
    if idx >= n:
        return
    var ad = Int(act_dim)
    var inv_n = Float32(1.0) / Float32(max(1, n))
    var base = idx * ad
    var new_lp: Float32 = 0.0
    for a in range(ad):
        var ls = _clamp(log_std.unsafe_offset(a).unsafe_load(), Float32(-3.0), Float32(0.5))
        var std = exp(ls)
        var diff = (actions.unsafe_offset(base + a).unsafe_load() - mean_act.unsafe_offset(base + a).unsafe_load()) / std
        new_lp += Float32(-0.5) * diff * diff - ls - _LOG_SQRT_2PI
    var lr = _clamp(new_lp - old_lp.unsafe_offset(idx).unsafe_load(), Float32(-6.0), Float32(6.0))
    var ratio = exp(lr)
    var a_val = _clamp(adv.unsafe_offset(idx).unsafe_load(), Float32(-8.0), Float32(8.0))
    var s1 = ratio * a_val
    var s2 = _clamp(ratio, Float32(1.0) - clip_eps, Float32(1.0) + clip_eps) * a_val
    p_loss_vec.unsafe_offset(idx).unsafe_store(-min(s1, s2) * inv_n)
    var active = Float32(1.0) if s1 <= s2 else Float32(0.0)
    var d_lp = -active * ratio * a_val * inv_n
    for a in range(ad):
        var ls = _clamp(log_std.unsafe_offset(a).unsafe_load(), Float32(-3.0), Float32(0.5))
        var inv_var = exp(Float32(-2.0) * ls)
        var diff = actions.unsafe_offset(base + a).unsafe_load() - mean_act.unsafe_offset(base + a).unsafe_load()
        d_act_out.unsafe_offset(base + a).unsafe_store(d_lp * diff * inv_var)
        var d_lp_dls = diff * diff * inv_var - Float32(1.0)
        d_lstd_step_out.unsafe_offset(base + a).unsafe_store(d_lp * d_lp_dls - entropy_coef * inv_n)
    var ve = vals.unsafe_offset(idx).unsafe_load() - returns.unsafe_offset(idx).unsafe_load()
    v_loss_vec.unsafe_offset(idx).unsafe_store(Float32(0.5) * ve * ve * inv_n)
    d_val_out.unsafe_offset(idx).unsafe_store(ve * inv_n)


def _gym_v2_lsgan_joint_bwd_gpu_kernel(
    logits: FP,       # [2 * half_b] read-only discriminator predictions
    d_out: FP,        # [2 * half_b] gradient w.r.t. logits
    loss_vec: FP,     # [2 * half_b] separate per-sample LSGAN loss (no aliasing with logits!)
    half_b_i: Int32,
    joint_b_i: Int32,
):
    """Joint Expert (+1.0) + Policy (-1.0) LSGAN loss & gradient into a dedicated non-aliased loss buffer."""
    var i = Int(global_idx.x)
    var joint_b = Int(joint_b_i)
    if i >= joint_b:
        return
    var half_b = Int(half_b_i)
    var inv_half = Float32(1.0) / Float32(max(1, half_b))
    var target = Float32(1.0) if i < half_b else Float32(-1.0)
    var err = logits.unsafe_offset(i).unsafe_load() - target
    loss_vec.unsafe_offset(i).unsafe_store(Float32(0.5) * err * err * inv_half)
    d_out.unsafe_offset(i).unsafe_store(err * inv_half)


def _gym_v2_tanh_bwd_gpu_kernel(da_in: FP, h_val: FP, dz_out: FP, n: Int32):
    var i = Int(global_idx.x)
    if i < Int(n):
        var hv = h_val.unsafe_offset(i).unsafe_load()
        dz_out.unsafe_offset(i).unsafe_store(da_in.unsafe_offset(i).unsafe_load() * (Float32(1.0) - hv * hv))


def _gym_v2_adam_gpu_kernel(w: FP, g: FP, m_buf: FP, v_buf: FP, n_i: Int32, lr: Float32, inv_b1: Float32, inv_b2: Float32, wd: Float32):
    var i = Int(global_idx.x)
    if i >= Int(n_i):
        return
    var wv = w.unsafe_offset(i).unsafe_load()
    var gv = _clamp(g.unsafe_offset(i).unsafe_load(), Float32(-5.0), Float32(5.0)) + wd * wv
    var mv = Float32(0.9) * m_buf.unsafe_offset(i).unsafe_load() + Float32(0.1) * gv
    var vv = Float32(0.999) * v_buf.unsafe_offset(i).unsafe_load() + Float32(0.001) * gv * gv
    m_buf.unsafe_offset(i).unsafe_store(mv)
    v_buf.unsafe_offset(i).unsafe_store(vv)
    w.unsafe_offset(i).unsafe_store(wv - lr * (mv * inv_b1) / (sqrt(vv * inv_b2) + Float32(1.0e-8)))


def _gym_v2_adam_clamped_gpu_kernel(
    w: FP,
    g: FP,
    m_buf: FP,
    v_buf: FP,
    n_i: Int32,
    lr: Float32,
    inv_b1: Float32,
    inv_b2: Float32,
    lo: Float32,
    hi: Float32,
):
    """GPU Adam update with parameter range clamping (used for `d_log_std`)."""
    var i = Int(global_idx.x)
    if i >= Int(n_i):
        return
    var wv = w.unsafe_offset(i).unsafe_load()
    var gv = _clamp(g.unsafe_offset(i).unsafe_load(), Float32(-5.0), Float32(5.0))
    var mv = Float32(0.9) * m_buf.unsafe_offset(i).unsafe_load() + Float32(0.1) * gv
    var vv = Float32(0.999) * v_buf.unsafe_offset(i).unsafe_load() + Float32(0.001) * gv * gv
    m_buf.unsafe_offset(i).unsafe_store(mv)
    v_buf.unsafe_offset(i).unsafe_store(vv)
    var updated = _clamp(wv - lr * (mv * inv_b1) / (sqrt(vv * inv_b2) + Float32(1.0e-8)), lo, hi)
    w.unsafe_offset(i).unsafe_store(updated)


struct _GpuMlp3(Movable):
    """100% GPU-resident 3-layer Tanh MLP (`in -> 64 -> 64 -> out`) trained via Tensor-Core `mma`."""
    var in_dim: Int
    var hid_dim: Int
    var out_dim: Int
    var adam_step: Int
    var d_w0: DeviceBuffer[DType.float32]; var d_b0: DeviceBuffer[DType.float32]
    var d_w1: DeviceBuffer[DType.float32]; var d_b1: DeviceBuffer[DType.float32]
    var d_w2: DeviceBuffer[DType.float32]; var d_b2: DeviceBuffer[DType.float32]
    var d_gw0: DeviceBuffer[DType.float32]; var d_gb0: DeviceBuffer[DType.float32]
    var d_gw1: DeviceBuffer[DType.float32]; var d_gb1: DeviceBuffer[DType.float32]
    var d_gw2: DeviceBuffer[DType.float32]; var d_gb2: DeviceBuffer[DType.float32]
    var d_mw0: DeviceBuffer[DType.float32]; var d_vw0: DeviceBuffer[DType.float32]
    var d_mb0: DeviceBuffer[DType.float32]; var d_vb0: DeviceBuffer[DType.float32]
    var d_mw1: DeviceBuffer[DType.float32]; var d_vw1: DeviceBuffer[DType.float32]
    var d_mb1: DeviceBuffer[DType.float32]; var d_vb1: DeviceBuffer[DType.float32]
    var d_mw2: DeviceBuffer[DType.float32]; var d_vw2: DeviceBuffer[DType.float32]
    var d_mb2: DeviceBuffer[DType.float32]; var d_vb2: DeviceBuffer[DType.float32]

    def __init__(out self, ctx: DeviceContext[], in_dim: Int, hid_dim: Int, out_dim: Int, seed: UInt32) raises:
        self.in_dim = in_dim
        self.hid_dim = hid_dim
        self.out_dim = out_dim
        self.adam_step = 0
        var cpu = _Mlp3(in_dim, hid_dim, out_dim, seed)

        def _up(c: DeviceContext[], src: List[Float32]) raises -> DeviceBuffer[DType.float32]:
            var db = c.enqueue_create_buffer[DType.float32](len(src))
            with db.map_to_host() as hb:
                _ = external_call["memcpy", Int](Int(hb.unsafe_ptr()), Int(src.unsafe_ptr()), len(src) * 4)
            return db^

        def _zeros(c: DeviceContext[], n: Int) raises -> DeviceBuffer[DType.float32]:
            var db = c.enqueue_create_buffer[DType.float32](n)
            with db.map_to_host() as hb:
                for i in range(n):
                    hb[i] = Float32(0.0)
            return db^

        self.d_w0 = _up(ctx, cpu.w0); self.d_b0 = _up(ctx, cpu.b0)
        self.d_w1 = _up(ctx, cpu.w1); self.d_b1 = _up(ctx, cpu.b1)
        self.d_w2 = _up(ctx, cpu.w2); self.d_b2 = _up(ctx, cpu.b2)
        self.d_gw0 = _zeros(ctx, len(cpu.w0)); self.d_gb0 = _zeros(ctx, len(cpu.b0))
        self.d_gw1 = _zeros(ctx, len(cpu.w1)); self.d_gb1 = _zeros(ctx, len(cpu.b1))
        self.d_gw2 = _zeros(ctx, len(cpu.w2)); self.d_gb2 = _zeros(ctx, len(cpu.b2))
        self.d_mw0 = _zeros(ctx, len(cpu.w0)); self.d_vw0 = _zeros(ctx, len(cpu.w0))
        self.d_mb0 = _zeros(ctx, len(cpu.b0)); self.d_vb0 = _zeros(ctx, len(cpu.b0))
        self.d_mw1 = _zeros(ctx, len(cpu.w1)); self.d_vw1 = _zeros(ctx, len(cpu.w1))
        self.d_mb1 = _zeros(ctx, len(cpu.b1)); self.d_vb1 = _zeros(ctx, len(cpu.b1))
        self.d_mw2 = _zeros(ctx, len(cpu.w2)); self.d_vw2 = _zeros(ctx, len(cpu.w2))
        self.d_mb2 = _zeros(ctx, len(cpu.b2)); self.d_vb2 = _zeros(ctx, len(cpu.b2))

    def forward_tc_gpu(self, ctx: DeviceContext[], x: FP, h0: FP, h1: FP, y_out: FP, batch: Int) raises:
        launch_tc_matmul_dev[True](ctx, x, _dptr(self.d_w0), h0, _dptr(self.d_b0), True, batch, self.in_dim, self.hid_dim, TC_ACT_TANH)
        launch_tc_matmul_dev[True](ctx, h0, _dptr(self.d_w1), h1, _dptr(self.d_b1), True, batch, self.hid_dim, self.hid_dim, TC_ACT_TANH)
        launch_tc_matmul_dev[True](ctx, h1, _dptr(self.d_w2), y_out, _dptr(self.d_b2), True, batch, self.hid_dim, self.out_dim, TC_ACT_NONE)

    def backward_and_adam_tc_gpu(
        mut self,
        ctx: DeviceContext[],
        x: FP,
        h0: FP,
        h1: FP,
        d_out: FP,
        d_h1: FP,
        d_z1: FP,
        d_h0: FP,
        d_z0: FP,
        batch: Int,
        lr: Float32,
        wd: Float32 = 0.0,
    ) raises:
        var blk = 128
        launch_tc_grad_w_dev(ctx, d_out, h1, _dptr(self.d_gw2), batch, self.out_dim, self.hid_dim)
        launch_reduce_bias_dev(ctx, d_out, _dptr(self.d_gb2), batch, self.out_dim)
        launch_tc_matmul_dev[False](ctx, d_out, _dptr(self.d_w2), d_h1, d_h1, False, batch, self.out_dim, self.hid_dim, TC_ACT_NONE)
        ctx.enqueue_function[_gym_v2_tanh_bwd_gpu_kernel](
            d_h1, h1, d_z1, Int32(batch * self.hid_dim), grid_dim=(batch * self.hid_dim + blk - 1) // blk, block_dim=blk,
        )

        launch_tc_grad_w_dev(ctx, d_z1, h0, _dptr(self.d_gw1), batch, self.hid_dim, self.hid_dim)
        launch_reduce_bias_dev(ctx, d_z1, _dptr(self.d_gb1), batch, self.hid_dim)
        launch_tc_matmul_dev[False](ctx, d_z1, _dptr(self.d_w1), d_h0, d_h0, False, batch, self.hid_dim, self.hid_dim, TC_ACT_NONE)
        ctx.enqueue_function[_gym_v2_tanh_bwd_gpu_kernel](
            d_h0, h0, d_z0, Int32(batch * self.hid_dim), grid_dim=(batch * self.hid_dim + blk - 1) // blk, block_dim=blk,
        )

        launch_tc_grad_w_dev(ctx, d_z0, x, _dptr(self.d_gw0), batch, self.hid_dim, self.in_dim)
        launch_reduce_bias_dev(ctx, d_z0, _dptr(self.d_gb0), batch, self.hid_dim)

        self.adam_step += 1
        var b1p: Float32 = 1.0
        var b2p: Float32 = 1.0
        for _ in range(min(self.adam_step, 500)):
            b1p *= Float32(0.9)
            b2p *= Float32(0.999)
        var ib1 = Float32(1.0) / max(Float32(1.0e-6), Float32(1.0) - b1p)
        var ib2 = Float32(1.0) / max(Float32(1.0e-6), Float32(1.0) - b2p)

        def _adam(c: DeviceContext[], w: FP, g: FP, m: FP, v: FP, sz: Int, l: Float32, i1: Float32, i2: Float32, wdec: Float32) raises:
            c.enqueue_function[_gym_v2_adam_gpu_kernel](
                w, g, m, v, Int32(sz), l, i1, i2, wdec, grid_dim=(sz + 127) // 128, block_dim=128,
            )

        _adam(ctx, _dptr(self.d_w0), _dptr(self.d_gw0), _dptr(self.d_mw0), _dptr(self.d_vw0), self.hid_dim * self.in_dim, lr, ib1, ib2, wd)
        _adam(ctx, _dptr(self.d_b0), _dptr(self.d_gb0), _dptr(self.d_mb0), _dptr(self.d_vb0), self.hid_dim, lr, ib1, ib2, Float32(0.0))
        _adam(ctx, _dptr(self.d_w1), _dptr(self.d_gw1), _dptr(self.d_mw1), _dptr(self.d_vw1), self.hid_dim * self.hid_dim, lr, ib1, ib2, wd)
        _adam(ctx, _dptr(self.d_b1), _dptr(self.d_gb1), _dptr(self.d_mb1), _dptr(self.d_vb1), self.hid_dim, lr, ib1, ib2, Float32(0.0))
        _adam(ctx, _dptr(self.d_w2), _dptr(self.d_gw2), _dptr(self.d_mw2), _dptr(self.d_vw2), self.out_dim * self.hid_dim, lr, ib1, ib2, wd)
        _adam(ctx, _dptr(self.d_b2), _dptr(self.d_gb2), _dptr(self.d_mb2), _dptr(self.d_vb2), self.out_dim, lr, ib1, ib2, Float32(0.0))


struct GpuPpoAmpTrainer(Movable):
    """FlintGym v2: 100% GPU-Resident Tensor-Core PPO + AMP Trainer (zero host round-trips during training!)."""
    var ctx: DeviceContext[]
    var num_envs: Int
    var horizon: Int
    var obs_dim: Int
    var act_dim: Int
    var hid_dim: Int
    var actor: _GpuMlp3
    var critic: _GpuMlp3
    var amp_disc: _GpuMlp3
    var d_log_std: DeviceBuffer[DType.float32]
    var d_glstd_step: DeviceBuffer[DType.float32]
    var d_glstd: DeviceBuffer[DType.float32]
    var d_mlstd: DeviceBuffer[DType.float32]
    var d_vlstd: DeviceBuffer[DType.float32]
    var lstd_adam_step: Int
    # GPU-resident rollout & scratch buffers
    var d_r_obs: DeviceBuffer[DType.float32]
    var d_r_next_obs: DeviceBuffer[DType.float32]
    var d_r_act: DeviceBuffer[DType.float32]
    var d_r_lp: DeviceBuffer[DType.float32]
    var d_r_rew: DeviceBuffer[DType.float32]
    var d_r_amp_rew: DeviceBuffer[DType.float32]
    var d_r_done: DeviceBuffer[DType.float32]
    var d_r_val: DeviceBuffer[DType.float32]
    var d_r_adv: DeviceBuffer[DType.float32]
    var d_r_ret: DeviceBuffer[DType.float32]
    var d_adv_stats: DeviceBuffer[DType.float32]
    var d_step_mean_act: DeviceBuffer[DType.float32]
    var d_step_act: DeviceBuffer[DType.float32]
    var d_step_pairs: DeviceBuffer[DType.float32]
    var d_step_disc: DeviceBuffer[DType.float32]
    var d_disc_loss: DeviceBuffer[DType.float32]
    var d_last_val: DeviceBuffer[DType.float32]
    var d_h0: DeviceBuffer[DType.float32]
    var d_h1: DeviceBuffer[DType.float32]
    var d_c_h0: DeviceBuffer[DType.float32]
    var d_c_h1: DeviceBuffer[DType.float32]
    var d_dh1: DeviceBuffer[DType.float32]
    var d_dz1: DeviceBuffer[DType.float32]
    var d_dh0: DeviceBuffer[DType.float32]
    var d_dz0: DeviceBuffer[DType.float32]
    var d_pred_act: DeviceBuffer[DType.float32]
    var d_pred_val: DeviceBuffer[DType.float32]
    var d_dact: DeviceBuffer[DType.float32]
    var d_dval: DeviceBuffer[DType.float32]
    var d_ploss: DeviceBuffer[DType.float32]
    var d_vloss: DeviceBuffer[DType.float32]
    var d_amp_ref: Optional[DeviceBuffer[DType.float32]]
    var amp_ref_count: Int
    var d_summary: DeviceBuffer[DType.float32]
    var h_summary: HostBuffer[DType.float32]
    var lr_actor: Float32
    var lr_critic: Float32
    var lr_disc: Float32
    var clip_eps: Float32
    var entropy_coef: Float32
    var iteration: Int
    var host_roundtrips_during_train: Int

    def __init__(
        out self,
        ctx: DeviceContext[],
        num_envs: Int = 4096,
        horizon: Int = 8,
        obs_dim: Int = GYM_V2_OBS_DIM,
        act_dim: Int = GYM_V2_ACT_DIM,
        hid_dim: Int = GYM_V2_HIDDEN,
        lr_actor: Float32 = 1.5e-3,
        lr_critic: Float32 = 3.0e-3,
        lr_disc: Float32 = 1.5e-3,
        clip_eps: Float32 = 0.2,
        seed: UInt32 = 0xF1176702,
        entropy_coef: Float32 = 0.005,
    ) raises:
        self.ctx = ctx
        self.num_envs = max(1, num_envs)
        self.horizon = max(1, horizon)
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.hid_dim = hid_dim
        self.actor = _GpuMlp3(ctx, obs_dim, hid_dim, act_dim, seed)
        self.critic = _GpuMlp3(ctx, obs_dim, hid_dim, 1, seed ^ UInt32(0x1111))
        self.amp_disc = _GpuMlp3(ctx, obs_dim * 2, hid_dim, 1, seed ^ UInt32(0x2222))
        self.d_log_std = ctx.enqueue_create_buffer[DType.float32](act_dim)
        self.d_glstd = ctx.enqueue_create_buffer[DType.float32](act_dim)
        self.d_mlstd = ctx.enqueue_create_buffer[DType.float32](act_dim)
        self.d_vlstd = ctx.enqueue_create_buffer[DType.float32](act_dim)
        with self.d_log_std.map_to_host() as hb:
            for a in range(act_dim):
                hb[a] = Float32(-0.5)
        with self.d_mlstd.map_to_host() as hb:
            for a in range(act_dim):
                hb[a] = Float32(0.0)
        with self.d_vlstd.map_to_host() as hb:
            for a in range(act_dim):
                hb[a] = Float32(0.0)
        self.lstd_adam_step = 0

        var total = self.horizon * self.num_envs
        var disc_cap = max(total, self.num_envs)
        self.d_glstd_step = ctx.enqueue_create_buffer[DType.float32](total * act_dim)
        self.d_r_obs = ctx.enqueue_create_buffer[DType.float32](total * obs_dim)
        self.d_r_next_obs = ctx.enqueue_create_buffer[DType.float32](total * obs_dim)
        self.d_r_act = ctx.enqueue_create_buffer[DType.float32](total * act_dim)
        self.d_r_lp = ctx.enqueue_create_buffer[DType.float32](total)
        self.d_r_rew = ctx.enqueue_create_buffer[DType.float32](total)
        self.d_r_amp_rew = ctx.enqueue_create_buffer[DType.float32](total)
        self.d_r_done = ctx.enqueue_create_buffer[DType.float32](total)
        self.d_r_val = ctx.enqueue_create_buffer[DType.float32](total)
        self.d_r_adv = ctx.enqueue_create_buffer[DType.float32](total)
        self.d_r_ret = ctx.enqueue_create_buffer[DType.float32](total)
        self.d_adv_stats = ctx.enqueue_create_buffer[DType.float32](2)
        self.d_step_mean_act = ctx.enqueue_create_buffer[DType.float32](self.num_envs * act_dim)
        self.d_step_act = ctx.enqueue_create_buffer[DType.float32](self.num_envs * act_dim)
        self.d_step_pairs = ctx.enqueue_create_buffer[DType.float32](disc_cap * obs_dim * 2)
        self.d_step_disc = ctx.enqueue_create_buffer[DType.float32](disc_cap)
        self.d_disc_loss = ctx.enqueue_create_buffer[DType.float32](disc_cap)
        self.d_last_val = ctx.enqueue_create_buffer[DType.float32](self.num_envs)

        self.d_h0 = ctx.enqueue_create_buffer[DType.float32](total * hid_dim)
        self.d_h1 = ctx.enqueue_create_buffer[DType.float32](total * hid_dim)
        self.d_c_h0 = ctx.enqueue_create_buffer[DType.float32](total * hid_dim)
        self.d_c_h1 = ctx.enqueue_create_buffer[DType.float32](total * hid_dim)
        self.d_dh1 = ctx.enqueue_create_buffer[DType.float32](total * hid_dim)
        self.d_dz1 = ctx.enqueue_create_buffer[DType.float32](total * hid_dim)
        self.d_dh0 = ctx.enqueue_create_buffer[DType.float32](total * hid_dim)
        self.d_dz0 = ctx.enqueue_create_buffer[DType.float32](total * hid_dim)
        self.d_pred_act = ctx.enqueue_create_buffer[DType.float32](total * act_dim)
        self.d_pred_val = ctx.enqueue_create_buffer[DType.float32](total)
        self.d_dact = ctx.enqueue_create_buffer[DType.float32](total * act_dim)
        self.d_dval = ctx.enqueue_create_buffer[DType.float32](total)
        self.d_ploss = ctx.enqueue_create_buffer[DType.float32](total)
        self.d_vloss = ctx.enqueue_create_buffer[DType.float32](total)
        self.d_amp_ref = None
        self.amp_ref_count = 0
        self.d_summary = ctx.enqueue_create_buffer[DType.float32](5)
        self.h_summary = ctx.enqueue_create_host_buffer[DType.float32](5)
        self.lr_actor = lr_actor
        self.lr_critic = lr_critic
        self.lr_disc = lr_disc
        self.clip_eps = clip_eps
        self.entropy_coef = entropy_coef
        self.iteration = 0
        self.host_roundtrips_during_train = 0
        ctx.synchronize()

    def get_log_std_host(self) raises -> List[Float32]:
        """Download current GPU-resident `d_log_std[act_dim]` vector to host for diagnostics/testing."""
        var out = List[Float32](length=self.act_dim, fill=Float32(0.0))
        with self.d_log_std.map_to_host() as hb:
            for a in range(self.act_dim):
                out[a] = hb[a]
        return out^

    def upload_amp_reference(mut self, amp_ref_transitions: List[Float32]) raises -> Int:
        """Upload SOMA-77 AMP expert transitions `[N * 2 * obs_dim]` ONCE into persistent GPU VRAM."""
        var pair_dim = self.obs_dim * 2
        var n_ref = len(amp_ref_transitions) // pair_dim
        if n_ref <= 0:
            return 0
        var db = self.ctx.enqueue_create_buffer[DType.float32](n_ref * pair_dim)
        with db.map_to_host() as hb:
            _ = external_call["memcpy", Int](
                Int(hb.unsafe_ptr()), Int(amp_ref_transitions.unsafe_ptr()), n_ref * pair_dim * 4
            )
        self.d_amp_ref = db^
        self.amp_ref_count = n_ref
        return n_ref

    def _run_ppo_amp_update_gpu(
        mut self,
        last_obs_dev: FP,
        total_env_steps: Int,
        epochs: Int,
    ) raises -> GymTrainMetrics:
        """Shared zero-host-copy GPU GAE + Tensor-Core PPO Actor/Critic + AMP Discriminator update."""
        var ne = self.num_envs
        var h = self.horizon
        var od = self.obs_dim
        var ad = self.act_dim
        var total = h * ne
        var inv_tot = Float32(1.0) / Float32(max(1, total))
        var blk = 128

        # 2. Bootstrap final critic value + GPU GAE + Parallel GPU Advantage Normalization
        self.critic.forward_tc_gpu(self.ctx, last_obs_dev, _dptr(self.d_c_h0), _dptr(self.d_c_h1), _dptr(self.d_last_val), ne)
        self.ctx.enqueue_function[_gym_v2_gae_gpu_kernel](
            _dptr(self.d_r_rew), _dptr(self.d_r_amp_rew), _dptr(self.d_r_done),
            _dptr(self.d_r_val), _dptr(self.d_last_val),
            _dptr(self.d_r_adv), _dptr(self.d_r_ret),
            Int32(h), Int32(ne), Float32(0.99), Float32(0.95), Float32(0.7), Float32(0.3),
            grid_dim=(ne + blk - 1) // blk, block_dim=blk,
        )
        launch_zero_f32_dev(self.ctx, _dptr(self.d_adv_stats), 2)
        launch_reduce_sum_dev(
            self.ctx, _dptr(self.d_r_adv), _dptr(self.d_adv_stats), 0, total, inv_tot, zero_first=False,
        )
        var adv_red_blocks = max(1, min(64, (total + REDUCE_BLOCK - 1) // REDUCE_BLOCK))
        self.ctx.enqueue_function[_gym_v2_reduce_var_gpu_kernel](
            _dptr(self.d_r_adv), _dptr(self.d_adv_stats), Int32(total), inv_tot, Int32(adv_red_blocks),
            grid_dim=adv_red_blocks, block_dim=REDUCE_BLOCK,
        )
        self.ctx.enqueue_function[_gym_v2_normalize_adv_gpu_kernel](
            _dptr(self.d_r_adv), _dptr(self.d_adv_stats), Int32(total),
            grid_dim=(total + blk - 1) // blk, block_dim=blk,
        )

        # 3. GPU Tensor-Core PPO Actor + Critic + `d_log_std` Epochs
        for _ in range(max(1, epochs)):
            self.actor.forward_tc_gpu(self.ctx, _dptr(self.d_r_obs), _dptr(self.d_h0), _dptr(self.d_h1), _dptr(self.d_pred_act), total)
            self.critic.forward_tc_gpu(self.ctx, _dptr(self.d_r_obs), _dptr(self.d_c_h0), _dptr(self.d_c_h1), _dptr(self.d_pred_val), total)
            self.ctx.enqueue_function[_gym_v2_ppo_bwd_gpu_kernel](
                _dptr(self.d_pred_act), _dptr(self.d_r_act), _dptr(self.d_r_lp), _dptr(self.d_r_adv),
                _dptr(self.d_log_std), _dptr(self.d_pred_val), _dptr(self.d_r_ret),
                _dptr(self.d_dact), _dptr(self.d_glstd_step), _dptr(self.d_dval),
                _dptr(self.d_ploss), _dptr(self.d_vloss),
                Int32(total), Int32(ad), self.clip_eps, self.entropy_coef,
                grid_dim=(total + blk - 1) // blk, block_dim=blk,
            )
            self.actor.backward_and_adam_tc_gpu(
                self.ctx, _dptr(self.d_r_obs), _dptr(self.d_h0), _dptr(self.d_h1),
                _dptr(self.d_dact), _dptr(self.d_dh1), _dptr(self.d_dz1), _dptr(self.d_dh0), _dptr(self.d_dz0),
                total, self.lr_actor,
            )
            launch_reduce_bias_dev(self.ctx, _dptr(self.d_glstd_step), _dptr(self.d_glstd), total, ad)
            self.lstd_adam_step += 1
            var lb1p: Float32 = 1.0
            var lb2p: Float32 = 1.0
            for _ in range(min(self.lstd_adam_step, 500)):
                lb1p *= Float32(0.9)
                lb2p *= Float32(0.999)
            var l_ib1 = Float32(1.0) / max(Float32(1.0e-6), Float32(1.0) - lb1p)
            var l_ib2 = Float32(1.0) / max(Float32(1.0e-6), Float32(1.0) - lb2p)
            var lstd_blk = 32 if ad <= 32 else 128
            self.ctx.enqueue_function[_gym_v2_adam_clamped_gpu_kernel](
                _dptr(self.d_log_std), _dptr(self.d_glstd), _dptr(self.d_mlstd), _dptr(self.d_vlstd),
                Int32(ad), self.lr_actor, l_ib1, l_ib2, Float32(-3.0), Float32(0.5),
                grid_dim=(ad + lstd_blk - 1) // lstd_blk, block_dim=lstd_blk,
            )
            self.critic.backward_and_adam_tc_gpu(
                self.ctx, _dptr(self.d_r_obs), _dptr(self.d_c_h0), _dptr(self.d_c_h1),
                _dptr(self.d_dval), _dptr(self.d_dh1), _dptr(self.d_dz1), _dptr(self.d_dh0), _dptr(self.d_dz0),
                total, self.lr_critic,
            )

        # 4. Joint GPU Tensor-Core AMP Discriminator LSGAN Update
        var joint_disc_batch = 0
        if self.d_amp_ref and self.amp_ref_count > 0 and total >= 2:
            var half_b = min(max(16, self.amp_ref_count), total // 2)
            joint_disc_batch = half_b * 2
            self.ctx.enqueue_function[_gym_v2_pack_amp_joint_gpu_kernel](
                _dptr(self.d_amp_ref.value()), _dptr(self.d_r_obs), _dptr(self.d_r_next_obs),
                _dptr(self.d_step_pairs), Int32(half_b), Int32(self.amp_ref_count), Int32(total), Int32(od),
                grid_dim=(joint_disc_batch + blk - 1) // blk, block_dim=blk,
            )
            self.amp_disc.forward_tc_gpu(
                self.ctx, _dptr(self.d_step_pairs), _dptr(self.d_h0), _dptr(self.d_h1),
                _dptr(self.d_step_disc), joint_disc_batch,
            )
            self.ctx.enqueue_function[_gym_v2_lsgan_joint_bwd_gpu_kernel](
                _dptr(self.d_step_disc), _dptr(self.d_dval), _dptr(self.d_disc_loss),
                Int32(half_b), Int32(joint_disc_batch),
                grid_dim=(joint_disc_batch + blk - 1) // blk, block_dim=blk,
            )
            self.amp_disc.backward_and_adam_tc_gpu(
                self.ctx, _dptr(self.d_step_pairs), _dptr(self.d_h0), _dptr(self.d_h1),
                _dptr(self.d_dval), _dptr(self.d_dh1), _dptr(self.d_dz1), _dptr(self.d_dh0), _dptr(self.d_dz0),
                joint_disc_batch, self.lr_disc, Float32(1.0e-3),
            )

        # 5. Parallel multi-block warp-shuffle reduction for 5 summary scalars -> single 20-byte host copy
        launch_zero_f32_dev(self.ctx, _dptr(self.d_summary), 5)
        launch_reduce_sum_dev(self.ctx, _dptr(self.d_r_rew), _dptr(self.d_summary), 0, total, inv_tot, zero_first=False)
        launch_reduce_sum_dev(self.ctx, _dptr(self.d_r_amp_rew), _dptr(self.d_summary), 1, total, inv_tot, zero_first=False)
        launch_reduce_sum_dev(self.ctx, _dptr(self.d_ploss), _dptr(self.d_summary), 2, total, Float32(1.0), zero_first=False)
        launch_reduce_sum_dev(self.ctx, _dptr(self.d_vloss), _dptr(self.d_summary), 3, total, Float32(1.0), zero_first=False)
        if joint_disc_batch > 0:
            launch_reduce_sum_dev(self.ctx, _dptr(self.d_disc_loss), _dptr(self.d_summary), 4, joint_disc_batch, Float32(1.0), zero_first=False)
        self.ctx.enqueue_copy(self.h_summary, self.d_summary)
        self.ctx.synchronize()

        return GymTrainMetrics(
            self.iteration,
            self.h_summary[0],
            self.h_summary[1],
            self.h_summary[2],
            self.h_summary[3],
            self.h_summary[4],
            Float32(0.0),
            total_env_steps,
        )

    def train_iteration_gpu(
        mut self,
        mut world: BatchedArticulatedWorld,
        epochs: Int = 2,
    ) raises -> GymTrainMetrics:
        """Run one complete GPU-resident rollout + GAE + Tensor-Core PPO/AMP update on `BatchedArticulatedWorld`."""
        world.ensure_gpu_resident()
        self.iteration += 1
        var ne = self.num_envs
        var h = self.horizon
        var od = self.obs_dim
        var ad = self.act_dim
        var blk = 128

        for t in range(h):
            var obs_t = _dptr(self.d_r_obs).unsafe_offset(t * ne * od)
            var next_obs_t = _dptr(self.d_r_next_obs).unsafe_offset(t * ne * od)
            var act_t = _dptr(self.d_r_act).unsafe_offset(t * ne * ad)
            var lp_t = _dptr(self.d_r_lp).unsafe_offset(t * ne)
            var rew_t = _dptr(self.d_r_rew).unsafe_offset(t * ne)
            var amp_t = _dptr(self.d_r_amp_rew).unsafe_offset(t * ne)
            var done_t = _dptr(self.d_r_done).unsafe_offset(t * ne)
            var val_t = _dptr(self.d_r_val).unsafe_offset(t * ne)

            self.ctx.enqueue_function[_gym_v2_copy_slice_gpu_kernel](
                world.obs_device_ptr(), obs_t, Int32(ne * od),
                grid_dim=(ne * od + blk - 1) // blk, block_dim=blk,
            )
            self.actor.forward_tc_gpu(self.ctx, obs_t, _dptr(self.d_h0), _dptr(self.d_h1), _dptr(self.d_step_mean_act), ne)
            self.critic.forward_tc_gpu(self.ctx, obs_t, _dptr(self.d_c_h0), _dptr(self.d_c_h1), val_t, ne)
            var step_seed = UInt32(self.iteration * 65537 + t * 997 + 13)
            self.ctx.enqueue_function[_gym_v2_sample_actions_gpu_kernel](
                _dptr(self.d_step_mean_act), _dptr(self.d_log_std), act_t, lp_t,
                Int32(ne), Int32(ad), step_seed,
                grid_dim=(ne + blk - 1) // blk, block_dim=blk,
            )
            world.step_gpu_resident(act_t, sync=False)
            self.ctx.enqueue_function[_gym_v2_copy_slice_gpu_kernel](
                world.obs_device_ptr(), next_obs_t, Int32(ne * od),
                grid_dim=(ne * od + blk - 1) // blk, block_dim=blk,
            )
            self.ctx.enqueue_function[_gym_v2_copy_slice_gpu_kernel](
                world.rew_device_ptr(), rew_t, Int32(ne),
                grid_dim=(ne + blk - 1) // blk, block_dim=blk,
            )
            self.ctx.enqueue_function[_gym_v2_copy_slice_gpu_kernel](
                world.done_device_ptr(), done_t, Int32(ne),
                grid_dim=(ne + blk - 1) // blk, block_dim=blk,
            )
            self.ctx.enqueue_function[_gym_v2_pack_amp_pairs_gpu_kernel](
                obs_t, next_obs_t, _dptr(self.d_step_pairs), Int32(ne), Int32(od),
                grid_dim=(ne + blk - 1) // blk, block_dim=blk,
            )
            self.amp_disc.forward_tc_gpu(
                self.ctx, _dptr(self.d_step_pairs), _dptr(self.d_h0), _dptr(self.d_h1), _dptr(self.d_step_disc), ne,
            )
            self.ctx.enqueue_function[_gym_v2_amp_reward_gpu_kernel](
                _dptr(self.d_step_disc), amp_t, Int32(ne),
                grid_dim=(ne + blk - 1) // blk, block_dim=blk,
            )

        return self._run_ppo_amp_update_gpu(world.obs_device_ptr(), world.total_env_steps, epochs)

    def train_iteration_gpu(
        mut self,
        mut world: GpuFeatherstoneBatchedWorld,
        epochs: Int = 2,
    ) raises -> GymTrainMetrics:
        """Run one complete GPU-resident rollout + GAE + Tensor-Core PPO/AMP update directly on
        the unified 3D ABA + `BatchedColliderSpec` SDF `GpuFeatherstoneBatchedWorld` (native 108-dim
        `GYM_V2_3DOF_OBS_DIM` heading-local observations matching `AmpSomaBridge` 1:1)."""
        world.ensure_gpu_resident()
        self.iteration += 1
        var ne = self.num_envs
        var h = self.horizon
        var od = self.obs_dim
        var ad = self.act_dim
        var blk = 128

        for t in range(h):
            var obs_t = _dptr(self.d_r_obs).unsafe_offset(t * ne * od)
            var next_obs_t = _dptr(self.d_r_next_obs).unsafe_offset(t * ne * od)
            var act_t = _dptr(self.d_r_act).unsafe_offset(t * ne * ad)
            var lp_t = _dptr(self.d_r_lp).unsafe_offset(t * ne)
            var rew_t = _dptr(self.d_r_rew).unsafe_offset(t * ne)
            var amp_t = _dptr(self.d_r_amp_rew).unsafe_offset(t * ne)
            var done_t = _dptr(self.d_r_done).unsafe_offset(t * ne)
            var val_t = _dptr(self.d_r_val).unsafe_offset(t * ne)

            self.ctx.enqueue_function[_gym_v2_copy_slice_gpu_kernel](
                world.obs_device_ptr(), obs_t, Int32(ne * od),
                grid_dim=(ne * od + blk - 1) // blk, block_dim=blk,
            )
            self.actor.forward_tc_gpu(self.ctx, obs_t, _dptr(self.d_h0), _dptr(self.d_h1), _dptr(self.d_step_mean_act), ne)
            self.critic.forward_tc_gpu(self.ctx, obs_t, _dptr(self.d_c_h0), _dptr(self.d_c_h1), val_t, ne)
            var step_seed = UInt32(self.iteration * 65537 + t * 997 + 13)
            self.ctx.enqueue_function[_gym_v2_sample_actions_gpu_kernel](
                _dptr(self.d_step_mean_act), _dptr(self.d_log_std), act_t, lp_t,
                Int32(ne), Int32(ad), step_seed,
                grid_dim=(ne + blk - 1) // blk, block_dim=blk,
            )
            world.step_gpu_resident(act_t, sync=False)
            self.ctx.enqueue_function[_gym_v2_copy_slice_gpu_kernel](
                world.obs_device_ptr(), next_obs_t, Int32(ne * od),
                grid_dim=(ne * od + blk - 1) // blk, block_dim=blk,
            )
            self.ctx.enqueue_function[_gym_v2_copy_slice_gpu_kernel](
                world.rew_device_ptr(), rew_t, Int32(ne),
                grid_dim=(ne + blk - 1) // blk, block_dim=blk,
            )
            self.ctx.enqueue_function[_gym_v2_copy_slice_gpu_kernel](
                world.done_device_ptr(), done_t, Int32(ne),
                grid_dim=(ne + blk - 1) // blk, block_dim=blk,
            )
            self.ctx.enqueue_function[_gym_v2_pack_amp_pairs_gpu_kernel](
                obs_t, next_obs_t, _dptr(self.d_step_pairs), Int32(ne), Int32(od),
                grid_dim=(ne + blk - 1) // blk, block_dim=blk,
            )
            self.amp_disc.forward_tc_gpu(
                self.ctx, _dptr(self.d_step_pairs), _dptr(self.d_h0), _dptr(self.d_h1), _dptr(self.d_step_disc), ne,
            )
            self.ctx.enqueue_function[_gym_v2_amp_reward_gpu_kernel](
                _dptr(self.d_step_disc), amp_t, Int32(ne),
                grid_dim=(ne + blk - 1) // blk, block_dim=blk,
            )

        return self._run_ppo_amp_update_gpu(world.obs_device_ptr(), world.total_env_steps, epochs)

    def export_policy_component(self) raises -> NeuralPolicyComponent:
        """Download trained GPU Actor weights into a compact `<100 KB` `.safetensors`-ready `NeuralPolicyComponent`."""
        var comp = NeuralPolicyComponent(self.obs_dim, self.hid_dim, self.act_dim)

        def _dl(db: DeviceBuffer[DType.float32], mut dst: List[Float32]) raises:
            with db.map_to_host() as hb:
                _ = external_call["memcpy", Int](Int(dst.unsafe_ptr()), Int(hb.unsafe_ptr()), len(dst) * 4)

        _dl(self.actor.d_w0, comp.w0)
        _dl(self.actor.d_b0, comp.b0)
        _dl(self.actor.d_w1, comp.w1)
        _dl(self.actor.d_b1, comp.b1)
        _dl(self.actor.d_w2, comp.w2)
        _dl(self.actor.d_b2, comp.b2)
        return comp^


# ============================================================================
# FlintGym v6: `GpuBatchedPhysicsWorld` Compatibility Adapter over
# `GpuFeatherstoneBatchedWorld` (Single 3D Spatial 6x6 ABA Kernel)
# ============================================================================


struct GpuBatchedPhysicsWorld(Movable):
    """Thin compatibility adapter delegating multi-body articulated contacts & multi-collider
    scenes on CPU & MAX GPU directly to `GpuFeatherstoneBatchedWorld` (zero duplicate kernels)."""

    var num_envs: Int
    var dt: Float32
    var substeps: Int
    var total_env_steps: Int
    var gpu_step_dispatches: Int
    var colliders: List[Float32]
    var num_colliders: Int

    var px: List[Float32]; var py: List[Float32]; var pz: List[Float32]
    var vx: List[Float32]; var vy: List[Float32]; var vz: List[Float32]
    var qx: List[Float32]; var qy: List[Float32]; var qz: List[Float32]; var qw: List[Float32]
    var wx: List[Float32]; var wy: List[Float32]; var wz: List[Float32]
    var j_ang: List[Float32]; var j_vel: List[Float32]
    var limb_pos: List[Float32]; var limb_quat: List[Float32]
    var contact_counts: List[Float32]
    var obs: List[Float32]

    var _fs: GpuFeatherstoneBatchedWorld

    def __init__(out self, num_envs: Int = 64, dt: Float32 = 1.0 / 60.0, substeps: Int = 2):
        var ne = max(1, num_envs)
        self.num_envs = ne
        self.dt = dt
        self.substeps = max(1, substeps)
        self.total_env_steps = 0
        self.gpu_step_dispatches = 0
        self.colliders = List[Float32]()
        self.num_colliders = 0

        self.px = List[Float32](length=ne, fill=Float32(0.0))
        self.py = List[Float32](length=ne, fill=Float32(0.95))
        self.pz = List[Float32](length=ne, fill=Float32(0.0))
        self.vx = List[Float32](length=ne, fill=Float32(0.0))
        self.vy = List[Float32](length=ne, fill=Float32(0.0))
        self.vz = List[Float32](length=ne, fill=Float32(0.0))
        self.qx = List[Float32](length=ne, fill=Float32(0.0))
        self.qy = List[Float32](length=ne, fill=Float32(0.0))
        self.qz = List[Float32](length=ne, fill=Float32(0.0))
        self.qw = List[Float32](length=ne, fill=Float32(1.0))
        self.wx = List[Float32](length=ne, fill=Float32(0.0))
        self.wy = List[Float32](length=ne, fill=Float32(0.0))
        self.wz = List[Float32](length=ne, fill=Float32(0.0))
        self.j_ang = List[Float32](length=ne * BATCH_MB_LIMBS, fill=Float32(0.0))
        self.j_vel = List[Float32](length=ne * BATCH_MB_LIMBS, fill=Float32(0.0))
        self.limb_pos = List[Float32](length=ne * BATCH_MB_LIMBS * 3, fill=Float32(0.0))
        self.limb_quat = List[Float32](length=ne * BATCH_MB_LIMBS * 4, fill=Float32(0.0))
        self.contact_counts = List[Float32](length=ne, fill=Float32(0.0))
        self.obs = List[Float32](length=ne * BATCH_MB_OBS_DIM, fill=Float32(0.0))

        var cols = List[BatchedColliderSpec]()
        cols.append(BatchedColliderSpec.ground_plane(Float32(0.0), Float32(0.85)))
        var fs = GpuFeatherstoneBatchedWorld(
            ne, BATCH_MB_LIMBS, cols, dt, max(1, substeps),
            use_free_base=True, target_vx=Float32(1.5), max_episode_steps=512,
        )
        # 4-limb biped tree: L_Upper(-1) -> L_Lower(0), R_Upper(-1) -> R_Lower(2)
        fs.parent_idx[0] = Float32(-1.0); fs.parent_idx[1] = Float32(0.0)
        fs.parent_idx[2] = Float32(-1.0); fs.parent_idx[3] = Float32(2.0)
        fs.link_len[0] = Float32(0.42); fs.link_len[1] = Float32(0.40)
        fs.link_len[2] = Float32(0.42); fs.link_len[3] = Float32(0.40)
        fs.link_offset[0 * 3 + 2] = Float32(-0.16)
        fs.link_offset[2 * 3 + 2] = Float32(0.16)
        for j in range(BATCH_MB_LIMBS):
            fs.joint_kp[j] = Float32(110.0)
            fs.joint_kd[j] = Float32(14.0)
        self._fs = fs^
        self.colliders = self._fs.colliders_packed.copy()
        self.num_colliders = self._fs.num_colliders

    def clear_colliders(mut self):
        self._fs.clear_colliders()
        self.colliders.clear()
        self.num_colliders = 0

    def add_collider(mut self, spec: BatchedColliderSpec):
        self._fs.add_collider(spec)
        self.colliders = self._fs.colliders_packed.copy()
        self.num_colliders = self._fs.num_colliders

    def sync_static_colliders_from_physics_world(mut self, phys: PhysicsWorld) -> Int:
        var added = self._fs.sync_static_colliders_from_physics_world(phys)
        self.colliders = self._fs.colliders_packed.copy()
        self.num_colliders = self._fs.num_colliders
        return added

    def _sync_from_fs(mut self):
        for e in range(self.num_envs):
            var r3 = e * 3
            var r4 = e * 4
            var x = self._fs.root_pos[r3 + 0]; var y = self._fs.root_pos[r3 + 1]; var z = self._fs.root_pos[r3 + 2]
            var lx = self._fs.root_vel[r3 + 0]; var ly = self._fs.root_vel[r3 + 1]; var lz = self._fs.root_vel[r3 + 2]
            var rqx = self._fs.root_quat[r4 + 0]; var rqy = self._fs.root_quat[r4 + 1]
            var rqz = self._fs.root_quat[r4 + 2]; var rqw = self._fs.root_quat[r4 + 3]
            var awx = self._fs.root_angvel[r3 + 0]; var awy = self._fs.root_angvel[r3 + 1]; var awz = self._fs.root_angvel[r3 + 2]
            self.px[e] = x; self.py[e] = y; self.pz[e] = z
            self.vx[e] = lx; self.vy[e] = ly; self.vz[e] = lz
            self.qx[e] = rqx; self.qy[e] = rqy; self.qz[e] = rqz; self.qw[e] = rqw
            self.wx[e] = awx; self.wy[e] = awy; self.wz[e] = awz
            var jb = e * BATCH_MB_LIMBS
            var ja0 = self._fs.q[jb + 0]; var ja1 = self._fs.q[jb + 1]
            var ja2 = self._fs.q[jb + 2]; var ja3 = self._fs.q[jb + 3]
            var jv0 = self._fs.qd[jb + 0]; var jv1 = self._fs.qd[jb + 1]
            var jv2 = self._fs.qd[jb + 2]; var jv3 = self._fs.qd[jb + 3]
            self.j_ang[jb + 0] = ja0; self.j_ang[jb + 1] = ja1; self.j_ang[jb + 2] = ja2; self.j_ang[jb + 3] = ja3
            self.j_vel[jb + 0] = jv0; self.j_vel[jb + 1] = jv1; self.j_vel[jb + 2] = jv2; self.j_vel[jb + 3] = jv3
            self.contact_counts[e] = self._fs.contact_cnt[e]

            # Mirror world link positions & compose hierarchical world quaternions
            var lpb = e * BATCH_MB_LIMBS * 3
            var lqb = e * BATCH_MB_LIMBS * 4
            for k in range(BATCH_MB_LIMBS * 3):
                self.limb_pos[lpb + k] = self._fs.link_pos[lpb + k]
            var q_l0 = _qmul_f32(rqx, rqy, rqz, rqw, Float32(0.0), Float32(0.0), sin(Float32(0.5) * ja0), cos(Float32(0.5) * ja0))
            var q_l1 = _qmul_f32(q_l0[0], q_l0[1], q_l0[2], q_l0[3], Float32(0.0), Float32(0.0), sin(Float32(0.5) * ja1), cos(Float32(0.5) * ja1))
            var q_r0 = _qmul_f32(rqx, rqy, rqz, rqw, Float32(0.0), Float32(0.0), sin(Float32(0.5) * ja2), cos(Float32(0.5) * ja2))
            var q_r1 = _qmul_f32(q_r0[0], q_r0[1], q_r0[2], q_r0[3], Float32(0.0), Float32(0.0), sin(Float32(0.5) * ja3), cos(Float32(0.5) * ja3))
            self.limb_quat[lqb + 0] = q_l0[0]; self.limb_quat[lqb + 1] = q_l0[1]; self.limb_quat[lqb + 2] = q_l0[2]; self.limb_quat[lqb + 3] = q_l0[3]
            self.limb_quat[lqb + 4] = q_l1[0]; self.limb_quat[lqb + 5] = q_l1[1]; self.limb_quat[lqb + 6] = q_l1[2]; self.limb_quat[lqb + 7] = q_l1[3]
            self.limb_quat[lqb + 8] = q_r0[0]; self.limb_quat[lqb + 9] = q_r0[1]; self.limb_quat[lqb + 10] = q_r0[2]; self.limb_quat[lqb + 11] = q_r0[3]
            self.limb_quat[lqb + 12] = q_r1[0]; self.limb_quat[lqb + 13] = q_r1[1]; self.limb_quat[lqb + 14] = q_r1[2]; self.limb_quat[lqb + 15] = q_r1[3]

            var ob = e * BATCH_MB_OBS_DIM
            self.obs[ob + 0] = x; self.obs[ob + 1] = y; self.obs[ob + 2] = z
            self.obs[ob + 3] = lx * Float32(0.25); self.obs[ob + 4] = ly * Float32(0.25); self.obs[ob + 5] = lz * Float32(0.25)
            self.obs[ob + 6] = rqx; self.obs[ob + 7] = rqy; self.obs[ob + 8] = rqz; self.obs[ob + 9] = rqw
            self.obs[ob + 10] = awx * Float32(0.2); self.obs[ob + 11] = awy * Float32(0.2); self.obs[ob + 12] = awz * Float32(0.2)
            self.obs[ob + 13] = ja0; self.obs[ob + 14] = ja1; self.obs[ob + 15] = ja2; self.obs[ob + 16] = ja3
            self.obs[ob + 17] = jv0 * Float32(0.1); self.obs[ob + 18] = jv1 * Float32(0.1)
            self.obs[ob + 19] = jv2 * Float32(0.1); self.obs[ob + 20] = jv3 * Float32(0.1)
            self.obs[ob + 21] = self.contact_counts[e]
            self.obs[ob + 22] = self.limb_pos[lpb + 4]
            self.obs[ob + 23] = self.limb_pos[lpb + 10]

    def step_cpu(mut self, actions: List[Float32]):
        self._fs.step_cpu(actions)
        self._sync_from_fs()
        self.total_env_steps = self._fs.total_env_steps

    def ensure_gpu_resident(mut self) raises:
        self._fs.ensure_gpu_resident()

    def step_gpu_resident(mut self, d_actions: FP, sync: Bool = False) raises:
        self._fs.step_gpu_resident(d_actions, sync=sync)
        self.total_env_steps = self._fs.total_env_steps
        self.gpu_step_dispatches = self._fs.gpu_step_dispatches

    def limb_world_position(self, env: Int, limb: Int) -> Vec3:
        var b = (env * BATCH_MB_LIMBS + limb) * 3
        return Vec3(self.limb_pos[b + 0], self.limb_pos[b + 1], self.limb_pos[b + 2])

    def limb_world_quaternion(self, env: Int, limb: Int) -> Tuple[Float32, Float32, Float32, Float32]:
        var b = (env * BATCH_MB_LIMBS + limb) * 4
        return (self.limb_quat[b + 0], self.limb_quat[b + 1], self.limb_quat[b + 2], self.limb_quat[b + 3])


struct GymAgentEnvBridge[E: AgentEnv](Movable):
    """Unified gameplay/RL bridge evaluating a `NeuralPolicyComponent` inside any `AgentEnv`."""

    var env: Self.E
    var action_spec: ActionSpec

    def __init__(out self, var env: Self.E):
        var spec = ActionSpec.discrete(max(1, env.meta().action_count))
        self.env = env^
        self.action_spec = spec^

    def run_policy_episode(
        mut self,
        policy: NeuralPolicyComponent,
        seed: UInt64 = 1,
        max_steps: Int = 128,
    ) -> Tuple[Float32, Int, Bool]:
        """Roll out `policy` inside `self.env`, returning `(total_reward, steps_taken, done)`."""
        var sr = self.env.replay(seed)
        var acts = List[Float32](length=policy.act_dim, fill=Float32(0.0))
        var total_rew: Float32 = 0.0
        var steps = 0
        var n_act = max(1, self.env.meta().action_count)

        while steps < max_steps and not sr.is_done():
            var p_obs = List[Float32](length=policy.obs_dim, fill=Float32(0.0))
            var copy_n = min(policy.obs_dim, len(sr.observation))
            for i in range(copy_n):
                p_obs[i] = sr.observation[i]
            policy.evaluate_into(p_obs, acts)
            var best_a = 0
            var best_v = Float32(-1.0e30)
            var lim = min(n_act, len(acts))
            for a in range(lim):
                var legal = True if a >= len(sr.action_mask) else sr.action_mask[a]
                if legal and acts[a] > best_v:
                    best_v = acts[a]
                    best_a = a
            sr = self.env.step(best_a)
            total_rew += sr.reward
            steps += 1
        return (total_rew, steps, sr.is_done())


# ---------------------------------------------------------------------------
# Masked Categorical Softmax Helper + VecPolicyTrainer & LeaguePolicy Bridge
# ---------------------------------------------------------------------------


def _masked_softmax_probs(
    logits: List[Float32],
    mask: List[Bool],
    n_act: Int,
    mut probs_out: List[Float32],
):
    """Computes numerically stable masked Categorical probabilities over `0..n_act-1`."""
    var max_l = Float32(-1.0e30)
    var any_legal = False
    for a in range(n_act):
        var legal = True if a >= len(mask) else mask[a]
        if legal:
            any_legal = True
            var v = logits[a] if a < len(logits) else Float32(0.0)
            if isfinite(v) and v > max_l:
                max_l = v
    var sum_e = Float32(0.0)
    for a in range(n_act):
        var legal = (not any_legal) or (a >= len(mask) or mask[a])
        if legal:
            var v = logits[a] if a < len(logits) else Float32(0.0)
            var ev = exp(_clamp(v - (max_l if any_legal else Float32(0.0)), Float32(-30.0), Float32(0.0)))
            probs_out[a] = ev
            sum_e += ev
        else:
            probs_out[a] = Float32(0.0)
    var inv_s = Float32(1.0) / max(Float32(1.0e-12), sum_e)
    for a in range(n_act):
        probs_out[a] *= inv_s


def _sample_categorical(probs: List[Float32], n_act: Int, mut rng: UInt32) -> Int:
    var u = _xorshift32(rng)
    var acc = Float32(0.0)
    var last_nz = 0
    for a in range(n_act):
        if probs[a] > Float32(0.0):
            last_nz = a
            acc += probs[a]
            if u <= acc:
                return a
    return last_nz


struct LeaguePolicy(Copyable, Movable):
    """Named neural policy snapshot usable inside `SelfPlayLeague` / `LeaguePolicyBridge`
    across Discrete, Continuous, and Hybrid (`ActionSpec`) spaces."""

    var name: String
    var policy: NeuralPolicyComponent
    var action_spec: ActionSpec
    var log_std: List[Float32]
    var frozen: Bool
    var elo_index: Int

    def __init__(
        out self,
        name: String,
        var policy: NeuralPolicyComponent,
        frozen: Bool = True,
        elo_index: Int = -1,
        action_spec: ActionSpec = ActionSpec.discrete(0),
        log_std: List[Float32] = List[Float32](),
    ):
        var spec = action_spec.copy()
        if spec.kind == ACTION_SPACE_DISCRETE and spec.num_discrete <= 1 and policy.act_dim > 1:
            spec = ActionSpec.discrete(policy.act_dim)
        var cdim = max(1, spec.continuous_dim if spec.continuous_dim > 0 else policy.act_dim)
        var ls = List[Float32](length=cdim, fill=Float32(-0.4))
        for i in range(min(cdim, len(log_std))):
            ls[i] = log_std[i]
        self.name = name
        self.policy = policy^
        self.action_spec = spec^
        self.log_std = ls^
        self.frozen = frozen
        self.elo_index = elo_index

    def select_action(
        self,
        obs: List[Float32],
        mask: List[Bool],
        mut rng: UInt32,
        deterministic: Bool = False,
    ) -> Tuple[Int, Float32]:
        """Evaluates `self.policy` with action-mask enforcement, returning `(action, log_prob)`."""
        var n_act = max(1, self.policy.act_dim)
        var p_obs = List[Float32](length=self.policy.obs_dim, fill=Float32(0.0))
        for i in range(min(self.policy.obs_dim, len(obs))):
            p_obs[i] = obs[i]
        var logits = List[Float32](length=n_act, fill=Float32(0.0))
        self.policy.evaluate_into(p_obs, logits)
        var probs = List[Float32](length=n_act, fill=Float32(0.0))
        _masked_softmax_probs(logits, mask, n_act, probs)
        var act = 0
        if deterministic:
            var best_p = Float32(-1.0)
            for a in range(n_act):
                if probs[a] > best_p:
                    best_p = probs[a]
                    act = a
        else:
            act = _sample_categorical(probs, n_act, rng)
        var lp = log(max(Float32(1.0e-8), probs[act]))
        return (act, lp)

    def select_continuous_action(
        self,
        obs: List[Float32],
        spec: ActionSpec,
        mut rng: UInt32,
        deterministic: Bool = False,
    ) -> Tuple[List[Float32], Float32]:
        """Samples a bounded diagonal-Gaussian continuous action vector and its log-prob."""
        var cdim = max(1, spec.continuous_dim if spec.continuous_dim > 0 else self.policy.act_dim)
        var p_obs = List[Float32](length=self.policy.obs_dim, fill=Float32(0.0))
        for i in range(min(self.policy.obs_dim, len(obs))):
            p_obs[i] = obs[i]
        var raw = List[Float32](length=max(1, self.policy.act_dim), fill=Float32(0.0))
        self.policy.evaluate_into(p_obs, raw)
        var c_act = List[Float32](length=cdim, fill=Float32(0.0))
        var lp = Float32(0.0)
        for d in range(cdim):
            var mu_d = raw[d] if d < len(raw) else Float32(0.0)
            var ls = self.log_std[d] if d < len(self.log_std) else Float32(-0.4)
            var sigma = exp(ls)
            var val = mu_d if deterministic else (mu_d + sigma * _rand_normal(rng))
            var lo = spec.low[d] if d < len(spec.low) else Float32(-1.0)
            var hi = spec.high[d] if d < len(spec.high) else Float32(1.0)
            var ca = _clamp(val, lo, hi)
            c_act[d] = ca
            var z = (ca - mu_d) / max(Float32(1.0e-4), sigma)
            lp += Float32(-0.5) * z * z - ls - _LOG_SQRT_2PI
        return (c_act^, lp)

    def select_hybrid_action(
        self,
        obs: List[Float32],
        mask: List[Bool],
        spec: ActionSpec,
        mut rng: UInt32,
        deterministic: Bool = False,
    ) -> Tuple[Int, List[Float32], Float32]:
        """Samples a joint discrete + continuous hybrid action and total log-prob."""
        var out_dim = max(1, self.policy.act_dim)
        var nd = max(1, min(spec.num_discrete, max(1, out_dim - 1)))
        var cdim = max(1, spec.continuous_dim if spec.continuous_dim > 0 else max(1, out_dim - nd))
        var p_obs = List[Float32](length=self.policy.obs_dim, fill=Float32(0.0))
        for i in range(min(self.policy.obs_dim, len(obs))):
            p_obs[i] = obs[i]
        var raw = List[Float32](length=out_dim, fill=Float32(0.0))
        self.policy.evaluate_into(p_obs, raw)
        var d_logits = List[Float32](length=nd, fill=Float32(0.0))
        for a in range(nd):
            d_logits[a] = raw[a]
        var probs = List[Float32](length=nd, fill=Float32(0.0))
        _masked_softmax_probs(d_logits, mask, nd, probs)
        var a_disc = 0
        if deterministic:
            var best_p = Float32(-1.0)
            for a in range(nd):
                if probs[a] > best_p:
                    best_p = probs[a]
                    a_disc = a
        else:
            a_disc = _sample_categorical(probs, nd, rng)
        var lp = log(max(Float32(1.0e-8), probs[a_disc]))
        var c_act = List[Float32](length=cdim, fill=Float32(0.0))
        for d in range(cdim):
            var mu_d = raw[nd + d] if (nd + d) < len(raw) else Float32(0.0)
            var ls = self.log_std[d] if d < len(self.log_std) else Float32(-0.4)
            var sigma = exp(ls)
            var val = mu_d if deterministic else (mu_d + sigma * _rand_normal(rng))
            var lo = spec.low[d] if d < len(spec.low) else Float32(-1.0)
            var hi = spec.high[d] if d < len(spec.high) else Float32(1.0)
            var ca = _clamp(val, lo, hi)
            c_act[d] = ca
            var z = (ca - mu_d) / max(Float32(1.0e-4), sigma)
            lp += Float32(-0.5) * z * z - ls - _LOG_SQRT_2PI
        return (a_disc, c_act^, lp)


struct VecMultiAgentBatch(Copyable, Movable):
    """Packed `[num_envs, num_agents]` observation, reward, done & mask batch for `VecMultiAgentEnv`."""

    var num_envs: Int
    var num_agents: Int
    var obs_dim: Int
    var obs: List[Float32]           # [num_envs * num_agents * obs_dim]
    var final_obs: List[Float32]     # [num_envs * num_agents * obs_dim] pre-reset obs for V(s_T) bootstrap (#088)
    var rewards: List[Float32]       # [num_envs * num_agents]
    var dones: List[Bool]            # [num_envs] terminated or truncated
    var terminateds: List[Bool]      # [num_envs] true terminal absorption
    var truncateds: List[Bool]       # [num_envs] time-limit truncation (bootstrap V(s_T))
    var active_agents: List[Int]     # [num_envs]
    var winners: List[Int]           # [num_envs]
    var masks: List[List[Bool]]      # [num_envs * num_agents]

    def __init__(out self, num_envs: Int, num_agents: Int, obs_dim: Int):
        self.num_envs = max(1, num_envs)
        self.num_agents = max(1, num_agents)
        self.obs_dim = max(1, obs_dim)
        var slots = self.num_envs * self.num_agents
        self.obs = List[Float32](length=slots * self.obs_dim, fill=Float32(0.0))
        self.final_obs = List[Float32](length=slots * self.obs_dim, fill=Float32(0.0))
        self.rewards = List[Float32](length=slots, fill=Float32(0.0))
        self.dones = List[Bool](length=self.num_envs, fill=False)
        self.terminateds = List[Bool](length=self.num_envs, fill=False)
        self.truncateds = List[Bool](length=self.num_envs, fill=False)
        self.active_agents = List[Int](length=self.num_envs, fill=0)
        self.winners = List[Int](length=self.num_envs, fill=-1)
        self.masks = List[List[Bool]](capacity=slots)
        for _ in range(slots):
            self.masks.append(List[Bool]())


@fieldwise_init
struct _VecMultiStepCtx[M: MultiAgentEnv](Copyable, Movable):
    var envs_addr: Int
    var mode: Int            # 0=joint, 1=aec, 2=continuous
    var n_agents: Int
    var int_acts_addr: Int   # [n_envs * n_agents] for joint, or [n_envs] for aec
    var agent_ids_addr: Int  # [n_envs] for aec / continuous
    var cont_acts_addr: Int  # [n_envs * cont_dim] for continuous
    var cont_dim: Int
    var out_addr: Int
    var final_obs_addr: Int
    var seeds_addr: Int
    var auto_reset: Bool


def _vec_multi_step_worker[M: MultiAgentEnv](ctx_addr: Int, i: Int):
    ref ctx = Pointer[_VecMultiStepCtx[M], origin=ImmAnyOrigin](unsafe_from_address=ctx_addr)[unsafe_offset=0]
    ref envs = Pointer[List[M], origin=MutAnyOrigin](unsafe_from_address=ctx.envs_addr)[unsafe_offset=0]
    ref out = Pointer[List[MultiAgentStepResult], origin=MutAnyOrigin](unsafe_from_address=ctx.out_addr)[unsafe_offset=0]
    ref final_obs = Pointer[List[List[List[Float32]]], origin=MutAnyOrigin](unsafe_from_address=ctx.final_obs_addr)[unsafe_offset=0]
    ref seeds = Pointer[List[UInt64], origin=MutAnyOrigin](unsafe_from_address=ctx.seeds_addr)[unsafe_offset=0]

    var res: MultiAgentStepResult
    if ctx.mode == 0:
        ref iacts = Pointer[List[Int], origin=ImmAnyOrigin](unsafe_from_address=ctx.int_acts_addr)[unsafe_offset=0]
        var a_vec = List[Int](capacity=ctx.n_agents)
        var base = i * ctx.n_agents
        for a in range(ctx.n_agents):
            a_vec.append(iacts[base + a] if (base + a) < len(iacts) else 0)
        res = envs[i].step_joint(a_vec)
    elif ctx.mode == 1:
        ref iacts = Pointer[List[Int], origin=ImmAnyOrigin](unsafe_from_address=ctx.int_acts_addr)[unsafe_offset=0]
        ref aids = Pointer[List[Int], origin=ImmAnyOrigin](unsafe_from_address=ctx.agent_ids_addr)[unsafe_offset=0]
        var ag = aids[i] if i < len(aids) else 0
        var act = iacts[i] if i < len(iacts) else 0
        res = envs[i].step_aec(ag, act)
    elif ctx.mode == 2:
        ref aids = Pointer[List[Int], origin=ImmAnyOrigin](unsafe_from_address=ctx.agent_ids_addr)[unsafe_offset=0]
        ref cacts = Pointer[List[Float32], origin=ImmAnyOrigin](unsafe_from_address=ctx.cont_acts_addr)[unsafe_offset=0]
        var ag = aids[i] if i < len(aids) else 0
        var cdim = max(1, ctx.cont_dim)
        var c_vec = List[Float32](capacity=cdim)
        var base = i * cdim
        for d in range(cdim):
            c_vec.append(cacts[base + d] if (base + d) < len(cacts) else Float32(0.0))
        res = envs[i].step_continuous(ag, c_vec)
    else:
        # Mode 3: Simultaneous joint hybrid (discrete + continuous) stepping across all agents
        ref iacts = Pointer[List[Int], origin=ImmAnyOrigin](unsafe_from_address=ctx.int_acts_addr)[unsafe_offset=0]
        ref cacts = Pointer[List[Float32], origin=ImmAnyOrigin](unsafe_from_address=ctx.cont_acts_addr)[unsafe_offset=0]
        var cdim = max(1, ctx.cont_dim)
        var d_vec = List[Int](capacity=ctx.n_agents)
        var c_vecs = List[List[Float32]](capacity=ctx.n_agents)
        var d_base = i * ctx.n_agents
        for a in range(ctx.n_agents):
            d_vec.append(iacts[d_base + a] if (d_base + a) < len(iacts) else 0)
            var cv = List[Float32](capacity=cdim)
            var c_base = (d_base + a) * cdim
            for d in range(cdim):
                cv.append(cacts[c_base + d] if (c_base + d) < len(cacts) else Float32(0.0))
            c_vecs.append(cv^)
        res = envs[i].step_hybrid(d_vec, c_vecs)

    final_obs[i] = res.observations.copy()
    if ctx.auto_reset and res.all_done():
        seeds[i] += UInt64(7919)
        var reset_r = envs[i].reset_multi(seeds[i])
        res.observations = reset_r.observations.copy()
        res.action_masks = reset_r.action_masks.copy()
        res.active_agent = reset_r.active_agent
    out[i] = res^


struct VecMultiAgentEnv[M: MultiAgentEnv](Movable):
    """`JobPool`-parallel vectorized multi-agent environment runner supporting joint,
    turn-based AEC, and continuous action stepping across `N` independent arenas (v7 #88)."""

    var envs: List[Self.M]
    var seeds: List[UInt64]
    var n_agents: Int
    var obs_dim: Int
    var total_steps: Int

    def __init__(out self, prototype: Self.M, num_envs: Int = 8, obs_dim: Int = 0):
        var n = max(1, num_envs)
        self.envs = List[Self.M](capacity=n)
        self.seeds = List[UInt64](capacity=n)
        for i in range(n):
            self.envs.append(prototype.copy())
            self.seeds.append(UInt64(1000 + i * 97))
        self.n_agents = max(1, self.envs[0].num_agents())
        var probe = self.envs[0].reset_multi(self.seeds[0])
        var det_obs = len(probe.observations[0]) if len(probe.observations) > 0 else 1
        self.obs_dim = obs_dim if obs_dim > 0 else max(1, det_obs)
        self.total_steps = 0

    def num_envs(self) -> Int:
        return len(self.envs)

    def action_spec(self, agent_id: Int = 0) -> ActionSpec:
        return self.envs[0].action_spec(agent_id)

    def _pack_results(
        self,
        results: List[MultiAgentStepResult],
        final_obs_list: List[List[List[Float32]]] = List[List[List[Float32]]](),
    ) -> VecMultiAgentBatch:
        var n = len(self.envs)
        var na = self.n_agents
        var batch = VecMultiAgentBatch(n, na, self.obs_dim)
        var has_final = len(final_obs_list) == n
        for i in range(n):
            ref r = results[i]
            var done_i = r.all_done()
            var any_term = False
            var any_trunc = False
            for a in range(min(na, len(r.terminated))):
                if r.terminated[a]:
                    any_term = True
            for a in range(min(na, len(r.truncated))):
                if r.truncated[a]:
                    any_trunc = True
            batch.dones[i] = done_i
            batch.terminateds[i] = done_i and any_term
            batch.truncateds[i] = done_i and any_trunc and (not any_term)
            batch.active_agents[i] = r.active_agent
            batch.winners[i] = r.winner
            for a in range(na):
                var slot = i * na + a
                if a < len(r.rewards):
                    batch.rewards[slot] = r.rewards[a]
                if a < len(r.observations):
                    var dst = slot * self.obs_dim
                    var lim = min(self.obs_dim, len(r.observations[a]))
                    for d in range(lim):
                        batch.obs[dst + d] = r.observations[a][d]
                if has_final and a < len(final_obs_list[i]):
                    var dst = slot * self.obs_dim
                    var lim = min(self.obs_dim, len(final_obs_list[i][a]))
                    for d in range(lim):
                        batch.final_obs[dst + d] = final_obs_list[i][a][d]
                elif a < len(r.observations):
                    var dst = slot * self.obs_dim
                    var lim = min(self.obs_dim, len(r.observations[a]))
                    for d in range(lim):
                        batch.final_obs[dst + d] = r.observations[a][d]
                if a < len(r.action_masks):
                    batch.masks[slot] = r.action_masks[a].copy()
        return batch^

    def reset_all(mut self, base_seed: UInt64 = 100) -> VecMultiAgentBatch:
        var n = len(self.envs)
        var results = List[MultiAgentStepResult](capacity=n)
        for i in range(n):
            self.seeds[i] = base_seed + UInt64(i * 97 + 13)
            results.append(self.envs[i].reset_multi(self.seeds[i]))
        return self._pack_results(results)

    def _run_batch(
        mut self,
        mode: Int,
        int_acts: List[Int],
        agent_ids: List[Int],
        cont_acts: List[Float32],
        cont_dim: Int,
        pool_address: Int,
        auto_reset: Bool,
    ) -> VecMultiAgentBatch:
        var n = len(self.envs)
        var results = List[MultiAgentStepResult](capacity=n)
        var final_obs_list = List[List[List[Float32]]](capacity=n)
        for _ in range(n):
            results.append(MultiAgentStepResult(self.n_agents))
            final_obs_list.append(List[List[Float32]]())
        var ctx = _VecMultiStepCtx[Self.M](
            Int(Pointer(to=self.envs)),
            mode,
            self.n_agents,
            Int(Pointer(to=int_acts)),
            Int(Pointer(to=agent_ids)),
            Int(Pointer(to=cont_acts)),
            cont_dim,
            Int(Pointer(to=results)),
            Int(Pointer(to=final_obs_list)),
            Int(Pointer(to=self.seeds)),
            auto_reset,
        )
        if pool_address != 0 and n >= 2:
            ref pool = Pointer[JobPool, origin=MutAnyOrigin](unsafe_from_address=pool_address)[unsafe_offset=0]
            run_parallel_ctx(pool, n, ctx, _vec_multi_step_worker[Self.M])
        else:
            for i in range(n):
                _vec_multi_step_worker[Self.M](Int(Pointer(to=ctx)), i)
        _ = len(int_acts)
        _ = len(agent_ids)
        _ = len(cont_acts)
        _ = len(final_obs_list)
        self.total_steps += n
        return self._pack_results(results, final_obs_list)

    def step_joint_batch(
        mut self,
        actions: List[Int],  # [num_envs * num_agents]
        pool_address: Int = 0,
        auto_reset: Bool = True,
    ) -> VecMultiAgentBatch:
        var empty_ids = List[Int]()
        var empty_c = List[Float32]()
        return self._run_batch(0, actions, empty_ids, empty_c, 0, pool_address, auto_reset)

    def step_aec_batch(
        mut self,
        agent_ids: List[Int],  # [num_envs]
        actions: List[Int],    # [num_envs]
        pool_address: Int = 0,
        auto_reset: Bool = True,
    ) -> VecMultiAgentBatch:
        var empty_c = List[Float32]()
        return self._run_batch(1, actions, agent_ids, empty_c, 0, pool_address, auto_reset)

    def step_continuous_batch(
        mut self,
        agent_ids: List[Int],       # [num_envs]
        action_vecs: List[Float32], # [num_envs * cont_dim]
        cont_dim: Int,
        pool_address: Int = 0,
        auto_reset: Bool = True,
    ) -> VecMultiAgentBatch:
        var empty_i = List[Int]()
        return self._run_batch(2, empty_i, agent_ids, action_vecs, cont_dim, pool_address, auto_reset)

    def step_hybrid_batch(
        mut self,
        discrete_actions: List[Int],      # [num_envs * num_agents]
        continuous_actions: List[Float32],# [num_envs * num_agents * cont_dim]
        cont_dim: Int,
        pool_address: Int = 0,
        auto_reset: Bool = True,
    ) -> VecMultiAgentBatch:
        """`JobPool`-parallel simultaneous joint hybrid (discrete + continuous) step across all envs."""
        var empty_ids = List[Int]()
        return self._run_batch(3, discrete_actions, empty_ids, continuous_actions, cont_dim, pool_address, auto_reset)


comptime _PPO_MAX_CHUNKS: Int = 8


@fieldwise_init
struct _BatchedPpoFwdCtx(Copyable, Movable):
    var actor_addr: Int
    var critic_addr: Int
    var mb_obs_addr: Int
    var mb_h0_a_addr: Int
    var mb_h1_a_addr: Int
    var mb_out_a_addr: Int
    var mb_h0_c_addr: Int
    var mb_h1_c_addr: Int
    var mb_val_c_addr: Int
    var mb_len: Int
    var n_chunks: Int


def _batched_ppo_fwd_worker(ctx_addr: Int, chunk_id: Int):
    """`JobPool` worker running batched `[m0..m1, dim]` actor + critic forward passes (`#088`)."""
    ref ctx = Pointer[_BatchedPpoFwdCtx, ImmAnyOrigin](unsafe_from_address=ctx_addr)[unsafe_offset=0]
    if chunk_id < 0 or chunk_id >= ctx.n_chunks:
        return
    var m0 = (chunk_id * ctx.mb_len) // ctx.n_chunks
    var m1 = ((chunk_id + 1) * ctx.mb_len) // ctx.n_chunks
    if m0 >= m1:
        return
    ref actor = Pointer[_Mlp3, ImmAnyOrigin](unsafe_from_address=ctx.actor_addr)[unsafe_offset=0]
    ref critic = Pointer[_Mlp3, ImmAnyOrigin](unsafe_from_address=ctx.critic_addr)[unsafe_offset=0]
    actor.forward_batch_range(ctx.mb_obs_addr, ctx.mb_h0_a_addr, ctx.mb_h1_a_addr, ctx.mb_out_a_addr, m0, m1)
    critic.forward_batch_range(ctx.mb_obs_addr, ctx.mb_h0_c_addr, ctx.mb_h1_c_addr, ctx.mb_val_c_addr, m0, m1)


@fieldwise_init
struct _BatchedPpoBwdCtx(Copyable, Movable):
    var actor_addr: Int
    var critic_addr: Int
    var mb_obs_addr: Int
    var mb_h0_a_addr: Int
    var mb_h1_a_addr: Int
    var mb_dout_a_addr: Int
    var mb_h0_c_addr: Int
    var mb_h1_c_addr: Int
    var mb_dval_c_addr: Int
    var chunk_ga_addr: Int
    var chunk_gc_addr: Int
    var chunk_dh1_addr: Int
    var chunk_dh0_addr: Int
    var actor_params: Int
    var critic_params: Int
    var hid_dim: Int
    var mb_len: Int
    var n_chunks: Int


def _zero_slice_simd8(base_addr: Int, count: Int):
    var p = Pointer[Float32, MutAnyOrigin](unsafe_from_address=base_addr)
    var z8 = SIMD[DType.float32, 8](0.0)
    var i = 0
    while i + 8 <= count:
        p.unsafe_offset(i).unsafe_store[width=8, alignment=1](z8)
        i += 8
    while i < count:
        p.unsafe_offset(i).unsafe_store(Float32(0.0))
        i += 1


def _accum_grad_simd8(mut dst: List[Float32], src: List[Float32], src_off: Int, count: Int):
    var dp = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(dst.unsafe_ptr()))
    var sp = Pointer[Float32, ImmAnyOrigin](unsafe_from_address=Int(src.unsafe_ptr())).unsafe_offset(src_off)
    var i = 0
    while i + 8 <= count:
        var v = dp.unsafe_offset(i).unsafe_load[width=8, alignment=1]() + sp.unsafe_offset(i).unsafe_load[width=8, alignment=1]()
        dp.unsafe_offset(i).unsafe_store[width=8, alignment=1](v)
        i += 8
    while i < count:
        dp.unsafe_offset(i).unsafe_store(dp.unsafe_offset(i).unsafe_load() + sp.unsafe_offset(i).unsafe_load())
        i += 1
    _ = len(dst); _ = len(src)


def _gather_obs_batch(
    obs_buf: List[Float32],
    perm: List[Int],
    mb_start: Int,
    mb_len: Int,
    obs_dim: Int,
    mut mb_obs: List[Float32],
):
    """Gathers shuffled minibatch observations into contiguous `[mb_len, obs_dim]` layout (`#088`)."""
    var sp_base = Pointer[Float32, ImmAnyOrigin](unsafe_from_address=Int(obs_buf.unsafe_ptr()))
    var dp_base = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(mb_obs.unsafe_ptr()))
    for m in range(mb_len):
        var idx = perm[mb_start + m]
        var sp = sp_base.unsafe_offset(idx * obs_dim)
        var dp = dp_base.unsafe_offset(m * obs_dim)
        var d = 0
        while d + 8 <= obs_dim:
            dp.unsafe_offset(d).unsafe_store[width=8, alignment=1](
                sp.unsafe_offset(d).unsafe_load[width=8, alignment=1]()
            )
            d += 8
        while d < obs_dim:
            dp.unsafe_offset(d).unsafe_store(sp.unsafe_offset(d).unsafe_load())
            d += 1
    _ = len(obs_buf); _ = len(mb_obs)


def _batched_ppo_bwd_worker(ctx_addr: Int, chunk_id: Int):
    """`JobPool` worker accumulating batched `[m0..m1, dim]` actor + critic gradients into
    per-chunk buffers for exact deterministic ordered reduction (`#088`)."""
    ref ctx = Pointer[_BatchedPpoBwdCtx, ImmAnyOrigin](unsafe_from_address=ctx_addr)[unsafe_offset=0]
    if chunk_id < 0 or chunk_id >= ctx.n_chunks:
        return
    var ga_addr = ctx.chunk_ga_addr + chunk_id * ctx.actor_params * 4
    var gc_addr = ctx.chunk_gc_addr + chunk_id * ctx.critic_params * 4
    _zero_slice_simd8(ga_addr, ctx.actor_params)
    _zero_slice_simd8(gc_addr, ctx.critic_params)
    var m0 = (chunk_id * ctx.mb_len) // ctx.n_chunks
    var m1 = ((chunk_id + 1) * ctx.mb_len) // ctx.n_chunks
    if m0 >= m1:
        return
    var dh1_addr = ctx.chunk_dh1_addr + chunk_id * ctx.hid_dim * 4
    var dh0_addr = ctx.chunk_dh0_addr + chunk_id * ctx.hid_dim * 4
    ref actor = Pointer[_Mlp3, ImmAnyOrigin](unsafe_from_address=ctx.actor_addr)[unsafe_offset=0]
    ref critic = Pointer[_Mlp3, ImmAnyOrigin](unsafe_from_address=ctx.critic_addr)[unsafe_offset=0]
    actor.backward_batch_range(
        ctx.mb_obs_addr, ctx.mb_h0_a_addr, ctx.mb_h1_a_addr, ctx.mb_dout_a_addr,
        ga_addr, dh1_addr, dh0_addr, m0, m1,
    )
    critic.backward_batch_range(
        ctx.mb_obs_addr, ctx.mb_h0_c_addr, ctx.mb_h1_c_addr, ctx.mb_dval_c_addr,
        gc_addr, dh1_addr, dh0_addr, m0, m1,
    )


struct VecPolicyTrainer(Movable):
    """Bridges `VecAgentEnv` and `VecMultiAgentEnv` / `MultiAgentEnv` onto `PpoAmpTrainer`
    for closed-loop Discrete (masked Categorical), Continuous (diagonal Gaussian), and
    Hybrid (`ActionSpec`) PPO training with GAE and Adam weight updates (v7 #88)."""

    var trainer: PpoAmpTrainer
    var action_spec: ActionSpec
    var log_std: List[Float32]
    var log_std_m: List[Float32]
    var log_std_v: List[Float32]
    var log_std_step: Int
    var gamma: Float32
    var gae_lambda: Float32
    var minibatch_size: Int
    var shuffle_rng: UInt64
    var total_env_steps: Int
    var updates_run: Int

    def __init__(
        out self,
        obs_dim: Int,
        act_dim: Int,
        hid_dim: Int = GYM_DEFAULT_HIDDEN,
        lr_actor: Float32 = 3.0e-3,
        lr_critic: Float32 = 5.0e-3,
        seed: UInt32 = 1337,
        action_spec: ActionSpec = ActionSpec.discrete(0),
        minibatch_size: Int = 32,
    ):
        var spec = action_spec.copy()
        var out_dim = max(1, act_dim)
        if spec.kind == ACTION_SPACE_DISCRETE and spec.num_discrete <= 1 and act_dim > 1:
            spec = ActionSpec.discrete(act_dim)
        elif spec.kind == ACTION_SPACE_CONTINUOUS:
            out_dim = max(1, spec.continuous_dim)
        elif spec.kind == ACTION_SPACE_HYBRID:
            out_dim = max(1, spec.num_discrete + spec.continuous_dim)
        self.trainer = PpoAmpTrainer(
            obs_dim=max(1, obs_dim),
            act_dim=out_dim,
            hid_dim=max(4, hid_dim),
            lr_actor=lr_actor,
            lr_critic=lr_critic,
            seed=seed,
        )
        var cdim = max(1, spec.continuous_dim if spec.continuous_dim > 0 else out_dim)
        self.action_spec = spec^
        self.log_std = List[Float32](length=cdim, fill=Float32(-0.4))
        self.log_std_m = List[Float32](length=cdim, fill=Float32(0.0))
        self.log_std_v = List[Float32](length=cdim, fill=Float32(0.0))
        self.log_std_step = 0
        self.gamma = Float32(0.99)
        self.gae_lambda = Float32(0.95)
        self.minibatch_size = max(4, minibatch_size)
        self.shuffle_rng = UInt64(seed) ^ UInt64(0x9E3779B97F4A7C15)
        self.total_env_steps = 0
        self.updates_run = 0

    def _shuffle_indices(mut self, mut perm: List[Int], n: Int):
        """Deterministic Fisher-Yates shuffle over `perm[0..n)` for PPO minibatch slicing (`#088`)."""
        if len(perm) != n:
            perm = List[Int](capacity=n)
            for i in range(n):
                perm.append(i)
        else:
            for i in range(n):
                perm[i] = i
        var i = n - 1
        while i > 0:
            self.shuffle_rng = self.shuffle_rng * UInt64(6364136223846793005) + UInt64(1442695040888963407)
            var j = Int((self.shuffle_rng >> UInt64(32)) % UInt64(i + 1))
            var tmp = perm[i]
            perm[i] = perm[j]
            perm[j] = tmp
            i -= 1

    @staticmethod
    def _zero_grad_simd8(mut g: List[Float32]):
        var n = len(g)
        var ptr = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(g.unsafe_ptr()))
        var z8 = SIMD[DType.float32, 8](0.0)
        var i = 0
        while i + 8 <= n:
            ptr.unsafe_offset(i).unsafe_store[width=8, alignment=1](z8)
            i += 8
        while i < n:
            g[i] = Float32(0.0)
            i += 1
        _ = len(g)

    def _adam_update_log_std(mut self, g_ls: List[Float32], lr: Float32):
        self.log_std_step += 1
        var b1p = Float32(1.0)
        var b2p = Float32(1.0)
        for _ in range(min(self.log_std_step, 500)):
            b1p *= Float32(0.9)
            b2p *= Float32(0.999)
        var ib1 = Float32(1.0) / max(Float32(1.0e-6), Float32(1.0) - b1p)
        var ib2 = Float32(1.0) / max(Float32(1.0e-6), Float32(1.0) - b2p)
        for k in range(min(len(self.log_std), len(g_ls))):
            var gk = _clamp(g_ls[k], Float32(-2.0), Float32(2.0))
            self.log_std_m[k] = Float32(0.9) * self.log_std_m[k] + Float32(0.1) * gk
            self.log_std_v[k] = Float32(0.999) * self.log_std_v[k] + Float32(0.001) * gk * gk
            var upd = lr * (self.log_std_m[k] * ib1) / (sqrt(self.log_std_v[k] * ib2) + Float32(1.0e-7))
            self.log_std[k] = _clamp(self.log_std[k] - upd, Float32(-2.5), Float32(0.8))

    def _compute_gae(
        self,
        rew_buf: List[Float32],
        val_buf: List[Float32],
        done_buf: List[Bool],
        n_steps: Int,
        n_envs: Int,
        mut adv: List[Float32],
        mut ret: List[Float32],
        last_vals: List[Float32] = List[Float32](),
        trunc_buf: List[Bool] = List[Bool](),
        boot_val_buf: List[Float32] = List[Float32](),
    ) -> Float32:
        """Generalized Advantage Estimation with exact `V(s_T)` bootstrapping on both rollout-horizon
        cutoffs and mid-rollout time-limit truncations, cleanly separated from true absorbing terminals (#088)."""
        var total_samples = n_steps * n_envs
        for e in range(n_envs):
            var gae = Float32(0.0)
            for t in range(n_steps - 1, -1, -1):
                var idx = t * n_envs + e
                var is_done = done_buf[idx]
                var is_trunc = trunc_buf[idx] if idx < len(trunc_buf) else False
                var boot_mask = Float32(1.0)
                var gae_mask = Float32(1.0)
                var next_v = Float32(0.0)
                if t + 1 < n_steps:
                    if not is_done:
                        next_v = val_buf[(t + 1) * n_envs + e]
                    elif is_trunc:
                        # Time-limit truncation: bootstrap V(s_T) while breaking GAE carry across reset
                        next_v = boot_val_buf[idx] if idx < len(boot_val_buf) else Float32(0.0)
                        gae_mask = Float32(0.0)
                    else:
                        boot_mask = Float32(0.0)
                        gae_mask = Float32(0.0)
                else:
                    # Rollout horizon boundary (t == n_steps - 1)
                    gae_mask = Float32(0.0)
                    if not is_done:
                        next_v = last_vals[e] if e < len(last_vals) else Float32(0.0)
                    elif is_trunc:
                        if idx < len(boot_val_buf):
                            next_v = boot_val_buf[idx]
                        elif e < len(last_vals):
                            next_v = last_vals[e]
                    else:
                        boot_mask = Float32(0.0)
                var delta = rew_buf[idx] + self.gamma * next_v * boot_mask - val_buf[idx]
                gae = delta + self.gamma * self.gae_lambda * gae_mask * gae
                adv[idx] = gae
                ret[idx] = gae + val_buf[idx]
        var mean_a = Float32(0.0)
        var mean_r = Float32(0.0)
        for i in range(total_samples):
            mean_a += adv[i]
            mean_r += rew_buf[i]
        var inv_n = Float32(1.0) / Float32(max(1, total_samples))
        mean_a *= inv_n
        mean_r *= inv_n
        var var_a = Float32(0.0)
        for i in range(total_samples):
            var d = adv[i] - mean_a
            var_a += d * d
        var inv_std = Float32(1.0) / max(Float32(1.0e-5), sqrt(var_a * inv_n))
        for i in range(total_samples):
            adv[i] = (adv[i] - mean_a) * inv_std
        return mean_r

    def _eval_critic_obs(
        self,
        src_obs: List[Float32],
        src_off: Int,
        src_dim: Int,
        mut x_tmp: List[Float32],
        mut h0: List[Float32],
        mut h1: List[Float32],
        mut v_out: List[Float32],
    ) -> Float32:
        var obs_dim = self.trainer.obs_dim
        var lim = min(obs_dim, src_dim)
        for d in range(obs_dim):
            x_tmp[d] = src_obs[src_off + d] if (d < lim and (src_off + d) < len(src_obs)) else Float32(0.0)
        var x_ptr = FP(unsafe_from_address=Int(x_tmp.unsafe_ptr()))
        self.trainer.critic.forward_into(x_ptr, h0, h1, v_out)
        _ = len(x_tmp)
        return v_out[0]

    def export_league_policy(self, name: String, frozen: Bool = True) -> LeaguePolicy:
        return LeaguePolicy(
            name,
            self.trainer.export_policy_component(),
            frozen=frozen,
            action_spec=self.action_spec,
            log_std=self.log_std,
        )

    def _dispatch_batched_fwd(
        self,
        mb_obs: List[Float32],
        mut mb_h0_a: List[Float32],
        mut mb_h1_a: List[Float32],
        mut mb_out_a: List[Float32],
        mut mb_h0_c: List[Float32],
        mut mb_h1_c: List[Float32],
        mut mb_val_c: List[Float32],
        mb_len: Int,
        pool_address: Int,
    ):
        """Runs parallel batched `[mb_len, dim]` actor + critic forward passes over `JobPool` (`#088`)."""
        var n_chunks = max(1, min(_PPO_MAX_CHUNKS, (mb_len + 3) // 4))
        var ctx = _BatchedPpoFwdCtx(
            Int(Pointer(to=self.trainer.actor)),
            Int(Pointer(to=self.trainer.critic)),
            Int(mb_obs.unsafe_ptr()),
            Int(mb_h0_a.unsafe_ptr()),
            Int(mb_h1_a.unsafe_ptr()),
            Int(mb_out_a.unsafe_ptr()),
            Int(mb_h0_c.unsafe_ptr()),
            Int(mb_h1_c.unsafe_ptr()),
            Int(mb_val_c.unsafe_ptr()),
            mb_len,
            n_chunks,
        )
        if pool_address != 0 and n_chunks >= 2:
            ref pool = Pointer[JobPool, MutAnyOrigin](unsafe_from_address=pool_address)[unsafe_offset=0]
            run_parallel_ctx(pool, n_chunks, ctx, _batched_ppo_fwd_worker)
        else:
            for c in range(n_chunks):
                _batched_ppo_fwd_worker(Int(Pointer(to=ctx)), c)
        _ = len(mb_obs); _ = len(mb_h0_a); _ = len(mb_h1_a); _ = len(mb_out_a)
        _ = len(mb_h0_c); _ = len(mb_h1_c); _ = len(mb_val_c)

    def _dispatch_batched_bwd_reduce(
        self,
        mb_obs: List[Float32],
        mb_h0_a: List[Float32],
        mb_h1_a: List[Float32],
        mb_dout_a: List[Float32],
        mb_h0_c: List[Float32],
        mb_h1_c: List[Float32],
        mb_dval_c: List[Float32],
        mut chunk_ga: List[Float32],
        mut chunk_gc: List[Float32],
        mut chunk_dh1: List[Float32],
        mut chunk_dh0: List[Float32],
        mut g_actor: List[Float32],
        mut g_critic: List[Float32],
        mb_len: Int,
        pool_address: Int,
    ):
        """Runs parallel batched `[mb_len, dim]` actor + critic backward passes across `JobPool`
        with exact deterministic ascending chunk gradient reduction (`#088`)."""
        var n_chunks = max(1, min(_PPO_MAX_CHUNKS, (mb_len + 3) // 4))
        var a_params = len(g_actor)
        var c_params = len(g_critic)
        var ctx = _BatchedPpoBwdCtx(
            Int(Pointer(to=self.trainer.actor)),
            Int(Pointer(to=self.trainer.critic)),
            Int(mb_obs.unsafe_ptr()),
            Int(mb_h0_a.unsafe_ptr()),
            Int(mb_h1_a.unsafe_ptr()),
            Int(mb_dout_a.unsafe_ptr()),
            Int(mb_h0_c.unsafe_ptr()),
            Int(mb_h1_c.unsafe_ptr()),
            Int(mb_dval_c.unsafe_ptr()),
            Int(chunk_ga.unsafe_ptr()),
            Int(chunk_gc.unsafe_ptr()),
            Int(chunk_dh1.unsafe_ptr()),
            Int(chunk_dh0.unsafe_ptr()),
            a_params,
            c_params,
            self.trainer.hid_dim,
            mb_len,
            n_chunks,
        )
        if pool_address != 0 and n_chunks >= 2:
            ref pool = Pointer[JobPool, MutAnyOrigin](unsafe_from_address=pool_address)[unsafe_offset=0]
            run_parallel_ctx(pool, n_chunks, ctx, _batched_ppo_bwd_worker)
        else:
            for c in range(n_chunks):
                _batched_ppo_bwd_worker(Int(Pointer(to=ctx)), c)
        # Strictly ascending chunk reduction preserves bit-for-bit determinism across thread counts
        for c in range(n_chunks):
            _accum_grad_simd8(g_actor, chunk_ga, c * a_params, a_params)
            _accum_grad_simd8(g_critic, chunk_gc, c * c_params, c_params)
        _ = len(mb_obs); _ = len(mb_h0_a); _ = len(mb_h1_a); _ = len(mb_dout_a)
        _ = len(mb_h0_c); _ = len(mb_h1_c); _ = len(mb_dval_c)
        _ = len(chunk_dh1); _ = len(chunk_dh0)

    def _ppo_update_discrete(
        mut self,
        obs_buf: List[Float32],
        mask_buf: List[List[Bool]],
        act_buf: List[Int],
        old_lp_buf: List[Float32],
        rew_buf: List[Float32],
        val_buf: List[Float32],
        done_buf: List[Bool],
        n_steps: Int,
        n_envs: Int,
        ppo_epochs: Int,
        last_vals: List[Float32] = List[Float32](),
        trunc_buf: List[Bool] = List[Bool](),
        boot_val_buf: List[Float32] = List[Float32](),
        pool_address: Int = 0,
    ) -> GymTrainMetrics:
        var obs_dim = self.trainer.obs_dim
        var act_dim = self.trainer.act_dim
        var hid_dim = self.trainer.hid_dim
        var total_samples = n_steps * n_envs
        var adv = List[Float32](length=total_samples, fill=Float32(0.0))
        var ret = List[Float32](length=total_samples, fill=Float32(0.0))
        var mean_r = self._compute_gae(
            rew_buf, val_buf, done_buf, n_steps, n_envs, adv, ret, last_vals, trunc_buf, boot_val_buf
        )
        var inv_n = Float32(1.0) / Float32(max(1, total_samples))

        var a_params = self.trainer.actor.total_params()
        var c_params = self.trainer.critic.total_params()
        var g_actor = List[Float32](length=a_params, fill=Float32(0.0))
        var g_critic = List[Float32](length=c_params, fill=Float32(0.0))
        var chunk_ga = List[Float32](length=_PPO_MAX_CHUNKS * a_params, fill=Float32(0.0))
        var chunk_gc = List[Float32](length=_PPO_MAX_CHUNKS * c_params, fill=Float32(0.0))
        var chunk_dh1 = List[Float32](length=_PPO_MAX_CHUNKS * hid_dim, fill=Float32(0.0))
        var chunk_dh0 = List[Float32](length=_PPO_MAX_CHUNKS * hid_dim, fill=Float32(0.0))

        var logits_tmp = List[Float32](length=act_dim, fill=Float32(0.0))
        var probs_tmp = List[Float32](length=act_dim, fill=Float32(0.0))

        var last_p_loss = Float32(0.0)
        var last_v_loss = Float32(0.0)
        var last_kl = Float32(0.0)
        var eps = self.trainer.clip_eps
        var ent_c = self.trainer.entropy_coef
        var n_ep = max(1, ppo_epochs)
        var mb_size = max(1, min(total_samples, self.minibatch_size))
        var perm = List[Int](capacity=total_samples)
        var mb_obs = List[Float32](length=mb_size * obs_dim, fill=Float32(0.0))
        var mb_new_lp = List[Float32](length=mb_size, fill=Float32(0.0))
        var mb_old_lp = List[Float32](length=mb_size, fill=Float32(0.0))
        var mb_adv = List[Float32](length=mb_size, fill=Float32(0.0))
        var mb_coeff = List[Float32](length=mb_size, fill=Float32(0.0))
        var mb_logits = List[Float32](length=mb_size * act_dim, fill=Float32(0.0))
        var mb_dlogits = List[Float32](length=mb_size * act_dim, fill=Float32(0.0))
        var mb_probs = List[Float32](length=mb_size * act_dim, fill=Float32(0.0))
        var mb_h0_a = List[Float32](length=mb_size * hid_dim, fill=Float32(0.0))
        var mb_h1_a = List[Float32](length=mb_size * hid_dim, fill=Float32(0.0))
        var mb_h0_c = List[Float32](length=mb_size * hid_dim, fill=Float32(0.0))
        var mb_h1_c = List[Float32](length=mb_size * hid_dim, fill=Float32(0.0))
        var mb_val_c = List[Float32](length=mb_size, fill=Float32(0.0))
        var mb_dval_c = List[Float32](length=mb_size, fill=Float32(0.0))

        for _ in range(n_ep):
            self._shuffle_indices(perm, total_samples)
            var p_loss_acc = Float32(0.0)
            var v_loss_acc = Float32(0.0)
            var kl_acc = Float32(0.0)
            var mb_start = 0
            while mb_start < total_samples:
                var mb_end = min(total_samples, mb_start + mb_size)
                var mb_len = mb_end - mb_start
                var inv_mb = Float32(1.0) / Float32(max(1, mb_len))
                Self._zero_grad_simd8(g_actor)
                Self._zero_grad_simd8(g_critic)

                # Phase 1: gather `[mb_len, obs_dim]` & run parallel batched actor + critic forward
                _gather_obs_batch(obs_buf, perm, mb_start, mb_len, obs_dim, mb_obs)
                self._dispatch_batched_fwd(
                    mb_obs, mb_h0_a, mb_h1_a, mb_logits, mb_h0_c, mb_h1_c, mb_val_c, mb_len, pool_address
                )
                for m in range(mb_len):
                    var idx = perm[mb_start + m]
                    for a in range(act_dim):
                        logits_tmp[a] = mb_logits[m * act_dim + a]
                    _masked_softmax_probs(logits_tmp, mask_buf[idx], act_dim, probs_tmp)
                    var a_taken = max(0, min(act_dim - 1, act_buf[idx]))
                    mb_new_lp[m] = log(max(Float32(1.0e-8), probs_tmp[a_taken]))
                    mb_old_lp[m] = old_lp_buf[idx]
                    mb_adv[m] = adv[idx]
                    for a in range(act_dim):
                        mb_probs[m * act_dim + a] = probs_tmp[a]

                # Phase 2: SIMD8 vectorized PPO ratio, clip, KL & policy coefficient over minibatch
                var eps_v = SIMD[DType.float32, 8](eps)
                var one_v = SIMD[DType.float32, 8](1.0)
                var zero_v = SIMD[DType.float32, 8](0.0)
                var neg10 = SIMD[DType.float32, 8](-10.0)
                var pos10 = SIMD[DType.float32, 8](10.0)
                var inv_v = SIMD[DType.float32, 8](inv_mb)
                var m = 0
                while m + 8 <= mb_len:
                    var nlp = mb_new_lp.unsafe_ptr().unsafe_offset(m).unsafe_load[width=8, alignment=1]()
                    var olp = mb_old_lp.unsafe_ptr().unsafe_offset(m).unsafe_load[width=8, alignment=1]()
                    var av = mb_adv.unsafe_ptr().unsafe_offset(m).unsafe_load[width=8, alignment=1]()
                    var kl_v = olp - nlp
                    kl_acc += abs(kl_v).reduce_add()
                    var diff_lp = min(pos10, max(neg10, nlp - olp))
                    var ratio_v = exp(diff_lp)
                    var r_clip_v = min(one_v + eps_v, max(one_v - eps_v, ratio_v))
                    var s1_v = ratio_v * av
                    var s2_v = r_clip_v * av
                    p_loss_acc += (-min(s1_v, s2_v)).reduce_add()
                    var clipped_hi = av.ge(zero_v) & ratio_v.gt(one_v + eps_v)
                    var clipped_lo = av.lt(zero_v) & ratio_v.lt(one_v - eps_v)
                    var coeff_v = (clipped_hi | clipped_lo).select(zero_v, -ratio_v * av * inv_v)
                    mb_coeff.unsafe_ptr().unsafe_offset(m).unsafe_store[width=8, alignment=1](coeff_v)
                    m += 8
                while m < mb_len:
                    var kl = mb_old_lp[m] - mb_new_lp[m]
                    kl_acc += abs(kl)
                    var ratio = exp(_clamp(mb_new_lp[m] - mb_old_lp[m], Float32(-10.0), Float32(10.0)))
                    var a_val = mb_adv[m]
                    var s1 = ratio * a_val
                    var r_clip = _clamp(ratio, Float32(1.0) - eps, Float32(1.0) + eps)
                    var s2 = r_clip * a_val
                    var clipped = (a_val >= Float32(0.0) and ratio > Float32(1.0) + eps) or (
                        a_val < Float32(0.0) and ratio < Float32(1.0) - eps
                    )
                    p_loss_acc += -min(s1, s2)
                    mb_coeff[m] = Float32(0.0) if clipped else (-ratio * a_val * inv_mb)
                    m += 1

                # Phase 3: build `[mb_len, act_dim]` & `[mb_len, 1]` gradients, then parallel batched backward + deterministic reduction
                for mi in range(mb_len):
                    var idx = perm[mb_start + mi]
                    var a_taken = max(0, min(act_dim - 1, act_buf[idx]))
                    var coeff = mb_coeff[mi]
                    for a in range(act_dim):
                        var one_hot = Float32(1.0) if a == a_taken else Float32(0.0)
                        var p_a = mb_probs[mi * act_dim + a]
                        var g_ent = Float32(0.0)
                        if p_a > Float32(1.0e-7):
                            g_ent = ent_c * inv_mb * p_a * (log(p_a) + Float32(1.0))
                        mb_dlogits[mi * act_dim + a] = coeff * (one_hot - p_a) + g_ent
                    var v_err = mb_val_c[mi] - ret[idx]
                    v_loss_acc += Float32(0.5) * v_err * v_err
                    mb_dval_c[mi] = v_err * inv_mb

                self._dispatch_batched_bwd_reduce(
                    mb_obs, mb_h0_a, mb_h1_a, mb_dlogits, mb_h0_c, mb_h1_c, mb_dval_c,
                    chunk_ga, chunk_gc, chunk_dh1, chunk_dh0, g_actor, g_critic, mb_len, pool_address,
                )
                self.trainer.actor.adam_update(g_actor, self.trainer.lr_actor)
                self.trainer.critic.adam_update(g_critic, self.trainer.lr_critic)
                mb_start = mb_end
            last_p_loss = p_loss_acc * inv_n
            last_v_loss = v_loss_acc * inv_n
            last_kl = kl_acc * inv_n

        self.trainer.iteration += 1
        self.updates_run += 1
        self.total_env_steps += total_samples
        return GymTrainMetrics(
            self.trainer.iteration,
            mean_r,
            Float32(0.0),
            last_p_loss,
            last_v_loss,
            Float32(0.0),
            last_kl,
            self.total_env_steps,
        )

    def _ppo_update_continuous(
        mut self,
        obs_buf: List[Float32],
        cont_act_buf: List[Float32],   # [total_samples * cont_dim]
        old_lp_buf: List[Float32],
        rew_buf: List[Float32],
        val_buf: List[Float32],
        done_buf: List[Bool],
        cont_dim: Int,
        n_steps: Int,
        n_envs: Int,
        ppo_epochs: Int,
        last_vals: List[Float32] = List[Float32](),
        trunc_buf: List[Bool] = List[Bool](),
        boot_val_buf: List[Float32] = List[Float32](),
        pool_address: Int = 0,
    ) -> GymTrainMetrics:
        """Parallel batched `[mb_len, dim]` diagonal Gaussian clipped PPO + GAE + Adam (`#088`)."""
        var obs_dim = self.trainer.obs_dim
        var out_dim = self.trainer.act_dim
        var cdim = max(1, min(cont_dim, out_dim))
        var hid_dim = self.trainer.hid_dim
        var total_samples = n_steps * n_envs
        var adv = List[Float32](length=total_samples, fill=Float32(0.0))
        var ret = List[Float32](length=total_samples, fill=Float32(0.0))
        var mean_r = self._compute_gae(
            rew_buf, val_buf, done_buf, n_steps, n_envs, adv, ret, last_vals, trunc_buf, boot_val_buf
        )
        var inv_n = Float32(1.0) / Float32(max(1, total_samples))

        var a_params = self.trainer.actor.total_params()
        var c_params = self.trainer.critic.total_params()
        var g_actor = List[Float32](length=a_params, fill=Float32(0.0))
        var g_critic = List[Float32](length=c_params, fill=Float32(0.0))
        var g_ls = List[Float32](length=len(self.log_std), fill=Float32(0.0))
        var chunk_ga = List[Float32](length=_PPO_MAX_CHUNKS * a_params, fill=Float32(0.0))
        var chunk_gc = List[Float32](length=_PPO_MAX_CHUNKS * c_params, fill=Float32(0.0))
        var chunk_dh1 = List[Float32](length=_PPO_MAX_CHUNKS * hid_dim, fill=Float32(0.0))
        var chunk_dh0 = List[Float32](length=_PPO_MAX_CHUNKS * hid_dim, fill=Float32(0.0))

        var last_p_loss = Float32(0.0)
        var last_v_loss = Float32(0.0)
        var last_kl = Float32(0.0)
        var eps = self.trainer.clip_eps
        var ent_c = self.trainer.entropy_coef
        var n_ep = max(1, ppo_epochs)
        var mb_size = max(1, min(total_samples, self.minibatch_size))
        var perm = List[Int](capacity=total_samples)
        var mb_obs = List[Float32](length=mb_size * obs_dim, fill=Float32(0.0))
        var mb_new_lp = List[Float32](length=mb_size, fill=Float32(0.0))
        var mb_old_lp = List[Float32](length=mb_size, fill=Float32(0.0))
        var mb_adv = List[Float32](length=mb_size, fill=Float32(0.0))
        var mb_coeff = List[Float32](length=mb_size, fill=Float32(0.0))
        var mb_mu = List[Float32](length=mb_size * out_dim, fill=Float32(0.0))
        var mb_dmu = List[Float32](length=mb_size * out_dim, fill=Float32(0.0))
        var mb_h0_a = List[Float32](length=mb_size * hid_dim, fill=Float32(0.0))
        var mb_h1_a = List[Float32](length=mb_size * hid_dim, fill=Float32(0.0))
        var mb_h0_c = List[Float32](length=mb_size * hid_dim, fill=Float32(0.0))
        var mb_h1_c = List[Float32](length=mb_size * hid_dim, fill=Float32(0.0))
        var mb_val_c = List[Float32](length=mb_size, fill=Float32(0.0))
        var mb_dval_c = List[Float32](length=mb_size, fill=Float32(0.0))

        for _ in range(n_ep):
            self._shuffle_indices(perm, total_samples)
            var p_loss_acc = Float32(0.0)
            var v_loss_acc = Float32(0.0)
            var kl_acc = Float32(0.0)
            var mb_start = 0
            while mb_start < total_samples:
                var mb_end = min(total_samples, mb_start + mb_size)
                var mb_len = mb_end - mb_start
                var inv_mb = Float32(1.0) / Float32(max(1, mb_len))
                Self._zero_grad_simd8(g_actor)
                Self._zero_grad_simd8(g_critic)
                Self._zero_grad_simd8(g_ls)

                _gather_obs_batch(obs_buf, perm, mb_start, mb_len, obs_dim, mb_obs)
                self._dispatch_batched_fwd(
                    mb_obs, mb_h0_a, mb_h1_a, mb_mu, mb_h0_c, mb_h1_c, mb_val_c, mb_len, pool_address
                )
                for m in range(mb_len):
                    var idx = perm[mb_start + m]
                    var new_lp = Float32(0.0)
                    for d in range(cdim):
                        var ls = self.log_std[d] if d < len(self.log_std) else Float32(-0.4)
                        var sigma = exp(ls)
                        var a_d = cont_act_buf[idx * cdim + d]
                        var z = (a_d - mb_mu[m * out_dim + d]) / max(Float32(1.0e-4), sigma)
                        new_lp += Float32(-0.5) * z * z - ls - _LOG_SQRT_2PI
                    mb_new_lp[m] = new_lp
                    mb_old_lp[m] = old_lp_buf[idx]
                    mb_adv[m] = adv[idx]

                var eps_v = SIMD[DType.float32, 8](eps)
                var one_v = SIMD[DType.float32, 8](1.0)
                var zero_v = SIMD[DType.float32, 8](0.0)
                var neg10 = SIMD[DType.float32, 8](-10.0)
                var pos10 = SIMD[DType.float32, 8](10.0)
                var inv_v = SIMD[DType.float32, 8](inv_mb)
                var m = 0
                while m + 8 <= mb_len:
                    var nlp = mb_new_lp.unsafe_ptr().unsafe_offset(m).unsafe_load[width=8, alignment=1]()
                    var olp = mb_old_lp.unsafe_ptr().unsafe_offset(m).unsafe_load[width=8, alignment=1]()
                    var av = mb_adv.unsafe_ptr().unsafe_offset(m).unsafe_load[width=8, alignment=1]()
                    kl_acc += abs(olp - nlp).reduce_add()
                    var ratio_v = exp(min(pos10, max(neg10, nlp - olp)))
                    var r_clip_v = min(one_v + eps_v, max(one_v - eps_v, ratio_v))
                    p_loss_acc += (-min(ratio_v * av, r_clip_v * av)).reduce_add()
                    var clipped_hi = av.ge(zero_v) & ratio_v.gt(one_v + eps_v)
                    var clipped_lo = av.lt(zero_v) & ratio_v.lt(one_v - eps_v)
                    var coeff_v = (clipped_hi | clipped_lo).select(zero_v, -ratio_v * av * inv_v)
                    mb_coeff.unsafe_ptr().unsafe_offset(m).unsafe_store[width=8, alignment=1](coeff_v)
                    m += 8
                while m < mb_len:
                    kl_acc += abs(mb_old_lp[m] - mb_new_lp[m])
                    var ratio = exp(_clamp(mb_new_lp[m] - mb_old_lp[m], Float32(-10.0), Float32(10.0)))
                    var a_val = mb_adv[m]
                    var s1 = ratio * a_val
                    var r_clip = _clamp(ratio, Float32(1.0) - eps, Float32(1.0) + eps)
                    var s2 = r_clip * a_val
                    var clipped = (a_val >= Float32(0.0) and ratio > Float32(1.0) + eps) or (
                        a_val < Float32(0.0) and ratio < Float32(1.0) - eps
                    )
                    p_loss_acc += -min(s1, s2)
                    mb_coeff[m] = Float32(0.0) if clipped else (-ratio * a_val * inv_mb)
                    m += 1

                for mi in range(mb_len):
                    var idx = perm[mb_start + mi]
                    var coeff = mb_coeff[mi]
                    var row_off = mi * out_dim
                    for d in range(out_dim):
                        mb_dmu[row_off + d] = Float32(0.0)
                    for d in range(cdim):
                        var ls = self.log_std[d] if d < len(self.log_std) else Float32(-0.4)
                        var sigma = exp(ls)
                        var inv_var = Float32(1.0) / max(Float32(1.0e-6), sigma * sigma)
                        var diff = cont_act_buf[idx * cdim + d] - mb_mu[row_off + d]
                        mb_dmu[row_off + d] = coeff * (diff * inv_var)
                        if d < len(g_ls):
                            g_ls[d] += coeff * (diff * diff * inv_var - Float32(1.0)) - ent_c * inv_mb
                    var v_err = mb_val_c[mi] - ret[idx]
                    v_loss_acc += Float32(0.5) * v_err * v_err
                    mb_dval_c[mi] = v_err * inv_mb

                self._dispatch_batched_bwd_reduce(
                    mb_obs, mb_h0_a, mb_h1_a, mb_dmu, mb_h0_c, mb_h1_c, mb_dval_c,
                    chunk_ga, chunk_gc, chunk_dh1, chunk_dh0, g_actor, g_critic, mb_len, pool_address,
                )
                self.trainer.actor.adam_update(g_actor, self.trainer.lr_actor)
                self.trainer.critic.adam_update(g_critic, self.trainer.lr_critic)
                self._adam_update_log_std(g_ls, self.trainer.lr_actor * Float32(0.5))
                mb_start = mb_end
            last_p_loss = p_loss_acc * inv_n
            last_v_loss = v_loss_acc * inv_n
            last_kl = kl_acc * inv_n

        self.trainer.iteration += 1
        self.updates_run += 1
        self.total_env_steps += total_samples
        return GymTrainMetrics(
            self.trainer.iteration,
            mean_r,
            Float32(0.0),
            last_p_loss,
            last_v_loss,
            Float32(0.0),
            last_kl,
            self.total_env_steps,
        )

    def _ppo_update_hybrid(
        mut self,
        obs_buf: List[Float32],
        mask_buf: List[List[Bool]],
        disc_act_buf: List[Int],
        cont_act_buf: List[Float32],
        old_lp_buf: List[Float32],
        rew_buf: List[Float32],
        val_buf: List[Float32],
        done_buf: List[Bool],
        n_disc: Int,
        cont_dim: Int,
        n_steps: Int,
        n_envs: Int,
        ppo_epochs: Int,
        last_vals: List[Float32] = List[Float32](),
        trunc_buf: List[Bool] = List[Bool](),
        boot_val_buf: List[Float32] = List[Float32](),
        pool_address: Int = 0,
    ) -> GymTrainMetrics:
        """Parallel batched `[mb_len, dim]` Hybrid (`ACTION_SPACE_HYBRID`) PPO update (`#088`)."""
        var obs_dim = self.trainer.obs_dim
        var out_dim = self.trainer.act_dim
        var nd = max(1, min(n_disc, out_dim))
        var cdim = max(1, min(cont_dim, max(1, out_dim - nd)))
        var hid_dim = self.trainer.hid_dim
        var total_samples = n_steps * n_envs
        var adv = List[Float32](length=total_samples, fill=Float32(0.0))
        var ret = List[Float32](length=total_samples, fill=Float32(0.0))
        var mean_r = self._compute_gae(
            rew_buf, val_buf, done_buf, n_steps, n_envs, adv, ret, last_vals, trunc_buf, boot_val_buf
        )
        var inv_n = Float32(1.0) / Float32(max(1, total_samples))

        var a_params = self.trainer.actor.total_params()
        var c_params = self.trainer.critic.total_params()
        var g_actor = List[Float32](length=a_params, fill=Float32(0.0))
        var g_critic = List[Float32](length=c_params, fill=Float32(0.0))
        var g_ls = List[Float32](length=len(self.log_std), fill=Float32(0.0))
        var chunk_ga = List[Float32](length=_PPO_MAX_CHUNKS * a_params, fill=Float32(0.0))
        var chunk_gc = List[Float32](length=_PPO_MAX_CHUNKS * c_params, fill=Float32(0.0))
        var chunk_dh1 = List[Float32](length=_PPO_MAX_CHUNKS * hid_dim, fill=Float32(0.0))
        var chunk_dh0 = List[Float32](length=_PPO_MAX_CHUNKS * hid_dim, fill=Float32(0.0))

        var disc_logits = List[Float32](length=nd, fill=Float32(0.0))
        var probs = List[Float32](length=nd, fill=Float32(0.0))

        var last_p_loss = Float32(0.0)
        var last_v_loss = Float32(0.0)
        var last_kl = Float32(0.0)
        var eps = self.trainer.clip_eps
        var ent_c = self.trainer.entropy_coef
        var n_ep = max(1, ppo_epochs)
        var mb_size = max(1, min(total_samples, self.minibatch_size))
        var perm = List[Int](capacity=total_samples)
        var mb_obs = List[Float32](length=mb_size * obs_dim, fill=Float32(0.0))
        var mb_new_lp = List[Float32](length=mb_size, fill=Float32(0.0))
        var mb_old_lp = List[Float32](length=mb_size, fill=Float32(0.0))
        var mb_adv = List[Float32](length=mb_size, fill=Float32(0.0))
        var mb_coeff = List[Float32](length=mb_size, fill=Float32(0.0))
        var mb_raw = List[Float32](length=mb_size * out_dim, fill=Float32(0.0))
        var mb_draw = List[Float32](length=mb_size * out_dim, fill=Float32(0.0))
        var mb_probs = List[Float32](length=mb_size * nd, fill=Float32(0.0))
        var mb_h0_a = List[Float32](length=mb_size * hid_dim, fill=Float32(0.0))
        var mb_h1_a = List[Float32](length=mb_size * hid_dim, fill=Float32(0.0))
        var mb_h0_c = List[Float32](length=mb_size * hid_dim, fill=Float32(0.0))
        var mb_h1_c = List[Float32](length=mb_size * hid_dim, fill=Float32(0.0))
        var mb_val_c = List[Float32](length=mb_size, fill=Float32(0.0))
        var mb_dval_c = List[Float32](length=mb_size, fill=Float32(0.0))

        for _ in range(n_ep):
            self._shuffle_indices(perm, total_samples)
            var p_loss_acc = Float32(0.0)
            var v_loss_acc = Float32(0.0)
            var kl_acc = Float32(0.0)
            var mb_start = 0
            while mb_start < total_samples:
                var mb_end = min(total_samples, mb_start + mb_size)
                var mb_len = mb_end - mb_start
                var inv_mb = Float32(1.0) / Float32(max(1, mb_len))
                Self._zero_grad_simd8(g_actor)
                Self._zero_grad_simd8(g_critic)
                Self._zero_grad_simd8(g_ls)

                _gather_obs_batch(obs_buf, perm, mb_start, mb_len, obs_dim, mb_obs)
                self._dispatch_batched_fwd(
                    mb_obs, mb_h0_a, mb_h1_a, mb_raw, mb_h0_c, mb_h1_c, mb_val_c, mb_len, pool_address
                )
                for m in range(mb_len):
                    var idx = perm[mb_start + m]
                    var row_off = m * out_dim
                    for a in range(nd):
                        disc_logits[a] = mb_raw[row_off + a]
                    _masked_softmax_probs(disc_logits, mask_buf[idx], nd, probs)
                    var a_taken = max(0, min(nd - 1, disc_act_buf[idx]))
                    var new_lp = log(max(Float32(1.0e-8), probs[a_taken]))
                    for d in range(cdim):
                        var mu_d = mb_raw[row_off + nd + d] if (nd + d) < out_dim else Float32(0.0)
                        var ls = self.log_std[d] if d < len(self.log_std) else Float32(-0.4)
                        var sigma = exp(ls)
                        var z = (cont_act_buf[idx * cdim + d] - mu_d) / max(Float32(1.0e-4), sigma)
                        new_lp += Float32(-0.5) * z * z - ls - _LOG_SQRT_2PI
                    mb_new_lp[m] = new_lp
                    mb_old_lp[m] = old_lp_buf[idx]
                    mb_adv[m] = adv[idx]
                    for a in range(nd):
                        mb_probs[m * nd + a] = probs[a]

                var eps_v = SIMD[DType.float32, 8](eps)
                var one_v = SIMD[DType.float32, 8](1.0)
                var zero_v = SIMD[DType.float32, 8](0.0)
                var neg10 = SIMD[DType.float32, 8](-10.0)
                var pos10 = SIMD[DType.float32, 8](10.0)
                var inv_v = SIMD[DType.float32, 8](inv_mb)
                var m = 0
                while m + 8 <= mb_len:
                    var nlp = mb_new_lp.unsafe_ptr().unsafe_offset(m).unsafe_load[width=8, alignment=1]()
                    var olp = mb_old_lp.unsafe_ptr().unsafe_offset(m).unsafe_load[width=8, alignment=1]()
                    var av = mb_adv.unsafe_ptr().unsafe_offset(m).unsafe_load[width=8, alignment=1]()
                    kl_acc += abs(olp - nlp).reduce_add()
                    var ratio_v = exp(min(pos10, max(neg10, nlp - olp)))
                    var r_clip_v = min(one_v + eps_v, max(one_v - eps_v, ratio_v))
                    p_loss_acc += (-min(ratio_v * av, r_clip_v * av)).reduce_add()
                    var clipped_hi = av.ge(zero_v) & ratio_v.gt(one_v + eps_v)
                    var clipped_lo = av.lt(zero_v) & ratio_v.lt(one_v - eps_v)
                    var coeff_v = (clipped_hi | clipped_lo).select(zero_v, -ratio_v * av * inv_v)
                    mb_coeff.unsafe_ptr().unsafe_offset(m).unsafe_store[width=8, alignment=1](coeff_v)
                    m += 8
                while m < mb_len:
                    kl_acc += abs(mb_old_lp[m] - mb_new_lp[m])
                    var ratio = exp(_clamp(mb_new_lp[m] - mb_old_lp[m], Float32(-10.0), Float32(10.0)))
                    var a_val = mb_adv[m]
                    var s1 = ratio * a_val
                    var r_clip = _clamp(ratio, Float32(1.0) - eps, Float32(1.0) + eps)
                    var s2 = r_clip * a_val
                    var clipped = (a_val >= Float32(0.0) and ratio > Float32(1.0) + eps) or (
                        a_val < Float32(0.0) and ratio < Float32(1.0) - eps
                    )
                    p_loss_acc += -min(s1, s2)
                    mb_coeff[m] = Float32(0.0) if clipped else (-ratio * a_val * inv_mb)
                    m += 1

                for mi in range(mb_len):
                    var idx = perm[mb_start + mi]
                    var a_taken = max(0, min(nd - 1, disc_act_buf[idx]))
                    var coeff = mb_coeff[mi]
                    var row_off = mi * out_dim
                    for k in range(out_dim):
                        mb_draw[row_off + k] = Float32(0.0)
                    for a in range(nd):
                        var one_hot = Float32(1.0) if a == a_taken else Float32(0.0)
                        var p_a = mb_probs[mi * nd + a]
                        var g_ent = Float32(0.0)
                        if p_a > Float32(1.0e-7):
                            g_ent = ent_c * inv_mb * p_a * (log(p_a) + Float32(1.0))
                        mb_draw[row_off + a] = coeff * (one_hot - p_a) + g_ent
                    for d in range(cdim):
                        if nd + d >= out_dim:
                            break
                        var ls = self.log_std[d] if d < len(self.log_std) else Float32(-0.4)
                        var sigma = exp(ls)
                        var inv_var = Float32(1.0) / max(Float32(1.0e-6), sigma * sigma)
                        var diff = cont_act_buf[idx * cdim + d] - mb_raw[row_off + nd + d]
                        mb_draw[row_off + nd + d] = coeff * (diff * inv_var)
                        if d < len(g_ls):
                            g_ls[d] += coeff * (diff * diff * inv_var - Float32(1.0)) - ent_c * inv_mb
                    var v_err = mb_val_c[mi] - ret[idx]
                    v_loss_acc += Float32(0.5) * v_err * v_err
                    mb_dval_c[mi] = v_err * inv_mb

                self._dispatch_batched_bwd_reduce(
                    mb_obs, mb_h0_a, mb_h1_a, mb_draw, mb_h0_c, mb_h1_c, mb_dval_c,
                    chunk_ga, chunk_gc, chunk_dh1, chunk_dh0, g_actor, g_critic, mb_len, pool_address,
                )
                self.trainer.actor.adam_update(g_actor, self.trainer.lr_actor)
                self.trainer.critic.adam_update(g_critic, self.trainer.lr_critic)
                self._adam_update_log_std(g_ls, self.trainer.lr_actor * Float32(0.5))
                mb_start = mb_end
            last_p_loss = p_loss_acc * inv_n
            last_v_loss = v_loss_acc * inv_n
            last_kl = kl_acc * inv_n

        self.trainer.iteration += 1
        self.updates_run += 1
        self.total_env_steps += total_samples
        return GymTrainMetrics(
            self.trainer.iteration,
            mean_r,
            Float32(0.0),
            last_p_loss,
            last_v_loss,
            Float32(0.0),
            last_kl,
            self.total_env_steps,
        )

    def train_iteration[E: AgentEnv](
        mut self,
        mut vec_env: VecAgentEnv[E],
        horizon: Int = 16,
        ppo_epochs: Int = 2,
        base_seed: UInt64 = 100,
        pool_address: Int = 0,
    ) -> GymTrainMetrics:
        """Runs a vectorized masked-Categorical PPO rollout & Adam update over `VecAgentEnv`."""
        var n_envs = vec_env.num_envs()
        var n_steps = max(2, horizon)
        var obs_dim = self.trainer.obs_dim
        var act_dim = self.trainer.act_dim
        var hid_dim = self.trainer.hid_dim
        var total = n_steps * n_envs

        var obs_buf = List[Float32](length=total * obs_dim, fill=Float32(0.0))
        var mask_buf = List[List[Bool]](capacity=total)
        var act_buf = List[Int](length=total, fill=0)
        var old_lp_buf = List[Float32](length=total, fill=Float32(0.0))
        var rew_buf = List[Float32](length=total, fill=Float32(0.0))
        var val_buf = List[Float32](length=total, fill=Float32(0.0))
        var done_buf = List[Bool](length=total, fill=False)
        var trunc_buf = List[Bool](length=total, fill=False)
        var boot_val_buf = List[Float32](length=total, fill=Float32(0.0))

        var batch = vec_env.reset_all(base_seed)
        var h0 = List[Float32](length=hid_dim, fill=Float32(0.0))
        var h1 = List[Float32](length=hid_dim, fill=Float32(0.0))
        var logits = List[Float32](length=act_dim, fill=Float32(0.0))
        var probs = List[Float32](length=act_dim, fill=Float32(0.0))
        var v_out = List[Float32](length=1, fill=Float32(0.0))
        var x_boot = List[Float32](length=obs_dim, fill=Float32(0.0))

        for t in range(n_steps):
            var step_acts = List[Int](capacity=n_envs)
            for e in range(n_envs):
                var idx = t * n_envs + e
                var dst_off = idx * obs_dim
                var src_off = e * vec_env.obs_dim
                var copy_n = min(obs_dim, vec_env.obs_dim)
                for d in range(copy_n):
                    obs_buf[dst_off + d] = batch.obs[src_off + d]
                var m_copy = batch.masks[e].copy()
                var x_ptr = FP(unsafe_from_address=Int(obs_buf.unsafe_ptr()) + dst_off * 4)
                self.trainer.actor.forward_into(x_ptr, h0, h1, logits)
                _masked_softmax_probs(logits, m_copy, act_dim, probs)
                var a = _sample_categorical(probs, act_dim, self.trainer.rng_state)
                act_buf[idx] = a
                old_lp_buf[idx] = log(max(Float32(1.0e-8), probs[a]))
                self.trainer.critic.forward_into(x_ptr, h0, h1, v_out)
                val_buf[idx] = v_out[0]
                mask_buf.append(m_copy^)
                step_acts.append(a)
            batch = vec_env.step_batch(step_acts, pool_address, auto_reset=True)
            for e in range(n_envs):
                var idx = t * n_envs + e
                rew_buf[idx] = batch.rewards[e]
                done_buf[idx] = batch.dones[e]
                trunc_buf[idx] = batch.truncateds[e]
                if batch.truncateds[e]:
                    boot_val_buf[idx] = self._eval_critic_obs(
                        batch.final_obs, e * vec_env.obs_dim, vec_env.obs_dim, x_boot, h0, h1, v_out
                    )

        var last_vals = List[Float32](length=n_envs, fill=Float32(0.0))
        for e in range(n_envs):
            var last_idx = (n_steps - 1) * n_envs + e
            if not done_buf[last_idx]:
                last_vals[e] = self._eval_critic_obs(
                    batch.obs, e * vec_env.obs_dim, vec_env.obs_dim, x_boot, h0, h1, v_out
                )

        return self._ppo_update_discrete(
            obs_buf, mask_buf, act_buf, old_lp_buf, rew_buf, val_buf, done_buf, n_steps, n_envs, ppo_epochs,
            last_vals, trunc_buf, boot_val_buf, pool_address,
        )

    def train_iteration_continuous[M: MultiAgentEnv](
        mut self,
        mut vec_env: VecMultiAgentEnv[M],
        agent_id: Int = 0,
        horizon: Int = 16,
        ppo_epochs: Int = 2,
        base_seed: UInt64 = 100,
        pool_address: Int = 0,
    ) -> GymTrainMetrics:
        """Runs a vectorized continuous diagonal-Gaussian PPO rollout & Adam update over `VecMultiAgentEnv`."""
        var n_envs = vec_env.num_envs()
        var n_steps = max(2, horizon)
        var obs_dim = self.trainer.obs_dim
        var spec = vec_env.action_spec(agent_id)
        var cdim = max(1, min(self.trainer.act_dim, spec.continuous_dim if spec.continuous_dim > 0 else self.trainer.act_dim))
        var hid_dim = self.trainer.hid_dim
        var total = n_steps * n_envs
        var ag = max(0, min(vec_env.n_agents - 1, agent_id))

        var obs_buf = List[Float32](length=total * obs_dim, fill=Float32(0.0))
        var act_buf = List[Float32](length=total * cdim, fill=Float32(0.0))
        var old_lp_buf = List[Float32](length=total, fill=Float32(0.0))
        var rew_buf = List[Float32](length=total, fill=Float32(0.0))
        var val_buf = List[Float32](length=total, fill=Float32(0.0))
        var done_buf = List[Bool](length=total, fill=False)
        var trunc_buf = List[Bool](length=total, fill=False)
        var boot_val_buf = List[Float32](length=total, fill=Float32(0.0))

        var batch = vec_env.reset_all(base_seed)
        var h0 = List[Float32](length=hid_dim, fill=Float32(0.0))
        var h1 = List[Float32](length=hid_dim, fill=Float32(0.0))
        var mu_out = List[Float32](length=self.trainer.act_dim, fill=Float32(0.0))
        var v_out = List[Float32](length=1, fill=Float32(0.0))
        var x_boot = List[Float32](length=obs_dim, fill=Float32(0.0))
        var agent_ids = List[Int](length=n_envs, fill=ag)

        for t in range(n_steps):
            var step_c = List[Float32](length=n_envs * cdim, fill=Float32(0.0))
            for e in range(n_envs):
                var idx = t * n_envs + e
                var dst_off = idx * obs_dim
                var src_slot = e * vec_env.n_agents + ag
                var src_off = src_slot * vec_env.obs_dim
                for d in range(min(obs_dim, vec_env.obs_dim)):
                    obs_buf[dst_off + d] = batch.obs[src_off + d]
                var x_ptr = FP(unsafe_from_address=Int(obs_buf.unsafe_ptr()) + dst_off * 4)
                self.trainer.actor.forward_into(x_ptr, h0, h1, mu_out)
                var lp = Float32(0.0)
                for d in range(cdim):
                    var ls = self.log_std[d] if d < len(self.log_std) else Float32(-0.4)
                    var sigma = exp(ls)
                    var z = _rand_normal(self.trainer.rng_state)
                    var raw_a = mu_out[d] + sigma * z
                    var lo = spec.low[d] if d < len(spec.low) else Float32(-1.0)
                    var hi = spec.high[d] if d < len(spec.high) else Float32(1.0)
                    var clamped_a = _clamp(raw_a, lo, hi)
                    act_buf[idx * cdim + d] = clamped_a
                    step_c[e * cdim + d] = clamped_a
                    var z_eff = (clamped_a - mu_out[d]) / max(Float32(1.0e-4), sigma)
                    lp += Float32(-0.5) * z_eff * z_eff - ls - _LOG_SQRT_2PI
                old_lp_buf[idx] = lp
                self.trainer.critic.forward_into(x_ptr, h0, h1, v_out)
                val_buf[idx] = v_out[0]
            batch = vec_env.step_continuous_batch(agent_ids, step_c, cdim, pool_address, auto_reset=True)
            for e in range(n_envs):
                var idx = t * n_envs + e
                rew_buf[idx] = batch.rewards[e * vec_env.n_agents + ag]
                done_buf[idx] = batch.dones[e]
                trunc_buf[idx] = batch.truncateds[e]
                if batch.truncateds[e]:
                    var f_off = (e * vec_env.n_agents + ag) * vec_env.obs_dim
                    boot_val_buf[idx] = self._eval_critic_obs(
                        batch.final_obs, f_off, vec_env.obs_dim, x_boot, h0, h1, v_out
                    )

        var last_vals = List[Float32](length=n_envs, fill=Float32(0.0))
        for e in range(n_envs):
            var last_idx = (n_steps - 1) * n_envs + e
            if not done_buf[last_idx]:
                var f_off = (e * vec_env.n_agents + ag) * vec_env.obs_dim
                last_vals[e] = self._eval_critic_obs(
                    batch.obs, f_off, vec_env.obs_dim, x_boot, h0, h1, v_out
                )

        return self._ppo_update_continuous(
            obs_buf, act_buf, old_lp_buf, rew_buf, val_buf, done_buf, cdim, n_steps, n_envs, ppo_epochs,
            last_vals, trunc_buf, boot_val_buf, pool_address,
        )

    def train_iteration_hybrid[M: MultiAgentEnv](
        mut self,
        mut vec_env: VecMultiAgentEnv[M],
        agent_id: Int = 0,
        horizon: Int = 16,
        ppo_epochs: Int = 2,
        base_seed: UInt64 = 100,
        pool_address: Int = 0,
    ) -> GymTrainMetrics:
        """Runs a vectorized `ActionSpec`-dispatched rollout over `VecMultiAgentEnv`:
        - `ACTION_SPACE_HYBRID`: simultaneous `step_hybrid_batch` + joint masked-Categorical + Gaussian PPO.
        - `ACTION_SPACE_CONTINUOUS`: `step_continuous_batch` + diagonal-Gaussian PPO.
        - `ACTION_SPACE_DISCRETE`: `step_joint_batch` + masked-Categorical PPO."""
        var spec = vec_env.action_spec(agent_id)
        var effective_kind = self.action_spec.kind if self.action_spec.kind != ACTION_SPACE_DISCRETE else spec.kind
        if effective_kind == ACTION_SPACE_CONTINUOUS:
            return self.train_iteration_continuous(vec_env, agent_id, horizon, ppo_epochs, base_seed, pool_address)

        var n_envs = vec_env.num_envs()
        var n_steps = max(2, horizon)
        var obs_dim = self.trainer.obs_dim
        var nd = max(1, min(spec.num_discrete, max(1, self.trainer.act_dim - 1)))
        var cdim = max(1, min(spec.continuous_dim if spec.continuous_dim > 0 else 1, max(1, self.trainer.act_dim - nd)))
        var hid_dim = self.trainer.hid_dim
        var total = n_steps * n_envs
        var ag = max(0, min(vec_env.n_agents - 1, agent_id))
        var na = vec_env.n_agents

        var obs_buf = List[Float32](length=total * obs_dim, fill=Float32(0.0))
        var mask_buf = List[List[Bool]](capacity=total)
        var disc_buf = List[Int](length=total, fill=0)
        var cont_buf = List[Float32](length=total * cdim, fill=Float32(0.0))
        var old_lp_buf = List[Float32](length=total, fill=Float32(0.0))
        var rew_buf = List[Float32](length=total, fill=Float32(0.0))
        var val_buf = List[Float32](length=total, fill=Float32(0.0))
        var done_buf = List[Bool](length=total, fill=False)
        var trunc_buf = List[Bool](length=total, fill=False)
        var boot_val_buf = List[Float32](length=total, fill=Float32(0.0))

        var batch = vec_env.reset_all(base_seed)
        var h0 = List[Float32](length=hid_dim, fill=Float32(0.0))
        var h1 = List[Float32](length=hid_dim, fill=Float32(0.0))
        var raw_out = List[Float32](length=self.trainer.act_dim, fill=Float32(0.0))
        var d_logits = List[Float32](length=nd, fill=Float32(0.0))
        var probs = List[Float32](length=nd, fill=Float32(0.0))
        var v_out = List[Float32](length=1, fill=Float32(0.0))
        var x_boot = List[Float32](length=obs_dim, fill=Float32(0.0))

        for t in range(n_steps):
            var step_joint = List[Int](length=n_envs * na, fill=0)
            var step_cont_all = List[Float32](length=n_envs * na * cdim, fill=Float32(0.0))
            for e in range(n_envs):
                var idx = t * n_envs + e
                var dst_off = idx * obs_dim
                var src_slot = e * na + ag
                var src_off = src_slot * vec_env.obs_dim
                for d in range(min(obs_dim, vec_env.obs_dim)):
                    obs_buf[dst_off + d] = batch.obs[src_off + d]
                var m_copy = batch.masks[src_slot].copy()
                var x_ptr = FP(unsafe_from_address=Int(obs_buf.unsafe_ptr()) + dst_off * 4)
                self.trainer.actor.forward_into(x_ptr, h0, h1, raw_out)
                for a in range(nd):
                    d_logits[a] = raw_out[a]
                _masked_softmax_probs(d_logits, m_copy, nd, probs)
                var a_disc = _sample_categorical(probs, nd, self.trainer.rng_state)
                var lp = log(max(Float32(1.0e-8), probs[a_disc]))
                for d in range(cdim):
                    var mu_d = raw_out[nd + d] if (nd + d) < len(raw_out) else Float32(0.0)
                    var ls = self.log_std[d] if d < len(self.log_std) else Float32(-0.4)
                    var sigma = exp(ls)
                    var raw_a = mu_d + sigma * _rand_normal(self.trainer.rng_state)
                    var lo = spec.low[d] if d < len(spec.low) else Float32(-1.0)
                    var hi = spec.high[d] if d < len(spec.high) else Float32(1.0)
                    var ca = _clamp(raw_a, lo, hi)
                    cont_buf[idx * cdim + d] = ca
                    step_cont_all[(e * na + ag) * cdim + d] = ca
                    var z_eff = (ca - mu_d) / max(Float32(1.0e-4), sigma)
                    lp += Float32(-0.5) * z_eff * z_eff - ls - _LOG_SQRT_2PI
                disc_buf[idx] = a_disc
                old_lp_buf[idx] = lp
                self.trainer.critic.forward_into(x_ptr, h0, h1, v_out)
                val_buf[idx] = v_out[0]
                mask_buf.append(m_copy^)
                for a_i in range(na):
                    if a_i == ag:
                        step_joint[e * na + a_i] = a_disc
                    else:
                        step_joint[e * na + a_i] = (t + e + a_i) % nd
                        for d in range(cdim):
                            var lo = spec.low[d] if d < len(spec.low) else Float32(-1.0)
                            var hi = spec.high[d] if d < len(spec.high) else Float32(1.0)
                            step_cont_all[(e * na + a_i) * cdim + d] = Float32(0.5) * (lo + hi)
            # Simultaneous joint hybrid stepping on EVERY tick via `step_hybrid_batch`
            batch = vec_env.step_hybrid_batch(step_joint, step_cont_all, cdim, pool_address, auto_reset=True)
            for e in range(n_envs):
                var idx = t * n_envs + e
                rew_buf[idx] = batch.rewards[e * na + ag]
                done_buf[idx] = batch.dones[e]
                trunc_buf[idx] = batch.truncateds[e]
                if batch.truncateds[e]:
                    var f_off = (e * na + ag) * vec_env.obs_dim
                    boot_val_buf[idx] = self._eval_critic_obs(
                        batch.final_obs, f_off, vec_env.obs_dim, x_boot, h0, h1, v_out
                    )

        var last_vals = List[Float32](length=n_envs, fill=Float32(0.0))
        for e in range(n_envs):
            var last_idx = (n_steps - 1) * n_envs + e
            if not done_buf[last_idx]:
                var f_off = (e * na + ag) * vec_env.obs_dim
                last_vals[e] = self._eval_critic_obs(
                    batch.obs, f_off, vec_env.obs_dim, x_boot, h0, h1, v_out
                )

        return self._ppo_update_hybrid(
            obs_buf, mask_buf, disc_buf, cont_buf, old_lp_buf, rew_buf, val_buf, done_buf,
            nd, cdim, n_steps, n_envs, ppo_epochs,
            last_vals, trunc_buf, boot_val_buf, pool_address,
        )


struct LeaguePolicyBridge(Movable):
    """Closed-loop neural self-play league connecting `SelfPlayLeague` Elo/Glicko-1 matchmaking
    with frozen/active `LeaguePolicy` snapshots trained by `VecPolicyTrainer` (`PpoAmpTrainer`)."""

    var league: SelfPlayLeague
    var policies: List[LeaguePolicy]
    var rng_state: UInt32

    def __init__(out self, seed: UInt64 = 2026):
        self.league = SelfPlayLeague(seed)
        self.policies = List[LeaguePolicy]()
        self.rng_state = UInt32((seed ^ UInt64(0x5E1F91A7)) & UInt64(0xFFFFFFFF))
        if self.rng_state == 0:
            self.rng_state = UInt32(0x12345678)

    def register_policy(mut self, var lp: LeaguePolicy, initial_elo: Float64 = 1200.0) -> Int:
        var idx = self.league.register_player(lp.name, len(self.policies), initial_elo)
        lp.elo_index = idx
        self.policies.append(lp^)
        return idx

    def snapshot_from_trainer(
        mut self, name: String, trainer: VecPolicyTrainer, initial_elo: Float64 = 1200.0
    ) -> Int:
        return self.register_policy(trainer.export_league_policy(name, frozen=True), initial_elo)

    def run_neural_self_play[M: MultiAgentEnv](
        mut self,
        mut env: M,
        mut focal_trainer: VecPolicyTrainer,
        focal_idx: Int,
        rounds: Int = 4,
        max_steps: Int = 48,
        ppo_epochs: Int = 2,
        base_seed: UInt64 = 8000,
        randomize_seating: Bool = True,
        use_aec: Bool = False,
        snapshot_every_rounds: Int = 0,
    ) -> GymTrainMetrics:
        """Executes closed-loop neural self-play rounds in `MultiAgentEnv`: pits `focal_trainer`
        against Elo-matched `LeaguePolicy` snapshots with randomized seat assignment, optional
        turn-based AEC stepping, strict per-round GAE truncation boundaries, and optional
        periodic frozen opponent snapshotting (v7 #88)."""
        var n_pol = len(self.policies)
        if n_pol < 2 or focal_idx < 0 or focal_idx >= n_pol:
            return GymTrainMetrics(0, Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0), 0)

        var obs_dim = focal_trainer.trainer.obs_dim
        var act_dim = focal_trainer.trainer.act_dim
        var hid_dim = focal_trainer.trainer.hid_dim
        var obs_buf = List[Float32]()
        var mask_buf = List[List[Bool]]()
        var act_buf = List[Int]()
        var old_lp_buf = List[Float32]()
        var rew_buf = List[Float32]()
        var val_buf = List[Float32]()
        var done_buf = List[Bool]()
        var trunc_buf = List[Bool]()
        var boot_val_buf = List[Float32]()

        var h0 = List[Float32](length=hid_dim, fill=Float32(0.0))
        var h1 = List[Float32](length=hid_dim, fill=Float32(0.0))
        var logits = List[Float32](length=act_dim, fill=Float32(0.0))
        var probs = List[Float32](length=act_dim, fill=Float32(0.0))
        var v_out = List[Float32](length=1, fill=Float32(0.0))
        var x_tmp = List[Float32](length=obs_dim, fill=Float32(0.0))

        for r_i in range(max(1, rounds)):
            var pair = self.league.select_matchmaking_pair(focal_idx)
            var opp_idx = pair[1] if pair[0] == focal_idx else pair[0]
            var focal_seat = (r_i % 2) if randomize_seating else 0
            var opp_seat = 1 - focal_seat
            var st = env.reset_multi(base_seed + UInt64(r_i * 67 + 11))
            var round_start_len = len(done_buf)

            if use_aec:
                for step_k in range(max(1, max_steps)):
                    if st.all_done():
                        break
                    var active = st.active_agent if (st.active_agent == 0 or st.active_agent == 1) else (step_k % 2)
                    if active == focal_seat:
                        for d in range(obs_dim):
                            x_tmp[d] = st.observations[focal_seat][d] if d < len(st.observations[focal_seat]) else Float32(0.0)
                            obs_buf.append(x_tmp[d])
                        var mf = st.action_masks[focal_seat].copy()
                        var x_ptr = FP(unsafe_from_address=Int(x_tmp.unsafe_ptr()))
                        focal_trainer.trainer.actor.forward_into(x_ptr, h0, h1, logits)
                        _masked_softmax_probs(logits, mf, act_dim, probs)
                        var af = _sample_categorical(probs, act_dim, focal_trainer.trainer.rng_state)
                        var lpf = log(max(Float32(1.0e-8), probs[af]))
                        focal_trainer.trainer.critic.forward_into(x_ptr, h0, h1, v_out)
                        st = env.step_aec(focal_seat, af)
                        mask_buf.append(mf^)
                        act_buf.append(af)
                        old_lp_buf.append(lpf)
                        rew_buf.append(st.rewards[focal_seat] if focal_seat < len(st.rewards) else Float32(0.0))
                        val_buf.append(v_out[0])
                        done_buf.append(st.all_done())
                        var f_term = focal_seat < len(st.terminated) and st.terminated[focal_seat]
                        var f_trunc = st.all_done() and (not f_term)
                        trunc_buf.append(f_trunc)
                        if f_trunc and focal_seat < len(st.observations):
                            boot_val_buf.append(
                                focal_trainer._eval_critic_obs(
                                    st.observations[focal_seat], 0, len(st.observations[focal_seat]), x_tmp, h0, h1, v_out
                                )
                            )
                        else:
                            boot_val_buf.append(Float32(0.0))
                    else:
                        var opp_res = self.policies[opp_idx].select_action(
                            st.observations[opp_seat], st.action_masks[opp_seat], self.rng_state, deterministic=False
                        )
                        st = env.step_aec(opp_seat, opp_res[0])
                        # Attribute opponent-turn damage/reward to focal's last transition
                        if len(rew_buf) > round_start_len and focal_seat < len(st.rewards):
                            rew_buf[len(rew_buf) - 1] += st.rewards[focal_seat]
            else:
                for _ in range(max(1, max_steps)):
                    if st.all_done():
                        break
                    for d in range(obs_dim):
                        x_tmp[d] = st.observations[focal_seat][d] if d < len(st.observations[focal_seat]) else Float32(0.0)
                        obs_buf.append(x_tmp[d])
                    var mf = st.action_masks[focal_seat].copy()
                    var x_ptr = FP(unsafe_from_address=Int(x_tmp.unsafe_ptr()))
                    focal_trainer.trainer.actor.forward_into(x_ptr, h0, h1, logits)
                    _masked_softmax_probs(logits, mf, act_dim, probs)
                    var af = _sample_categorical(probs, act_dim, focal_trainer.trainer.rng_state)
                    var lpf = log(max(Float32(1.0e-8), probs[af]))
                    focal_trainer.trainer.critic.forward_into(x_ptr, h0, h1, v_out)
                    var opp_res = self.policies[opp_idx].select_action(
                        st.observations[opp_seat], st.action_masks[opp_seat], self.rng_state, deterministic=False
                    )
                    var ao = opp_res[0]
                    var acts: List[Int] = [af, ao] if focal_seat == 0 else [ao, af]
                    st = env.step_joint(acts)
                    mask_buf.append(mf^)
                    act_buf.append(af)
                    old_lp_buf.append(lpf)
                    rew_buf.append(st.rewards[focal_seat] if focal_seat < len(st.rewards) else Float32(0.0))
                    val_buf.append(v_out[0])
                    done_buf.append(st.all_done())
                    var f_term = focal_seat < len(st.terminated) and st.terminated[focal_seat]
                    var f_trunc = st.all_done() and (not f_term)
                    trunc_buf.append(f_trunc)
                    if f_trunc and focal_seat < len(st.observations):
                        boot_val_buf.append(
                            focal_trainer._eval_critic_obs(
                                st.observations[focal_seat], 0, len(st.observations[focal_seat]), x_tmp, h0, h1, v_out
                            )
                        )
                    else:
                        boot_val_buf.append(Float32(0.0))

            # Enforce strict episode boundary on round truncation while bootstrapping V(s_T) (#088)
            if len(done_buf) > round_start_len:
                var last_i = len(done_buf) - 1
                if not done_buf[last_i]:
                    done_buf[last_i] = True
                    trunc_buf[last_i] = True
                    if focal_seat < len(st.observations):
                        boot_val_buf[last_i] = focal_trainer._eval_critic_obs(
                            st.observations[focal_seat], 0, len(st.observations[focal_seat]), x_tmp, h0, h1, v_out
                        )

            var sc_focal = 0.5
            if st.winner == focal_seat:
                sc_focal = 1.0
            elif st.winner == opp_seat:
                sc_focal = 0.0
            self.league.record_match(focal_idx, opp_idx, sc_focal)

            if snapshot_every_rounds > 0 and ((r_i + 1) % snapshot_every_rounds == 0):
                var snap_name = self.policies[focal_idx].name + "_snap_" + String(len(self.policies))
                _ = self.snapshot_from_trainer(snap_name, focal_trainer, initial_elo=1200.0)

        var n_samples = len(act_buf)
        if n_samples == 0:
            return GymTrainMetrics(0, Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0), 0)
        var empty_last = List[Float32]()
        var metrics = focal_trainer._ppo_update_discrete(
            obs_buf, mask_buf, act_buf, old_lp_buf, rew_buf, val_buf, done_buf, n_samples, 1, ppo_epochs,
            empty_last, trunc_buf, boot_val_buf,
        )
        # Keep the league entry for focal_idx synchronized with updated actor weights
        self.policies[focal_idx].policy = focal_trainer.trainer.export_policy_component()
        return metrics

    def run_neural_self_play_batch[M: MultiAgentEnv](
        mut self,
        mut venv: VecMultiAgentEnv[M],
        mut focal_trainer: VecPolicyTrainer,
        focal_idx: Int,
        n_steps: Int = 24,
        ppo_epochs: Int = 2,
        pool_address: Int = 0,
        base_seed: UInt64 = 9000,
        randomize_seating: Bool = True,
        snapshot_every_batches: Int = 0,
    ) -> GymTrainMetrics:
        """Multi-env vectorized neural self-play across all `venv.num_envs()` arenas in parallel
        via `ActionSpec`-dispatched `step_joint_batch` (discrete) or `step_hybrid_batch`
        (continuous / hybrid) + `JobPool`, with per-env Elo matchmaking and PPO updates."""
        var n_pol = len(self.policies)
        var n_envs = venv.num_envs()
        if n_pol < 2 or focal_idx < 0 or focal_idx >= n_pol or n_envs <= 0:
            return GymTrainMetrics(0, Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0), 0)

        var obs_dim = focal_trainer.trainer.obs_dim
        var act_dim = focal_trainer.trainer.act_dim
        var hid_dim = focal_trainer.trainer.hid_dim
        var steps = max(1, n_steps)
        var na = venv.n_agents
        var env_spec = venv.action_spec(0)
        var eff_kind = focal_trainer.action_spec.kind
        var use_spec = focal_trainer.action_spec.copy()
        if eff_kind == ACTION_SPACE_DISCRETE and env_spec.kind != ACTION_SPACE_DISCRETE:
            if (
                (env_spec.kind == ACTION_SPACE_HYBRID and act_dim >= env_spec.num_discrete + env_spec.continuous_dim)
                or (env_spec.kind == ACTION_SPACE_CONTINUOUS and act_dim >= env_spec.continuous_dim)
            ):
                eff_kind = env_spec.kind
                use_spec = env_spec.copy()

        var opp_indices = List[Int](capacity=n_envs)
        var focal_seats = List[Int](capacity=n_envs)
        for ei in range(n_envs):
            var pair = self.league.select_matchmaking_pair(focal_idx)
            opp_indices.append(pair[1] if pair[0] == focal_idx else pair[0])
            focal_seats.append((ei % 2) if randomize_seating else 0)

        var batch = venv.reset_all(base_seed)
        var obs_buf = List[Float32](capacity=steps * n_envs * obs_dim)
        var mask_buf = List[List[Bool]](capacity=steps * n_envs)
        var act_buf = List[Int](capacity=steps * n_envs)
        var old_lp_buf = List[Float32](capacity=steps * n_envs)
        var rew_buf = List[Float32](capacity=steps * n_envs)
        var val_buf = List[Float32](capacity=steps * n_envs)
        var done_buf = List[Bool](capacity=steps * n_envs)
        var trunc_buf = List[Bool](capacity=steps * n_envs)
        var boot_val_buf = List[Float32](capacity=steps * n_envs)

        var h0 = List[Float32](length=hid_dim, fill=Float32(0.0))
        var h1 = List[Float32](length=hid_dim, fill=Float32(0.0))
        var raw_out = List[Float32](length=act_dim, fill=Float32(0.0))
        var v_out = List[Float32](length=1, fill=Float32(0.0))
        var x_tmp = List[Float32](length=obs_dim, fill=Float32(0.0))
        var opp_obs = List[Float32](length=obs_dim, fill=Float32(0.0))
        var joint_acts = List[Int](length=n_envs * na, fill=0)

        if eff_kind == ACTION_SPACE_HYBRID:
            var nd = max(1, min(use_spec.num_discrete, max(1, act_dim - 1)))
            var cdim = max(1, min(use_spec.continuous_dim if use_spec.continuous_dim > 0 else 1, max(1, act_dim - nd)))
            var d_logits = List[Float32](length=nd, fill=Float32(0.0))
            var probs = List[Float32](length=nd, fill=Float32(0.0))
            var cont_buf = List[Float32](capacity=steps * n_envs * cdim)
            var joint_cont = List[Float32](length=n_envs * na * cdim, fill=Float32(0.0))
            for t in range(steps):
                for ei in range(n_envs):
                    var f_seat = focal_seats[ei]
                    var o_seat = 1 - f_seat
                    var f_slot = ei * na + f_seat
                    var o_slot = ei * na + o_seat
                    var f_ob = f_slot * venv.obs_dim
                    var o_ob = o_slot * venv.obs_dim
                    for d in range(obs_dim):
                        var fv = batch.obs[f_ob + d] if d < venv.obs_dim else Float32(0.0)
                        x_tmp[d] = fv
                        obs_buf.append(fv)
                        opp_obs[d] = batch.obs[o_ob + d] if d < venv.obs_dim else Float32(0.0)
                    var mf = batch.masks[f_slot].copy()
                    var x_ptr = FP(unsafe_from_address=Int(x_tmp.unsafe_ptr()))
                    focal_trainer.trainer.actor.forward_into(x_ptr, h0, h1, raw_out)
                    for a in range(nd):
                        d_logits[a] = raw_out[a]
                    _masked_softmax_probs(d_logits, mf, nd, probs)
                    var af = _sample_categorical(probs, nd, focal_trainer.trainer.rng_state)
                    var lpf = log(max(Float32(1.0e-8), probs[af]))
                    for d in range(cdim):
                        var mu_d = raw_out[nd + d] if (nd + d) < len(raw_out) else Float32(0.0)
                        var ls = focal_trainer.log_std[d] if d < len(focal_trainer.log_std) else Float32(-0.4)
                        var sigma = exp(ls)
                        var raw_a = mu_d + sigma * _rand_normal(focal_trainer.trainer.rng_state)
                        var lo = use_spec.low[d] if d < len(use_spec.low) else Float32(-1.0)
                        var hi = use_spec.high[d] if d < len(use_spec.high) else Float32(1.0)
                        var ca = _clamp(raw_a, lo, hi)
                        cont_buf.append(ca)
                        joint_cont[f_slot * cdim + d] = ca
                        var z = (ca - mu_d) / max(Float32(1.0e-4), sigma)
                        lpf += Float32(-0.5) * z * z - ls - _LOG_SQRT_2PI
                    focal_trainer.trainer.critic.forward_into(x_ptr, h0, h1, v_out)
                    var opp_res = self.policies[opp_indices[ei]].select_hybrid_action(
                        opp_obs, batch.masks[o_slot], use_spec, self.rng_state, deterministic=False
                    )
                    joint_acts[f_slot] = af
                    joint_acts[o_slot] = opp_res[0]
                    for d in range(cdim):
                        joint_cont[o_slot * cdim + d] = opp_res[1][d] if d < len(opp_res[1]) else Float32(0.0)
                    mask_buf.append(mf^)
                    act_buf.append(af)
                    old_lp_buf.append(lpf)
                    val_buf.append(v_out[0])
                batch = venv.step_hybrid_batch(joint_acts, joint_cont, cdim, pool_address=pool_address, auto_reset=True)
                for ei in range(n_envs):
                    var f_seat = focal_seats[ei]
                    var o_seat = 1 - f_seat
                    rew_buf.append(batch.rewards[ei * na + f_seat])
                    done_buf.append(batch.dones[ei])
                    trunc_buf.append(batch.truncateds[ei])
                    if batch.truncateds[ei]:
                        var f_off = (ei * na + f_seat) * venv.obs_dim
                        boot_val_buf.append(
                            focal_trainer._eval_critic_obs(batch.final_obs, f_off, venv.obs_dim, x_tmp, h0, h1, v_out)
                        )
                    else:
                        boot_val_buf.append(Float32(0.0))
                    if batch.dones[ei]:
                        var sc_f = 0.5
                        if batch.winners[ei] == f_seat:
                            sc_f = 1.0
                        elif batch.winners[ei] == o_seat:
                            sc_f = 0.0
                        self.league.record_match(focal_idx, opp_indices[ei], sc_f)
                        var pair = self.league.select_matchmaking_pair(focal_idx)
                        opp_indices[ei] = pair[1] if pair[0] == focal_idx else pair[0]
                        if randomize_seating:
                            focal_seats[ei] = 1 - focal_seats[ei]
            var last_vals = List[Float32](length=n_envs, fill=Float32(0.0))
            for ei in range(n_envs):
                if not done_buf[(steps - 1) * n_envs + ei]:
                    var f_off = (ei * na + focal_seats[ei]) * venv.obs_dim
                    last_vals[ei] = focal_trainer._eval_critic_obs(batch.obs, f_off, venv.obs_dim, x_tmp, h0, h1, v_out)
            var metrics = focal_trainer._ppo_update_hybrid(
                obs_buf, mask_buf, act_buf, cont_buf, old_lp_buf, rew_buf, val_buf, done_buf,
                nd, cdim, steps, n_envs, ppo_epochs,
                last_vals, trunc_buf, boot_val_buf, pool_address,
            )
            self.policies[focal_idx].policy = focal_trainer.trainer.export_policy_component()
            self.policies[focal_idx].action_spec = use_spec.copy()
            self.policies[focal_idx].log_std = focal_trainer.log_std.copy()
            if snapshot_every_batches > 0:
                var snap_name = self.policies[focal_idx].name + "_vec_snap_" + String(len(self.policies))
                _ = self.snapshot_from_trainer(snap_name, focal_trainer, initial_elo=1200.0)
            return metrics

        if eff_kind == ACTION_SPACE_CONTINUOUS:
            var cdim = max(1, min(use_spec.continuous_dim if use_spec.continuous_dim > 0 else act_dim, act_dim))
            var cont_buf = List[Float32](capacity=steps * n_envs * cdim)
            var joint_cont = List[Float32](length=n_envs * na * cdim, fill=Float32(0.0))
            for t in range(steps):
                for ei in range(n_envs):
                    var f_seat = focal_seats[ei]
                    var o_seat = 1 - f_seat
                    var f_slot = ei * na + f_seat
                    var o_slot = ei * na + o_seat
                    var f_ob = f_slot * venv.obs_dim
                    var o_ob = o_slot * venv.obs_dim
                    for d in range(obs_dim):
                        var fv = batch.obs[f_ob + d] if d < venv.obs_dim else Float32(0.0)
                        x_tmp[d] = fv
                        obs_buf.append(fv)
                        opp_obs[d] = batch.obs[o_ob + d] if d < venv.obs_dim else Float32(0.0)
                    var x_ptr = FP(unsafe_from_address=Int(x_tmp.unsafe_ptr()))
                    focal_trainer.trainer.actor.forward_into(x_ptr, h0, h1, raw_out)
                    var lpf = Float32(0.0)
                    for d in range(cdim):
                        var mu_d = raw_out[d]
                        var ls = focal_trainer.log_std[d] if d < len(focal_trainer.log_std) else Float32(-0.4)
                        var sigma = exp(ls)
                        var raw_a = mu_d + sigma * _rand_normal(focal_trainer.trainer.rng_state)
                        var lo = use_spec.low[d] if d < len(use_spec.low) else Float32(-1.0)
                        var hi = use_spec.high[d] if d < len(use_spec.high) else Float32(1.0)
                        var ca = _clamp(raw_a, lo, hi)
                        cont_buf.append(ca)
                        joint_cont[f_slot * cdim + d] = ca
                        var z = (ca - mu_d) / max(Float32(1.0e-4), sigma)
                        lpf += Float32(-0.5) * z * z - ls - _LOG_SQRT_2PI
                    focal_trainer.trainer.critic.forward_into(x_ptr, h0, h1, v_out)
                    var opp_res = self.policies[opp_indices[ei]].select_continuous_action(
                        opp_obs, use_spec, self.rng_state, deterministic=False
                    )
                    joint_acts[f_slot] = 0
                    joint_acts[o_slot] = 0
                    for d in range(cdim):
                        joint_cont[o_slot * cdim + d] = opp_res[0][d] if d < len(opp_res[0]) else Float32(0.0)
                    old_lp_buf.append(lpf)
                    val_buf.append(v_out[0])
                batch = venv.step_hybrid_batch(joint_acts, joint_cont, cdim, pool_address=pool_address, auto_reset=True)
                for ei in range(n_envs):
                    var f_seat = focal_seats[ei]
                    var o_seat = 1 - f_seat
                    rew_buf.append(batch.rewards[ei * na + f_seat])
                    done_buf.append(batch.dones[ei])
                    trunc_buf.append(batch.truncateds[ei])
                    if batch.truncateds[ei]:
                        var f_off = (ei * na + f_seat) * venv.obs_dim
                        boot_val_buf.append(
                            focal_trainer._eval_critic_obs(batch.final_obs, f_off, venv.obs_dim, x_tmp, h0, h1, v_out)
                        )
                    else:
                        boot_val_buf.append(Float32(0.0))
                    if batch.dones[ei]:
                        var sc_f = 0.5
                        if batch.winners[ei] == f_seat:
                            sc_f = 1.0
                        elif batch.winners[ei] == o_seat:
                            sc_f = 0.0
                        self.league.record_match(focal_idx, opp_indices[ei], sc_f)
                        var pair = self.league.select_matchmaking_pair(focal_idx)
                        opp_indices[ei] = pair[1] if pair[0] == focal_idx else pair[0]
                        if randomize_seating:
                            focal_seats[ei] = 1 - focal_seats[ei]
            var last_vals = List[Float32](length=n_envs, fill=Float32(0.0))
            for ei in range(n_envs):
                if not done_buf[(steps - 1) * n_envs + ei]:
                    var f_off = (ei * na + focal_seats[ei]) * venv.obs_dim
                    last_vals[ei] = focal_trainer._eval_critic_obs(batch.obs, f_off, venv.obs_dim, x_tmp, h0, h1, v_out)
            var metrics = focal_trainer._ppo_update_continuous(
                obs_buf, cont_buf, old_lp_buf, rew_buf, val_buf, done_buf, cdim, steps, n_envs, ppo_epochs,
                last_vals, trunc_buf, boot_val_buf, pool_address,
            )
            self.policies[focal_idx].policy = focal_trainer.trainer.export_policy_component()
            self.policies[focal_idx].action_spec = use_spec.copy()
            self.policies[focal_idx].log_std = focal_trainer.log_std.copy()
            if snapshot_every_batches > 0:
                var snap_name = self.policies[focal_idx].name + "_vec_snap_" + String(len(self.policies))
                _ = self.snapshot_from_trainer(snap_name, focal_trainer, initial_elo=1200.0)
            return metrics

        var probs = List[Float32](length=act_dim, fill=Float32(0.0))
        for t in range(steps):
            for ei in range(n_envs):
                var f_seat = focal_seats[ei]
                var o_seat = 1 - f_seat
                var f_slot = ei * na + f_seat
                var o_slot = ei * na + o_seat
                var f_ob = f_slot * venv.obs_dim
                var o_ob = o_slot * venv.obs_dim
                for d in range(obs_dim):
                    var fv = batch.obs[f_ob + d] if d < venv.obs_dim else Float32(0.0)
                    x_tmp[d] = fv
                    obs_buf.append(fv)
                    opp_obs[d] = batch.obs[o_ob + d] if d < venv.obs_dim else Float32(0.0)
                var mf = batch.masks[f_slot].copy()
                var x_ptr = FP(unsafe_from_address=Int(x_tmp.unsafe_ptr()))
                focal_trainer.trainer.actor.forward_into(x_ptr, h0, h1, raw_out)
                _masked_softmax_probs(raw_out, mf, act_dim, probs)
                var af = _sample_categorical(probs, act_dim, focal_trainer.trainer.rng_state)
                var lpf = log(max(Float32(1.0e-8), probs[af]))
                focal_trainer.trainer.critic.forward_into(x_ptr, h0, h1, v_out)
                var opp_res = self.policies[opp_indices[ei]].select_action(
                    opp_obs, batch.masks[o_slot], self.rng_state, deterministic=False
                )
                joint_acts[ei * na + f_seat] = af
                joint_acts[ei * na + o_seat] = opp_res[0]
                mask_buf.append(mf^)
                act_buf.append(af)
                old_lp_buf.append(lpf)
                val_buf.append(v_out[0])

            batch = venv.step_joint_batch(joint_acts, pool_address=pool_address, auto_reset=True)
            for ei in range(n_envs):
                var f_seat = focal_seats[ei]
                var o_seat = 1 - f_seat
                rew_buf.append(batch.rewards[ei * na + f_seat])
                done_buf.append(batch.dones[ei])
                trunc_buf.append(batch.truncateds[ei])
                if batch.truncateds[ei]:
                    var f_off = (ei * na + f_seat) * venv.obs_dim
                    boot_val_buf.append(
                        focal_trainer._eval_critic_obs(batch.final_obs, f_off, venv.obs_dim, x_tmp, h0, h1, v_out)
                    )
                else:
                    boot_val_buf.append(Float32(0.0))
                if batch.dones[ei]:
                    var sc_f = 0.5
                    if batch.winners[ei] == f_seat:
                        sc_f = 1.0
                    elif batch.winners[ei] == o_seat:
                        sc_f = 0.0
                    self.league.record_match(focal_idx, opp_indices[ei], sc_f)
                    var pair = self.league.select_matchmaking_pair(focal_idx)
                    opp_indices[ei] = pair[1] if pair[0] == focal_idx else pair[0]
                    if randomize_seating:
                        focal_seats[ei] = 1 - focal_seats[ei]

        var last_vals = List[Float32](length=n_envs, fill=Float32(0.0))
        for ei in range(n_envs):
            if not done_buf[(steps - 1) * n_envs + ei]:
                var f_off = (ei * na + focal_seats[ei]) * venv.obs_dim
                last_vals[ei] = focal_trainer._eval_critic_obs(batch.obs, f_off, venv.obs_dim, x_tmp, h0, h1, v_out)

        var metrics = focal_trainer._ppo_update_discrete(
            obs_buf, mask_buf, act_buf, old_lp_buf, rew_buf, val_buf, done_buf, steps, n_envs, ppo_epochs,
            last_vals, trunc_buf, boot_val_buf, pool_address,
        )
        self.policies[focal_idx].policy = focal_trainer.trainer.export_policy_component()
        if snapshot_every_batches > 0:
            var snap_name = self.policies[focal_idx].name + "_vec_snap_" + String(len(self.policies))
            _ = self.snapshot_from_trainer(snap_name, focal_trainer, initial_elo=1200.0)
        return metrics

