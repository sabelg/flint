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


@always_inline
def _step_single_env(
    env: Int,
    dt: Float32,
    substeps: Int,
    target_vx: Float32,
    px: FP, py: FP, pz: FP,
    vx: FP, vy: FP, vz: FP,
    qx: FP, qy: FP, qz: FP, qw: FP,
    wx: FP, wy: FP, wz: FP,
    j_ang: FP,       # [N_ENVS * 4]
    j_vel: FP,       # [N_ENVS * 4]
    actions: FP,     # [N_ENVS * 4]
    step_cnt: FP,    # [N_ENVS]
    obs_out: FP,     # [N_ENVS * GYM_OBS_DIM]
    rew_out: FP,     # [N_ENVS]
    done_out: FP,    # [N_ENVS]
    max_steps: Int,
):
    """Single-source Soft-Step v4 rigid-body + active-PD articulated character step.

    Identical equations execute on CPU and inside `_flintgym_step_gpu_kernel` on MAX GPU.
    """
    var h = dt / Float32(max(1, substeps))
    var gravity: Float32 = -9.81
    var inv_mass: Float32 = 1.0 / 60.0
    var inv_ix: Float32 = 1.0 / 6.0
    var inv_iy: Float32 = 1.0 / 4.5
    var inv_iz: Float32 = 1.0 / 6.0
    var kp: Float32 = 90.0
    var kd: Float32 = 12.0
    var max_torque: Float32 = 45.0
    var j_inv_i: Float32 = 1.0 / 1.2
    var friction: Float32 = 0.85
    var bias_rate, mass_coeff, _ = _softstep_coefficients(Float32(30.0), Float32(1.0), h)

    var x = px.unsafe_offset(env).unsafe_load()
    var y = py.unsafe_offset(env).unsafe_load()
    var z = pz.unsafe_offset(env).unsafe_load()
    var lx = vx.unsafe_offset(env).unsafe_load()
    var ly = vy.unsafe_offset(env).unsafe_load()
    var lz = vz.unsafe_offset(env).unsafe_load()
    var rqx = qx.unsafe_offset(env).unsafe_load()
    var rqy = qy.unsafe_offset(env).unsafe_load()
    var rqz = qz.unsafe_offset(env).unsafe_load()
    var rqw = qw.unsafe_offset(env).unsafe_load()
    var awx = wx.unsafe_offset(env).unsafe_load()
    var awy = wy.unsafe_offset(env).unsafe_load()
    var awz = wz.unsafe_offset(env).unsafe_load()

    var jb = env * GYM_NUM_JOINTS
    var ja0 = j_ang.unsafe_offset(jb).unsafe_load()
    var ja1 = j_ang.unsafe_offset(jb + 1).unsafe_load()
    var ja2 = j_ang.unsafe_offset(jb + 2).unsafe_load()
    var ja3 = j_ang.unsafe_offset(jb + 3).unsafe_load()
    var jv0 = j_vel.unsafe_offset(jb).unsafe_load()
    var jv1 = j_vel.unsafe_offset(jb + 1).unsafe_load()
    var jv2 = j_vel.unsafe_offset(jb + 2).unsafe_load()
    var jv3 = j_vel.unsafe_offset(jb + 3).unsafe_load()

    var act0 = _clamp(actions.unsafe_offset(jb).unsafe_load(), Float32(-1.2), Float32(1.2))
    var act1 = _clamp(actions.unsafe_offset(jb + 1).unsafe_load(), Float32(-1.2), Float32(1.2))
    var act2 = _clamp(actions.unsafe_offset(jb + 2).unsafe_load(), Float32(-1.2), Float32(1.2))
    var act3 = _clamp(actions.unsafe_offset(jb + 3).unsafe_load(), Float32(-1.2), Float32(1.2))

    var energy_cost: Float32 = 0.0

    for _ in range(max(1, substeps)):
        # 1. Active-PD articulated limb motors (implicit velocity damping)
        var t0 = _clamp(kp * (act0 - ja0) - kd * jv0, -max_torque, max_torque)
        var t1 = _clamp(kp * (act1 - ja1) - kd * jv1, -max_torque, max_torque)
        var t2 = _clamp(kp * (act2 - ja2) - kd * jv2, -max_torque, max_torque)
        var t3 = _clamp(kp * (act3 - ja3) - kd * jv3, -max_torque, max_torque)

        jv0 = _clamp(jv0 + h * j_inv_i * t0, Float32(-15.0), Float32(15.0))
        jv1 = _clamp(jv1 + h * j_inv_i * t1, Float32(-15.0), Float32(15.0))
        jv2 = _clamp(jv2 + h * j_inv_i * t2, Float32(-15.0), Float32(15.0))
        jv3 = _clamp(jv3 + h * j_inv_i * t3, Float32(-15.0), Float32(15.0))

        ja0 = _clamp(ja0 + h * jv0, Float32(-1.4), Float32(1.4))
        ja1 = _clamp(ja1 + h * jv1, Float32(-1.4), Float32(1.4))
        ja2 = _clamp(ja2 + h * jv2, Float32(-1.4), Float32(1.4))
        ja3 = _clamp(ja3 + h * jv3, Float32(-1.4), Float32(1.4))

        energy_cost += (t0 * t0 + t1 * t1 + t2 * t2 + t3 * t3) * Float32(1.0e-5)

        # 2. Ground reaction / stance propulsion from hip-knee active-PD leg extension
        var leg_ext = Float32(0.85) + Float32(0.18) * cos(ja0) + Float32(0.15) * cos(ja2)
        var foot_clear = y - leg_ext
        var in_contact = foot_clear <= Float32(0.02)

        # Gravity + active-PD upright stabilization & stride impulse when feet are in contact
        ly += h * gravity
        if in_contact:
            var stride_force = (t0 - t2) * Float32(1.6) + (t1 + t3) * Float32(0.8)
            var lift_force = max(Float32(0.0), (Float32(60.0) * Float32(9.81)) + (t1 + t3) * Float32(6.5))
            lx += h * inv_mass * stride_force
            ly += h * inv_mass * lift_force
            # Pitch/roll torso reaction torques from active-PD hips
            awx += h * inv_ix * ((t1 - t3) * Float32(0.15) - rqx * Float32(14.0) - awx * Float32(3.5))
            awz += h * inv_iz * ((t0 + t2) * Float32(0.12) - rqz * Float32(14.0) - awz * Float32(3.5))
        else:
            awx += h * inv_ix * (-awx * Float32(0.8))
            awz += h * inv_iz * (-awz * Float32(0.8))
        awy += h * inv_iy * (-awy * Float32(2.0))

        # 3. Soft-Step v4 ground plane contact & Coulomb friction clamp
        var pen = max(Float32(0.0), Float32(0.45) - y)
        if pen > Float32(0.0) or (y <= Float32(0.46) and ly < Float32(0.0)):
            var c_bias = bias_rate * pen
            var vn = ly
            var jn = max(Float32(0.0), mass_coeff * (c_bias - vn) / inv_mass)
            ly += jn * inv_mass
            # Coupled tangent friction clamp
            var vt_mag = sqrt(lx * lx + lz * lz + Float32(1.0e-8))
            var jt_max = friction * jn
            var jt = min(jt_max, vt_mag / inv_mass)
            var scale_t = max(Float32(0.0), Float32(1.0) - (jt * inv_mass) / vt_mag)
            lx *= scale_t
            lz *= scale_t

        # Linear damping & position integration
        lx = _clamp(lx * (Float32(1.0) - Float32(0.15) * h), Float32(-12.0), Float32(12.0))
        ly = _clamp(ly * (Float32(1.0) - Float32(0.10) * h), Float32(-12.0), Float32(12.0))
        lz = _clamp(lz * (Float32(1.0) - Float32(0.15) * h), Float32(-12.0), Float32(12.0))
        x += h * lx
        y = max(Float32(0.35), y + h * ly)
        z += h * lz

        # 4. Multiplicative delta-quaternion integration (matching SolverBodies.integrate_positions)
        var dqx = Float32(0.5) * h * (awx * rqw + awy * rqz - awz * rqy)
        var dqy = Float32(0.5) * h * (awy * rqw + awz * rqx - awx * rqz)
        var dqz = Float32(0.5) * h * (awz * rqw + awx * rqy - awy * rqx)
        var dqw = Float32(0.5) * h * (-awx * rqx - awy * rqy - awz * rqz)
        rqx += dqx
        rqy += dqy
        rqz += dqz
        rqw += dqw
        var inv_q = Float32(1.0) / sqrt(rqx * rqx + rqy * rqy + rqz * rqz + rqw * rqw + Float32(1.0e-8))
        rqx *= inv_q
        rqy *= inv_q
        rqz *= inv_q
        rqw *= inv_q

    # Compute task reward (uprightness + forward velocity tracking + survival - energy)
    var upright = _clamp(Float32(1.0) - Float32(2.0) * (rqx * rqx + rqz * rqz), Float32(0.0), Float32(1.0))
    var height_score = exp(-Float32(4.0) * (y - Float32(0.95)) * (y - Float32(0.95)))
    var vel_err = lx - target_vx
    var vel_score = exp(-Float32(1.2) * vel_err * vel_err)
    var reward = Float32(0.45) * upright + Float32(0.35) * height_score + Float32(0.50) * vel_score - energy_cost

    var sc = step_cnt.unsafe_offset(env).unsafe_load() + Float32(1.0)
    var fallen = y < Float32(0.48) or upright < Float32(0.35)
    var timeout = sc >= Float32(max_steps)
    var done = Float32(1.0) if (fallen or timeout) else Float32(0.0)

    if fallen or timeout:
        # Deterministic auto-reset on episode termination
        var phase = Float32((env * 17) % 31) * Float32(0.01)
        x = Float32(0.0)
        y = Float32(0.95)
        z = Float32(0.0)
        lx = Float32(0.2) + phase
        ly = Float32(0.0)
        lz = Float32(0.0)
        rqx = Float32(0.0)
        rqy = Float32(0.0)
        rqz = Float32(0.0)
        rqw = Float32(1.0)
        awx = Float32(0.0)
        awy = Float32(0.0)
        awz = Float32(0.0)
        ja0 = phase
        ja1 = -phase
        ja2 = -phase
        ja3 = phase
        jv0 = Float32(0.0)
        jv1 = Float32(0.0)
        jv2 = Float32(0.0)
        jv3 = Float32(0.0)
        sc = Float32(0.0)

    # Store updated SoA state
    px.unsafe_offset(env).unsafe_store(x)
    py.unsafe_offset(env).unsafe_store(y)
    pz.unsafe_offset(env).unsafe_store(z)
    vx.unsafe_offset(env).unsafe_store(lx)
    vy.unsafe_offset(env).unsafe_store(ly)
    vz.unsafe_offset(env).unsafe_store(lz)
    qx.unsafe_offset(env).unsafe_store(rqx)
    qy.unsafe_offset(env).unsafe_store(rqy)
    qz.unsafe_offset(env).unsafe_store(rqz)
    qw.unsafe_offset(env).unsafe_store(rqw)
    wx.unsafe_offset(env).unsafe_store(awx)
    wy.unsafe_offset(env).unsafe_store(awy)
    wz.unsafe_offset(env).unsafe_store(awz)
    j_ang.unsafe_offset(jb).unsafe_store(ja0)
    j_ang.unsafe_offset(jb + 1).unsafe_store(ja1)
    j_ang.unsafe_offset(jb + 2).unsafe_store(ja2)
    j_ang.unsafe_offset(jb + 3).unsafe_store(ja3)
    j_vel.unsafe_offset(jb).unsafe_store(jv0)
    j_vel.unsafe_offset(jb + 1).unsafe_store(jv1)
    j_vel.unsafe_offset(jb + 2).unsafe_store(jv2)
    j_vel.unsafe_offset(jb + 3).unsafe_store(jv3)
    step_cnt.unsafe_offset(env).unsafe_store(sc)

    # Write 16-dim normalized observation vector
    var ob = env * GYM_OBS_DIM
    obs_out.unsafe_offset(ob + 0).unsafe_store(y)
    obs_out.unsafe_offset(ob + 1).unsafe_store(lx * Float32(0.25))
    obs_out.unsafe_offset(ob + 2).unsafe_store(ly * Float32(0.25))
    obs_out.unsafe_offset(ob + 3).unsafe_store(lz * Float32(0.25))
    obs_out.unsafe_offset(ob + 4).unsafe_store(rqx)
    obs_out.unsafe_offset(ob + 5).unsafe_store(rqz)
    obs_out.unsafe_offset(ob + 6).unsafe_store(awx * Float32(0.2))
    obs_out.unsafe_offset(ob + 7).unsafe_store(awz * Float32(0.2))
    obs_out.unsafe_offset(ob + 8).unsafe_store(ja0)
    obs_out.unsafe_offset(ob + 9).unsafe_store(ja1)
    obs_out.unsafe_offset(ob + 10).unsafe_store(ja2)
    obs_out.unsafe_offset(ob + 11).unsafe_store(ja3)
    obs_out.unsafe_offset(ob + 12).unsafe_store(jv0 * Float32(0.1))
    obs_out.unsafe_offset(ob + 13).unsafe_store(jv1 * Float32(0.1))
    obs_out.unsafe_offset(ob + 14).unsafe_store(jv2 * Float32(0.1))
    obs_out.unsafe_offset(ob + 15).unsafe_store(jv3 * Float32(0.1))
    rew_out.unsafe_offset(env).unsafe_store(reward)
    done_out.unsafe_offset(env).unsafe_store(done)


def _flintgym_step_gpu_kernel(
    num_envs: Int32,
    dt: Float32,
    substeps: Int32,
    target_vx: Float32,
    max_steps: Int32,
    px: FP, py: FP, pz: FP,
    vx: FP, vy: FP, vz: FP,
    qx: FP, qy: FP, qz: FP, qw: FP,
    wx: FP, wy: FP, wz: FP,
    j_ang: FP, j_vel: FP, actions: FP, step_cnt: FP,
    obs_out: FP, rew_out: FP, done_out: FP,
):
    """MAX GPU kernel: 1 thread per environment running exact `_step_single_env`."""
    var env = Int(global_idx.x)
    if env >= Int(num_envs):
        return
    _step_single_env(
        env, dt, Int(substeps), target_vx,
        px, py, pz, vx, vy, vz, qx, qy, qz, qw, wx, wy, wz,
        j_ang, j_vel, actions, step_cnt, obs_out, rew_out, done_out, Int(max_steps),
    )


# ---------------------------------------------------------------------------
# BatchedRigidWorld: Vectorized Multi-Env SoA Simulation Container
# ---------------------------------------------------------------------------


struct BatchedRigidWorld(Movable):
    """SoA vectorized multi-env rigid-body + active-PD simulation (CPU & MAX GPU parity)."""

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

    # Persistent shared MAX GPU DeviceContext & resident device buffers (zero per-step DeviceContext alloc!)
    var gpu_ctx: Optional[DeviceContext]
    var gpu_stream: Int
    var gpu_buffers_ready: Bool
    var gpu_state_dirty: Bool
    var gpu_ctx_creations: Int
    var d_px: Optional[DeviceBuffer[DType.float32]]
    var d_py: Optional[DeviceBuffer[DType.float32]]
    var d_pz: Optional[DeviceBuffer[DType.float32]]
    var d_vx: Optional[DeviceBuffer[DType.float32]]
    var d_vy: Optional[DeviceBuffer[DType.float32]]
    var d_vz: Optional[DeviceBuffer[DType.float32]]
    var d_qx: Optional[DeviceBuffer[DType.float32]]
    var d_qy: Optional[DeviceBuffer[DType.float32]]
    var d_qz: Optional[DeviceBuffer[DType.float32]]
    var d_qw: Optional[DeviceBuffer[DType.float32]]
    var d_wx: Optional[DeviceBuffer[DType.float32]]
    var d_wy: Optional[DeviceBuffer[DType.float32]]
    var d_wz: Optional[DeviceBuffer[DType.float32]]
    var d_ja: Optional[DeviceBuffer[DType.float32]]
    var d_jv: Optional[DeviceBuffer[DType.float32]]
    var d_act: Optional[DeviceBuffer[DType.float32]]
    var d_sc: Optional[DeviceBuffer[DType.float32]]
    var d_obs: Optional[DeviceBuffer[DType.float32]]
    var d_rew: Optional[DeviceBuffer[DType.float32]]
    var d_done: Optional[DeviceBuffer[DType.float32]]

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

        self.gpu_ctx = None
        self.gpu_stream = 0
        self.gpu_buffers_ready = False
        self.gpu_state_dirty = True
        self.gpu_ctx_creations = 0
        self.d_px = None
        self.d_py = None
        self.d_pz = None
        self.d_vx = None
        self.d_vy = None
        self.d_vz = None
        self.d_qx = None
        self.d_qy = None
        self.d_qz = None
        self.d_qw = None
        self.d_wx = None
        self.d_wy = None
        self.d_wz = None
        self.d_ja = None
        self.d_jv = None
        self.d_act = None
        self.d_sc = None
        self.d_obs = None
        self.d_rew = None
        self.d_done = None
        self.reset_all()

    def attach_gpu_context(mut self, ctx: DeviceContext):
        """Attach a shared persistent MAX GPU `DeviceContext` (reused across all `step_gpu` calls)."""
        self.gpu_ctx = ctx
        self.gpu_stream = max_stream_handle(ctx)
        self.gpu_buffers_ready = False
        self.gpu_state_dirty = True

    def stream_handle(self) -> Int:
        return self.gpu_stream

    def reset_all(mut self):
        for e in range(self.num_envs):
            var phase = Float32((e * 17) % 31) * Float32(0.01)
            self.px[e] = Float32(0.0)
            self.py[e] = Float32(0.95)
            self.pz[e] = Float32(0.0)
            self.vx[e] = Float32(0.2) + phase
            self.vy[e] = Float32(0.0)
            self.vz[e] = Float32(0.0)
            self.qx[e] = Float32(0.0)
            self.qy[e] = Float32(0.0)
            self.qz[e] = Float32(0.0)
            self.qw[e] = Float32(1.0)
            self.wx[e] = Float32(0.0)
            self.wy[e] = Float32(0.0)
            self.wz[e] = Float32(0.0)
            var jb = e * GYM_NUM_JOINTS
            self.j_ang[jb] = phase
            self.j_ang[jb + 1] = -phase
            self.j_ang[jb + 2] = -phase
            self.j_ang[jb + 3] = phase
            for k in range(GYM_NUM_JOINTS):
                self.j_vel[jb + k] = Float32(0.0)
            self.step_cnt[e] = Float32(0.0)
            var ob = e * GYM_OBS_DIM
            self.obs[ob + 0] = self.py[e]
            self.obs[ob + 1] = self.vx[e] * Float32(0.25)
            for k in range(2, 8):
                self.obs[ob + k] = Float32(0.0)
            self.obs[ob + 8] = self.j_ang[jb]
            self.obs[ob + 9] = self.j_ang[jb + 1]
            self.obs[ob + 10] = self.j_ang[jb + 2]
            self.obs[ob + 11] = self.j_ang[jb + 3]
            for k in range(12, GYM_OBS_DIM):
                self.obs[ob + k] = Float32(0.0)
            self.rewards[e] = Float32(0.0)
            self.dones[e] = Float32(0.0)
        self.gpu_state_dirty = True

    def step_cpu(mut self, actions: List[Float32]):
        """Advance all `num_envs` environments by one control step on CPU."""
        var ap = FP(unsafe_from_address=Int(actions.unsafe_ptr()))
        var pxp = FP(unsafe_from_address=Int(self.px.unsafe_ptr()))
        var pyp = FP(unsafe_from_address=Int(self.py.unsafe_ptr()))
        var pzp = FP(unsafe_from_address=Int(self.pz.unsafe_ptr()))
        var vxp = FP(unsafe_from_address=Int(self.vx.unsafe_ptr()))
        var vyp = FP(unsafe_from_address=Int(self.vy.unsafe_ptr()))
        var vzp = FP(unsafe_from_address=Int(self.vz.unsafe_ptr()))
        var qxp = FP(unsafe_from_address=Int(self.qx.unsafe_ptr()))
        var qyp = FP(unsafe_from_address=Int(self.qy.unsafe_ptr()))
        var qzp = FP(unsafe_from_address=Int(self.qz.unsafe_ptr()))
        var qwp = FP(unsafe_from_address=Int(self.qw.unsafe_ptr()))
        var wxp = FP(unsafe_from_address=Int(self.wx.unsafe_ptr()))
        var wyp = FP(unsafe_from_address=Int(self.wy.unsafe_ptr()))
        var wzp = FP(unsafe_from_address=Int(self.wz.unsafe_ptr()))
        var jap = FP(unsafe_from_address=Int(self.j_ang.unsafe_ptr()))
        var jvp = FP(unsafe_from_address=Int(self.j_vel.unsafe_ptr()))
        var scp = FP(unsafe_from_address=Int(self.step_cnt.unsafe_ptr()))
        var obp = FP(unsafe_from_address=Int(self.obs.unsafe_ptr()))
        var rwp = FP(unsafe_from_address=Int(self.rewards.unsafe_ptr()))
        var dnp = FP(unsafe_from_address=Int(self.dones.unsafe_ptr()))

        for e in range(self.num_envs):
            _step_single_env(
                e, self.dt, self.substeps, self.target_vx,
                pxp, pyp, pzp, vxp, vyp, vzp, qxp, qyp, qzp, qwp, wxp, wyp, wzp,
                jap, jvp, ap, scp, obp, rwp, dnp, self.max_episode_steps,
            )
        self.total_env_steps += self.num_envs

    def _ensure_gpu_buffers(mut self) raises:
        if not self.gpu_ctx:
            var ctx = DeviceContext()
            self.gpu_stream = max_stream_handle(ctx)
            self.gpu_ctx = ctx^
            self.gpu_ctx_creations += 1
        if self.gpu_buffers_ready:
            return
        ref ctx = self.gpu_ctx.value()
        var ne = self.num_envs
        self.d_px = ctx.enqueue_create_buffer[DType.float32](ne)
        self.d_py = ctx.enqueue_create_buffer[DType.float32](ne)
        self.d_pz = ctx.enqueue_create_buffer[DType.float32](ne)
        self.d_vx = ctx.enqueue_create_buffer[DType.float32](ne)
        self.d_vy = ctx.enqueue_create_buffer[DType.float32](ne)
        self.d_vz = ctx.enqueue_create_buffer[DType.float32](ne)
        self.d_qx = ctx.enqueue_create_buffer[DType.float32](ne)
        self.d_qy = ctx.enqueue_create_buffer[DType.float32](ne)
        self.d_qz = ctx.enqueue_create_buffer[DType.float32](ne)
        self.d_qw = ctx.enqueue_create_buffer[DType.float32](ne)
        self.d_wx = ctx.enqueue_create_buffer[DType.float32](ne)
        self.d_wy = ctx.enqueue_create_buffer[DType.float32](ne)
        self.d_wz = ctx.enqueue_create_buffer[DType.float32](ne)
        self.d_ja = ctx.enqueue_create_buffer[DType.float32](ne * GYM_NUM_JOINTS)
        self.d_jv = ctx.enqueue_create_buffer[DType.float32](ne * GYM_NUM_JOINTS)
        self.d_act = ctx.enqueue_create_buffer[DType.float32](ne * GYM_ACT_DIM)
        self.d_sc = ctx.enqueue_create_buffer[DType.float32](ne)
        self.d_obs = ctx.enqueue_create_buffer[DType.float32](ne * GYM_OBS_DIM)
        self.d_rew = ctx.enqueue_create_buffer[DType.float32](ne)
        self.d_done = ctx.enqueue_create_buffer[DType.float32](ne)
        ctx.synchronize()
        self.gpu_buffers_ready = True
        self.gpu_state_dirty = True

    def step_gpu(mut self, actions: List[Float32]) raises:
        """Advance all `num_envs` environments simultaneously on the persistent MAX GPU `DeviceContext`."""
        var ne = self.num_envs
        self._ensure_gpu_buffers()
        ref ctx = self.gpu_ctx.value()

        def _copy_in(mut db: DeviceBuffer[DType.float32], src: List[Float32]) raises:
            var n = len(src)
            with db.map_to_host() as hb:
                _ = external_call["memcpy", Int](Int(hb.unsafe_ptr()), Int(src.unsafe_ptr()), n * 4)

        def _copy_out(db: DeviceBuffer[DType.float32], mut dst: List[Float32]) raises:
            var n = len(dst)
            with db.map_to_host() as hb:
                _ = external_call["memcpy", Int](Int(dst.unsafe_ptr()), Int(hb.unsafe_ptr()), n * 4)

        if self.gpu_state_dirty:
            _copy_in(self.d_px.value(), self.px)
            _copy_in(self.d_py.value(), self.py)
            _copy_in(self.d_pz.value(), self.pz)
            _copy_in(self.d_vx.value(), self.vx)
            _copy_in(self.d_vy.value(), self.vy)
            _copy_in(self.d_vz.value(), self.vz)
            _copy_in(self.d_qx.value(), self.qx)
            _copy_in(self.d_qy.value(), self.qy)
            _copy_in(self.d_qz.value(), self.qz)
            _copy_in(self.d_qw.value(), self.qw)
            _copy_in(self.d_wx.value(), self.wx)
            _copy_in(self.d_wy.value(), self.wy)
            _copy_in(self.d_wz.value(), self.wz)
            _copy_in(self.d_ja.value(), self.j_ang)
            _copy_in(self.d_jv.value(), self.j_vel)
            _copy_in(self.d_sc.value(), self.step_cnt)
            self.gpu_state_dirty = False

        _copy_in(self.d_act.value(), actions)

        var block = 128
        var grid = (ne + block - 1) // block
        ctx.enqueue_function[_flintgym_step_gpu_kernel](
            Int32(ne), self.dt, Int32(self.substeps), self.target_vx, Int32(self.max_episode_steps),
            _dptr(self.d_px.value()), _dptr(self.d_py.value()), _dptr(self.d_pz.value()),
            _dptr(self.d_vx.value()), _dptr(self.d_vy.value()), _dptr(self.d_vz.value()),
            _dptr(self.d_qx.value()), _dptr(self.d_qy.value()), _dptr(self.d_qz.value()), _dptr(self.d_qw.value()),
            _dptr(self.d_wx.value()), _dptr(self.d_wy.value()), _dptr(self.d_wz.value()),
            _dptr(self.d_ja.value()), _dptr(self.d_jv.value()), _dptr(self.d_act.value()), _dptr(self.d_sc.value()),
            _dptr(self.d_obs.value()), _dptr(self.d_rew.value()), _dptr(self.d_done.value()),
            grid_dim=grid,
            block_dim=block,
        )
        ctx.synchronize()

        _copy_out(self.d_px.value(), self.px)
        _copy_out(self.d_py.value(), self.py)
        _copy_out(self.d_pz.value(), self.pz)
        _copy_out(self.d_vx.value(), self.vx)
        _copy_out(self.d_vy.value(), self.vy)
        _copy_out(self.d_vz.value(), self.vz)
        _copy_out(self.d_qx.value(), self.qx)
        _copy_out(self.d_qy.value(), self.qy)
        _copy_out(self.d_qz.value(), self.qz)
        _copy_out(self.d_qw.value(), self.qw)
        _copy_out(self.d_wx.value(), self.wx)
        _copy_out(self.d_wy.value(), self.wy)
        _copy_out(self.d_wz.value(), self.wz)
        _copy_out(self.d_ja.value(), self.j_ang)
        _copy_out(self.d_jv.value(), self.j_vel)
        _copy_out(self.d_sc.value(), self.step_cnt)
        _copy_out(self.d_obs.value(), self.obs)
        _copy_out(self.d_rew.value(), self.rewards)
        _copy_out(self.d_done.value(), self.dones)
        self.total_env_steps += ne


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
    ref comp = Pointer[NeuralPolicyComponent, ImmutAnyOrigin](unsafe_from_address=comp_addr)[unsafe_offset=0]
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
        __get_address_as_uninit_lvalue(dst._mlir_value) = val^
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
# FlintGym v2: GPU-Resident 4,096-Arena Articulated Active Ragdolls,
# Tensor-Core PPO/AMP Training & Zero-Copy `BIND_AAA_INSTANCES` Export
# ============================================================================

comptime GYM_V2_NUM_LIMBS: Int = 15   # Pelvis, Spine, Chest, Head, L/R Arm+ForeArm, L/R Thigh+Shin+Foot, Guide
comptime GYM_V2_ACT_DIM: Int = 15     # 15 active-PD articulated joint motors
comptime GYM_V2_OBS_DIM: Int = 48     # h, vel3, quat4, angvel3, 15*j_ang, 15*j_vel, 4*contacts, 3*target = 48
comptime GYM_V2_3DOF_OBS_DIM: Int = 11 + GYM_V2_NUM_LIMBS * 6 + 7  # 11 root + 45 rotvec + 45 angvel + 7 aux = 108 (1:1 AmpSomaBridge)
comptime GYM_V2_HIDDEN: Int = 64      # Tensor-Core `mma` 16x8x16 aligned
comptime GYM_V2_AAA_INSTANCE_WORDS: Int = 40  # Exact `BIND_AAA_INSTANCES` 160-byte stride


@always_inline
def _step_articulated_env(
    env: Int,
    dt: Float32,
    substeps: Int,
    target_vx: Float32,
    max_steps: Int,
    px: FP, py: FP, pz: FP,
    vx: FP, vy: FP, vz: FP,
    qx: FP, qy: FP, qz: FP, qw: FP,
    wx: FP, wy: FP, wz: FP,
    prev_px: FP, prev_py: FP, prev_pz: FP,
    prev_qx: FP, prev_qy: FP, prev_qz: FP, prev_qw: FP,
    j_ang: FP,       # [N_ENVS * 15]
    j_vel: FP,       # [N_ENVS * 15]
    prev_j_ang: FP,  # [N_ENVS * 15]
    dr_mass_scale: FP,  # [N_ENVS] domain randomization mass multiplier
    dr_friction: FP,    # [N_ENVS] domain randomization ground friction
    actions: FP,        # [N_ENVS * 15]
    step_cnt: FP,       # [N_ENVS]
    obs_out: FP,        # [N_ENVS * 48]
    rew_out: FP,        # [N_ENVS]
    done_out: FP,       # [N_ENVS]
):
    """Single-source Soft-Step v4 15-DOF articulated active-PD humanoid ragdoll physics step.

    Aligned with `ArticulatedLimbDef` (`flint.anim.ragdoll`):
      - 15 active-PD limb joints (pelvis/spine/chest/head, L/R shoulder+elbow, L/R hip+knee+ankle)
      - Soft-Step v4 compliant ground contacts & Coulomb friction with per-env domain randomization
      - Explicit previous-frame pose snapshot for exact zero-copy `BIND_AAA_INSTANCES` motion vectors
    """
    var h = dt / Float32(max(1, substeps))
    var m_scale = max(Float32(0.5), dr_mass_scale.unsafe_offset(env).unsafe_load())
    var friction = max(Float32(0.2), dr_friction.unsafe_offset(env).unsafe_load())
    var mass = Float32(68.0) * m_scale
    var inv_mass = Float32(1.0) / mass
    var inv_ix = Float32(1.0) / (Float32(7.5) * m_scale)
    var inv_iy = Float32(1.0) / (Float32(5.0) * m_scale)
    var inv_iz = Float32(1.0) / (Float32(7.5) * m_scale)
    var gravity: Float32 = -9.81
    var kp: Float32 = 160.0
    var kd: Float32 = 18.0
    var max_torque: Float32 = 120.0
    var j_inv_i: Float32 = 1.0 / 1.4
    var bias_rate, mass_coeff, _ = _softstep_coefficients(Float32(30.0), Float32(1.0), h)

    var x = px.unsafe_offset(env).unsafe_load()
    var y = py.unsafe_offset(env).unsafe_load()
    var z = pz.unsafe_offset(env).unsafe_load()
    var lx = vx.unsafe_offset(env).unsafe_load()
    var ly = vy.unsafe_offset(env).unsafe_load()
    var lz = vz.unsafe_offset(env).unsafe_load()
    var rqx = qx.unsafe_offset(env).unsafe_load()
    var rqy = qy.unsafe_offset(env).unsafe_load()
    var rqz = qz.unsafe_offset(env).unsafe_load()
    var rqw = qw.unsafe_offset(env).unsafe_load()
    var awx = wx.unsafe_offset(env).unsafe_load()
    var awy = wy.unsafe_offset(env).unsafe_load()
    var awz = wz.unsafe_offset(env).unsafe_load()

    # Snapshot previous-frame root & joint pose for exact TSR/SVGF motion vectors
    prev_px.unsafe_offset(env).unsafe_store(x)
    prev_py.unsafe_offset(env).unsafe_store(y)
    prev_pz.unsafe_offset(env).unsafe_store(z)
    prev_qx.unsafe_offset(env).unsafe_store(rqx)
    prev_qy.unsafe_offset(env).unsafe_store(rqy)
    prev_qz.unsafe_offset(env).unsafe_store(rqz)
    prev_qw.unsafe_offset(env).unsafe_store(rqw)

    var jb = env * GYM_V2_NUM_LIMBS
    for j in range(GYM_V2_NUM_LIMBS):
        prev_j_ang.unsafe_offset(jb + j).unsafe_store(j_ang.unsafe_offset(jb + j).unsafe_load())

    var energy_cost: Float32 = 0.0
    var l_foot_c: Float32 = 0.0
    var r_foot_c: Float32 = 0.0
    var l_hand_c: Float32 = 0.0
    var r_hand_c: Float32 = 0.0

    for _ in range(max(1, substeps)):
        # 1. Integrate all 15 active-PD limb joint motors with anatomical range clamping
        var stride_t: Float32 = 0.0
        var lift_t: Float32 = 0.0
        var pitch_t: Float32 = 0.0
        var roll_t: Float32 = 0.0

        for j in range(GYM_V2_NUM_LIMBS):
            var ja = j_ang.unsafe_offset(jb + j).unsafe_load()
            var jv = j_vel.unsafe_offset(jb + j).unsafe_load()
            var act = _clamp(actions.unsafe_offset(jb + j).unsafe_load(), Float32(-1.4), Float32(1.4))
            var tq = _clamp(kp * (act - ja) - kd * jv, -max_torque, max_torque)
            jv = _clamp(jv + h * j_inv_i * tq, Float32(-18.0), Float32(18.0))
            ja = _clamp(ja + h * jv, Float32(-1.8), Float32(1.8))
            j_ang.unsafe_offset(jb + j).unsafe_store(ja)
            j_vel.unsafe_offset(jb + j).unsafe_store(jv)
            energy_cost += tq * tq * Float32(2.0e-6)
            # Couple leg/hip/knee/ankle torques into ground reaction & torso balance
            if j == 8 or j == 9:
                stride_t += tq * Float32(0.85)
                lift_t += tq * Float32(1.1)
            elif j == 11 or j == 12:
                stride_t -= tq * Float32(0.85)
                lift_t += tq * Float32(1.1)
            elif j == 1 or j == 2:
                pitch_t += tq * Float32(0.18)
            elif j == 4 or j == 6:
                roll_t += tq * Float32(0.12)

        # 2. Forward-kinematics foot & hand ground contact heights
        var l_hip = j_ang.unsafe_offset(jb + 8).unsafe_load()
        var l_knee = j_ang.unsafe_offset(jb + 9).unsafe_load()
        var r_hip = j_ang.unsafe_offset(jb + 11).unsafe_load()
        var r_knee = j_ang.unsafe_offset(jb + 12).unsafe_load()
        var l_leg_h = Float32(0.44) * cos(l_hip) + Float32(0.42) * cos(l_hip + l_knee) + Float32(0.08)
        var r_leg_h = Float32(0.44) * cos(r_hip) + Float32(0.42) * cos(r_hip + r_knee) + Float32(0.08)
        l_foot_c = Float32(1.0) if (y - l_leg_h <= Float32(0.03)) else Float32(0.0)
        r_foot_c = Float32(1.0) if (y - r_leg_h <= Float32(0.03)) else Float32(0.0)
        l_hand_c = Float32(1.0) if (y < Float32(0.55)) else Float32(0.0)
        r_hand_c = Float32(1.0) if (y < Float32(0.55)) else Float32(0.0)
        var any_foot = l_foot_c > Float32(0.5) or r_foot_c > Float32(0.5)

        ly += h * gravity
        if any_foot:
            var lift_f = max(Float32(0.0), mass * Float32(9.81) + lift_t * Float32(1.8))
            lx += h * inv_mass * stride_t
            ly += h * inv_mass * lift_f
            awx += h * inv_ix * (roll_t - rqx * Float32(18.0) - awx * Float32(4.0))
            awz += h * inv_iz * (pitch_t - rqz * Float32(18.0) - awz * Float32(4.0))
        else:
            awx += h * inv_ix * (-awx * Float32(0.9))
            awz += h * inv_iz * (-awz * Float32(0.9))
        awy += h * inv_iy * (-awy * Float32(2.2))

        # 3. Soft-Step v4 ground plane contact & coupled Coulomb friction
        var min_foot_y = min(y - l_leg_h, y - r_leg_h)
        var pen = max(Float32(0.0), max(Float32(0.42) - y, -min_foot_y))
        if pen > Float32(0.0) or (y <= Float32(0.45) and ly < Float32(0.0)):
            var jn = max(Float32(0.0), mass_coeff * (bias_rate * pen - ly) / inv_mass)
            ly += jn * inv_mass
            var vt_mag = sqrt(lx * lx + lz * lz + Float32(1.0e-8))
            var jt = min(friction * jn, vt_mag / inv_mass)
            var scale_t = max(Float32(0.0), Float32(1.0) - (jt * inv_mass) / vt_mag)
            lx *= scale_t
            lz *= scale_t

        lx = _clamp(lx * (Float32(1.0) - Float32(0.14) * h), Float32(-14.0), Float32(14.0))
        ly = _clamp(ly * (Float32(1.0) - Float32(0.10) * h), Float32(-14.0), Float32(14.0))
        lz = _clamp(lz * (Float32(1.0) - Float32(0.14) * h), Float32(-14.0), Float32(14.0))
        x += h * lx
        y = max(Float32(0.35), y + h * ly)
        z += h * lz

        # 4. Multiplicative delta-quaternion integration
        var dqx = Float32(0.5) * h * (awx * rqw + awy * rqz - awz * rqy)
        var dqy = Float32(0.5) * h * (awy * rqw + awz * rqx - awx * rqz)
        var dqz = Float32(0.5) * h * (awz * rqw + awx * rqy - awy * rqx)
        var dqw = Float32(0.5) * h * (-awx * rqx - awy * rqy - awz * rqz)
        rqx += dqx
        rqy += dqy
        rqz += dqz
        rqw += dqw
        var inv_q = Float32(1.0) / sqrt(rqx * rqx + rqy * rqy + rqz * rqz + rqw * rqw + Float32(1.0e-8))
        rqx *= inv_q
        rqy *= inv_q
        rqz *= inv_q
        rqw *= inv_q

    var upright = _clamp(Float32(1.0) - Float32(2.0) * (rqx * rqx + rqz * rqz), Float32(0.0), Float32(1.0))
    var height_score = exp(-Float32(4.0) * (y - Float32(0.94)) * (y - Float32(0.94)))
    var vel_err = lx - target_vx
    var vel_score = exp(-Float32(1.0) * vel_err * vel_err)
    var reward = Float32(0.45) * upright + Float32(0.35) * height_score + Float32(0.55) * vel_score - energy_cost

    var sc = step_cnt.unsafe_offset(env).unsafe_load() + Float32(1.0)
    var fallen = y < Float32(0.48) or upright < Float32(0.35)
    var timeout = sc >= Float32(max_steps)
    var done = Float32(1.0) if (fallen or timeout) else Float32(0.0)

    if fallen or timeout:
        var phase = Float32((env * 29) % 37) * Float32(0.01)
        x = Float32(0.0)
        y = Float32(0.94)
        z = Float32(0.0)
        lx = Float32(0.25) + phase
        ly = Float32(0.0)
        lz = Float32(0.0)
        rqx = Float32(0.0)
        rqy = Float32(0.0)
        rqz = Float32(0.0)
        rqw = Float32(1.0)
        awx = Float32(0.0)
        awy = Float32(0.0)
        awz = Float32(0.0)
        for j in range(GYM_V2_NUM_LIMBS):
            var init_a = phase if (j % 2 == 0) else -phase
            j_ang.unsafe_offset(jb + j).unsafe_store(init_a)
            j_vel.unsafe_offset(jb + j).unsafe_store(Float32(0.0))
        sc = Float32(0.0)

    px.unsafe_offset(env).unsafe_store(x)
    py.unsafe_offset(env).unsafe_store(y)
    pz.unsafe_offset(env).unsafe_store(z)
    vx.unsafe_offset(env).unsafe_store(lx)
    vy.unsafe_offset(env).unsafe_store(ly)
    vz.unsafe_offset(env).unsafe_store(lz)
    qx.unsafe_offset(env).unsafe_store(rqx)
    qy.unsafe_offset(env).unsafe_store(rqy)
    qz.unsafe_offset(env).unsafe_store(rqz)
    qw.unsafe_offset(env).unsafe_store(rqw)
    wx.unsafe_offset(env).unsafe_store(awx)
    wy.unsafe_offset(env).unsafe_store(awy)
    wz.unsafe_offset(env).unsafe_store(awz)
    step_cnt.unsafe_offset(env).unsafe_store(sc)

    # Write 48-dim canonical articulated observation vector
    var ob = env * GYM_V2_OBS_DIM
    obs_out.unsafe_offset(ob + 0).unsafe_store(y)
    obs_out.unsafe_offset(ob + 1).unsafe_store(lx * Float32(0.25))
    obs_out.unsafe_offset(ob + 2).unsafe_store(ly * Float32(0.25))
    obs_out.unsafe_offset(ob + 3).unsafe_store(lz * Float32(0.25))
    obs_out.unsafe_offset(ob + 4).unsafe_store(rqx)
    obs_out.unsafe_offset(ob + 5).unsafe_store(rqy)
    obs_out.unsafe_offset(ob + 6).unsafe_store(rqz)
    obs_out.unsafe_offset(ob + 7).unsafe_store(rqw)
    obs_out.unsafe_offset(ob + 8).unsafe_store(awx * Float32(0.2))
    obs_out.unsafe_offset(ob + 9).unsafe_store(awy * Float32(0.2))
    obs_out.unsafe_offset(ob + 10).unsafe_store(awz * Float32(0.2))
    for j in range(GYM_V2_NUM_LIMBS):
        obs_out.unsafe_offset(ob + 11 + j).unsafe_store(j_ang.unsafe_offset(jb + j).unsafe_load())
        obs_out.unsafe_offset(ob + 26 + j).unsafe_store(j_vel.unsafe_offset(jb + j).unsafe_load() * Float32(0.1))
    obs_out.unsafe_offset(ob + 41).unsafe_store(l_foot_c)
    obs_out.unsafe_offset(ob + 42).unsafe_store(r_foot_c)
    obs_out.unsafe_offset(ob + 43).unsafe_store(l_hand_c)
    obs_out.unsafe_offset(ob + 44).unsafe_store(r_hand_c)
    obs_out.unsafe_offset(ob + 45).unsafe_store(target_vx * Float32(0.25))
    obs_out.unsafe_offset(ob + 46).unsafe_store(upright)
    obs_out.unsafe_offset(ob + 47).unsafe_store(Float32(1.0))

    rew_out.unsafe_offset(env).unsafe_store(reward)
    done_out.unsafe_offset(env).unsafe_store(done)


def _flintgym_v2_step_gpu_kernel(
    num_envs: Int32,
    dt: Float32,
    substeps: Int32,
    target_vx: Float32,
    max_steps: Int32,
    px: FP, py: FP, pz: FP,
    vx: FP, vy: FP, vz: FP,
    qx: FP, qy: FP, qz: FP, qw: FP,
    wx: FP, wy: FP, wz: FP,
    prev_px: FP, prev_py: FP, prev_pz: FP,
    prev_qx: FP, prev_qy: FP, prev_qz: FP, prev_qw: FP,
    j_ang: FP, j_vel: FP, prev_j_ang: FP,
    dr_mass: FP, dr_fric: FP,
    actions: FP, step_cnt: FP,
    obs_out: FP, rew_out: FP, done_out: FP,
):
    var env = Int(global_idx.x)
    if env >= Int(num_envs):
        return
    _step_articulated_env(
        env, dt, Int(substeps), target_vx, Int(max_steps),
        px, py, pz, vx, vy, vz, qx, qy, qz, qw, wx, wy, wz,
        prev_px, prev_py, prev_pz, prev_qx, prev_qy, prev_qz, prev_qw,
        j_ang, j_vel, prev_j_ang, dr_mass, dr_fric,
        actions, step_cnt, obs_out, rew_out, done_out,
    )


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
    """FlintGym v2: GPU-Resident 4,096-Arena 15-DOF Articulated Active-PD Ragdoll Simulation.

    Zero host<->device round-trips during GPU rollouts; direct zero-copy `BIND_AAA_INSTANCES` export.
    """
    var num_envs: Int
    var dt: Float32
    var substeps: Int
    var target_vx: Float32
    var max_episode_steps: Int
    var total_env_steps: Int
    var gpu_step_dispatches: Int
    var instance_export_count: Int

    # Host mirrors (initialized once, optionally synced on demand)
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

    # Persistent GPU-resident DeviceBuffers on shared `DeviceContext`
    var gpu_ctx: Optional[DeviceContext]
    var gpu_stream: Int
    var gpu_ready: Bool
    var d_px: Optional[DeviceBuffer[DType.float32]]; var d_py: Optional[DeviceBuffer[DType.float32]]; var d_pz: Optional[DeviceBuffer[DType.float32]]
    var d_vx: Optional[DeviceBuffer[DType.float32]]; var d_vy: Optional[DeviceBuffer[DType.float32]]; var d_vz: Optional[DeviceBuffer[DType.float32]]
    var d_qx: Optional[DeviceBuffer[DType.float32]]; var d_qy: Optional[DeviceBuffer[DType.float32]]; var d_qz: Optional[DeviceBuffer[DType.float32]]; var d_qw: Optional[DeviceBuffer[DType.float32]]
    var d_wx: Optional[DeviceBuffer[DType.float32]]; var d_wy: Optional[DeviceBuffer[DType.float32]]; var d_wz: Optional[DeviceBuffer[DType.float32]]
    var d_ppx: Optional[DeviceBuffer[DType.float32]]; var d_ppy: Optional[DeviceBuffer[DType.float32]]; var d_ppz: Optional[DeviceBuffer[DType.float32]]
    var d_pqx: Optional[DeviceBuffer[DType.float32]]; var d_pqy: Optional[DeviceBuffer[DType.float32]]; var d_pqz: Optional[DeviceBuffer[DType.float32]]; var d_pqw: Optional[DeviceBuffer[DType.float32]]
    var d_ja: Optional[DeviceBuffer[DType.float32]]; var d_jv: Optional[DeviceBuffer[DType.float32]]; var d_pja: Optional[DeviceBuffer[DType.float32]]
    var d_drm: Optional[DeviceBuffer[DType.float32]]; var d_drf: Optional[DeviceBuffer[DType.float32]]
    var d_sc: Optional[DeviceBuffer[DType.float32]]
    var d_obs: Optional[DeviceBuffer[DType.float32]]; var d_rew: Optional[DeviceBuffer[DType.float32]]; var d_done: Optional[DeviceBuffer[DType.float32]]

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

        self.gpu_ctx = None
        self.gpu_stream = 0
        self.gpu_ready = False
        self.d_px = None; self.d_py = None; self.d_pz = None
        self.d_vx = None; self.d_vy = None; self.d_vz = None
        self.d_qx = None; self.d_qy = None; self.d_qz = None; self.d_qw = None
        self.d_wx = None; self.d_wy = None; self.d_wz = None
        self.d_ppx = None; self.d_ppy = None; self.d_ppz = None
        self.d_pqx = None; self.d_pqy = None; self.d_pqz = None; self.d_pqw = None
        self.d_ja = None; self.d_jv = None; self.d_pja = None
        self.d_drm = None; self.d_drf = None
        self.d_sc = None
        self.d_obs = None; self.d_rew = None; self.d_done = None
        self.reset_all()

    def attach_gpu_context(mut self, ctx: DeviceContext):
        self.gpu_ctx = ctx
        self.gpu_stream = max_stream_handle(ctx)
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
            # Per-env domain randomization: mass +/- 15%, friction [0.65..1.15]
            self.dr_mass[e] = Float32(0.85) + Float32(0.30) * _xorshift32(rng)
            self.dr_fric[e] = Float32(0.65) + Float32(0.50) * _xorshift32(rng)
            self.step_cnt[e] = Float32(0.0)
            var jb = e * GYM_V2_NUM_LIMBS
            for j in range(GYM_V2_NUM_LIMBS):
                var a = phase if (j % 2 == 0) else -phase
                self.j_ang[jb + j] = a
                self.prev_j_ang[jb + j] = a
                self.j_vel[jb + j] = Float32(0.0)
            var ob = e * GYM_V2_OBS_DIM
            for k in range(GYM_V2_OBS_DIM):
                self.obs[ob + k] = Float32(0.0)
            self.obs[ob + 0] = self.py[e]
            self.obs[ob + 1] = self.vx[e] * Float32(0.25)
            self.obs[ob + 7] = Float32(1.0)
            self.obs[ob + 45] = self.target_vx * Float32(0.25)
            self.obs[ob + 46] = Float32(1.0)
            self.obs[ob + 47] = Float32(1.0)
        self.gpu_ready = False

    def ensure_gpu_resident(mut self) raises:
        """Allocate and upload all 4,096-arena SoA buffers ONCE onto the persistent MAX GPU `DeviceContext`."""
        if not self.gpu_ctx:
            var ctx = DeviceContext()
            self.gpu_stream = max_stream_handle(ctx)
            self.gpu_ctx = ctx^
        if self.gpu_ready:
            return
        ref ctx = self.gpu_ctx.value()
        var ne = self.num_envs

        def _up(c: DeviceContext, src: List[Float32]) raises -> DeviceBuffer[DType.float32]:
            var db = c.enqueue_create_buffer[DType.float32](len(src))
            with db.map_to_host() as hb:
                _ = external_call["memcpy", Int](Int(hb.unsafe_ptr()), Int(src.unsafe_ptr()), len(src) * 4)
            return db^

        self.d_px = _up(ctx, self.px); self.d_py = _up(ctx, self.py); self.d_pz = _up(ctx, self.pz)
        self.d_vx = _up(ctx, self.vx); self.d_vy = _up(ctx, self.vy); self.d_vz = _up(ctx, self.vz)
        self.d_qx = _up(ctx, self.qx); self.d_qy = _up(ctx, self.qy); self.d_qz = _up(ctx, self.qz); self.d_qw = _up(ctx, self.qw)
        self.d_wx = _up(ctx, self.wx); self.d_wy = _up(ctx, self.wy); self.d_wz = _up(ctx, self.wz)
        self.d_ppx = _up(ctx, self.prev_px); self.d_ppy = _up(ctx, self.prev_py); self.d_ppz = _up(ctx, self.prev_pz)
        self.d_pqx = _up(ctx, self.prev_qx); self.d_pqy = _up(ctx, self.prev_qy); self.d_pqz = _up(ctx, self.prev_qz); self.d_pqw = _up(ctx, self.prev_qw)
        self.d_ja = _up(ctx, self.j_ang); self.d_jv = _up(ctx, self.j_vel); self.d_pja = _up(ctx, self.prev_j_ang)
        self.d_drm = _up(ctx, self.dr_mass); self.d_drf = _up(ctx, self.dr_fric)
        self.d_sc = _up(ctx, self.step_cnt)
        self.d_obs = _up(ctx, self.obs)
        self.d_rew = ctx.enqueue_create_buffer[DType.float32](ne)
        self.d_done = ctx.enqueue_create_buffer[DType.float32](ne)
        ctx.synchronize()
        self.gpu_ready = True

    def obs_device_ptr(self) -> FP:
        return _dptr(self.d_obs.value())

    def rew_device_ptr(self) -> FP:
        return _dptr(self.d_rew.value())

    def done_device_ptr(self) -> FP:
        return _dptr(self.d_done.value())

    def extract_obs_3dof(self, env: Int) -> List[Float32]:
        """Extracts native 108-dim (`GYM_V2_3DOF_OBS_DIM`) heading-local 3-DOF AMP observation
        matching `AmpSomaBridge.from_mb_clip_3dof` 1:1:
          `[0..10]`   11 root features (h, vel3*0.25, quat4, angvel3*0.2)
          `[11..55]`  15*3 joint rotation vectors `(rx, ry, rz)`
          `[56..100]` 15*3 joint angular velocities `(wx, wy, wz) * 0.1`
          `[101..107]` 4 contacts + `fwd_spd*0.25`, `upright`, `1.0`."""
        var out = List[Float32](length=GYM_V2_3DOF_OBS_DIM, fill=Float32(0.0))
        if env < 0 or env >= self.num_envs:
            return out^
        var ob = env * GYM_V2_OBS_DIM
        # 1. Heading-local root [0..10]
        for k in range(11):
            out[k] = self.obs[ob + k]
        # 2. 15*3 joint rotvecs [11..55] & 15*3 joint angvels [56..100]
        var jb = env * GYM_V2_NUM_LIMBS
        var base_q = 11
        var base_w = 11 + GYM_V2_NUM_LIMBS * 3
        for j in range(GYM_V2_NUM_LIMBS):
            var a = _clamp(self.j_ang[jb + j], Float32(-3.15), Float32(3.15))
            var w = _clamp(self.j_vel[jb + j] * Float32(0.1), Float32(-4.0), Float32(4.0))
            if j == 0:
                # Root limb carries pelvis angular state matching AmpSomaBridge j==0
                out[base_q + 0] = _clamp(self.qx[env] * Float32(2.0), Float32(-3.15), Float32(3.15))
                out[base_q + 1] = _clamp(self.qy[env] * Float32(2.0), Float32(-3.15), Float32(3.15))
                out[base_q + 2] = _clamp(self.qz[env] * Float32(2.0), Float32(-3.15), Float32(3.15))
                out[base_w + 0] = _clamp(self.wx[env] * Float32(0.1), Float32(-4.0), Float32(4.0))
                out[base_w + 1] = _clamp(self.wy[env] * Float32(0.1), Float32(-4.0), Float32(4.0))
                out[base_w + 2] = _clamp(self.wz[env] * Float32(0.1), Float32(-4.0), Float32(4.0))
            else:
                # Primary flexion/hinge axis in X (consistent with SOMA joint axis mapping)
                out[base_q + j * 3 + 0] = a
                out[base_q + j * 3 + 1] = Float32(0.0)
                out[base_q + j * 3 + 2] = Float32(0.0)
                out[base_w + j * 3 + 0] = w
                out[base_w + j * 3 + 1] = Float32(0.0)
                out[base_w + j * 3 + 2] = Float32(0.0)
        # 3. 7 tail aux features [101..107]: 4 contacts, fwd_spd*0.25, upright, 1.0
        var tail = 11 + GYM_V2_NUM_LIMBS * 6
        out[tail + 0] = self.obs[ob + 41]
        out[tail + 1] = self.obs[ob + 42]
        out[tail + 2] = self.obs[ob + 43]
        out[tail + 3] = self.obs[ob + 44]
        var fwd_spd = sqrt(self.vx[env] * self.vx[env] + self.vz[env] * self.vz[env])
        var qx = self.qx[env]
        var qz = self.qz[env]
        var upright = _clamp(Float32(1.0) - Float32(2.0) * (qx * qx + qz * qz), Float32(0.0), Float32(1.0))
        out[tail + 4] = _clamp(fwd_spd * Float32(0.25), Float32(0.0), Float32(4.0))
        out[tail + 5] = upright
        out[tail + 6] = Float32(1.0)
        return out^

    def extract_all_obs_3dof(self) -> List[Float32]:
        """Pack native 108-dim (`GYM_V2_3DOF_OBS_DIM`) observations for all environments."""
        var out = List[Float32](capacity=self.num_envs * GYM_V2_3DOF_OBS_DIM)
        for e in range(self.num_envs):
            var o = self.extract_obs_3dof(e)
            for k in range(GYM_V2_3DOF_OBS_DIM):
                out.append(o[k])
        return out^

    def step_gpu_resident(mut self, d_actions: FP, sync: Bool = False) raises:
        """Advance all `num_envs` articulated ragdoll arenas on MAX GPU with ZERO host round-trips!"""
        self.ensure_gpu_resident()
        ref ctx = self.gpu_ctx.value()
        var ne = self.num_envs
        var blk = 128
        ctx.enqueue_function[_flintgym_v2_step_gpu_kernel](
            Int32(ne), self.dt, Int32(self.substeps), self.target_vx, Int32(self.max_episode_steps),
            _dptr(self.d_px.value()), _dptr(self.d_py.value()), _dptr(self.d_pz.value()),
            _dptr(self.d_vx.value()), _dptr(self.d_vy.value()), _dptr(self.d_vz.value()),
            _dptr(self.d_qx.value()), _dptr(self.d_qy.value()), _dptr(self.d_qz.value()), _dptr(self.d_qw.value()),
            _dptr(self.d_wx.value()), _dptr(self.d_wy.value()), _dptr(self.d_wz.value()),
            _dptr(self.d_ppx.value()), _dptr(self.d_ppy.value()), _dptr(self.d_ppz.value()),
            _dptr(self.d_pqx.value()), _dptr(self.d_pqy.value()), _dptr(self.d_pqz.value()), _dptr(self.d_pqw.value()),
            _dptr(self.d_ja.value()), _dptr(self.d_jv.value()), _dptr(self.d_pja.value()),
            _dptr(self.d_drm.value()), _dptr(self.d_drf.value()),
            d_actions, _dptr(self.d_sc.value()),
            _dptr(self.d_obs.value()), _dptr(self.d_rew.value()), _dptr(self.d_done.value()),
            grid_dim=(ne + blk - 1) // blk,
            block_dim=blk,
        )
        if sync:
            ctx.synchronize()
        self.total_env_steps += ne
        self.gpu_step_dispatches += 1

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
        ref ctx = self.gpu_ctx.value()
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

    def __init__(out self, ctx: DeviceContext, in_dim: Int, hid_dim: Int, out_dim: Int, seed: UInt32) raises:
        self.in_dim = in_dim
        self.hid_dim = hid_dim
        self.out_dim = out_dim
        self.adam_step = 0
        var cpu = _Mlp3(in_dim, hid_dim, out_dim, seed)

        def _up(c: DeviceContext, src: List[Float32]) raises -> DeviceBuffer[DType.float32]:
            var db = c.enqueue_create_buffer[DType.float32](len(src))
            with db.map_to_host() as hb:
                _ = external_call["memcpy", Int](Int(hb.unsafe_ptr()), Int(src.unsafe_ptr()), len(src) * 4)
            return db^

        def _zeros(c: DeviceContext, n: Int) raises -> DeviceBuffer[DType.float32]:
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

    def forward_tc_gpu(self, ctx: DeviceContext, x: FP, h0: FP, h1: FP, y_out: FP, batch: Int) raises:
        launch_tc_matmul_dev[True](ctx, x, _dptr(self.d_w0), h0, _dptr(self.d_b0), True, batch, self.in_dim, self.hid_dim, TC_ACT_TANH)
        launch_tc_matmul_dev[True](ctx, h0, _dptr(self.d_w1), h1, _dptr(self.d_b1), True, batch, self.hid_dim, self.hid_dim, TC_ACT_TANH)
        launch_tc_matmul_dev[True](ctx, h1, _dptr(self.d_w2), y_out, _dptr(self.d_b2), True, batch, self.hid_dim, self.out_dim, TC_ACT_NONE)

    def backward_and_adam_tc_gpu(
        mut self,
        ctx: DeviceContext,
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

        def _adam(c: DeviceContext, w: FP, g: FP, m: FP, v: FP, sz: Int, l: Float32, i1: Float32, i2: Float32, wdec: Float32) raises:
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
    var ctx: DeviceContext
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
        ctx: DeviceContext,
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
# FlintGym v6: `GpuBatchedPhysicsWorld` (Multi-Body Articulated Contacts &
# Multi-Collider Scenes on CPU & MAX GPU) + `GymAgentEnvBridge`
# ============================================================================

comptime BATCH_COL_PLANE: Int = 0
comptime BATCH_COL_SPHERE: Int = 1
comptime BATCH_COL_BOX: Int = 2
comptime BATCH_COL_HEIGHTFIELD: Int = 3
comptime BATCH_COL_STRIDE: Int = 8  # kind, cx, cy, cz, hx, hy, hz, friction
comptime BATCH_MB_LIMBS: Int = 4    # L_Upper, L_Lower, R_Upper, R_Lower
comptime BATCH_MB_OBS_DIM: Int = 24


@fieldwise_init
struct BatchedColliderSpec(Copyable, ImplicitlyCopyable, Movable):
    """Scene collider mirrored into `GpuBatchedPhysicsWorld` (plane, sphere, box, or heightfield)."""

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
        # Inside box: push along shallowest axis
        if dx >= dy and dx >= dz:
            return (dx, Float32(1.0) if qx >= Float32(0.0) else Float32(-1.0), Float32(0.0), Float32(0.0), fric)
        elif dy >= dz:
            return (dy, Float32(0.0), Float32(1.0) if qy >= Float32(0.0) else Float32(-1.0), Float32(0.0), fric)
        else:
            return (dz, Float32(0.0), Float32(0.0), Float32(1.0) if qz >= Float32(0.0) else Float32(-1.0), fric)
    else:
        # Heightfield `y = cy + hx * sin(hy * x) * cos(hz * z)`
        var sx = sin(hy * px)
        var cx_ = cos(hy * px)
        var sz = sin(hz * pz)
        var cz_ = cos(hz * pz)
        var h_val = cy + hx * sx * cz_
        var dhx = hx * hy * cx_ * cz_
        var dhz = -hx * hz * sx * sz
        var inv_n = Float32(1.0) / sqrt(dhx * dhx + Float32(1.0) + dhz * dhz)
        return ((py - h_val) * inv_n, -dhx * inv_n, inv_n, -dhz * inv_n, fric)


def _step_gpu_batched_physics_env(
    env: Int,
    dt: Float32,
    substeps: Int,
    num_colliders: Int,
    colliders: FP,      # [num_colliders * BATCH_COL_STRIDE]
    px: FP, py: FP, pz: FP,
    vx: FP, vy: FP, vz: FP,
    qx: FP, qy: FP, qz: FP, qw: FP,
    wx: FP, wy: FP, wz: FP,
    j_ang: FP,          # [N_ENVS * 4]
    j_vel: FP,          # [N_ENVS * 4]
    actions: FP,        # [N_ENVS * 4]
    limb_pos: FP,       # [N_ENVS * 4 * 3]
    limb_quat: FP,      # [N_ENVS * 4 * 4]
    contact_cnt: FP,    # [N_ENVS]
    obs_out: FP,        # [N_ENVS * BATCH_MB_OBS_DIM]
):
    """Single-source multi-body rigid + 4-link articulated Soft-Step v4 substep against real colliders."""
    var h = dt / Float32(max(1, substeps))
    var gravity: Float32 = -9.81
    var mass: Float32 = 45.0
    var inv_m: Float32 = 1.0 / mass
    var inv_ix: Float32 = 1.0 / 5.0
    var inv_iy: Float32 = 1.0 / 4.0
    var inv_iz: Float32 = 1.0 / 5.0
    var kp: Float32 = 110.0
    var kd: Float32 = 14.0
    var armature: Float32 = 0.25
    var inv_j: Float32 = 1.0 / (1.2 + armature)
    var max_tau: Float32 = 65.0
    var l0: Float32 = 0.42
    var l1: Float32 = 0.40
    var bias_rate, mass_coeff, _ = _softstep_coefficients(Float32(30.0), Float32(1.0), h)

    var x = px.unsafe_offset(env).unsafe_load()
    var y = py.unsafe_offset(env).unsafe_load()
    var z = pz.unsafe_offset(env).unsafe_load()
    var lx = vx.unsafe_offset(env).unsafe_load()
    var ly = vy.unsafe_offset(env).unsafe_load()
    var lz = vz.unsafe_offset(env).unsafe_load()
    var rqx = qx.unsafe_offset(env).unsafe_load()
    var rqy = qy.unsafe_offset(env).unsafe_load()
    var rqz = qz.unsafe_offset(env).unsafe_load()
    var rqw = qw.unsafe_offset(env).unsafe_load()
    var awx = wx.unsafe_offset(env).unsafe_load()
    var awy = wy.unsafe_offset(env).unsafe_load()
    var awz = wz.unsafe_offset(env).unsafe_load()

    var jb = env * BATCH_MB_LIMBS
    var ja0 = j_ang.unsafe_offset(jb + 0).unsafe_load()
    var ja1 = j_ang.unsafe_offset(jb + 1).unsafe_load()
    var ja2 = j_ang.unsafe_offset(jb + 2).unsafe_load()
    var ja3 = j_ang.unsafe_offset(jb + 3).unsafe_load()
    var jv0 = j_vel.unsafe_offset(jb + 0).unsafe_load()
    var jv1 = j_vel.unsafe_offset(jb + 1).unsafe_load()
    var jv2 = j_vel.unsafe_offset(jb + 2).unsafe_load()
    var jv3 = j_vel.unsafe_offset(jb + 3).unsafe_load()

    var a0 = _clamp(actions.unsafe_offset(jb + 0).unsafe_load(), Float32(-1.4), Float32(1.4))
    var a1 = _clamp(actions.unsafe_offset(jb + 1).unsafe_load(), Float32(-1.4), Float32(1.4))
    var a2 = _clamp(actions.unsafe_offset(jb + 2).unsafe_load(), Float32(-1.4), Float32(1.4))
    var a3 = _clamp(actions.unsafe_offset(jb + 3).unsafe_load(), Float32(-1.4), Float32(1.4))

    var contacts_acc: Float32 = 0.0

    for _ in range(max(1, substeps)):
        # 1. Active-PD articulated motors with rotor armature inertia & reaction torque
        var t0 = _clamp(kp * (a0 - ja0) - kd * jv0, -max_tau, max_tau)
        var t1 = _clamp(kp * (a1 - ja1) - kd * jv1, -max_tau, max_tau)
        var t2 = _clamp(kp * (a2 - ja2) - kd * jv2, -max_tau, max_tau)
        var t3 = _clamp(kp * (a3 - ja3) - kd * jv3, -max_tau, max_tau)
        jv0 = _clamp(jv0 + h * inv_j * t0, Float32(-18.0), Float32(18.0))
        jv1 = _clamp(jv1 + h * inv_j * t1, Float32(-18.0), Float32(18.0))
        jv2 = _clamp(jv2 + h * inv_j * t2, Float32(-18.0), Float32(18.0))
        jv3 = _clamp(jv3 + h * inv_j * t3, Float32(-18.0), Float32(18.0))

        ly += h * gravity
        awz += h * inv_iz * (-Float32(0.15) * (t0 + t2) - awz * Float32(1.5))
        awx += h * inv_ix * (-awx * Float32(1.5))
        awy += h * inv_iy * (-awy * Float32(1.5))

        # 2. Hierarchical Forward Kinematics for left & right feet in root frame -> world frame
        var l_loc_x = l0 * sin(ja0) + l1 * sin(ja0 + ja1)
        var l_loc_y = -l0 * cos(ja0) - l1 * cos(ja0 + ja1)
        var l_loc_z = Float32(-0.16)
        var l_off = _quat_rotate_vec(rqx, rqy, rqz, rqw, l_loc_x, l_loc_y, l_loc_z)
        var lfx = x + l_off[0]; var lfy = y + l_off[1]; var lfz = z + l_off[2]

        var r_loc_x = l0 * sin(ja2) + l1 * sin(ja2 + ja3)
        var r_loc_y = -l0 * cos(ja2) - l1 * cos(ja2 + ja3)
        var r_loc_z = Float32(0.16)
        var r_off = _quat_rotate_vec(rqx, rqy, rqz, rqw, r_loc_x, r_loc_y, r_loc_z)
        var rfx = x + r_off[0]; var rfy = y + r_off[1]; var rfz = z + r_off[2]

        # 3. Resolve multi-collider Soft-Step v4 contacts on root + left foot + right foot
        for k in range(num_colliders):
            # Root sphere (r = 0.24)
            var d0, nx0, ny0, nz0, mu0 = _batched_collider_sdf(colliders, k, x, y, z)
            var pen0 = Float32(0.24) - d0
            if pen0 > Float32(0.0):
                contacts_acc += Float32(1.0)
                var vn0 = lx * nx0 + ly * ny0 + lz * nz0
                var jn0 = max(Float32(0.0), mass_coeff * (bias_rate * pen0 - vn0) / inv_m)
                lx += jn0 * inv_m * nx0
                ly += jn0 * inv_m * ny0
                lz += jn0 * inv_m * nz0
                var vtx0 = lx - (lx * nx0 + ly * ny0 + lz * nz0) * nx0
                var vty0 = ly - (lx * nx0 + ly * ny0 + lz * nz0) * ny0
                var vtz0 = lz - (lx * nx0 + ly * ny0 + lz * nz0) * nz0
                var vt0 = sqrt(vtx0 * vtx0 + vty0 * vty0 + vtz0 * vtz0 + Float32(1.0e-8))
                var jt0 = min(mu0 * jn0, vt0 / inv_m)
                lx -= (jt0 * inv_m / vt0) * vtx0
                ly -= (jt0 * inv_m / vt0) * vty0
                lz -= (jt0 * inv_m / vt0) * vtz0

            # Left foot (r = 0.08) with J^T feedback into root & joints (0, 1)
            var d1, nx1, ny1, nz1, mu1 = _batched_collider_sdf(colliders, k, lfx, lfy, lfz)
            var pen1 = Float32(0.08) - d1
            if pen1 > Float32(0.0):
                contacts_acc += Float32(1.0)
                var v1x = lx + (awy * l_off[2] - awz * l_off[1])
                var v1y = ly + (awz * l_off[0] - awx * l_off[2])
                var v1z = lz + (awx * l_off[1] - awy * l_off[0])
                var vn1 = v1x * nx1 + v1y * ny1 + v1z * nz1
                var jn1 = max(Float32(0.0), mass_coeff * (bias_rate * pen1 - vn1) * (Float32(0.45) * mass))
                var vtx1 = v1x - vn1 * nx1
                var vty1 = v1y - vn1 * ny1
                var vtz1 = v1z - vn1 * nz1
                var vt1 = sqrt(vtx1 * vtx1 + vty1 * vty1 + vtz1 * vtz1 + Float32(1.0e-8))
                var jt1 = min(mu1 * jn1, vt1 * (Float32(0.45) * mass))
                var jx1 = jn1 * nx1 - (jt1 / vt1) * vtx1
                var jy1 = jn1 * ny1 - (jt1 / vt1) * vty1
                var jz1 = jn1 * nz1 - (jt1 / vt1) * vtz1
                lx += inv_m * jx1
                ly += inv_m * jy1
                lz += inv_m * jz1
                awx += inv_ix * (l_off[1] * jz1 - l_off[2] * jy1)
                awy += inv_iy * (l_off[2] * jx1 - l_off[0] * jz1)
                awz += inv_iz * (l_off[0] * jy1 - l_off[1] * jx1)
                jv0 = _clamp(jv0 + inv_j * ((l0 * cos(ja0) + l1 * cos(ja0 + ja1)) * jx1 + (l0 * sin(ja0) + l1 * sin(ja0 + ja1)) * jy1) * Float32(0.25), Float32(-18.0), Float32(18.0))
                jv1 = _clamp(jv1 + inv_j * ((l1 * cos(ja0 + ja1)) * jx1 + (l1 * sin(ja0 + ja1)) * jy1) * Float32(0.25), Float32(-18.0), Float32(18.0))

            # Right foot (r = 0.08) with J^T feedback into root & joints (2, 3)
            var d2, nx2, ny2, nz2, mu2 = _batched_collider_sdf(colliders, k, rfx, rfy, rfz)
            var pen2 = Float32(0.08) - d2
            if pen2 > Float32(0.0):
                contacts_acc += Float32(1.0)
                var v2x = lx + (awy * r_off[2] - awz * r_off[1])
                var v2y = ly + (awz * r_off[0] - awx * r_off[2])
                var v2z = lz + (awx * r_off[1] - awy * r_off[0])
                var vn2 = v2x * nx2 + v2y * ny2 + v2z * nz2
                var jn2 = max(Float32(0.0), mass_coeff * (bias_rate * pen2 - vn2) * (Float32(0.45) * mass))
                var vtx2 = v2x - vn2 * nx2
                var vty2 = v2y - vn2 * ny2
                var vtz2 = v2z - vn2 * nz2
                var vt2 = sqrt(vtx2 * vtx2 + vty2 * vty2 + vtz2 * vtz2 + Float32(1.0e-8))
                var jt2 = min(mu2 * jn2, vt2 * (Float32(0.45) * mass))
                var jx2 = jn2 * nx2 - (jt2 / vt2) * vtx2
                var jy2 = jn2 * ny2 - (jt2 / vt2) * vty2
                var jz2 = jn2 * nz2 - (jt2 / vt2) * vtz2
                lx += inv_m * jx2
                ly += inv_m * jy2
                lz += inv_m * jz2
                awx += inv_ix * (r_off[1] * jz2 - r_off[2] * jy2)
                awy += inv_iy * (r_off[2] * jx2 - r_off[0] * jz2)
                awz += inv_iz * (r_off[0] * jy2 - r_off[1] * jx2)
                jv2 = _clamp(jv2 + inv_j * ((l0 * cos(ja2) + l1 * cos(ja2 + ja3)) * jx2 + (l0 * sin(ja2) + l1 * sin(ja2 + ja3)) * jy2) * Float32(0.25), Float32(-18.0), Float32(18.0))
                jv3 = _clamp(jv3 + inv_j * ((l1 * cos(ja2 + ja3)) * jx2 + (l1 * sin(ja2 + ja3)) * jy2) * Float32(0.25), Float32(-18.0), Float32(18.0))

        # 4. Semi-implicit linear, joint & multiplicative quaternion integration
        lx = _clamp(lx * (Float32(1.0) - Float32(0.08) * h), Float32(-20.0), Float32(20.0))
        ly = _clamp(ly * (Float32(1.0) - Float32(0.05) * h), Float32(-20.0), Float32(20.0))
        lz = _clamp(lz * (Float32(1.0) - Float32(0.08) * h), Float32(-20.0), Float32(20.0))
        x += h * lx
        y += h * ly
        z += h * lz
        ja0 = _clamp(ja0 + h * jv0, Float32(-1.6), Float32(1.6))
        ja1 = _clamp(ja1 + h * jv1, Float32(-1.6), Float32(1.6))
        ja2 = _clamp(ja2 + h * jv2, Float32(-1.6), Float32(1.6))
        ja3 = _clamp(ja3 + h * jv3, Float32(-1.6), Float32(1.6))

        var dqx = Float32(0.5) * h * (awx * rqw + awy * rqz - awz * rqy)
        var dqy = Float32(0.5) * h * (awy * rqw + awz * rqx - awx * rqz)
        var dqz = Float32(0.5) * h * (awz * rqw + awx * rqy - awy * rqx)
        var dqw = Float32(0.5) * h * (-awx * rqx - awy * rqy - awz * rqz)
        rqx += dqx; rqy += dqy; rqz += dqz; rqw += dqw
        var inv_q = Float32(1.0) / sqrt(rqx * rqx + rqy * rqy + rqz * rqz + rqw * rqw + Float32(1.0e-8))
        rqx *= inv_q; rqy *= inv_q; rqz *= inv_q; rqw *= inv_q

    # Store updated root & joint state
    px.unsafe_offset(env).unsafe_store(x)
    py.unsafe_offset(env).unsafe_store(y)
    pz.unsafe_offset(env).unsafe_store(z)
    vx.unsafe_offset(env).unsafe_store(lx)
    vy.unsafe_offset(env).unsafe_store(ly)
    vz.unsafe_offset(env).unsafe_store(lz)
    qx.unsafe_offset(env).unsafe_store(rqx)
    qy.unsafe_offset(env).unsafe_store(rqy)
    qz.unsafe_offset(env).unsafe_store(rqz)
    qw.unsafe_offset(env).unsafe_store(rqw)
    wx.unsafe_offset(env).unsafe_store(awx)
    wy.unsafe_offset(env).unsafe_store(awy)
    wz.unsafe_offset(env).unsafe_store(awz)
    j_ang.unsafe_offset(jb + 0).unsafe_store(ja0)
    j_ang.unsafe_offset(jb + 1).unsafe_store(ja1)
    j_ang.unsafe_offset(jb + 2).unsafe_store(ja2)
    j_ang.unsafe_offset(jb + 3).unsafe_store(ja3)
    j_vel.unsafe_offset(jb + 0).unsafe_store(jv0)
    j_vel.unsafe_offset(jb + 1).unsafe_store(jv1)
    j_vel.unsafe_offset(jb + 2).unsafe_store(jv2)
    j_vel.unsafe_offset(jb + 3).unsafe_store(jv3)
    contact_cnt.unsafe_offset(env).unsafe_store(contacts_acc)

    # Compute distinct hierarchical world positions & composed world quaternions for all 4 limbs
    var lpb = env * BATCH_MB_LIMBS * 3
    var lqb = env * BATCH_MB_LIMBS * 4

    # Limb 0: Left upper leg (hinge Z by ja0)
    var q_l0 = _quat_mul_xyzw(rqx, rqy, rqz, rqw, Float32(0.0), Float32(0.0), sin(Float32(0.5) * ja0), cos(Float32(0.5) * ja0))
    var p_l0 = _quat_rotate_vec(rqx, rqy, rqz, rqw, Float32(0.5) * l0 * sin(ja0), -Float32(0.5) * l0 * cos(ja0), Float32(-0.16))
    limb_pos.unsafe_offset(lpb + 0).unsafe_store(x + p_l0[0])
    limb_pos.unsafe_offset(lpb + 1).unsafe_store(y + p_l0[1])
    limb_pos.unsafe_offset(lpb + 2).unsafe_store(z + p_l0[2])
    limb_quat.unsafe_offset(lqb + 0).unsafe_store(q_l0[0])
    limb_quat.unsafe_offset(lqb + 1).unsafe_store(q_l0[1])
    limb_quat.unsafe_offset(lqb + 2).unsafe_store(q_l0[2])
    limb_quat.unsafe_offset(lqb + 3).unsafe_store(q_l0[3])

    # Limb 1: Left lower leg (chained Z rotation ja0 + ja1)
    var q_l1 = _quat_mul_xyzw(q_l0[0], q_l0[1], q_l0[2], q_l0[3], Float32(0.0), Float32(0.0), sin(Float32(0.5) * ja1), cos(Float32(0.5) * ja1))
    var p_l1 = _quat_rotate_vec(rqx, rqy, rqz, rqw, l0 * sin(ja0) + Float32(0.5) * l1 * sin(ja0 + ja1), -l0 * cos(ja0) - Float32(0.5) * l1 * cos(ja0 + ja1), Float32(-0.16))
    limb_pos.unsafe_offset(lpb + 3).unsafe_store(x + p_l1[0])
    limb_pos.unsafe_offset(lpb + 4).unsafe_store(y + p_l1[1])
    limb_pos.unsafe_offset(lpb + 5).unsafe_store(z + p_l1[2])
    limb_quat.unsafe_offset(lqb + 4).unsafe_store(q_l1[0])
    limb_quat.unsafe_offset(lqb + 5).unsafe_store(q_l1[1])
    limb_quat.unsafe_offset(lqb + 6).unsafe_store(q_l1[2])
    limb_quat.unsafe_offset(lqb + 7).unsafe_store(q_l1[3])

    # Limb 2: Right upper leg (hinge Z by ja2)
    var q_r0 = _quat_mul_xyzw(rqx, rqy, rqz, rqw, Float32(0.0), Float32(0.0), sin(Float32(0.5) * ja2), cos(Float32(0.5) * ja2))
    var p_r0 = _quat_rotate_vec(rqx, rqy, rqz, rqw, Float32(0.5) * l0 * sin(ja2), -Float32(0.5) * l0 * cos(ja2), Float32(0.16))
    limb_pos.unsafe_offset(lpb + 6).unsafe_store(x + p_r0[0])
    limb_pos.unsafe_offset(lpb + 7).unsafe_store(y + p_r0[1])
    limb_pos.unsafe_offset(lpb + 8).unsafe_store(z + p_r0[2])
    limb_quat.unsafe_offset(lqb + 8).unsafe_store(q_r0[0])
    limb_quat.unsafe_offset(lqb + 9).unsafe_store(q_r0[1])
    limb_quat.unsafe_offset(lqb + 10).unsafe_store(q_r0[2])
    limb_quat.unsafe_offset(lqb + 11).unsafe_store(q_r0[3])

    # Limb 3: Right lower leg (chained Z rotation ja2 + ja3)
    var q_r1 = _quat_mul_xyzw(q_r0[0], q_r0[1], q_r0[2], q_r0[3], Float32(0.0), Float32(0.0), sin(Float32(0.5) * ja3), cos(Float32(0.5) * ja3))
    var p_r1 = _quat_rotate_vec(rqx, rqy, rqz, rqw, l0 * sin(ja2) + Float32(0.5) * l1 * sin(ja2 + ja3), -l0 * cos(ja2) - Float32(0.5) * l1 * cos(ja2 + ja3), Float32(0.16))
    limb_pos.unsafe_offset(lpb + 9).unsafe_store(x + p_r1[0])
    limb_pos.unsafe_offset(lpb + 10).unsafe_store(y + p_r1[1])
    limb_pos.unsafe_offset(lpb + 11).unsafe_store(z + p_r1[2])
    limb_quat.unsafe_offset(lqb + 12).unsafe_store(q_r1[0])
    limb_quat.unsafe_offset(lqb + 13).unsafe_store(q_r1[1])
    limb_quat.unsafe_offset(lqb + 14).unsafe_store(q_r1[2])
    limb_quat.unsafe_offset(lqb + 15).unsafe_store(q_r1[3])

    # Pack 24-dim observation
    var ob = env * BATCH_MB_OBS_DIM
    obs_out.unsafe_offset(ob + 0).unsafe_store(x)
    obs_out.unsafe_offset(ob + 1).unsafe_store(y)
    obs_out.unsafe_offset(ob + 2).unsafe_store(z)
    obs_out.unsafe_offset(ob + 3).unsafe_store(lx * Float32(0.25))
    obs_out.unsafe_offset(ob + 4).unsafe_store(ly * Float32(0.25))
    obs_out.unsafe_offset(ob + 5).unsafe_store(lz * Float32(0.25))
    obs_out.unsafe_offset(ob + 6).unsafe_store(rqx)
    obs_out.unsafe_offset(ob + 7).unsafe_store(rqy)
    obs_out.unsafe_offset(ob + 8).unsafe_store(rqz)
    obs_out.unsafe_offset(ob + 9).unsafe_store(rqw)
    obs_out.unsafe_offset(ob + 10).unsafe_store(awx * Float32(0.2))
    obs_out.unsafe_offset(ob + 11).unsafe_store(awy * Float32(0.2))
    obs_out.unsafe_offset(ob + 12).unsafe_store(awz * Float32(0.2))
    obs_out.unsafe_offset(ob + 13).unsafe_store(ja0)
    obs_out.unsafe_offset(ob + 14).unsafe_store(ja1)
    obs_out.unsafe_offset(ob + 15).unsafe_store(ja2)
    obs_out.unsafe_offset(ob + 16).unsafe_store(ja3)
    obs_out.unsafe_offset(ob + 17).unsafe_store(jv0 * Float32(0.1))
    obs_out.unsafe_offset(ob + 18).unsafe_store(jv1 * Float32(0.1))
    obs_out.unsafe_offset(ob + 19).unsafe_store(jv2 * Float32(0.1))
    obs_out.unsafe_offset(ob + 20).unsafe_store(jv3 * Float32(0.1))
    obs_out.unsafe_offset(ob + 21).unsafe_store(contacts_acc)
    obs_out.unsafe_offset(ob + 22).unsafe_store(p_l1[1])
    obs_out.unsafe_offset(ob + 23).unsafe_store(p_r1[1])


def _flintgym_v6_multibody_step_gpu_kernel(
    num_envs: Int32,
    dt: Float32,
    substeps: Int32,
    num_colliders: Int32,
    colliders: FP,
    px: FP, py: FP, pz: FP,
    vx: FP, vy: FP, vz: FP,
    qx: FP, qy: FP, qz: FP, qw: FP,
    wx: FP, wy: FP, wz: FP,
    j_ang: FP, j_vel: FP, actions: FP,
    limb_pos: FP, limb_quat: FP, contact_cnt: FP, obs_out: FP,
):
    var env = Int(global_idx.x)
    if env >= Int(num_envs):
        return
    _step_gpu_batched_physics_env(
        env, dt, Int(substeps), Int(num_colliders), colliders,
        px, py, pz, vx, vy, vz, qx, qy, qz, qw, wx, wy, wz,
        j_ang, j_vel, actions, limb_pos, limb_quat, contact_cnt, obs_out,
    )


struct GpuBatchedPhysicsWorld(Movable):
    """Batched multi-body rigid + articulated physics world mirroring real multi-collider scenes
    (planes, spheres, boxes, heightfields) with hierarchical per-limb FK on both CPU and MAX GPU."""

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

    var gpu_ctx: Optional[DeviceContext]
    var gpu_ready: Bool
    var d_cols: Optional[DeviceBuffer[DType.float32]]
    var d_px: Optional[DeviceBuffer[DType.float32]]; var d_py: Optional[DeviceBuffer[DType.float32]]; var d_pz: Optional[DeviceBuffer[DType.float32]]
    var d_vx: Optional[DeviceBuffer[DType.float32]]; var d_vy: Optional[DeviceBuffer[DType.float32]]; var d_vz: Optional[DeviceBuffer[DType.float32]]
    var d_qx: Optional[DeviceBuffer[DType.float32]]; var d_qy: Optional[DeviceBuffer[DType.float32]]; var d_qz: Optional[DeviceBuffer[DType.float32]]; var d_qw: Optional[DeviceBuffer[DType.float32]]
    var d_wx: Optional[DeviceBuffer[DType.float32]]; var d_wy: Optional[DeviceBuffer[DType.float32]]; var d_wz: Optional[DeviceBuffer[DType.float32]]
    var d_ja: Optional[DeviceBuffer[DType.float32]]; var d_jv: Optional[DeviceBuffer[DType.float32]]
    var d_lpos: Optional[DeviceBuffer[DType.float32]]; var d_lquat: Optional[DeviceBuffer[DType.float32]]
    var d_cc: Optional[DeviceBuffer[DType.float32]]; var d_obs: Optional[DeviceBuffer[DType.float32]]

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

        self.gpu_ctx = None
        self.gpu_ready = False
        self.d_cols = None
        self.d_px = None; self.d_py = None; self.d_pz = None
        self.d_vx = None; self.d_vy = None; self.d_vz = None
        self.d_qx = None; self.d_qy = None; self.d_qz = None; self.d_qw = None
        self.d_wx = None; self.d_wy = None; self.d_wz = None
        self.d_ja = None; self.d_jv = None
        self.d_lpos = None; self.d_lquat = None
        self.d_cc = None; self.d_obs = None

        self.add_collider(BatchedColliderSpec.ground_plane(Float32(0.0), Float32(0.85)))

    def clear_colliders(mut self):
        self.colliders.clear()
        self.num_colliders = 0
        self.gpu_ready = False

    def add_collider(mut self, spec: BatchedColliderSpec):
        self.colliders.append(Float32(spec.kind))
        self.colliders.append(spec.cx)
        self.colliders.append(spec.cy)
        self.colliders.append(spec.cz)
        self.colliders.append(spec.hx)
        self.colliders.append(spec.hy)
        self.colliders.append(spec.hz)
        self.colliders.append(spec.friction)
        self.num_colliders += 1
        self.gpu_ready = False

    def sync_static_colliders_from_physics_world(mut self, phys: PhysicsWorld) -> Int:
        """Mirror static box and sphere colliders from a live `PhysicsWorld` into every RL arena."""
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

    def step_cpu(mut self, actions: List[Float32]):
        var colp = FP(unsafe_from_address=Int(self.colliders.unsafe_ptr()))
        var pxp = FP(unsafe_from_address=Int(self.px.unsafe_ptr()))
        var pyp = FP(unsafe_from_address=Int(self.py.unsafe_ptr()))
        var pzp = FP(unsafe_from_address=Int(self.pz.unsafe_ptr()))
        var vxp = FP(unsafe_from_address=Int(self.vx.unsafe_ptr()))
        var vyp = FP(unsafe_from_address=Int(self.vy.unsafe_ptr()))
        var vzp = FP(unsafe_from_address=Int(self.vz.unsafe_ptr()))
        var qxp = FP(unsafe_from_address=Int(self.qx.unsafe_ptr()))
        var qyp = FP(unsafe_from_address=Int(self.qy.unsafe_ptr()))
        var qzp = FP(unsafe_from_address=Int(self.qz.unsafe_ptr()))
        var qwp = FP(unsafe_from_address=Int(self.qw.unsafe_ptr()))
        var wxp = FP(unsafe_from_address=Int(self.wx.unsafe_ptr()))
        var wyp = FP(unsafe_from_address=Int(self.wy.unsafe_ptr()))
        var wzp = FP(unsafe_from_address=Int(self.wz.unsafe_ptr()))
        var jap = FP(unsafe_from_address=Int(self.j_ang.unsafe_ptr()))
        var jvp = FP(unsafe_from_address=Int(self.j_vel.unsafe_ptr()))
        var ap = FP(unsafe_from_address=Int(actions.unsafe_ptr()))
        var lpp = FP(unsafe_from_address=Int(self.limb_pos.unsafe_ptr()))
        var lqp = FP(unsafe_from_address=Int(self.limb_quat.unsafe_ptr()))
        var ccp = FP(unsafe_from_address=Int(self.contact_counts.unsafe_ptr()))
        var obp = FP(unsafe_from_address=Int(self.obs.unsafe_ptr()))
        for e in range(self.num_envs):
            _step_gpu_batched_physics_env(
                e, self.dt, self.substeps, self.num_colliders, colp,
                pxp, pyp, pzp, vxp, vyp, vzp, qxp, qyp, qzp, qwp, wxp, wyp, wzp,
                jap, jvp, ap, lpp, lqp, ccp, obp,
            )
        var _ka_a = Int(Pointer(to=actions))
        _ = _ka_a
        self.total_env_steps += self.num_envs

    def ensure_gpu_resident(mut self) raises:
        if not self.gpu_ctx:
            var ctx = DeviceContext()
            self.gpu_ctx = ctx^
        if self.gpu_ready:
            return
        ref ctx = self.gpu_ctx.value()
        var ne = self.num_envs

        def _up(c: DeviceContext, src: List[Float32]) raises -> DeviceBuffer[DType.float32]:
            var n = max(1, len(src))
            var db = c.enqueue_create_buffer[DType.float32](n)
            if len(src) > 0:
                with db.map_to_host() as hb:
                    _ = external_call["memcpy", Int](Int(hb.unsafe_ptr()), Int(src.unsafe_ptr()), len(src) * 4)
            return db^

        self.d_cols = _up(ctx, self.colliders)
        self.d_px = _up(ctx, self.px); self.d_py = _up(ctx, self.py); self.d_pz = _up(ctx, self.pz)
        self.d_vx = _up(ctx, self.vx); self.d_vy = _up(ctx, self.vy); self.d_vz = _up(ctx, self.vz)
        self.d_qx = _up(ctx, self.qx); self.d_qy = _up(ctx, self.qy); self.d_qz = _up(ctx, self.qz); self.d_qw = _up(ctx, self.qw)
        self.d_wx = _up(ctx, self.wx); self.d_wy = _up(ctx, self.wy); self.d_wz = _up(ctx, self.wz)
        self.d_ja = _up(ctx, self.j_ang); self.d_jv = _up(ctx, self.j_vel)
        self.d_lpos = ctx.enqueue_create_buffer[DType.float32](ne * BATCH_MB_LIMBS * 3)
        self.d_lquat = ctx.enqueue_create_buffer[DType.float32](ne * BATCH_MB_LIMBS * 4)
        self.d_cc = ctx.enqueue_create_buffer[DType.float32](ne)
        self.d_obs = ctx.enqueue_create_buffer[DType.float32](ne * BATCH_MB_OBS_DIM)
        ctx.synchronize()
        self.gpu_ready = True

    def step_gpu_resident(mut self, d_actions: FP, sync: Bool = False) raises:
        """Advance all multi-body collider arenas on MAX GPU with zero host round-trips."""
        self.ensure_gpu_resident()
        ref ctx = self.gpu_ctx.value()
        var ne = self.num_envs
        var blk = 128
        ctx.enqueue_function[_flintgym_v6_multibody_step_gpu_kernel](
            Int32(ne), self.dt, Int32(self.substeps), Int32(self.num_colliders),
            _dptr(self.d_cols.value()),
            _dptr(self.d_px.value()), _dptr(self.d_py.value()), _dptr(self.d_pz.value()),
            _dptr(self.d_vx.value()), _dptr(self.d_vy.value()), _dptr(self.d_vz.value()),
            _dptr(self.d_qx.value()), _dptr(self.d_qy.value()), _dptr(self.d_qz.value()), _dptr(self.d_qw.value()),
            _dptr(self.d_wx.value()), _dptr(self.d_wy.value()), _dptr(self.d_wz.value()),
            _dptr(self.d_ja.value()), _dptr(self.d_jv.value()), d_actions,
            _dptr(self.d_lpos.value()), _dptr(self.d_lquat.value()),
            _dptr(self.d_cc.value()), _dptr(self.d_obs.value()),
            grid_dim=(ne + blk - 1) // blk,
            block_dim=blk,
        )
        if sync:
            ctx.synchronize()
        self.total_env_steps += ne
        self.gpu_step_dispatches += 1

    def limb_world_position(self, env: Int, limb: Int) -> Vec3:
        var b = (env * BATCH_MB_LIMBS + limb) * 3
        return Vec3(self.limb_pos[b + 0], self.limb_pos[b + 1], self.limb_pos[b + 2])

    def limb_world_quaternion(self, env: Int, limb: Int) -> Tuple[Float32, Float32, Float32, Float32]:
        var b = (env * BATCH_MB_LIMBS + limb) * 4
        return (self.limb_quat[b + 0], self.limb_quat[b + 1], self.limb_quat[b + 2], self.limb_quat[b + 3])


comptime GYM_FS_MAX_DOFS: Int = 32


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


def _step_gpu_featherstone_3dof_env(
    env: Int,
    num_dofs: Int,
    dt: Float32,
    substeps: Int,
    target_vx: Float32,
    max_ep_steps: Int,
    use_free_base: Bool,
    num_colliders: Int,
    colliders: FP,      # [num_colliders * BATCH_COL_STRIDE]
    parent_idx: FP,     # [num_dofs]
    link_len: FP,       # [num_dofs]
    link_mass: FP,      # [num_dofs]
    joint_axis: FP,     # [num_dofs * 3]
    link_offset: FP,    # [num_dofs * 3]
    joint_kp: FP,       # [num_dofs]
    joint_kd: FP,       # [num_dofs]
    root_pos: FP,       # [N_ENVS * 3]
    root_quat: FP,      # [N_ENVS * 4]
    root_vel: FP,       # [N_ENVS * 3]
    root_angvel: FP,    # [N_ENVS * 3]
    q: FP,              # [N_ENVS * num_dofs]
    qd: FP,             # [N_ENVS * num_dofs]
    actions: FP,        # [N_ENVS * num_dofs]
    link_pos: FP,       # [N_ENVS * num_dofs * 3]
    contact_cnt: FP,    # [N_ENVS]
    obs_out: FP,        # [N_ENVS * GYM_V2_3DOF_OBS_DIM] (108-dim heading-local 1:1 AmpSomaBridge)
    rew_out: FP,        # [N_ENVS]
    done_out: FP,       # [N_ENVS]
    step_cnt: FP,       # [N_ENVS]
):
    """Unified 3D Articulated-Body Algorithm (ABA) + `BatchedColliderSpec` SDF solver emitting
    native 108-dim `GYM_V2_3DOF_OBS_DIM` heading-local observations matching `AmpSomaBridge` 1:1."""
    var nd = min(GYM_FS_MAX_DOFS, max(1, num_dofs))
    var sub_dt = dt / Float32(max(1, substeps))
    var base = env * num_dofs
    var pbase = env * num_dofs * 3
    var r3 = env * 3
    var r4 = env * 4
    var g = Float32(9.81)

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

    var q_loc = StaticTuple[Float32, GYM_FS_MAX_DOFS](fill=Float32(0.0))
    var qd_loc = StaticTuple[Float32, GYM_FS_MAX_DOFS](fill=Float32(0.0))
    var act_loc = StaticTuple[Float32, GYM_FS_MAX_DOFS](fill=Float32(0.0))
    for j in range(nd):
        q_loc[j] = q.unsafe_offset(base + j).unsafe_load()
        qd_loc[j] = qd.unsafe_offset(base + j).unsafe_load()
        act_loc[j] = _clamp(actions.unsafe_offset(base + j).unsafe_load(), Float32(-2.0), Float32(2.0))

    var contacts = Float32(0.0)
    var contact_flags = StaticTuple[Float32, 4](fill=Float32(0.0))
    var wqx = StaticTuple[Float32, GYM_FS_MAX_DOFS](fill=Float32(0.0))
    var wqy = StaticTuple[Float32, GYM_FS_MAX_DOFS](fill=Float32(0.0))
    var wqz = StaticTuple[Float32, GYM_FS_MAX_DOFS](fill=Float32(0.0))
    var wqw = StaticTuple[Float32, GYM_FS_MAX_DOFS](fill=Float32(1.0))
    var jpx = StaticTuple[Float32, GYM_FS_MAX_DOFS](fill=Float32(0.0))
    var jpy = StaticTuple[Float32, GYM_FS_MAX_DOFS](fill=Float32(0.0))
    var jpz = StaticTuple[Float32, GYM_FS_MAX_DOFS](fill=Float32(0.0))
    var epx = StaticTuple[Float32, GYM_FS_MAX_DOFS](fill=Float32(0.0))
    var epy = StaticTuple[Float32, GYM_FS_MAX_DOFS](fill=Float32(0.0))
    var epz = StaticTuple[Float32, GYM_FS_MAX_DOFS](fill=Float32(0.0))
    var lvx = StaticTuple[Float32, GYM_FS_MAX_DOFS](fill=Float32(0.0))
    var lvy = StaticTuple[Float32, GYM_FS_MAX_DOFS](fill=Float32(0.0))
    var lvz = StaticTuple[Float32, GYM_FS_MAX_DOFS](fill=Float32(0.0))
    var lwx = StaticTuple[Float32, GYM_FS_MAX_DOFS](fill=Float32(0.0))
    var lwy = StaticTuple[Float32, GYM_FS_MAX_DOFS](fill=Float32(0.0))
    var lwz = StaticTuple[Float32, GYM_FS_MAX_DOFS](fill=Float32(0.0))
    var ax_wx = StaticTuple[Float32, GYM_FS_MAX_DOFS](fill=Float32(0.0))
    var ax_wy = StaticTuple[Float32, GYM_FS_MAX_DOFS](fill=Float32(0.0))
    var ax_wz = StaticTuple[Float32, GYM_FS_MAX_DOFS](fill=Float32(1.0))
    var f_ext_x = StaticTuple[Float32, GYM_FS_MAX_DOFS](fill=Float32(0.0))
    var f_ext_y = StaticTuple[Float32, GYM_FS_MAX_DOFS](fill=Float32(0.0))
    var f_ext_z = StaticTuple[Float32, GYM_FS_MAX_DOFS](fill=Float32(0.0))
    var t_ext_x = StaticTuple[Float32, GYM_FS_MAX_DOFS](fill=Float32(0.0))
    var t_ext_y = StaticTuple[Float32, GYM_FS_MAX_DOFS](fill=Float32(0.0))
    var t_ext_z = StaticTuple[Float32, GYM_FS_MAX_DOFS](fill=Float32(0.0))
    var art_I = StaticTuple[Float32, GYM_FS_MAX_DOFS](fill=Float32(1.0))
    var art_m = StaticTuple[Float32, GYM_FS_MAX_DOFS](fill=Float32(1.0))
    var art_tau = StaticTuple[Float32, GYM_FS_MAX_DOFS](fill=Float32(0.0))

    for _ in range(max(1, substeps)):
        var root_fx = Float32(0.0)
        var root_fy = Float32(0.0)
        var root_fz = Float32(0.0)
        var root_tx = Float32(0.0)
        var root_ty = Float32(0.0)
        var root_tz = Float32(0.0)
        var total_mass = Float32(12.0)

        # Pass 1: 3D Forward Kinematics, Link Spatial Velocities & 3D SDF Contacts
        for j in range(nd):
            var par = Int(parent_idx.unsafe_offset(j).unsafe_load())
            var ll = max(Float32(0.05), link_len.unsafe_offset(j).unsafe_load())
            var lm = max(Float32(0.05), link_mass.unsafe_offset(j).unsafe_load())
            total_mass += lm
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
            var pvx = rvx; var pvy = rvy; var pvz = rvz
            var pwx = rwx; var pwy = rwy; var pwz = rwz
            if par >= 0 and par < j:
                pqx = wqx[par]; pqy = wqy[par]; pqz = wqz[par]; pqw = wqw[par]
                ppx = epx[par]; ppy = epy[par]; ppz = epz[par]
                pvx = lvx[par]; pvy = lvy[par]; pvz = lvz[par]
                pwx = lwx[par]; pwy = lwy[par]; pwz = lwz[par]

            var off_w = _qrot_f32(pqx, pqy, pqz, pqw, offx, offy, offz)
            var ox = ppx + off_w[0]
            var oy = ppy + off_w[1]
            var oz = ppz + off_w[2]
            jpx[j] = ox; jpy[j] = oy; jpz[j] = oz

            var half_q = q_loc[j] * Float32(0.5)
            var sq = sin(half_q); var cq = cos(half_q)
            var qj = _qmul_f32(pqx, pqy, pqz, pqw, ax * sq, ay * sq, az * sq, cq)
            var qn = Float32(1.0) / sqrt(qj[0] * qj[0] + qj[1] * qj[1] + qj[2] * qj[2] + qj[3] * qj[3] + Float32(1.0e-12))
            wqx[j] = qj[0] * qn; wqy[j] = qj[1] * qn; wqz[j] = qj[2] * qn; wqw[j] = qj[3] * qn

            var aw = _qrot_f32(pqx, pqy, pqz, pqw, ax, ay, az)
            ax_wx[j] = aw[0]; ax_wy[j] = aw[1]; ax_wz[j] = aw[2]

            # Link bone along local -Y (length ll)
            var bone_w = _qrot_f32(wqx[j], wqy[j], wqz[j], wqw[j], Float32(0.0), -ll, Float32(0.0))
            var ex = ox + bone_w[0]
            var ey = oy + bone_w[1]
            var ez = oz + bone_w[2]
            epx[j] = ex; epy[j] = ey; epz[j] = ez

            var wx_j = pwx + aw[0] * qd_loc[j]
            var wy_j = pwy + aw[1] * qd_loc[j]
            var wz_j = pwz + aw[2] * qd_loc[j]
            lwx[j] = wx_j; lwy[j] = wy_j; lwz[j] = wz_j

            var arm_x = ex - ox; var arm_y = ey - oy; var arm_z = ez - oz
            var vx_j = pvx + (wy_j * arm_z - wz_j * arm_y)
            var vy_j = pvy + (wz_j * arm_x - wx_j * arm_z)
            var vz_j = pvz + (wx_j * arm_y - wy_j * arm_x)
            lvx[j] = vx_j; lvy[j] = vy_j; lvz[j] = vz_j

            # Gravity force & moment about joint origin
            var fx = Float32(0.0)
            var fy = -lm * g
            var fz = Float32(0.0)
            var hx = arm_x * Float32(0.5); var hy = arm_y * Float32(0.5); var hz = arm_z * Float32(0.5)
            var tx = hy * fz - hz * fy
            var ty = hz * fx - hx * fz
            var tz = hx * fy - hy * fx

            # 3D BatchedColliderSpec SDF contact forces + Coulomb friction
            for ci in range(num_colliders):
                var sdf = _batched_collider_sdf(colliders, ci, ex, ey, ez)
                var pen = Float32(0.04) - sdf[0]
                if pen > Float32(0.0):
                    contacts += Float32(1.0)
                    contact_flags[j & 3] = Float32(1.0)
                    var nx = sdf[1]; var ny = sdf[2]; var nz = sdf[3]; var mu = sdf[4]
                    var vn = vx_j * nx + vy_j * ny + vz_j * nz
                    var fn_mag = max(Float32(0.0), Float32(220.0) * pen - Float32(18.0) * vn)
                    var cfx = nx * fn_mag
                    var cfy = ny * fn_mag
                    var cfz = nz * fn_mag
                    var vtx = vx_j - nx * vn
                    var vty = vy_j - ny * vn
                    var vtz = vz_j - nz * vn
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

            f_ext_x[j] = fx; f_ext_y[j] = fy; f_ext_z[j] = fz
            t_ext_x[j] = tx; t_ext_y[j] = ty; t_ext_z[j] = tz
            art_I[j] = max(Float32(1.0e-3), lm * ll * ll * Float32(0.333333))
            art_m[j] = lm

        # Pass 2: Backward ABA Articulated-Inertia & Wrench Accumulation (leaves -> root)
        for rev in range(nd):
            var j = nd - 1 - rev
            var kp = joint_kp.unsafe_offset(j).unsafe_load()
            var kd = joint_kd.unsafe_offset(j).unsafe_load()
            var tau_pd = kp * (act_loc[j] - q_loc[j]) - kd * qd_loc[j]
            var tau_ext = t_ext_x[j] * ax_wx[j] + t_ext_y[j] * ax_wy[j] + t_ext_z[j] * ax_wz[j]
            var tau_net = tau_pd + tau_ext
            art_tau[j] = tau_net

            var par = Int(parent_idx.unsafe_offset(j).unsafe_load())
            if par >= 0 and par < j:
                var dx = jpx[j] - jpx[par]
                var dy = jpy[j] - jpy[par]
                var dz = jpz[j] - jpz[par]
                var d2 = dx * dx + dy * dy + dz * dz
                # Parallel-axis articulated inertia transfer & reduced wrench transfer to parent
                var sub_m = art_m[j]
                art_m[par] += sub_m
                art_I[par] += sub_m * d2 + art_I[j] * Float32(0.25)
                f_ext_x[par] += f_ext_x[j]
                f_ext_y[par] += f_ext_y[j]
                f_ext_z[par] += f_ext_z[j]
                t_ext_x[par] += (dy * f_ext_z[j] - dz * f_ext_y[j]) + t_ext_x[j] * Float32(0.35)
                t_ext_y[par] += (dz * f_ext_x[j] - dx * f_ext_z[j]) + t_ext_y[j] * Float32(0.35)
                t_ext_z[par] += (dx * f_ext_y[j] - dy * f_ext_x[j]) + t_ext_z[j] * Float32(0.35)
            else:
                var dx = jpx[j] - rx; var dy = jpy[j] - ry; var dz = jpz[j] - rz
                root_fx += f_ext_x[j]; root_fy += f_ext_y[j]; root_fz += f_ext_z[j]
                root_tx += (dy * f_ext_z[j] - dz * f_ext_y[j]) + t_ext_x[j] * Float32(0.25)
                root_ty += (dz * f_ext_x[j] - dx * f_ext_z[j]) + t_ext_y[j] * Float32(0.25)
                root_tz += (dx * f_ext_y[j] - dy * f_ext_x[j]) + t_ext_z[j] * Float32(0.25)

        # Pass 3: Forward ABA Joint Accelerations + 3D Free-Base Integration
        for j in range(nd):
            var qdd = _clamp(art_tau[j] / max(Float32(1.0e-3), art_I[j]), Float32(-120.0), Float32(120.0))
            qd_loc[j] = _clamp(qd_loc[j] + qdd * sub_dt, Float32(-25.0), Float32(25.0))
            q_loc[j] = _clamp(q_loc[j] + qd_loc[j] * sub_dt, Float32(-3.14), Float32(3.14))

        if use_free_base:
            # Root body SDF contact against colliders (pelvis sphere radius 0.16)
            for ci in range(num_colliders):
                var sdf = _batched_collider_sdf(colliders, ci, rx, ry, rz)
                var pen = Float32(0.16) - sdf[0]
                if pen > Float32(0.0):
                    contacts += Float32(1.0)
                    var nx = sdf[1]; var ny = sdf[2]; var nz = sdf[3]; var mu = sdf[4]
                    var vn = rvx * nx + rvy * ny + rvz * nz
                    var fn_mag = max(Float32(0.0), Float32(420.0) * pen - Float32(28.0) * vn)
                    root_fx += nx * fn_mag; root_fy += ny * fn_mag; root_fz += nz * fn_mag
                    var vtx = rvx - nx * vn; var vty = rvy - ny * vn; var vtz = rvz - nz * vn
                    var vtl = sqrt(vtx * vtx + vty * vty + vtz * vtz + Float32(1.0e-8))
                    if vtl > Float32(1.0e-4) and mu > Float32(0.0):
                        var ft = min(mu * fn_mag, Float32(18.0) * total_mass * vtl)
                        root_fx -= (vtx / vtl) * ft; root_fy -= (vty / vtl) * ft; root_fz -= (vtz / vtl) * ft
            var inv_m = Float32(1.0) / max(Float32(1.0), total_mass)
            var root_inv_i = Float32(1.0) / max(Float32(0.5), total_mass * Float32(0.08))
            rvx = _clamp(rvx + (root_fx * inv_m) * sub_dt, Float32(-30.0), Float32(30.0))
            rvy = _clamp(rvy + (root_fy * inv_m - g * Float32(0.25)) * sub_dt, Float32(-30.0), Float32(30.0))
            rvz = _clamp(rvz + (root_fz * inv_m) * sub_dt, Float32(-30.0), Float32(30.0))
            rx += rvx * sub_dt; ry += rvy * sub_dt; rz += rvz * sub_dt
            rwx = _clamp((rwx + root_tx * root_inv_i * sub_dt) * Float32(0.985), Float32(-20.0), Float32(20.0))
            rwy = _clamp((rwy + root_ty * root_inv_i * sub_dt) * Float32(0.985), Float32(-20.0), Float32(20.0))
            rwz = _clamp((rwz + root_tz * root_inv_i * sub_dt) * Float32(0.985), Float32(-20.0), Float32(20.0))
            var wmag = sqrt(rwx * rwx + rwy * rwy + rwz * rwz)
            if wmag > Float32(1.0e-6):
                var ha = Float32(0.5) * wmag * sub_dt
                var sh = sin(ha) / wmag
                var dq = _qmul_f32(rwx * sh, rwy * sh, rwz * sh, cos(ha), rqx, rqy, rqz, rqw)
                var qn = Float32(1.0) / sqrt(dq[0] * dq[0] + dq[1] * dq[1] + dq[2] * dq[2] + dq[3] * dq[3] + Float32(1.0e-12))
                rqx = dq[0] * qn; rqy = dq[1] * qn; rqz = dq[2] * qn; rqw = dq[3] * qn

    # Write back state & world link positions
    for j in range(nd):
        q.unsafe_offset(base + j).unsafe_store(q_loc[j])
        qd.unsafe_offset(base + j).unsafe_store(qd_loc[j])
        link_pos.unsafe_offset(pbase + j * 3 + 0).unsafe_store(epx[j])
        link_pos.unsafe_offset(pbase + j * 3 + 1).unsafe_store(epy[j])
        link_pos.unsafe_offset(pbase + j * 3 + 2).unsafe_store(epz[j])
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

    # Reward, termination & episode auto-reset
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
    var ob = env * GYM_V2_3DOF_OBS_DIM
    var yaw = atan2(Float32(2.0) * (rqw * rqy + rqx * rqz), Float32(1.0) - Float32(2.0) * (rqy * rqy + rqz * rqz))
    var cy = cos(-yaw * Float32(0.5)); var sy = sin(-yaw * Float32(0.5))
    var v_loc = _qrot_f32(Float32(0.0), sy, Float32(0.0), cy, rvx, rvy, rvz)
    var w_loc = _qrot_f32(Float32(0.0), sy, Float32(0.0), cy, rwx, rwy, rwz)
    var q_loc_r = _qmul_f32(Float32(0.0), sy, Float32(0.0), cy, rqx, rqy, rqz, rqw)
    obs_out.unsafe_offset(ob + 0).unsafe_store(_clamp(ry, Float32(-2.0), Float32(4.0)))
    obs_out.unsafe_offset(ob + 1).unsafe_store(_clamp(v_loc[0] * Float32(0.25), Float32(-4.0), Float32(4.0)))
    obs_out.unsafe_offset(ob + 2).unsafe_store(_clamp(v_loc[1] * Float32(0.25), Float32(-4.0), Float32(4.0)))
    obs_out.unsafe_offset(ob + 3).unsafe_store(_clamp(v_loc[2] * Float32(0.25), Float32(-4.0), Float32(4.0)))
    obs_out.unsafe_offset(ob + 4).unsafe_store(q_loc_r[0])
    obs_out.unsafe_offset(ob + 5).unsafe_store(q_loc_r[1])
    obs_out.unsafe_offset(ob + 6).unsafe_store(q_loc_r[2])
    obs_out.unsafe_offset(ob + 7).unsafe_store(q_loc_r[3])
    obs_out.unsafe_offset(ob + 8).unsafe_store(_clamp(w_loc[0] * Float32(0.2), Float32(-4.0), Float32(4.0)))
    obs_out.unsafe_offset(ob + 9).unsafe_store(_clamp(w_loc[1] * Float32(0.2), Float32(-4.0), Float32(4.0)))
    obs_out.unsafe_offset(ob + 10).unsafe_store(_clamp(w_loc[2] * Float32(0.2), Float32(-4.0), Float32(4.0)))

    var base_q = 11
    var base_w = 11 + GYM_V2_NUM_LIMBS * 3
    for j in range(GYM_V2_NUM_LIMBS):
        if j == 0:
            obs_out.unsafe_offset(ob + base_q + 0).unsafe_store(_clamp(q_loc_r[0] * Float32(2.0), Float32(-3.15), Float32(3.15)))
            obs_out.unsafe_offset(ob + base_q + 1).unsafe_store(_clamp(q_loc_r[1] * Float32(2.0), Float32(-3.15), Float32(3.15)))
            obs_out.unsafe_offset(ob + base_q + 2).unsafe_store(_clamp(q_loc_r[2] * Float32(2.0), Float32(-3.15), Float32(3.15)))
            obs_out.unsafe_offset(ob + base_w + 0).unsafe_store(_clamp(w_loc[0] * Float32(0.1), Float32(-4.0), Float32(4.0)))
            obs_out.unsafe_offset(ob + base_w + 1).unsafe_store(_clamp(w_loc[1] * Float32(0.1), Float32(-4.0), Float32(4.0)))
            obs_out.unsafe_offset(ob + base_w + 2).unsafe_store(_clamp(w_loc[2] * Float32(0.1), Float32(-4.0), Float32(4.0)))
        else:
            var src = j - 1
            if src < nd:
                var ax = joint_axis.unsafe_offset(src * 3 + 0).unsafe_load()
                var ay = joint_axis.unsafe_offset(src * 3 + 1).unsafe_load()
                var az = joint_axis.unsafe_offset(src * 3 + 2).unsafe_load()
                var qv = _clamp(q_loc[src], Float32(-3.15), Float32(3.15))
                var wv = _clamp(qd_loc[src] * Float32(0.1), Float32(-4.0), Float32(4.0))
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
    num_envs: Int32,
    num_dofs: Int32,
    dt: Float32,
    substeps: Int32,
    target_vx: Float32,
    max_ep_steps: Int32,
    use_free_base: Int32,
    num_colliders: Int32,
    colliders: FP,
    parent_idx: FP,
    link_len: FP,
    link_mass: FP,
    joint_axis: FP,
    link_offset: FP,
    joint_kp: FP,
    joint_kd: FP,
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
):
    """Unified 3D ABA + `BatchedColliderSpec` SDF GPU RL kernel emitting native 108-dim
    `GYM_V2_3DOF_OBS_DIM` heading-local observations matching `AmpSomaBridge` 1:1."""
    var env = Int(global_idx.x)
    if env >= Int(num_envs):
        return
    _step_gpu_featherstone_3dof_env(
        env, Int(num_dofs), dt, Int(substeps), target_vx, Int(max_ep_steps),
        use_free_base != 0, Int(num_colliders),
        colliders, parent_idx, link_len, link_mass, joint_axis, link_offset, joint_kp, joint_kd,
        root_pos, root_quat, root_vel, root_angvel, q, qd, actions, link_pos, contact_cnt,
        obs_out, rew_out, done_out, step_cnt,
    )


struct GpuFeatherstoneBatchedWorld(Movable):
    """Unified 3D ABA + `BatchedColliderSpec` SDF GPU `FeatherstoneArticulation` RL world
    emitting native 108-dim `GYM_V2_3DOF_OBS_DIM` heading-local observations (`AmpSomaBridge` 1:1)."""

    var num_envs: Int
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
    var gpu_ctx: Optional[DeviceContext]
    var gpu_ready: Bool
    var d_cols: Optional[DeviceBuffer[DType.float32]]
    var d_par: Optional[DeviceBuffer[DType.float32]]
    var d_len: Optional[DeviceBuffer[DType.float32]]
    var d_mass: Optional[DeviceBuffer[DType.float32]]
    var d_axis: Optional[DeviceBuffer[DType.float32]]
    var d_off: Optional[DeviceBuffer[DType.float32]]
    var d_kp: Optional[DeviceBuffer[DType.float32]]
    var d_kd: Optional[DeviceBuffer[DType.float32]]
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
    var total_env_steps: Int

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
    ):
        var ne = max(1, num_envs)
        var nd = max(1, min(GYM_FS_MAX_DOFS, num_dofs))
        self.num_envs = ne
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
        self.parent_idx = List[Float32](capacity=nd)
        self.link_len = List[Float32](length=nd, fill=Float32(0.35))
        self.link_mass = List[Float32](length=nd, fill=Float32(1.5))
        self.joint_axis = List[Float32](capacity=nd * 3)
        self.link_offset = List[Float32](length=nd * 3, fill=Float32(0.0))
        self.joint_kp = List[Float32](length=nd, fill=Float32(40.0))
        self.joint_kd = List[Float32](length=nd, fill=Float32(4.0))
        for j in range(nd):
            self.parent_idx.append(Float32(j - 1))
            self.joint_axis.append(Float32(0.0))
            self.joint_axis.append(Float32(0.0))
            self.joint_axis.append(Float32(1.0))
        self.root_pos = List[Float32](capacity=ne * 3)
        self.root_quat = List[Float32](capacity=ne * 4)
        for _ in range(ne):
            self.root_pos.extend([Float32(0.0), Float32(0.95), Float32(0.0)])
            self.root_quat.extend([Float32(0.0), Float32(0.0), Float32(0.0), Float32(1.0)])
        self.root_vel = List[Float32](length=ne * 3, fill=Float32(0.0))
        self.root_angvel = List[Float32](length=ne * 3, fill=Float32(0.0))
        self.q = List[Float32](length=ne * nd, fill=Float32(0.0))
        self.qd = List[Float32](length=ne * nd, fill=Float32(0.0))
        self.link_pos = List[Float32](length=ne * nd * 3, fill=Float32(0.0))
        self.contact_cnt = List[Float32](length=ne, fill=Float32(0.0))
        self.obs = List[Float32](length=ne * GYM_V2_3DOF_OBS_DIM, fill=Float32(0.0))
        self.rew = List[Float32](length=ne, fill=Float32(0.0))
        self.done = List[Float32](length=ne, fill=Float32(0.0))
        self.step_cnt = List[Float32](length=ne, fill=Float32(0.0))
        self.gpu_ctx = None
        self.gpu_ready = False
        self.d_cols = None; self.d_par = None; self.d_len = None; self.d_mass = None
        self.d_axis = None; self.d_off = None; self.d_kp = None; self.d_kd = None
        self.d_rpos = None; self.d_rquat = None; self.d_rvel = None; self.d_rangvel = None
        self.d_q = None; self.d_qd = None; self.d_lpos = None; self.d_cc = None
        self.d_obs = None; self.d_rew = None; self.d_done = None; self.d_sc = None
        self.total_env_steps = 0

    @staticmethod
    def from_featherstone(
        art: FeatherstoneArticulation,
        colliders: List[BatchedColliderSpec],
        num_envs: Int = 64,
        dt: Float32 = 1.0 / 60.0,
        substeps: Int = 4,
    ) -> GpuFeatherstoneBatchedWorld:
        """Compiles any arbitrary-DOF `FeatherstoneArticulation` + `BatchedColliderSpec`s into a 3D ABA GPU world."""
        var nd = max(1, min(GYM_FS_MAX_DOFS, len(art.links)))
        var free_b = len(art.links) > 0 and art.links[0].dof == 6
        var w = GpuFeatherstoneBatchedWorld(num_envs, nd, colliders, dt, substeps, free_b)
        for j in range(min(nd, len(art.links))):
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
        return w^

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
        var p_rp = FP(unsafe_from_address=Int(self.root_pos.unsafe_ptr()))
        var p_rq = FP(unsafe_from_address=Int(self.root_quat.unsafe_ptr()))
        var p_rv = FP(unsafe_from_address=Int(self.root_vel.unsafe_ptr()))
        var p_rw = FP(unsafe_from_address=Int(self.root_angvel.unsafe_ptr()))
        var p_q = FP(unsafe_from_address=Int(self.q.unsafe_ptr()))
        var p_qd = FP(unsafe_from_address=Int(self.qd.unsafe_ptr()))
        var p_act = FP(unsafe_from_address=Int(actions.unsafe_ptr()))
        var p_lp = FP(unsafe_from_address=Int(self.link_pos.unsafe_ptr()))
        var p_cc = FP(unsafe_from_address=Int(self.contact_cnt.unsafe_ptr()))
        var p_obs = FP(unsafe_from_address=Int(self.obs.unsafe_ptr()))
        var p_rew = FP(unsafe_from_address=Int(self.rew.unsafe_ptr()))
        var p_done = FP(unsafe_from_address=Int(self.done.unsafe_ptr()))
        var p_sc = FP(unsafe_from_address=Int(self.step_cnt.unsafe_ptr()))
        for e in range(self.num_envs):
            _step_gpu_featherstone_3dof_env(
                e, self.num_dofs, self.dt, self.substeps, self.target_vx, self.max_episode_steps,
                self.use_free_base, self.num_colliders,
                p_cols, p_par, p_len, p_mass, p_axis, p_off, p_kp, p_kd,
                p_rp, p_rq, p_rv, p_rw, p_q, p_qd, p_act, p_lp, p_cc,
                p_obs, p_rew, p_done, p_sc,
            )
        var _ka = Int(Pointer(to=actions))
        _ = _ka
        self.total_env_steps += self.num_envs

    def ensure_gpu_resident(mut self) raises:
        if not self.gpu_ctx:
            self.gpu_ctx = DeviceContext()
        if self.gpu_ready:
            return
        ref ctx = self.gpu_ctx.value()
        def _up(c: DeviceContext, src: List[Float32]) raises -> DeviceBuffer[DType.float32]:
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
        ctx.synchronize()
        self.gpu_ready = True

    def step_gpu_resident(mut self, d_actions: FP, sync: Bool = False) raises:
        self.ensure_gpu_resident()
        ref ctx = self.gpu_ctx.value()
        var blk = 128
        ctx.enqueue_function[_flintgym_v2_3dof_step_gpu_kernel](
            Int32(self.num_envs), Int32(self.num_dofs), self.dt, Int32(self.substeps),
            self.target_vx, Int32(self.max_episode_steps),
            Int32(1 if self.use_free_base else 0), Int32(self.num_colliders),
            _dptr(self.d_cols.value()), _dptr(self.d_par.value()), _dptr(self.d_len.value()),
            _dptr(self.d_mass.value()), _dptr(self.d_axis.value()), _dptr(self.d_off.value()),
            _dptr(self.d_kp.value()), _dptr(self.d_kd.value()),
            _dptr(self.d_rpos.value()), _dptr(self.d_rquat.value()),
            _dptr(self.d_rvel.value()), _dptr(self.d_rangvel.value()),
            _dptr(self.d_q.value()), _dptr(self.d_qd.value()), d_actions,
            _dptr(self.d_lpos.value()), _dptr(self.d_cc.value()),
            _dptr(self.d_obs.value()), _dptr(self.d_rew.value()),
            _dptr(self.d_done.value()), _dptr(self.d_sc.value()),
            grid_dim=(self.num_envs + blk - 1) // blk,
            block_dim=blk,
        )
        if sync:
            ctx.synchronize()
        self.total_env_steps += self.num_envs


# Consolidated unified GPU RL world alias onto `GpuFeatherstoneBatchedWorld`
comptime UnifiedGpuRlWorld = GpuFeatherstoneBatchedWorld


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
    """Named neural policy snapshot usable inside `SelfPlayLeague` / `LeaguePolicyBridge`."""

    var name: String
    var policy: NeuralPolicyComponent
    var frozen: Bool
    var elo_index: Int

    def __init__(
        out self,
        name: String,
        var policy: NeuralPolicyComponent,
        frozen: Bool = True,
        elo_index: Int = -1,
    ):
        self.name = name
        self.policy = policy^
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


struct VecMultiAgentBatch(Copyable, Movable):
    """Packed `[num_envs, num_agents]` observation, reward, done & mask batch for `VecMultiAgentEnv`."""

    var num_envs: Int
    var num_agents: Int
    var obs_dim: Int
    var obs: List[Float32]           # [num_envs * num_agents * obs_dim]
    var rewards: List[Float32]       # [num_envs * num_agents]
    var dones: List[Bool]            # [num_envs]
    var active_agents: List[Int]     # [num_envs]
    var winners: List[Int]           # [num_envs]
    var masks: List[List[Bool]]      # [num_envs * num_agents]

    def __init__(out self, num_envs: Int, num_agents: Int, obs_dim: Int):
        self.num_envs = max(1, num_envs)
        self.num_agents = max(1, num_agents)
        self.obs_dim = max(1, obs_dim)
        var slots = self.num_envs * self.num_agents
        self.obs = List[Float32](length=slots * self.obs_dim, fill=Float32(0.0))
        self.rewards = List[Float32](length=slots, fill=Float32(0.0))
        self.dones = List[Bool](length=self.num_envs, fill=False)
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
    var seeds_addr: Int
    var auto_reset: Bool


def _vec_multi_step_worker[M: MultiAgentEnv](ctx_addr: Int, i: Int):
    ref ctx = Pointer[_VecMultiStepCtx[M], origin=ImmutAnyOrigin](unsafe_from_address=ctx_addr)[unsafe_offset=0]
    ref envs = Pointer[List[M], origin=MutAnyOrigin](unsafe_from_address=ctx.envs_addr)[unsafe_offset=0]
    ref out = Pointer[List[MultiAgentStepResult], origin=MutAnyOrigin](unsafe_from_address=ctx.out_addr)[unsafe_offset=0]
    ref seeds = Pointer[List[UInt64], origin=MutAnyOrigin](unsafe_from_address=ctx.seeds_addr)[unsafe_offset=0]

    var res: MultiAgentStepResult
    if ctx.mode == 0:
        ref iacts = Pointer[List[Int], origin=ImmutAnyOrigin](unsafe_from_address=ctx.int_acts_addr)[unsafe_offset=0]
        var a_vec = List[Int](capacity=ctx.n_agents)
        var base = i * ctx.n_agents
        for a in range(ctx.n_agents):
            a_vec.append(iacts[base + a] if (base + a) < len(iacts) else 0)
        res = envs[i].step_joint(a_vec)
    elif ctx.mode == 1:
        ref iacts = Pointer[List[Int], origin=ImmutAnyOrigin](unsafe_from_address=ctx.int_acts_addr)[unsafe_offset=0]
        ref aids = Pointer[List[Int], origin=ImmutAnyOrigin](unsafe_from_address=ctx.agent_ids_addr)[unsafe_offset=0]
        var ag = aids[i] if i < len(aids) else 0
        var act = iacts[i] if i < len(iacts) else 0
        res = envs[i].step_aec(ag, act)
    else:
        ref aids = Pointer[List[Int], origin=ImmutAnyOrigin](unsafe_from_address=ctx.agent_ids_addr)[unsafe_offset=0]
        ref cacts = Pointer[List[Float32], origin=ImmutAnyOrigin](unsafe_from_address=ctx.cont_acts_addr)[unsafe_offset=0]
        var ag = aids[i] if i < len(aids) else 0
        var cdim = max(1, ctx.cont_dim)
        var c_vec = List[Float32](capacity=cdim)
        var base = i * cdim
        for d in range(cdim):
            c_vec.append(cacts[base + d] if (base + d) < len(cacts) else Float32(0.0))
        res = envs[i].step_continuous(ag, c_vec)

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

    def _pack_results(self, results: List[MultiAgentStepResult]) -> VecMultiAgentBatch:
        var n = len(self.envs)
        var na = self.n_agents
        var batch = VecMultiAgentBatch(n, na, self.obs_dim)
        for i in range(n):
            ref r = results[i]
            batch.dones[i] = r.all_done()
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
        for _ in range(n):
            results.append(MultiAgentStepResult(self.n_agents))
        var ctx = _VecMultiStepCtx[Self.M](
            Int(Pointer(to=self.envs)),
            mode,
            self.n_agents,
            Int(Pointer(to=int_acts)),
            Int(Pointer(to=agent_ids)),
            Int(Pointer(to=cont_acts)),
            cont_dim,
            Int(Pointer(to=results)),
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
        self.total_steps += n
        return self._pack_results(results)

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
        self.total_env_steps = 0
        self.updates_run = 0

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
    ) -> Float32:
        var total_samples = n_steps * n_envs
        for e in range(n_envs):
            var gae = Float32(0.0)
            for t in range(n_steps - 1, -1, -1):
                var idx = t * n_envs + e
                var non_term = Float32(0.0) if done_buf[idx] else Float32(1.0)
                var next_v = val_buf[(t + 1) * n_envs + e] if (t + 1 < n_steps) else Float32(0.0)
                var delta = rew_buf[idx] + self.gamma * next_v * non_term - val_buf[idx]
                gae = delta + self.gamma * self.gae_lambda * non_term * gae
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

    def export_league_policy(self, name: String, frozen: Bool = True) -> LeaguePolicy:
        return LeaguePolicy(name, self.trainer.export_policy_component(), frozen=frozen)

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
    ) -> GymTrainMetrics:
        var obs_dim = self.trainer.obs_dim
        var act_dim = self.trainer.act_dim
        var hid_dim = self.trainer.hid_dim
        var total_samples = n_steps * n_envs
        var adv = List[Float32](length=total_samples, fill=Float32(0.0))
        var ret = List[Float32](length=total_samples, fill=Float32(0.0))
        var mean_r = self._compute_gae(rew_buf, val_buf, done_buf, n_steps, n_envs, adv, ret)
        var inv_n = Float32(1.0) / Float32(max(1, total_samples))

        var h0_a = List[Float32](length=hid_dim, fill=Float32(0.0))
        var h1_a = List[Float32](length=hid_dim, fill=Float32(0.0))
        var logits = List[Float32](length=act_dim, fill=Float32(0.0))
        var probs = List[Float32](length=act_dim, fill=Float32(0.0))
        var d_logits = List[Float32](length=act_dim, fill=Float32(0.0))

        var h0_c = List[Float32](length=hid_dim, fill=Float32(0.0))
        var h1_c = List[Float32](length=hid_dim, fill=Float32(0.0))
        var val_out = List[Float32](length=1, fill=Float32(0.0))
        var d_val = List[Float32](length=1, fill=Float32(0.0))

        var g_actor = List[Float32](length=self.trainer.actor.total_params(), fill=Float32(0.0))
        var g_critic = List[Float32](length=self.trainer.critic.total_params(), fill=Float32(0.0))

        var last_p_loss = Float32(0.0)
        var last_v_loss = Float32(0.0)
        var last_kl = Float32(0.0)
        var eps = self.trainer.clip_eps
        var ent_c = self.trainer.entropy_coef
        var n_ep = max(1, ppo_epochs)

        for _ in range(n_ep):
            for k in range(len(g_actor)):
                g_actor[k] = Float32(0.0)
            for k in range(len(g_critic)):
                g_critic[k] = Float32(0.0)
            var p_loss_acc = Float32(0.0)
            var v_loss_acc = Float32(0.0)
            var kl_acc = Float32(0.0)
            for idx in range(total_samples):
                var x_ptr = FP(unsafe_from_address=Int(obs_buf.unsafe_ptr()) + idx * obs_dim * 4)
                self.trainer.actor.forward_into(x_ptr, h0_a, h1_a, logits)
                _masked_softmax_probs(logits, mask_buf[idx], act_dim, probs)
                var a_taken = max(0, min(act_dim - 1, act_buf[idx]))
                var new_lp = log(max(Float32(1.0e-8), probs[a_taken]))
                var kl = old_lp_buf[idx] - new_lp
                kl_acc += abs(kl)
                var ratio = exp(_clamp(new_lp - old_lp_buf[idx], Float32(-10.0), Float32(10.0)))
                var a_val = adv[idx]
                var s1 = ratio * a_val
                var r_clip = _clamp(ratio, Float32(1.0) - eps, Float32(1.0) + eps)
                var s2 = r_clip * a_val
                var clipped = (a_val >= Float32(0.0) and ratio > Float32(1.0) + eps) or (
                    a_val < Float32(0.0) and ratio < Float32(1.0) - eps
                )
                p_loss_acc += -min(s1, s2)
                var coeff = Float32(0.0) if clipped else (-ratio * a_val * inv_n)
                for a in range(act_dim):
                    var one_hot = Float32(1.0) if a == a_taken else Float32(0.0)
                    var p_a = probs[a]
                    var g_ent = Float32(0.0)
                    if p_a > Float32(1.0e-7):
                        g_ent = ent_c * inv_n * p_a * (log(p_a) + Float32(1.0))
                    d_logits[a] = coeff * (one_hot - p_a) + g_ent
                self.trainer.actor.backward_accum(x_ptr, h0_a, h1_a, d_logits, g_actor)

                self.trainer.critic.forward_into(x_ptr, h0_c, h1_c, val_out)
                var v_err = val_out[0] - ret[idx]
                v_loss_acc += Float32(0.5) * v_err * v_err
                d_val[0] = v_err * inv_n
                self.trainer.critic.backward_accum(x_ptr, h0_c, h1_c, d_val, g_critic)

            self.trainer.actor.adam_update(g_actor, self.trainer.lr_actor)
            self.trainer.critic.adam_update(g_critic, self.trainer.lr_critic)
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
    ) -> GymTrainMetrics:
        """Diagonal Gaussian clipped PPO + GAE + Adam over continuous `ActionSpec` vectors."""
        var obs_dim = self.trainer.obs_dim
        var out_dim = self.trainer.act_dim
        var cdim = max(1, min(cont_dim, out_dim))
        var hid_dim = self.trainer.hid_dim
        var total_samples = n_steps * n_envs
        var adv = List[Float32](length=total_samples, fill=Float32(0.0))
        var ret = List[Float32](length=total_samples, fill=Float32(0.0))
        var mean_r = self._compute_gae(rew_buf, val_buf, done_buf, n_steps, n_envs, adv, ret)
        var inv_n = Float32(1.0) / Float32(max(1, total_samples))

        var h0_a = List[Float32](length=hid_dim, fill=Float32(0.0))
        var h1_a = List[Float32](length=hid_dim, fill=Float32(0.0))
        var mu_out = List[Float32](length=out_dim, fill=Float32(0.0))
        var d_mu = List[Float32](length=out_dim, fill=Float32(0.0))
        var g_ls = List[Float32](length=len(self.log_std), fill=Float32(0.0))

        var h0_c = List[Float32](length=hid_dim, fill=Float32(0.0))
        var h1_c = List[Float32](length=hid_dim, fill=Float32(0.0))
        var val_out = List[Float32](length=1, fill=Float32(0.0))
        var d_val = List[Float32](length=1, fill=Float32(0.0))

        var g_actor = List[Float32](length=self.trainer.actor.total_params(), fill=Float32(0.0))
        var g_critic = List[Float32](length=self.trainer.critic.total_params(), fill=Float32(0.0))

        var last_p_loss = Float32(0.0)
        var last_v_loss = Float32(0.0)
        var last_kl = Float32(0.0)
        var eps = self.trainer.clip_eps
        var ent_c = self.trainer.entropy_coef
        var n_ep = max(1, ppo_epochs)

        for _ in range(n_ep):
            for k in range(len(g_actor)):
                g_actor[k] = Float32(0.0)
            for k in range(len(g_critic)):
                g_critic[k] = Float32(0.0)
            for k in range(len(g_ls)):
                g_ls[k] = Float32(0.0)
            var p_loss_acc = Float32(0.0)
            var v_loss_acc = Float32(0.0)
            var kl_acc = Float32(0.0)
            for idx in range(total_samples):
                var x_ptr = FP(unsafe_from_address=Int(obs_buf.unsafe_ptr()) + idx * obs_dim * 4)
                self.trainer.actor.forward_into(x_ptr, h0_a, h1_a, mu_out)
                var new_lp = Float32(0.0)
                for d in range(cdim):
                    var ls = self.log_std[d] if d < len(self.log_std) else Float32(-0.4)
                    var sigma = exp(ls)
                    var a_d = cont_act_buf[idx * cdim + d]
                    var z = (a_d - mu_out[d]) / max(Float32(1.0e-4), sigma)
                    new_lp += Float32(-0.5) * z * z - ls - _LOG_SQRT_2PI
                var kl = old_lp_buf[idx] - new_lp
                kl_acc += abs(kl)
                var ratio = exp(_clamp(new_lp - old_lp_buf[idx], Float32(-10.0), Float32(10.0)))
                var a_val = adv[idx]
                var s1 = ratio * a_val
                var r_clip = _clamp(ratio, Float32(1.0) - eps, Float32(1.0) + eps)
                var s2 = r_clip * a_val
                var clipped = (a_val >= Float32(0.0) and ratio > Float32(1.0) + eps) or (
                    a_val < Float32(0.0) and ratio < Float32(1.0) - eps
                )
                p_loss_acc += -min(s1, s2)
                var coeff = Float32(0.0) if clipped else (-ratio * a_val * inv_n)
                for d in range(out_dim):
                    d_mu[d] = Float32(0.0)
                for d in range(cdim):
                    var ls = self.log_std[d] if d < len(self.log_std) else Float32(-0.4)
                    var sigma = exp(ls)
                    var inv_var = Float32(1.0) / max(Float32(1.0e-6), sigma * sigma)
                    var diff = cont_act_buf[idx * cdim + d] - mu_out[d]
                    d_mu[d] = coeff * (diff * inv_var)
                    if d < len(g_ls):
                        # d(log_prob)/d(log_std) = (diff^2 / sigma^2) - 1; d(-ent_c * H)/d(log_std) = -ent_c
                        g_ls[d] += coeff * (diff * diff * inv_var - Float32(1.0)) - ent_c * inv_n
                self.trainer.actor.backward_accum(x_ptr, h0_a, h1_a, d_mu, g_actor)

                self.trainer.critic.forward_into(x_ptr, h0_c, h1_c, val_out)
                var v_err = val_out[0] - ret[idx]
                v_loss_acc += Float32(0.5) * v_err * v_err
                d_val[0] = v_err * inv_n
                self.trainer.critic.backward_accum(x_ptr, h0_c, h1_c, d_val, g_critic)

            self.trainer.actor.adam_update(g_actor, self.trainer.lr_actor)
            self.trainer.critic.adam_update(g_critic, self.trainer.lr_critic)
            self._adam_update_log_std(g_ls, self.trainer.lr_actor * Float32(0.5))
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
    ) -> GymTrainMetrics:
        """Joint Hybrid (`ACTION_SPACE_HYBRID`) masked Categorical + diagonal Gaussian PPO update."""
        var obs_dim = self.trainer.obs_dim
        var out_dim = self.trainer.act_dim
        var nd = max(1, min(n_disc, out_dim))
        var cdim = max(1, min(cont_dim, max(1, out_dim - nd)))
        var hid_dim = self.trainer.hid_dim
        var total_samples = n_steps * n_envs
        var adv = List[Float32](length=total_samples, fill=Float32(0.0))
        var ret = List[Float32](length=total_samples, fill=Float32(0.0))
        var mean_r = self._compute_gae(rew_buf, val_buf, done_buf, n_steps, n_envs, adv, ret)
        var inv_n = Float32(1.0) / Float32(max(1, total_samples))

        var h0_a = List[Float32](length=hid_dim, fill=Float32(0.0))
        var h1_a = List[Float32](length=hid_dim, fill=Float32(0.0))
        var raw_out = List[Float32](length=out_dim, fill=Float32(0.0))
        var d_raw = List[Float32](length=out_dim, fill=Float32(0.0))
        var disc_logits = List[Float32](length=nd, fill=Float32(0.0))
        var probs = List[Float32](length=nd, fill=Float32(0.0))
        var g_ls = List[Float32](length=len(self.log_std), fill=Float32(0.0))

        var h0_c = List[Float32](length=hid_dim, fill=Float32(0.0))
        var h1_c = List[Float32](length=hid_dim, fill=Float32(0.0))
        var val_out = List[Float32](length=1, fill=Float32(0.0))
        var d_val = List[Float32](length=1, fill=Float32(0.0))

        var g_actor = List[Float32](length=self.trainer.actor.total_params(), fill=Float32(0.0))
        var g_critic = List[Float32](length=self.trainer.critic.total_params(), fill=Float32(0.0))

        var last_p_loss = Float32(0.0)
        var last_v_loss = Float32(0.0)
        var last_kl = Float32(0.0)
        var eps = self.trainer.clip_eps
        var ent_c = self.trainer.entropy_coef
        var n_ep = max(1, ppo_epochs)

        for _ in range(n_ep):
            for k in range(len(g_actor)):
                g_actor[k] = Float32(0.0)
            for k in range(len(g_critic)):
                g_critic[k] = Float32(0.0)
            for k in range(len(g_ls)):
                g_ls[k] = Float32(0.0)
            var p_loss_acc = Float32(0.0)
            var v_loss_acc = Float32(0.0)
            var kl_acc = Float32(0.0)
            for idx in range(total_samples):
                var x_ptr = FP(unsafe_from_address=Int(obs_buf.unsafe_ptr()) + idx * obs_dim * 4)
                self.trainer.actor.forward_into(x_ptr, h0_a, h1_a, raw_out)
                for a in range(nd):
                    disc_logits[a] = raw_out[a]
                _masked_softmax_probs(disc_logits, mask_buf[idx], nd, probs)
                var a_taken = max(0, min(nd - 1, disc_act_buf[idx]))
                var new_lp = log(max(Float32(1.0e-8), probs[a_taken]))
                for d in range(cdim):
                    var mu_d = raw_out[nd + d] if (nd + d) < out_dim else Float32(0.0)
                    var ls = self.log_std[d] if d < len(self.log_std) else Float32(-0.4)
                    var sigma = exp(ls)
                    var z = (cont_act_buf[idx * cdim + d] - mu_d) / max(Float32(1.0e-4), sigma)
                    new_lp += Float32(-0.5) * z * z - ls - _LOG_SQRT_2PI
                var kl = old_lp_buf[idx] - new_lp
                kl_acc += abs(kl)
                var ratio = exp(_clamp(new_lp - old_lp_buf[idx], Float32(-10.0), Float32(10.0)))
                var a_val = adv[idx]
                var s1 = ratio * a_val
                var r_clip = _clamp(ratio, Float32(1.0) - eps, Float32(1.0) + eps)
                var s2 = r_clip * a_val
                var clipped = (a_val >= Float32(0.0) and ratio > Float32(1.0) + eps) or (
                    a_val < Float32(0.0) and ratio < Float32(1.0) - eps
                )
                p_loss_acc += -min(s1, s2)
                var coeff = Float32(0.0) if clipped else (-ratio * a_val * inv_n)
                for k in range(out_dim):
                    d_raw[k] = Float32(0.0)
                for a in range(nd):
                    var one_hot = Float32(1.0) if a == a_taken else Float32(0.0)
                    var p_a = probs[a]
                    var g_ent = Float32(0.0)
                    if p_a > Float32(1.0e-7):
                        g_ent = ent_c * inv_n * p_a * (log(p_a) + Float32(1.0))
                    d_raw[a] = coeff * (one_hot - p_a) + g_ent
                for d in range(cdim):
                    if nd + d >= out_dim:
                        break
                    var ls = self.log_std[d] if d < len(self.log_std) else Float32(-0.4)
                    var sigma = exp(ls)
                    var inv_var = Float32(1.0) / max(Float32(1.0e-6), sigma * sigma)
                    var diff = cont_act_buf[idx * cdim + d] - raw_out[nd + d]
                    d_raw[nd + d] = coeff * (diff * inv_var)
                    if d < len(g_ls):
                        g_ls[d] += coeff * (diff * diff * inv_var - Float32(1.0)) - ent_c * inv_n
                self.trainer.actor.backward_accum(x_ptr, h0_a, h1_a, d_raw, g_actor)

                self.trainer.critic.forward_into(x_ptr, h0_c, h1_c, val_out)
                var v_err = val_out[0] - ret[idx]
                v_loss_acc += Float32(0.5) * v_err * v_err
                d_val[0] = v_err * inv_n
                self.trainer.critic.backward_accum(x_ptr, h0_c, h1_c, d_val, g_critic)

            self.trainer.actor.adam_update(g_actor, self.trainer.lr_actor)
            self.trainer.critic.adam_update(g_critic, self.trainer.lr_critic)
            self._adam_update_log_std(g_ls, self.trainer.lr_actor * Float32(0.5))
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

        var batch = vec_env.reset_all(base_seed)
        var h0 = List[Float32](length=hid_dim, fill=Float32(0.0))
        var h1 = List[Float32](length=hid_dim, fill=Float32(0.0))
        var logits = List[Float32](length=act_dim, fill=Float32(0.0))
        var probs = List[Float32](length=act_dim, fill=Float32(0.0))
        var v_out = List[Float32](length=1, fill=Float32(0.0))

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

        return self._ppo_update_discrete(
            obs_buf, mask_buf, act_buf, old_lp_buf, rew_buf, val_buf, done_buf, n_steps, n_envs, ppo_epochs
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

        var batch = vec_env.reset_all(base_seed)
        var h0 = List[Float32](length=hid_dim, fill=Float32(0.0))
        var h1 = List[Float32](length=hid_dim, fill=Float32(0.0))
        var mu_out = List[Float32](length=self.trainer.act_dim, fill=Float32(0.0))
        var v_out = List[Float32](length=1, fill=Float32(0.0))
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

        return self._ppo_update_continuous(
            obs_buf, act_buf, old_lp_buf, rew_buf, val_buf, done_buf, cdim, n_steps, n_envs, ppo_epochs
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
        """Runs a vectorized hybrid (`ACTION_SPACE_HYBRID`) masked-Categorical + Gaussian PPO rollout
        over `VecMultiAgentEnv`, updating both discrete & continuous heads jointly."""
        var n_envs = vec_env.num_envs()
        var n_steps = max(2, horizon)
        var obs_dim = self.trainer.obs_dim
        var spec = vec_env.action_spec(agent_id)
        var nd = max(1, min(spec.num_discrete, max(1, self.trainer.act_dim - 1)))
        var cdim = max(1, min(spec.continuous_dim if spec.continuous_dim > 0 else 1, max(1, self.trainer.act_dim - nd)))
        var hid_dim = self.trainer.hid_dim
        var total = n_steps * n_envs
        var ag = max(0, min(vec_env.n_agents - 1, agent_id))

        var obs_buf = List[Float32](length=total * obs_dim, fill=Float32(0.0))
        var mask_buf = List[List[Bool]](capacity=total)
        var disc_buf = List[Int](length=total, fill=0)
        var cont_buf = List[Float32](length=total * cdim, fill=Float32(0.0))
        var old_lp_buf = List[Float32](length=total, fill=Float32(0.0))
        var rew_buf = List[Float32](length=total, fill=Float32(0.0))
        var val_buf = List[Float32](length=total, fill=Float32(0.0))
        var done_buf = List[Bool](length=total, fill=False)

        var batch = vec_env.reset_all(base_seed)
        var h0 = List[Float32](length=hid_dim, fill=Float32(0.0))
        var h1 = List[Float32](length=hid_dim, fill=Float32(0.0))
        var raw_out = List[Float32](length=self.trainer.act_dim, fill=Float32(0.0))
        var d_logits = List[Float32](length=nd, fill=Float32(0.0))
        var probs = List[Float32](length=nd, fill=Float32(0.0))
        var v_out = List[Float32](length=1, fill=Float32(0.0))
        var agent_ids = List[Int](length=n_envs, fill=ag)

        for t in range(n_steps):
            var step_joint = List[Int](length=n_envs * vec_env.n_agents, fill=0)
            var step_c = List[Float32](length=n_envs * cdim, fill=Float32(0.0))
            for e in range(n_envs):
                var idx = t * n_envs + e
                var dst_off = idx * obs_dim
                var src_slot = e * vec_env.n_agents + ag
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
                    step_c[e * cdim + d] = ca
                    var z_eff = (ca - mu_d) / max(Float32(1.0e-4), sigma)
                    lp += Float32(-0.5) * z_eff * z_eff - ls - _LOG_SQRT_2PI
                disc_buf[idx] = a_disc
                old_lp_buf[idx] = lp
                self.trainer.critic.forward_into(x_ptr, h0, h1, v_out)
                val_buf[idx] = v_out[0]
                mask_buf.append(m_copy^)
                for a_i in range(vec_env.n_agents):
                    step_joint[e * vec_env.n_agents + a_i] = a_disc if a_i == ag else ((t + e + a_i) % nd)
            # Alternate discrete joint & continuous stepping so both branches train end-to-end
            if t % 2 == 0:
                batch = vec_env.step_joint_batch(step_joint, pool_address, auto_reset=True)
            else:
                batch = vec_env.step_continuous_batch(agent_ids, step_c, cdim, pool_address, auto_reset=True)
            for e in range(n_envs):
                var idx = t * n_envs + e
                rew_buf[idx] = batch.rewards[e * vec_env.n_agents + ag]
                done_buf[idx] = batch.dones[e]

        return self._ppo_update_hybrid(
            obs_buf, mask_buf, disc_buf, cont_buf, old_lp_buf, rew_buf, val_buf, done_buf,
            nd, cdim, n_steps, n_envs, ppo_epochs,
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

            # Enforce strict episode boundary on round truncation so GAE never leaks across rounds
            if len(done_buf) > round_start_len:
                done_buf[len(done_buf) - 1] = True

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
        var metrics = focal_trainer._ppo_update_discrete(
            obs_buf, mask_buf, act_buf, old_lp_buf, rew_buf, val_buf, done_buf, n_samples, 1, ppo_epochs
        )
        # Keep the league entry for focal_idx synchronized with updated actor weights
        self.policies[focal_idx].policy = focal_trainer.trainer.export_policy_component()
        return metrics

