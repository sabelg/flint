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
from std.math import abs, cos, exp, isfinite, log, max, min, sin, sqrt, tanh
from std.memory import bitcast
from max.gpu import global_idx
from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer
from flint.app.engine_app import EngineApp, EnginePlugin
from flint.assets.json import JsonDocument, parse_json
from flint.core.serial import BlobReader, BlobWriter, fourcc
from flint.ecs.world import STORAGE_TABLE, World, comp_hash64
from flint.ml.gpu import FP, _dptr, max_stream_handle
from flint.ml.safetensors import SafeTensorWeights
from flint.platform.os import write_bytes
from flint.scene.scene import ComponentRegistry
from flint.scene.transform_hierarchy import SerializableComponent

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
    """Compact deterministic actor policy component (<100 KB `.safetensors`, `<0.1 ms` CPU eval)."""

    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.ml.NeuralPolicyComponent")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    comptime SCHEMA_NAME: StaticString = "NeuralPolicyComponent"
    comptime SCHEMA_FOURCC: UInt32 = fourcc("NPOL")
    comptime SCHEMA_VERSION: Int = 1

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

        return (
            "{\"enabled\":"
            + ("true" if self.enabled else "false")
            + ",\"obs_dim\":" + String(self.obs_dim)
            + ",\"hid_dim\":" + String(self.hid_dim)
            + ",\"act_dim\":" + String(self.act_dim)
            + ",\"params\":" + String(self.param_count())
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

        def _read_arr(d: JsonDocument, parent: Int, key: String, mut dst: List[Float32]):
            var arr_n = d.object_get(parent, key)
            if arr_n < 0:
                return
            var n = min(len(dst), d.array_size(arr_n))
            for i in range(n):
                dst[i] = Float32(d.number(d.at(arr_n, i), 0.0))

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


struct NeuralPolicyPlugin(EnginePlugin, Copyable, ImplicitlyCopyable, Movable):
    """Opt-in `EnginePlugin` registering `NeuralPolicyComponent` in `EngineApp.world`."""

    def __init__(out self):
        pass

    def build(self, mut app: EngineApp):
        register_neural_policy_component(app.world)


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
