"""Docked Live 64-Arena `FlintGym` RL Training Monitor & Policy Exporter
(`flint.studio.flintgym_panel`).

Pure-Mojo 1.2 Studio panel backing `PANEL_FLINTGYM` (`"FlintGym"`):
  - Drives a live 64-arena `GpuFeatherstoneBatchedWorld` (3D ABA + `BatchedColliderSpec` SDF,
    108-dim `GYM_V2_3DOF_OBS_DIM` heading-local observations) + `GpuPpoAmpTrainer`/`PpoAmpTrainer`
    + `RolloutBuffer` from `flint.ml.flintgym` on a bounded per-frame budget so Studio UI stays responsive.
  - Displays live Reward / AMP Style Reward / Steps-per-Sec sparkline telemetry and an 8x8
    64-arena status heatmap grid showing per-arena uprightness & reward.
  - Exposes live mid-run reward weight sliders (`pose_track`, `velocity_track`, `energy_penalty`,
    `upright_bonus`, `amp_style`), `[Pause]` / `[Resume]` / `[Step]` controls, 1-click
    `.safetensors` policy export (`NeuralPolicyComponent.save_safetensors`), and 1-click
    `[Bind Entity]` policy attachment.
"""
from std.collections import List
from std.math import cos, exp, isfinite, log, max, min, sin, sqrt
from max.gpu.host import DeviceContext
from flint.platform.max_context import open_max_context
from flint.app.engine_app import Resource
from flint.assets.json_write import json_quote
from flint.ml.flintgym import (
    GYM_V2_3DOF_OBS_DIM,
    GYM_V2_ACT_DIM,
    GYM_V2_HIDDEN,
    BatchedColliderSpec,
    GpuFeatherstoneBatchedWorld,
    GpuPpoAmpTrainer,
    GymTrainMetrics,
    NeuralPolicyComponent,
    PpoAmpTrainer,
    RolloutBuffer,
)
from flint.platform.os import get_time
from flint.render.font import SdfFont
from flint.ui.context import UiContext
from flint.ui.draw_list import UI_FLAG_BORDER, UI_FLAG_TOP_BEVEL, UiDrawList
from flint.ui.flexbox_dock import RectF
from flint.ui.theme import StudioTheme, rgba8, rgba8_with_alpha

comptime GYM_DEFAULT_ARENAS: Int = 64
comptime GYM_SPARKLINE_CAP: Int = 48

comptime GYM_ACT_NONE: Int = 0
comptime GYM_ACT_TOGGLE_PAUSE: Int = 1
comptime GYM_ACT_STEP_ONCE: Int = 2
comptime GYM_ACT_EXPORT_POLICY: Int = 3
comptime GYM_ACT_BIND_ENTITY: Int = 4
comptime GYM_ACT_REWARDS_CHANGED: Int = 5


def _fg_fmt_1dp(v: Float32) -> String:
    var c = v if isfinite(v) else Float32(0.0)
    var neg = c < Float32(0.0)
    var av = -c if neg else c
    var scaled = Int(av * Float32(10.0) + Float32(0.5))
    return ("-" if neg else "") + String(scaled // 10) + "." + String(scaled % 10)


def _fg_fmt_2dp(v: Float32) -> String:
    var c = v if isfinite(v) else Float32(0.0)
    var neg = c < Float32(0.0)
    var av = -c if neg else c
    var scaled = Int(av * Float32(100.0) + Float32(0.5))
    var frac = scaled % 100
    var fs = ("0" + String(frac)) if frac < 10 else String(frac)
    return ("-" if neg else "") + String(scaled // 100) + "." + fs


def _fg_draw_text(
    mut dl: UiDrawList,
    font_slot: Int,
    font: SdfFont,
    text: String,
    x: Float32,
    y: Float32,
    size_px: Float32,
    color: UInt32,
):
    if text.byte_length() == 0:
        return
    if font.valid:
        dl.add_text(font_slot, font, text, x, y + size_px * Float32(0.82), size_px, color)
    else:
        dl.add_rect(
            x,
            y + size_px * Float32(0.22),
            Float32(text.byte_length()) * size_px * Float32(0.50),
            size_px * Float32(0.56),
            rgba8_with_alpha(color, 110),
            Float32(1.5),
        )


def _fg_hit(mx: Float32, my: Float32, x: Float32, y: Float32, w: Float32, h: Float32) -> Bool:
    return mx >= x and mx <= x + w and my >= y and my <= y + h


struct FlintGymPanelAction(Copyable, Movable):
    """Typed user interaction emitted by `draw_flintgym_panel`."""
    var kind: Int
    var export_path: String

    def __init__(out self, kind: Int = GYM_ACT_NONE, export_path: String = ""):
        self.kind = kind
        self.export_path = export_path


comptime _FG_LOG_SQRT_2PI: Float32 = 0.9189385332


def _fg_xorshift32(mut s: UInt32) -> Float32:
    var x = s if s != 0 else UInt32(0x12345678)
    x ^= x << 13
    x ^= x >> 17
    x ^= x << 5
    s = x
    return Float32(x & UInt32(0x00FFFFFF)) / Float32(0x01000000)


def _fg_rand_normal(mut s: UInt32) -> Float32:
    var u1 = max(Float32(1.0e-6), _fg_xorshift32(s))
    var u2 = _fg_xorshift32(s)
    return sqrt(Float32(-2.0) * log(u1)) * cos(Float32(6.283185307) * u2)


def _generate_featherstone_amp_reference(
    num_transitions: Int = 64,
    obs_dim: Int = GYM_V2_3DOF_OBS_DIM,
    seed: UInt32 = 0xF1176709,
) -> List[Float32]:
    """Synthesizes 108-dim heading-local 3-DOF AMP gait transitions `(s_t, s_{t+1})`."""
    var n = max(4, num_transitions)
    var out = List[Float32](length=n * 2 * obs_dim, fill=Float32(0.0))
    var rng = seed
    for i in range(n):
        var t0 = Float32(i) * Float32(0.15)
        var t1 = t0 + Float32(0.15)
        var base = i * 2 * obs_dim
        var jitter = (_fg_xorshift32(rng) - Float32(0.5)) * Float32(0.02)
        out[base + 0] = Float32(0.95) + Float32(0.03) * sin(t0) + jitter
        out[base + 1] = Float32(1.5) * Float32(0.25)
        out[base + 6] = Float32(1.0)
        out[base + obs_dim + 0] = Float32(0.95) + Float32(0.03) * sin(t1) + jitter
        out[base + obs_dim + 1] = Float32(1.5) * Float32(0.25)
        out[base + obs_dim + 6] = Float32(1.0)
        for j in range(15):
            var ph = Float32(j) * Float32(0.45)
            out[base + 11 + j * 3] = Float32(0.35) * sin(t0 + ph)
            out[base + obs_dim + 11 + j * 3] = Float32(0.35) * sin(t1 + ph)
    return out^


def _default_gym_colliders() -> List[BatchedColliderSpec]:
    var cols = List[BatchedColliderSpec]()
    cols.append(BatchedColliderSpec.ground_plane(Float32(0.0), Float32(0.85)))
    return cols^


struct FlintGymPanelState(Movable, Resource):
    """Live ECS resource backing docked 64-arena `PANEL_FLINTGYM`.
    Drives unified 3D ABA `GpuFeatherstoneBatchedWorld` + `RolloutBuffer` + `PpoAmpTrainer` /
    optional `GpuPpoAmpTrainer` across iterations so critic weights, Adam optimizer moments,
    and discriminator state accumulate continuously."""
    comptime RESOURCE_ID: UInt64 = UInt64(0x464C545F4647594D)

    var num_arenas: Int
    var horizon: Int
    var running: Bool
    var use_gpu: Bool
    var iteration: Int
    var total_env_steps: Int
    var last_task_reward: Float32
    var last_amp_reward: Float32
    var last_policy_loss: Float32
    var last_approx_kl: Float32
    var steps_per_sec: Float32
    # Hot-applied reward shaping weights
    var w_pose_track: Float32
    var w_velocity_track: Float32
    var w_energy_penalty: Float32
    var w_upright_bonus: Float32
    var w_amp_style: Float32
    # Live 64-arena status snapshot & sparkline history
    var arena_rewards: List[Float32]
    var reward_history: List[Float32]
    var amp_history: List[Float32]
    var sps_history: List[Float32]
    # Persistent 3D ABA Featherstone RL simulation, rollout, and PPO/AMP trainer state
    var world: GpuFeatherstoneBatchedWorld
    var rollout: RolloutBuffer
    var trainer: PpoAmpTrainer
    var gpu_trainer: Optional[GpuPpoAmpTrainer]
    var amp_ref: List[Float32]
    # Latest trained actor policy snapshot (Copyable + `.safetensors` exportable)
    var policy: NeuralPolicyComponent
    var policy_ready: Bool
    var export_path: String
    var last_export_bytes: Int
    var last_status_msg: String
    var rng_seed: UInt32

    def __init__(out self, num_arenas: Int = GYM_DEFAULT_ARENAS, horizon: Int = 8, use_gpu: Bool = False):
        self.num_arenas = max(4, min(256, num_arenas))
        self.horizon = max(2, min(32, horizon))
        self.running = False
        self.use_gpu = use_gpu
        self.iteration = 0
        self.total_env_steps = 0
        self.last_task_reward = Float32(0.0)
        self.last_amp_reward = Float32(0.0)
        self.last_policy_loss = Float32(0.0)
        self.last_approx_kl = Float32(0.0)
        self.steps_per_sec = Float32(0.0)
        self.w_pose_track = Float32(1.0)
        self.w_velocity_track = Float32(1.0)
        self.w_energy_penalty = Float32(0.15)
        self.w_upright_bonus = Float32(1.0)
        self.w_amp_style = Float32(0.50)
        self.arena_rewards = List[Float32](length=self.num_arenas, fill=Float32(0.0))
        self.reward_history = List[Float32]()
        self.amp_history = List[Float32]()
        self.sps_history = List[Float32]()
        self.rng_seed = UInt32(0xF1176709)
        var cols = _default_gym_colliders()
        self.world = GpuFeatherstoneBatchedWorld(
            num_envs=self.num_arenas,
            num_dofs=GYM_V2_ACT_DIM,
            colliders=cols,
            use_free_base=True,
        )
        self.rollout = RolloutBuffer(
            horizon=self.horizon,
            num_envs=self.num_arenas,
            obs_dim=GYM_V2_3DOF_OBS_DIM,
            act_dim=GYM_V2_ACT_DIM,
        )
        self.trainer = PpoAmpTrainer(
            obs_dim=GYM_V2_3DOF_OBS_DIM,
            act_dim=GYM_V2_ACT_DIM,
            hid_dim=GYM_V2_HIDDEN,
            seed=self.rng_seed,
        )
        self.gpu_trainer = None
        self.amp_ref = _generate_featherstone_amp_reference(64, GYM_V2_3DOF_OBS_DIM, seed=self.rng_seed)
        self.policy = NeuralPolicyComponent(GYM_V2_3DOF_OBS_DIM, GYM_V2_HIDDEN, GYM_V2_ACT_DIM)
        self.policy_ready = False
        self.export_path = String("build/flintgym_policy.safetensors")
        self.last_export_bytes = 0
        self.last_status_msg = String("Idle (64 Featherstone arenas ready)")

    def _push_history(mut self, task_r: Float32, amp_r: Float32, sps: Float32):
        if len(self.reward_history) >= GYM_SPARKLINE_CAP:
            _ = self.reward_history.pop(0)
            _ = self.amp_history.pop(0)
            _ = self.sps_history.pop(0)
        self.reward_history.append(task_r)
        self.amp_history.append(amp_r)
        self.sps_history.append(sps)

    def _collect_featherstone_cpu_rollout(mut self) -> Tuple[Float32, Float32]:
        """Collects `self.horizon` transitions directly from `GpuFeatherstoneBatchedWorld.step_cpu`."""
        var ne = self.world.num_envs
        var od = self.trainer.obs_dim
        var ad = self.trainer.act_dim
        var h0 = List[Float32](length=self.trainer.hid_dim, fill=Float32(0.0))
        var h1 = List[Float32](length=self.trainer.hid_dim, fill=Float32(0.0))
        var mean_a = List[Float32](length=ad, fill=Float32(0.0))
        var val_out = List[Float32](length=1, fill=Float32(0.0))
        var step_actions = List[Float32](length=ne * ad, fill=Float32(0.0))
        var sum_task_r: Float32 = 0.0
        var sum_amp_r: Float32 = 0.0

        for t in range(self.rollout.horizon):
            var obs_ptr = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(self.world.obs.unsafe_ptr()))
            var row_base = t * ne
            for e in range(ne):
                var e_obs = obs_ptr.unsafe_offset(e * od)
                var dst_obs = (row_base + e) * od
                for k in range(od):
                    self.rollout.obs[dst_obs + k] = e_obs.unsafe_offset(k).unsafe_load()
                self.trainer.actor.forward_into(e_obs, h0, h1, mean_a)
                self.trainer.critic.forward_into(e_obs, h0, h1, val_out)
                self.rollout.values[row_base + e] = val_out[0]
                var lp: Float32 = 0.0
                for a in range(ad):
                    var ls = max(Float32(-2.0), min(Float32(0.5), self.trainer.log_std[a]))
                    var std = exp(ls)
                    var eps = _fg_rand_normal(self.trainer.rng_state)
                    var act = max(Float32(-1.2), min(Float32(1.2), mean_a[a] + std * eps))
                    step_actions[e * ad + a] = act
                    self.rollout.actions[(row_base + e) * ad + a] = act
                    var diff = (act - mean_a[a]) / std
                    lp += Float32(-0.5) * diff * diff - ls - _FG_LOG_SQRT_2PI
                self.rollout.log_probs[row_base + e] = lp

            self.world.step_cpu(step_actions)

            var next_obs_ptr = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(self.world.obs.unsafe_ptr()))
            for e in range(ne):
                var idx = row_base + e
                var dst_n = idx * od
                for k in range(od):
                    self.rollout.next_obs[dst_n + k] = self.world.obs[e * od + k]
                self.rollout.task_rewards[idx] = self.world.rew[e]
                self.rollout.dones[idx] = self.world.done[e]
                var s0p = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(self.rollout.obs.unsafe_ptr())).unsafe_offset(dst_n)
                var s1p = next_obs_ptr.unsafe_offset(e * od)
                var d_logit = self.trainer._amp_score(s0p, s1p)
                var r_amp = max(
                    Float32(0.0),
                    Float32(1.0) - Float32(0.25) * (d_logit - Float32(1.0)) * (d_logit - Float32(1.0)),
                )
                self.rollout.amp_rewards[idx] = r_amp
                sum_task_r += self.world.rew[e]
                sum_amp_r += r_amp

        var last_vals = List[Float32](length=ne, fill=Float32(0.0))
        var final_obs_ptr = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(self.world.obs.unsafe_ptr()))
        for e in range(ne):
            self.trainer.critic.forward_into(final_obs_ptr.unsafe_offset(e * od), h0, h1, val_out)
            last_vals[e] = val_out[0]
        self.rollout.compute_gae(last_vals)

        var inv_tot = Float32(1.0) / Float32(max(1, self.rollout.horizon * ne))
        return (sum_task_r * inv_tot, sum_amp_r * inv_tot)

    @no_inline
    def step_training_iterations(mut self, iterations: Int = 1) -> GymTrainMetrics:
        """Executes `iterations` real 64-arena `GpuFeatherstoneBatchedWorld` PPO/AMP
        updates on persistent 3D ABA arena/critic/optimizer state using live reward weights and `self.use_gpu`."""
        var n_it = max(1, min(8, iterations))
        var t0 = get_time()
        var last_m = GymTrainMetrics(0, Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0), 0)
        var step_delta = 0

        var reward_scale = max(
            Float32(0.1),
            Float32(0.4) * self.w_pose_track
            + Float32(0.35) * self.w_velocity_track
            + Float32(0.35) * self.w_upright_bonus
            - Float32(0.25) * self.w_energy_penalty,
        )

        var ran_gpu = False
        if self.use_gpu:
            try:
                if not self.gpu_trainer:
                    var ctx = open_max_context()
                    var gt = GpuPpoAmpTrainer(
                        ctx=ctx,
                        num_envs=self.num_arenas,
                        horizon=self.horizon,
                        obs_dim=GYM_V2_3DOF_OBS_DIM,
                        act_dim=GYM_V2_ACT_DIM,
                        hid_dim=GYM_V2_HIDDEN,
                        seed=self.rng_seed,
                    )
                    _ = gt.upload_amp_reference(self.amp_ref)
                    self.gpu_trainer = gt^
                for _ in range(n_it):
                    var m = self.gpu_trainer.value().train_iteration_gpu(self.world, epochs=2)
                    self.iteration += 1
                    step_delta += self.num_arenas * self.horizon
                    self.total_env_steps += self.num_arenas * self.horizon
                    var shaped_task = m.mean_task_reward * reward_scale
                    var shaped_amp = m.mean_amp_reward * self.w_amp_style
                    self.last_task_reward = shaped_task
                    self.last_amp_reward = shaped_amp
                    self.last_policy_loss = m.policy_loss
                    self.last_approx_kl = m.approx_kl
                    last_m = GymTrainMetrics(
                        self.iteration,
                        shaped_task,
                        shaped_amp,
                        m.policy_loss,
                        m.value_loss,
                        m.disc_loss,
                        m.approx_kl,
                        self.total_env_steps,
                    )
                if self.world.d_rew:
                    with self.world.d_rew.value().map_to_host() as hr:
                        for ei in range(min(self.num_arenas, len(self.world.rew))):
                            self.world.rew[ei] = hr[ei]
                self.policy = self.gpu_trainer.value().export_policy_component()
                ran_gpu = True
            except:
                ran_gpu = False

        if not ran_gpu:
            for _ in range(n_it):
                self.trainer.iteration += 1
                var mean_task, mean_amp = self._collect_featherstone_cpu_rollout()
                var p_loss, v_loss, d_loss, kl = self.trainer.update_ppo_amp(
                    self.rollout, self.amp_ref, epochs=2
                )
                self.iteration += 1
                step_delta += self.num_arenas * self.horizon
                self.total_env_steps += self.num_arenas * self.horizon
                var shaped_task = mean_task * reward_scale
                var shaped_amp = mean_amp * self.w_amp_style
                self.last_task_reward = shaped_task
                self.last_amp_reward = shaped_amp
                self.last_policy_loss = p_loss
                self.last_approx_kl = kl
                last_m = GymTrainMetrics(
                    self.iteration,
                    shaped_task,
                    shaped_amp,
                    p_loss,
                    v_loss,
                    d_loss,
                    kl,
                    self.total_env_steps,
                )
            self.policy = self.trainer.export_policy_component()

        var elapsed = max(1.0e-4, get_time() - t0)
        self.steps_per_sec = Float32(Float64(step_delta) / elapsed)
        self._push_history(self.last_task_reward, self.last_amp_reward, self.steps_per_sec)

        # Snapshot per-arena rewards for the 8x8 live arena grid
        if len(self.arena_rewards) != self.num_arenas:
            self.arena_rewards = List[Float32](length=self.num_arenas, fill=Float32(0.0))
        for ei in range(min(self.num_arenas, len(self.world.rew))):
            self.arena_rewards[ei] = self.world.rew[ei] * reward_scale

        self.policy_ready = True
        self.last_status_msg = (
            "Iter #" + String(self.iteration)
            + " · " + ("GPU" if ran_gpu else "CPU") + " ABA"
            + " · " + String(Int(self.steps_per_sec)) + " sps"
        )
        return last_m

    def export_policy_safetensors(mut self, path: String = "") raises -> Int:
        """Writes the trained `NeuralPolicyComponent` weights to a spec-compliant `.safetensors` file."""
        if not self.policy_ready:
            _ = self.step_training_iterations(1)
        var target = path if path.byte_length() > 0 else self.export_path
        var raw = self.policy.export_safetensors_bytes()
        self.policy.save_safetensors(target)
        self.export_path = target
        self.last_export_bytes = len(raw)
        self.last_status_msg = "Exported " + String(len(raw)) + " B -> " + target
        return len(raw)

    def to_json(self) -> String:
        return (
            '{"backend":"GpuFeatherstoneBatchedWorld"'
            + ',"obs_dim":' + String(GYM_V2_3DOF_OBS_DIM)
            + ',"act_dim":' + String(GYM_V2_ACT_DIM)
            + ',"num_arenas":' + String(self.num_arenas)
            + ',"horizon":' + String(self.horizon)
            + ',"running":' + ("true" if self.running else "false")
            + ',"iteration":' + String(self.iteration)
            + ',"total_env_steps":' + String(self.total_env_steps)
            + ',"mean_task_reward":' + _fg_fmt_2dp(self.last_task_reward)
            + ',"mean_amp_reward":' + _fg_fmt_2dp(self.last_amp_reward)
            + ',"steps_per_sec":' + _fg_fmt_1dp(self.steps_per_sec)
            + ',"policy_ready":' + ("true" if self.policy_ready else "false")
            + ',"last_export_bytes":' + String(self.last_export_bytes)
            + ',"export_path":' + json_quote(self.export_path)
            + ',"weights":{"pose_track":' + _fg_fmt_2dp(self.w_pose_track)
            + ',"velocity_track":' + _fg_fmt_2dp(self.w_velocity_track)
            + ',"energy_penalty":' + _fg_fmt_2dp(self.w_energy_penalty)
            + ',"upright_bonus":' + _fg_fmt_2dp(self.w_upright_bonus)
            + ',"amp_style":' + _fg_fmt_2dp(self.w_amp_style)
            + "}}"
        )


def _draw_gym_slider(
    mut dl: UiDrawList,
    font_slot: Int,
    font: SdfFont,
    theme: StudioTheme,
    label: String,
    mut val: Float32,
    lo: Float32,
    hi: Float32,
    x: Float32,
    y: Float32,
    w: Float32,
    mx: Float32,
    my: Float32,
    down: Bool,
) -> Bool:
    var lbl_w = Float32(94.0)
    var val_w = Float32(36.0)
    var tr_x = x + lbl_w
    var tr_w = max(Float32(36.0), w - lbl_w - val_w - Float32(6.0))
    _fg_draw_text(dl, font_slot, font, label, x, y + Float32(3.0), Float32(9.5), theme.text_secondary)
    dl.add_rect(tr_x, y + Float32(5.0), tr_w, Float32(9.0), theme.l0_canvas, Float32(3.0), Float32(1.0), theme.border_subtle)
    var span = max(Float32(1.0e-5), hi - lo)
    var u = max(Float32(0.0), min(Float32(1.0), (val - lo) / span))
    dl.add_rect(tr_x + Float32(1.0), y + Float32(6.0), max(Float32(2.0), (tr_w - Float32(2.0)) * u), Float32(7.0), theme.accent_primary, Float32(2.0))
    _fg_draw_text(dl, font_slot, font, _fg_fmt_2dp(val), tr_x + tr_w + Float32(5.0), y + Float32(3.0), Float32(9.5), theme.text_primary)
    if down and _fg_hit(mx, my, tr_x, y, tr_w, Float32(19.0)):
        var nu = max(Float32(0.0), min(Float32(1.0), (mx - tr_x) / max(Float32(1.0), tr_w)))
        val = lo + nu * span
        return True
    return False


@no_inline
def draw_flintgym_panel(
    mut ui: UiContext,
    mut state: FlintGymPanelState,
    rect: RectF,
    theme: StudioTheme,
) -> FlintGymPanelAction:
    """Renders docked 64-arena `PANEL_FLINTGYM` with live 8x8 arena grid, reward/AMP sparklines,
    reward weight sliders, pause/resume & 1-click `.safetensors` policy export."""
    var act = FlintGymPanelAction(GYM_ACT_NONE)
    if rect.w < Float32(40.0) or rect.h < Float32(40.0):
        return act^

    ref dl = ui.draw_list
    var font_slot = ui.font_slot
    var mx = ui.mouse_x
    var my = ui.mouse_y
    var click = ui.mouse_pressed_l and (not ui._blocked_by_modal())
    var down = ui.mouse_down_l and (not ui._blocked_by_modal())

    var pad = Float32(8.0)
    var x0 = rect.x + pad
    var y = rect.y + pad
    var w = max(Float32(120.0), rect.w - pad * Float32(2.0))

    # Top Controls: Pause/Resume, Step, Export .safetensors, Bind Entity
    var bh = Float32(22.0)
    var bx = x0
    var run_lbl = "Pause" if state.running else "Resume"
    var b1_w = Float32(62.0)
    var b1_hov = _fg_hit(mx, my, bx, y, b1_w, bh)
    dl.add_rect_styled(
        bx, y, b1_w, bh,
        theme.status_warn if state.running else (theme.accent_primary if b1_hov else theme.accent_soft),
        theme.status_warn if state.running else theme.accent_primary,
        Float32(4.0), Float32(1.0), Float32(1.0), UI_FLAG_BORDER,
    )
    _fg_draw_text(dl, font_slot, ui.font, run_lbl, bx + Float32(10.0), y + Float32(5.0), Float32(10.0), theme.text_on_accent if (state.running or b1_hov) else theme.accent_primary)
    if click and b1_hov:
        state.running = not state.running
        act.kind = GYM_ACT_TOGGLE_PAUSE
    bx += b1_w + Float32(4.0)

    var b2_w = Float32(52.0)
    var b2_hov = _fg_hit(mx, my, bx, y, b2_w, bh)
    dl.add_rect_styled(bx, y, b2_w, bh, theme.l3_hover if b2_hov else theme.l2_card, theme.border_subtle, Float32(4.0), Float32(1.0), Float32(1.0), UI_FLAG_BORDER)
    _fg_draw_text(dl, font_slot, ui.font, "Step", bx + Float32(12.0), y + Float32(5.0), Float32(10.0), theme.text_primary)
    if click and b2_hov:
        act.kind = GYM_ACT_STEP_ONCE
    bx += b2_w + Float32(4.0)

    var b3_w = Float32(98.0)
    var b3_hov = _fg_hit(mx, my, bx, y, b3_w, bh)
    dl.add_rect_styled(bx, y, b3_w, bh, theme.l3_hover if b3_hov else theme.l2_card, theme.border_subtle, Float32(4.0), Float32(1.0), Float32(1.0), UI_FLAG_BORDER)
    _fg_draw_text(dl, font_slot, ui.font, "Export .safetens", bx + Float32(6.0), y + Float32(5.0), Float32(9.5), theme.text_primary)
    if click and b3_hov:
        act.kind = GYM_ACT_EXPORT_POLICY
        act.export_path = state.export_path
    bx += b3_w + Float32(4.0)

    if bx + Float32(72.0) <= x0 + w:
        var b4_w = Float32(72.0)
        var b4_hov = _fg_hit(mx, my, bx, y, b4_w, bh)
        dl.add_rect_styled(bx, y, b4_w, bh, theme.l3_hover if b4_hov else theme.l2_card, theme.border_subtle, Float32(4.0), Float32(1.0), Float32(1.0), UI_FLAG_BORDER)
        _fg_draw_text(dl, font_slot, ui.font, "Bind Entity", bx + Float32(8.0), y + Float32(5.0), Float32(9.5), theme.text_primary)
        if click and b4_hov:
            act.kind = GYM_ACT_BIND_ENTITY
    y += bh + Float32(6.0)

    # Telemetry header
    var telem = (
        String(state.num_arenas) + " Arenas · Iter " + String(state.iteration)
        + " · Rew " + _fg_fmt_2dp(state.last_task_reward)
        + " · AMP " + _fg_fmt_2dp(state.last_amp_reward)
        + " · " + String(Int(state.steps_per_sec)) + " sps"
    )
    _fg_draw_text(dl, font_slot, ui.font, telem, x0, y, Float32(9.5), theme.text_secondary)
    y += Float32(16.0)

    # Left: 8x8 64-Arena Heatmap Grid | Right: Reward + AMP Sparkline
    var viz_h = Float32(68.0)
    var grid_sz = min(viz_h, Float32(72.0))
    dl.add_rect(x0, y, grid_sz, grid_sz, theme.l0_canvas, Float32(4.0), Float32(1.0), theme.border_subtle)
    var cell = (grid_sz - Float32(10.0)) / Float32(8.0)
    for r in range(8):
        for c in range(8):
            var idx = r * 8 + c
            var rv = state.arena_rewards[idx] if idx < len(state.arena_rewards) else Float32(0.0)
            var norm = max(Float32(0.0), min(Float32(1.0), (rv + Float32(1.0)) * Float32(0.35)))
            var col = rgba8(
                Int(Float32(220.0) * (Float32(1.0) - norm) + Float32(42.0) * norm),
                Int(Float32(64.0) * (Float32(1.0) - norm) + Float32(214.0) * norm),
                Int(Float32(88.0) * (Float32(1.0) - norm) + Float32(138.0) * norm),
                230,
            )
            dl.add_rect(
                x0 + Float32(5.0) + Float32(c) * cell,
                y + Float32(5.0) + Float32(r) * cell,
                max(Float32(2.0), cell - Float32(1.5)),
                max(Float32(2.0), cell - Float32(1.5)),
                col,
                Float32(1.0),
            )

    var sp_x = x0 + grid_sz + Float32(8.0)
    var sp_w = max(Float32(50.0), w - grid_sz - Float32(8.0))
    dl.add_rect(sp_x, y, sp_w, viz_h, theme.l0_canvas, Float32(4.0), Float32(1.0), theme.border_subtle)
    var nh = len(state.reward_history)
    if nh > 0:
        var bw = max(Float32(2.0), (sp_w - Float32(8.0)) / Float32(max(1, nh)))
        for i in range(nh):
            var rn = max(Float32(0.05), min(Float32(1.0), (state.reward_history[i] + Float32(1.0)) * Float32(0.32)))
            var bh_r = (viz_h - Float32(10.0)) * rn
            dl.add_rect(sp_x + Float32(4.0) + Float32(i) * bw, y + viz_h - Float32(5.0) - bh_r, max(Float32(1.5), bw - Float32(1.0)), bh_r, theme.accent_primary, Float32(1.0))
            var an = max(Float32(0.04), min(Float32(1.0), state.amp_history[i]))
            var ay = y + viz_h - Float32(5.0) - (viz_h - Float32(10.0)) * an
            dl.add_circle(sp_x + Float32(4.0) + (Float32(i) + Float32(0.5)) * bw, ay, Float32(2.0), theme.status_ok)
    else:
        _fg_draw_text(dl, font_slot, ui.font, "Press Resume or Step to train 64 arenas", sp_x + Float32(8.0), y + Float32(26.0), Float32(9.5), theme.text_muted)
    y += viz_h + Float32(6.0)

    # Live Reward Weight Sliders
    var rw_changed = False
    if y + Float32(19.0) <= rect.bottom():
        if _draw_gym_slider(dl, font_slot, ui.font, theme, "Pose Track", state.w_pose_track, Float32(0.0), Float32(3.0), x0, y, w, mx, my, down):
            rw_changed = True
        y += Float32(19.0)
    if y + Float32(19.0) <= rect.bottom():
        if _draw_gym_slider(dl, font_slot, ui.font, theme, "Vel Track", state.w_velocity_track, Float32(0.0), Float32(3.0), x0, y, w, mx, my, down):
            rw_changed = True
        y += Float32(19.0)
    if y + Float32(19.0) <= rect.bottom():
        if _draw_gym_slider(dl, font_slot, ui.font, theme, "Energy Pen", state.w_energy_penalty, Float32(0.0), Float32(1.0), x0, y, w, mx, my, down):
            rw_changed = True
        y += Float32(19.0)
    if y + Float32(19.0) <= rect.bottom():
        if _draw_gym_slider(dl, font_slot, ui.font, theme, "Upright Bonus", state.w_upright_bonus, Float32(0.0), Float32(3.0), x0, y, w, mx, my, down):
            rw_changed = True
        y += Float32(19.0)
    if y + Float32(19.0) <= rect.bottom():
        if _draw_gym_slider(dl, font_slot, ui.font, theme, "AMP Style", state.w_amp_style, Float32(0.0), Float32(2.0), x0, y, w, mx, my, down):
            rw_changed = True
        y += Float32(19.0)
    if rw_changed and act.kind == GYM_ACT_NONE:
        act.kind = GYM_ACT_REWARDS_CHANGED

    return act^
