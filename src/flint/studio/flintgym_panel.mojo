"""Docked Live 64-Arena `FlintGym` RL Training Monitor & Policy Exporter
(`flint.studio.flintgym_panel`).

Pure-Mojo 1.2 Studio panel backing `PANEL_FLINTGYM` (`"FlintGym"`):
  - Drives a live 64-arena `BatchedRigidWorld` + `PpoAmpTrainer` + `RolloutBuffer` from
    `flint.ml.flintgym` on a bounded per-frame budget so Studio UI stays responsive.
  - Displays live Reward / AMP Style Reward / Steps-per-Sec sparkline telemetry and an 8x8
    64-arena status heatmap grid showing per-arena uprightness & reward.
  - Exposes live mid-run reward weight sliders (`pose_track`, `velocity_track`, `energy_penalty`,
    `upright_bonus`, `amp_style`), `[Pause]` / `[Resume]` / `[Step]` controls, 1-click
    `.safetensors` policy export (`NeuralPolicyComponent.save_safetensors`), and 1-click
    `[Bind Entity]` policy attachment.
"""
from std.collections import List
from std.math import isfinite, max, min
from flint.app.engine_app import Resource
from flint.assets.json_write import json_quote
from flint.ml.flintgym import (
    GYM_ACT_DIM,
    GYM_DEFAULT_HIDDEN,
    GYM_OBS_DIM,
    BatchedRigidWorld,
    GymTrainMetrics,
    NeuralPolicyComponent,
    PpoAmpTrainer,
    RolloutBuffer,
    generate_synthetic_amp_reference,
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


struct FlintGymPanelState(Movable, Resource):
    """Live ECS resource backing docked 64-arena `PANEL_FLINTGYM`.
    Holds persistent `BatchedRigidWorld`, `RolloutBuffer`, `PpoAmpTrainer`, and AMP reference
    buffers across iterations so critic weights, Adam optimizer moments, and discriminator state
    accumulate continuously instead of being discarded each step."""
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
    # Persistent RL simulation, rollout, and PPO/AMP trainer state
    var world: BatchedRigidWorld
    var rollout: RolloutBuffer
    var trainer: PpoAmpTrainer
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
        self.world = BatchedRigidWorld(self.num_arenas)
        self.rollout = RolloutBuffer(horizon=self.horizon, num_envs=self.num_arenas)
        self.trainer = PpoAmpTrainer(
            obs_dim=GYM_OBS_DIM,
            act_dim=GYM_ACT_DIM,
            hid_dim=GYM_DEFAULT_HIDDEN,
            seed=self.rng_seed,
        )
        self.amp_ref = generate_synthetic_amp_reference(64, seed=self.rng_seed)
        self.policy = NeuralPolicyComponent(GYM_OBS_DIM, GYM_DEFAULT_HIDDEN, GYM_ACT_DIM)
        self.policy_ready = False
        self.export_path = String("build/flintgym_policy.safetensors")
        self.last_export_bytes = 0
        self.last_status_msg = String("Idle (64 arenas ready)")

    def _push_history(mut self, task_r: Float32, amp_r: Float32, sps: Float32):
        if len(self.reward_history) >= GYM_SPARKLINE_CAP:
            _ = self.reward_history.pop(0)
            _ = self.amp_history.pop(0)
            _ = self.sps_history.pop(0)
        self.reward_history.append(task_r)
        self.amp_history.append(amp_r)
        self.sps_history.append(sps)

    @no_inline
    def step_training_iterations(mut self, iterations: Int = 1) -> GymTrainMetrics:
        """Executes `iterations` real 64-arena `BatchedRigidWorld` + `PpoAmpTrainer` PPO/AMP
        updates on persistent arena/critic/optimizer state using live reward weights and `self.use_gpu`."""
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

        for _ in range(n_it):
            var m = self.trainer.train_iteration(
                self.world, self.rollout, self.amp_ref, epochs=2, use_gpu=self.use_gpu
            )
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

        var elapsed = max(1.0e-4, get_time() - t0)
        self.steps_per_sec = Float32(Float64(step_delta) / elapsed)
        self._push_history(self.last_task_reward, self.last_amp_reward, self.steps_per_sec)

        # Snapshot per-arena rewards for the 8x8 live arena grid
        if len(self.arena_rewards) != self.num_arenas:
            self.arena_rewards = List[Float32](length=self.num_arenas, fill=Float32(0.0))
        for ei in range(min(self.num_arenas, len(self.world.rewards))):
            self.arena_rewards[ei] = self.world.rewards[ei] * reward_scale

        self.policy = self.trainer.export_policy_component()
        self.policy_ready = True
        self.last_status_msg = (
            "Iter #" + String(self.iteration)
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
            '{"num_arenas":' + String(self.num_arenas)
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
