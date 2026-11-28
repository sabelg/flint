"""Flint Studio RGBMocap panel & 3D capture overlay (`flint.studio.mocap_panel`), v5 port.

Ported from the tweak-panel branch: `MocapStudioState` (backend probe, cleanup config + metrics,
raw / cleaned SOMA-77 take, demo loader, playback) and `MocapPanelResult` are unchanged. The panel
and overlay are redrawn with v5's `UiContext` widgets and `project_world_to_viewport` (the
Obsidian & Flint Ember theme, icons and glass panels they used are not on v5). Added: a
"Retarget to rig" action that writes the cleaned take as a SOMA BVH, the input of
`anim.retarget_clip` / the Rig panel.
"""
from std.collections import List
from std.math import abs, cos, isfinite, max, min, sin
from flint.anim.mocap_filter import (
    ContactCleanupConfig,
    MocapCleanupMetrics,
    apply_mocap_cleanup_to_take,
)
from flint.core.math import Vec3
from flint.ml.rgbmocap import (
    MOCAP_BACKEND_GEMX,
    MOCAP_BACKEND_RTMPOSE_MBERT,
    MocapBackendInfo,
    MocapTake,
    SOMA77_HIPS,
    SOMA77_LEFT_FOOT,
    SOMA77_RIGHT_FOOT,
    export_mocap_take_bvh,
    generate_demo_mocap_take,
    probe_mocap_backends,
)
from flint.studio.gizmo import project_world_to_viewport
from flint.ui.context import UiContext, pack_rgba8
from flint.ui.draw_list import UiDrawList
from flint.ui.flexbox_dock import FlexStyle, RectF


struct MocapStudioState(Copyable, Movable):
    """Retained state for the Flint Studio RGBMocap panel & 3D capture viewport overlay."""
    var backends: List[MocapBackendInfo]
    var selected_backend: Int
    var source_path: String
    var output_bvh_path: String
    var cleanup_cfg: ContactCleanupConfig
    var metrics: MocapCleanupMetrics
    var raw_take: MocapTake
    var clean_take: MocapTake
    var has_take: Bool
    var playing: Bool
    var current_frame: Int
    var playback_accum: Float32
    var show_frustum_overlay: Bool
    var show_contact_rings: Bool
    var show_skeleton_overlay: Bool
    var status_message: String
    var job_running: Bool
    var job_progress: Float32
    var scroll_y: Float32
    var initialized: Bool

    def __init__(out self):
        self.backends = List[MocapBackendInfo]()
        self.selected_backend = MOCAP_BACKEND_GEMX
        self.source_path = String("")
        self.output_bvh_path = String("exports/mocap_take.bvh")
        self.cleanup_cfg = ContactCleanupConfig()
        self.metrics = MocapCleanupMetrics()
        self.raw_take = MocapTake()
        self.clean_take = MocapTake()
        self.has_take = False
        self.playing = False
        self.current_frame = 0
        self.playback_accum = Float32(0.0)
        self.show_frustum_overlay = True
        self.show_contact_rings = True
        self.show_skeleton_overlay = True
        self.status_message = String("Ready")
        self.job_running = False
        self.job_progress = Float32(0.0)
        self.scroll_y = Float32(0.0)
        self.initialized = False

    def init_default(mut self, cache_root: String = ""):
        """Probes commercial-safe model caches and loads a realistic demo take ready for inspection."""
        self.initialized = True
        self.backends = probe_mocap_backends(cache_root)
        self.selected_backend = MOCAP_BACKEND_GEMX
        self.show_frustum_overlay = True
        self.show_contact_rings = True
        self.show_skeleton_overlay = True
        self.cleanup_cfg = ContactCleanupConfig()
        self.load_demo_take()

    def load_demo_take(mut self, num_frames: Int = 90, fps: Float32 = 30.0):
        """Loads the deterministic synthetic SOMA-77 walk+turn+wave demo take and applies cleanup."""
        self.raw_take = generate_demo_mocap_take(num_frames, fps)
        self.raw_take.backend_id = self.selected_backend
        self.source_path = String("demo://soma_walk_turn_wave.mp4")
        self.output_bvh_path = String("exports/mocap_demo_soma.bvh")
        self.has_take = self.raw_take.num_frames() > 0
        self.playing = False
        self.playback_accum = Float32(0.0)
        self.job_running = False
        self.job_progress = Float32(0.0)
        self.recompute_cleanup()
        if self.clean_take.num_frames() > 0:
            self.current_frame = min(23, self.clean_take.num_frames() - 1)
        else:
            self.current_frame = 0

    def recompute_cleanup(mut self):
        """Re-applies `cleanup_cfg` onto a fresh copy of `raw_take` and refreshes live telemetry."""
        if not self.has_take or self.raw_take.num_frames() == 0:
            self.clean_take = MocapTake()
            self.metrics = MocapCleanupMetrics()
            self.status_message = String("No capture take loaded")
            return
        self.clean_take = self.raw_take.copy()
        self.clean_take.backend_id = self.selected_backend
        self.metrics = apply_mocap_cleanup_to_take(self.clean_take, self.cleanup_cfg)
        self.clean_take.selected_track_id = self.raw_take.selected_track_id
        if self.clean_take.num_frames() > 0:
            self.current_frame = max(0, min(self.clean_take.num_frames() - 1, self.current_frame))
        var pct = _slide_reduction_pct(self.metrics.foot_slide_before_cm, self.metrics.foot_slide_after_cm)
        self.status_message = (
            "Cleanup ready ("
            + _fmt_f32_1dp(self.metrics.foot_slide_before_cm)
            + " -> "
            + _fmt_f32_1dp(self.metrics.foot_slide_after_cm)
            + " cm, -"
            + String(pct)
            + "%)"
        )

    def step_playback(mut self, dt: Float32):
        """Advances take playback deterministically at `clean_take.fps` when `playing` is enabled."""
        if not self.has_take:
            return
        var nf = self.clean_take.num_frames()
        if nf <= 0:
            self.current_frame = 0
            return
        self.current_frame = max(0, min(nf - 1, self.current_frame))
        if not self.playing or not isfinite(dt) or dt <= Float32(0.0):
            return
        var fps = self.clean_take.fps if (isfinite(self.clean_take.fps) and self.clean_take.fps > Float32(1.0)) else Float32(30.0)
        var frame_dt = Float64(1.0) / Float64(fps)
        var accum = Float64(self.playback_accum) + Float64(min(dt, Float32(0.25)))
        while accum + 1.0e-6 >= frame_dt:
            accum = max(0.0, accum - frame_dt)
            self.current_frame = (self.current_frame + 1) % nf
        self.playback_accum = Float32(accum)

    def export_bvh(mut self, out_path: String = "") raises -> String:
        """Writes the cleaned take as a SOMA BVH (centimetres, ZYX); returns the path. This is the
        clip `anim.retarget_clip` and the Rig panel retarget onto a `mixamorig:` rig."""
        if not self.has_take or self.clean_take.num_frames() == 0:
            raise Error("no MoCap take loaded")
        var path = out_path if out_path.byte_length() > 0 else self.output_bvh_path
        if path.byte_length() == 0:
            path = "build/mocap_export.bvh"
        export_mocap_take_bvh(self.clean_take, path)
        self.status_message = "Exported " + String(self.clean_take.num_frames()) + "f BVH -> " + path
        return path


struct MocapPanelResult(Copyable, Movable):
    """Per-frame action flags emitted by `draw_mocap_panel`."""
    var run_capture_clicked: Bool
    var load_demo_clicked: Bool
    var apply_to_scene_clicked: Bool
    var export_bvh_clicked: Bool
    var export_glb_clicked: Bool
    var retarget_clicked: Bool
    var cleanup_changed: Bool
    var frame_scrubbed: Bool
    var track_changed: Bool

    def __init__(out self):
        self.run_capture_clicked = False
        self.load_demo_clicked = False
        self.apply_to_scene_clicked = False
        self.export_bvh_clicked = False
        self.export_glb_clicked = False
        self.retarget_clicked = False
        self.cleanup_changed = False
        self.frame_scrubbed = False
        self.track_changed = False


def _fmt_f32_1dp(v: Float32) -> String:
    if not isfinite(v):
        return String("--")
    var neg = v < Float32(0.0)
    var mag = -v if neg else v
    var scaled = Int(mag * Float32(10.0) + Float32(0.5))
    var whole = scaled // 10
    var frac = scaled % 10
    return ("-" if neg else "") + String(whole) + "." + String(frac)


def _slide_reduction_pct(before_cm: Float32, after_cm: Float32) -> Int:
    if not isfinite(before_cm) or before_cm <= Float32(1.0e-4):
        return 0
    var a = after_cm if isfinite(after_cm) else before_cm
    var ratio = (before_cm - a) / before_cm
    return max(0, min(100, Int(ratio * Float32(100.0) + Float32(0.5))))


def _confidence_color(conf: Float32) -> UInt32:
    var c = conf if isfinite(conf) else Float32(0.0)
    if c >= Float32(0.8):
        return pack_rgba8(61, 220, 132)
    if c >= Float32(0.55):
        return pack_rgba8(255, 196, 70)
    return pack_rgba8(240, 82, 82)


def draw_mocap_panel(mut ui: UiContext, mut state: MocapStudioState, rect: RectF, dt: Float32 = 1.0 / 60.0) -> MocapPanelResult:
    """The MoCap dock panel (inside `begin_dock_panel`): backend + cache probe, source, cleanup
    (One Euro, foot / palm lock, ground align) with foot-slide telemetry, transport + scrubber,
    overlay toggles, and Demo / Capture / Export BVH / Retarget-to-rig actions."""
    var res = MocapPanelResult()
    if not state.initialized:
        state.init_default()
    var w = max(Float32(160.0), rect.w - Float32(16.0))
    ui.label("RGBMocap (GEM-X / RTMPose)", ui.theme.accent)
    ui.begin_box("mc_backend_row", FlexStyle.row(gap=4.0, pad=0.0))
    if ui.button("mc_gemx", ("* " if state.selected_backend == MOCAP_BACKEND_GEMX else "") + "GEM-X", 84.0, 20.0):
        state.selected_backend = MOCAP_BACKEND_GEMX
    if ui.button("mc_rtm", ("* " if state.selected_backend == MOCAP_BACKEND_RTMPOSE_MBERT else "") + "RTMPose", 92.0, 20.0):
        state.selected_backend = MOCAP_BACKEND_RTMPOSE_MBERT
    if ui.button("mc_probe", "Re-probe", 72.0, 20.0):
        state.backends = probe_mocap_backends()
    ui.end_box()
    var ready = False
    for b in state.backends:
        if b.id == state.selected_backend and b.weights_present:
            ready = True
    ui.label("Weights: " + ("ready" if ready else "cache empty (demo take active)"), ui.theme.text_muted)
    _ = ui.text_input("mc_src", state.source_path, w, "video / image folder")
    ui.begin_box("mc_src_row", FlexStyle.row(gap=4.0, pad=0.0))
    if ui.button("mc_demo", "Demo", 60.0, 22.0):
        res.load_demo_clicked = True
    if ui.button("mc_cap", "Running..." if state.job_running else "Capture", 84.0, 22.0):
        res.run_capture_clicked = True
    ui.end_box()
    var nf = state.clean_take.num_frames() if state.has_take else 0
    ui.label(String(nf) + " frames @ " + String(Int(state.clean_take.fps + 0.5)) + " fps | " + state.status_message, ui.theme.text_muted)

    if ui.tree_node("mc_cleanup", "Motion Cleanup", default_open=True):
        var dirty = False
        if ui.checkbox("mc_euro", "One Euro filter", state.cleanup_cfg.enable_one_euro):
            dirty = True
        if ui.checkbox("mc_foot", "Foot contact lock", state.cleanup_cfg.enable_foot_lock):
            dirty = True
        if ui.slider_float("mc_lock_s", "Lock", state.cleanup_cfg.foot_lock_strength, Float32(0.0), Float32(1.0), w=w - 10):
            dirty = True
        if ui.slider_float("mc_lock_h", "Height", state.cleanup_cfg.foot_height_thresh_m, Float32(0.01), Float32(0.2), w=w - 10):
            dirty = True
        if ui.checkbox("mc_palm", "Palm contact", state.cleanup_cfg.enable_palm_lock):
            dirty = True
        if ui.checkbox("mc_ground", "Ground align", state.cleanup_cfg.enable_ground_align):
            dirty = True
        if dirty and not ui.mouse_down_l:
            state.recompute_cleanup()
            res.cleanup_changed = True
        elif dirty:
            res.cleanup_changed = True
        ui.label(
            "Foot slide " + _fmt_f32_1dp(state.metrics.foot_slide_before_cm) + " -> " + _fmt_f32_1dp(state.metrics.foot_slide_after_cm)
            + " cm  (-" + String(_slide_reduction_pct(state.metrics.foot_slide_before_cm, state.metrics.foot_slide_after_cm)) + "%)",
            ui.theme.accent,
        )
        ui.tree_pop()

    if ui.tree_node("mc_timeline", "Timeline", default_open=True):
        if nf > 0:
            var f = Float32(state.current_frame)
            if ui.slider_float("mc_scrub", "Frame", f, Float32(0.0), Float32(max(1, nf - 1)), w=w - 10):
                state.current_frame = max(0, min(nf - 1, Int(f + 0.5)))
                state.playing = False
                res.frame_scrubbed = True
            var conf = state.clean_take.frames[state.current_frame].mean_confidence
            ui.label("Frame " + String(state.current_frame + 1) + " / " + String(nf) + " | confidence " + _fmt_f32_1dp(conf * 100) + "%", _confidence_color(conf))
        ui.begin_box("mc_transport", FlexStyle.row(gap=4.0, pad=0.0))
        if ui.button("mc_prev", "<", 26.0, 20.0) and nf > 0:
            state.current_frame = (state.current_frame + nf - 1) % nf
            state.playing = False
        if ui.button("mc_play", "Pause" if state.playing else "Play", 56.0, 20.0):
            state.playing = not state.playing
        if ui.button("mc_next", ">", 26.0, 20.0) and nf > 0:
            state.current_frame = (state.current_frame + 1) % nf
            state.playing = False
        ui.end_box()
        ui.begin_box("mc_overlays", FlexStyle.row(gap=4.0, pad=0.0))
        _ = ui.checkbox("mc_ov_skel", "Skel", state.show_skeleton_overlay)
        _ = ui.checkbox("mc_ov_frus", "Frustum", state.show_frustum_overlay)
        _ = ui.checkbox("mc_ov_cont", "Contacts", state.show_contact_rings)
        ui.end_box()
        ui.tree_pop()

    _ = ui.text_input("mc_out", state.output_bvh_path, w, "exports/take.bvh")
    ui.begin_box("mc_export_row", FlexStyle.row(gap=4.0, pad=0.0))
    if ui.button("mc_bvh", "Export BVH", 92.0, 24.0):
        res.export_bvh_clicked = True
    if ui.button("mc_retarget", "Retarget to rig", 120.0, 24.0):
        res.retarget_clicked = True
    ui.end_box()
    state.step_playback(dt)
    return res^


def emit_mocap_viewport_overlay(
    mut dl: UiDrawList,
    state: MocapStudioState,
    vp: RectF,
    cam_pos: Vec3,
    cam_fwd: Vec3,
    cam_right: Vec3,
    cam_up: Vec3,
    fov_y_deg: Float32,
):
    """Draws the current frame's SOMA skeleton (confidence-coloured bones, Hips / contact joints),
    foot-contact rings on the ground and the capture camera position into `dl` (`pack_rgba8`
    colours, clipped to `vp`)."""
    if not state.has_take or vp.w < Float32(16.0) or vp.h < Float32(16.0):
        return
    var nf = state.clean_take.num_frames()
    if nf <= 0:
        return
    ref frame = state.clean_take.frames[max(0, min(nf - 1, state.current_frame))]
    var nj = len(frame.joint_positions)
    dl.push_clip(Int(vp.x), Int(vp.y), Int(vp.right()), Int(vp.bottom()))
    if state.show_skeleton_overlay:
        for j in range(min(nj, len(state.clean_take.parent_indices))):
            var p = state.clean_take.parent_indices[j]
            if p < 0 or p >= nj:
                continue
            var a = project_world_to_viewport(frame.joint_positions[p], vp.x, vp.y, vp.w, vp.h, cam_pos, cam_fwd, cam_right, cam_up, fov_y_deg)
            var b = project_world_to_viewport(frame.joint_positions[j], vp.x, vp.y, vp.w, vp.h, cam_pos, cam_fwd, cam_right, cam_up, fov_y_deg)
            if a[3] and b[3]:
                var c = frame.joint_confidences[j] if j < len(frame.joint_confidences) else frame.mean_confidence
                dl.add_line(a[0], a[1], b[0], b[1], 2.0, _confidence_color(c))
        if nj > SOMA77_HIPS:
            var h = project_world_to_viewport(frame.joint_positions[SOMA77_HIPS], vp.x, vp.y, vp.w, vp.h, cam_pos, cam_fwd, cam_right, cam_up, fov_y_deg)
            if h[3]:
                dl.add_circle(h[0], h[1], 5.0, pack_rgba8(255, 140, 60))
    if state.show_contact_rings:
        var feet = [SOMA77_LEFT_FOOT, SOMA77_RIGHT_FOOT]
        var locked = [frame.left_foot_contact, frame.right_foot_contact]
        for k in range(2):
            if feet[k] >= nj or not locked[k]:
                continue
            var fp = frame.joint_positions[feet[k]]
            var prev = Vec3(fp.x + 0.15, state.metrics.estimated_ground_y, fp.z)
            for i in range(1, 21):
                var ang = Float32(6.2831853) * Float32(i) / 20.0
                var cur = Vec3(fp.x + cos(ang) * 0.15, state.metrics.estimated_ground_y, fp.z + sin(ang) * 0.15)
                var a = project_world_to_viewport(prev, vp.x, vp.y, vp.w, vp.h, cam_pos, cam_fwd, cam_right, cam_up, fov_y_deg)
                var b = project_world_to_viewport(cur, vp.x, vp.y, vp.w, vp.h, cam_pos, cam_fwd, cam_right, cam_up, fov_y_deg)
                if a[3] and b[3]:
                    dl.add_line(a[0], a[1], b[0], b[1], 1.8, pack_rgba8(61, 220, 132))
                prev = cur
    if state.show_frustum_overlay:
        var c = project_world_to_viewport(frame.camera.pos, vp.x, vp.y, vp.w, vp.h, cam_pos, cam_fwd, cam_right, cam_up, fov_y_deg)
        if c[3]:
            dl.add_circle(c[0], c[1], 4.0, pack_rgba8(90, 170, 255))
            var tip = project_world_to_viewport(frame.camera.pos + frame.camera.forward.normalized() * Float32(0.6), vp.x, vp.y, vp.w, vp.h, cam_pos, cam_fwd, cam_right, cam_up, fov_y_deg)
            if tip[3]:
                dl.add_line(c[0], c[1], tip[0], tip[1], 1.5, pack_rgba8(90, 170, 255))
    dl.pop_clip()
