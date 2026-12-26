"""Headless Shots, TSR Turntable Capture, Pure-Mojo Animated GIF89a & A/B Comparison (`flint.sketch.stage_capture`).

Extracted from `flint.sketch.stage` to keep the stage facade modular. Provides:
- `detect_cli_and_headless`: parses `--shots`, `--headless-smoke`, `--out`, and display/headless env flags
- `sync_stage_time_to_renderer`: synchronizes sanitized stage time/dt to `RenderWorld` and Vulkan GPU slot
- `resolve_capture_step_time`: clamps capture `dt` and optional timeline `sample_time`
- `execute_capture_subframes_pixels` / `execute_capture_subframes`: runs 5-subframe TSR accumulation
  on Vulkan (or 1 frame on Tier 0), reads back pixels, and writes PNG
- `TurntableConfig`, `compute_turntable_eye`, `capture_turntable_frames`: deterministic multi-angle
  TSR turntable frame-burst capture with optional PNG sequence and animated GIF export
- `encode_animated_gif`, `write_animated_gif`: zero-dependency pure-Mojo median-cut + LZW GIF89a encoder
- `compose_ab_split_pixels`, `write_ab_comparison_png`: A/B split-wipe comparison PNG export helper
"""
from std.collections import List
from std.math import isfinite, max, min
from std.sys import argv
from flint.app import EngineApp, Resource, Resources
from flint.assets.image import write_png
from flint.assets.media_enc import encode_animated_gif, write_animated_gif
from flint.core.detmath import det_cos, det_sin
from flint.core.math import Vec3
from flint.ecs.world import comp_hash64
from flint.platform.kms import on_virtual_console
from flint.platform.os import env_flag, env_value, make_dirs, parent_directory, write_bytes
from flint.render.plugin import RenderPluginStateResource
from flint.render.render_world import RenderCameraPacket, RenderWorld, ScalableRenderer
from flint.sketch.stage_camera import clamp_f32_from_f64

comptime _TWO_PI: Float32 = 6.283185307179586


@fieldwise_init
struct TurntableConfig(Copyable, Movable):
    """Deterministic multi-angle orbit capture configuration."""

    var frame_count: Int
    var fps: Int
    var target: Vec3
    var radius: Float32
    var elevation_rad: Float32
    var start_yaw_rad: Float32
    var sweep_rad: Float32
    var fov_deg: Float32
    var near_z: Float32
    var far_z: Float32
    var exposure: Float32
    var step_dt: Float32

    @staticmethod
    def default(
        frame_count: Int = 24,
        fps: Int = 12,
        target: Vec3 = Vec3(0.0, 0.0, 0.0),
        radius: Float32 = 4.0,
        elevation_rad: Float32 = 0.35,
    ) -> TurntableConfig:
        var safe_frames = max(1, frame_count)
        var safe_fps = max(1, min(60, fps))
        var safe_radius = radius if (isfinite(radius) and radius > Float32(0.05)) else Float32(4.0)
        var safe_elev = clamp_f32_from_f64(Float64(elevation_rad), -1.45, 1.45, Float32(0.35))
        return TurntableConfig(
            frame_count=safe_frames,
            fps=safe_fps,
            target=target,
            radius=safe_radius,
            elevation_rad=safe_elev,
            start_yaw_rad=Float32(0.0),
            sweep_rad=_TWO_PI,
            fov_deg=Float32(55.0),
            near_z=Float32(0.1),
            far_z=Float32(500.0),
            exposure=Float32(1.0),
            step_dt=Float32(1.0) / Float32(safe_fps),
        )


def detect_cli_and_headless(
    headless_arg: Bool,
) -> Tuple[Bool, Bool, Bool, String]:
    """Parses `--shots`, `--headless-smoke`, `--out`, and environment display availability."""
    var shots_mode = False
    var headless_smoke = False
    var out_path = String("")
    var args = argv()
    var i = 1
    while i < len(args):
        var a = String(args[i])
        if a == "--shots":
            shots_mode = True
        elif a == "--headless-smoke":
            headless_smoke = True
        elif a == "--out" and i + 1 < len(args):
            out_path = String(args[i + 1])
            i += 1
        elif a.startswith("--out="):
            out_path = String(a[byte=6:])
        i += 1
    if out_path.byte_length() == 0:
        out_path = (
            "/tmp/flint_sketch_smoke.png"
            if (headless_smoke and not shots_mode)
            else "build/shots/flint_sketch.png"
        )
    var no_display = (
        env_flag("FLINT_HEADLESS")
        or (
            env_value("FLINT_BACKEND").byte_length() == 0
            and env_value("WAYLAND_DISPLAY").byte_length() == 0
            and env_value("DISPLAY").byte_length() == 0
            and not on_virtual_console()
        )
    )
    var effective_headless = headless_arg or shots_mode or headless_smoke or no_display
    return (shots_mode, headless_smoke, effective_headless, out_path^)


def sync_stage_time_to_renderer(
    mut resources: Resources,
    time_sec: Float32,
    dt: Float32,
) -> Float32:
    """Publishes sanitized `time_sec` and `dt` into `RenderWorld` and the active Vulkan GPU slot."""
    var safe_t = time_sec if isfinite(time_sec) else Float32(0.0)
    var rw_opt = resources.get_ptr_mut[RenderWorld]()
    if rw_opt:
        rw_opt.value()[unsafe_offset=0].scene_time_sec = safe_t
    var rend_opt = resources.get_ptr_mut[ScalableRenderer]()
    if rend_opt:
        ref ren = rend_opt.value()[unsafe_offset=0]
        if len(ren.gpu_slot) > 0:
            ren.gpu_slot[0].image_frame_dt = dt
            ren.gpu_slot[0].external_scene_time_sec = safe_t
            ren.gpu_slot[0].scene_time_sec = safe_t
    return safe_t


def resolve_capture_step_time(
    cur_time_sec: Float32,
    dt: Float32,
    sample_time: Float32,
) -> Tuple[Float32, Float32]:
    """Computes clamped `(step_dt, next_time_sec)` for a single screenshot capture."""
    var step_dt = clamp_f32_from_f64(Float64(dt), 0.0, 10.0)
    var safe_cur = cur_time_sec if isfinite(cur_time_sec) else Float32(0.0)
    var next_time = Float64(safe_cur) + Float64(step_dt)
    if isfinite(sample_time) and sample_time >= 0:
        next_time = Float64(sample_time)
    return (step_dt, clamp_f32_from_f64(next_time, 0.0, 1.0e12))


def _noop_capture_substep(_ctx: Int, _sub_dt: Float32):
    pass


struct StageCaptureContextResource(Resource, Movable):
    """Per-capture callback bridge from `Stage3D` into `stage_capture` without circular imports."""

    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.sketch.StageCaptureContextResource")
    var stage_ctx: Int
    var prepare_substep: def(Int, Float32) thin -> None

    def __init__(out self):
        self.stage_ctx = 0
        self.prepare_substep = _noop_capture_substep


def execute_capture_subframes_pixels(
    mut app: EngineApp,
    step_dt: Float32,
) -> Tuple[Bool, List[UInt32], Int, Int]:
    """Renders path-tracer shutter subframes or 5 TSR subframes on Vulkan (1 frame on Tier 0) and returns pixels."""
    var cap_ctx = app.resources.get_ptr[StageCaptureContextResource]()
    var rend_opt = app.resources.get_ptr_mut[ScalableRenderer]()
    var render_state = app.resources.get_ptr[RenderPluginStateResource]()
    if not rend_opt or not render_state:
        return (False, List[UInt32](), 0, 0)
    ref ren = rend_opt.value()[unsafe_offset=0]
    ref stats = render_state.value()[]
    var previous_frames = stats.rendered_frames
    if ren.uses_vulkan():
        if ren.pt_enabled:
            var spp = max(1, ren.pt_samples_per_pixel)
            var shutter = max(Float32(0.0), ren.pt_shutter_seconds)
            var sub_dt = Float32(0.0)
            if shutter > Float32(0.0) and spp > 1:
                sub_dt = shutter / Float32(spp - 1)
            var prev_readback = ren.gpu_slot[0].force_readback
            var prev_freeze = ren.gpu_slot[0].pt_freeze_accum_reset
            var prev_sample_idx = ren.gpu_slot[0].pt_sample_index
            ren.gpu_slot[0].pt_freeze_accum_reset = True
            for sub in range(spp):
                ren.gpu_slot[0].pt_sample_index = sub
                ren.gpu_slot[0].force_readback = sub == (spp - 1)
                var dt_use = step_dt if sub == 0 else sub_dt
                if sub > 0 and dt_use > Float32(0.0) and cap_ctx:
                    ref cc = cap_ctx.value()[]
                    if cc.stage_ctx != 0:
                        cc.prepare_substep(cc.stage_ctx, dt_use)
                app.step_one_frame(dt_use)
                if not stats.last_render_ok:
                    break
            ren.gpu_slot[0].force_readback = prev_readback
            ren.gpu_slot[0].pt_freeze_accum_reset = prev_freeze
            ren.gpu_slot[0].pt_sample_index = prev_sample_idx
        else:
            var prev_tsr = ren.gpu_slot[0].tsr_history_weight
            var prev_readback = ren.gpu_slot[0].force_readback
            var prev_commit = ren.gpu_slot[0].commit_image_history
            for sub in range(5):
                ren.gpu_slot[0].commit_image_history = sub == 4
                ren.gpu_slot[0].tsr_history_weight = Float32(0.0) if sub == 0 else Float32(0.80)
                if sub == 4:
                    ren.gpu_slot[0].force_readback = True
                app.step_one_frame(step_dt if sub == 0 else Float32(0.0))
                if not stats.last_render_ok:
                    break
            ren.gpu_slot[0].force_readback = prev_readback
            ren.gpu_slot[0].commit_image_history = prev_commit
            ren.gpu_slot[0].tsr_history_weight = prev_tsr
    else:
        app.step_one_frame(step_dt)

    if stats.rendered_frames == previous_frames or not stats.last_render_ok:
        return (False, List[UInt32](), 0, 0)

    var px = ren.readback_pixels()
    return (True, px^, ren.width, ren.height)


def execute_capture_subframes(
    mut app: EngineApp,
    step_dt: Float32,
    out_path: String,
) -> Bool:
    """Renders 5 TSR accumulation subframes on Vulkan (or 1 frame on Tier 0) and writes PNG."""
    var cap = execute_capture_subframes_pixels(app, step_dt)
    if not cap[0]:
        return False
    var px = cap[1].copy()
    var width = cap[2]
    var height = cap[3]
    var pdir = parent_directory(out_path)
    if pdir.byte_length() > 0 and pdir != ".":
        _ = make_dirs(pdir)
    return write_png(out_path, px, width, height)


def compute_turntable_eye(cfg: TurntableConfig, frame_index: Int) -> Vec3:
    """Computes deterministic orbit camera position for `frame_index` in `[0, cfg.frame_count)`."""
    var total = max(1, cfg.frame_count)
    var frac = Float32(frame_index) / Float32(total)
    var yaw = cfg.start_yaw_rad + cfg.sweep_rad * frac
    var elev = clamp_f32_from_f64(Float64(cfg.elevation_rad), -1.45, 1.45, Float32(0.35))
    var radius = cfg.radius if (isfinite(cfg.radius) and cfg.radius > Float32(0.05)) else Float32(4.0)
    var cos_e = det_cos(elev)
    var sin_e = det_sin(elev)
    var ox = radius * cos_e * det_sin(yaw)
    var oy = radius * sin_e
    var oz = radius * cos_e * det_cos(yaw)
    return Vec3(cfg.target.x + ox, cfg.target.y + oy, cfg.target.z + oz)


def _format_frame_index(idx: Int) -> String:
    var s = String(idx)
    while s.byte_length() < 4:
        var updated_s = "0" + s
        s = updated_s^
    return s^


def capture_turntable_frames(
    mut app: EngineApp,
    cfg: TurntableConfig,
    out_dir: String = "",
    gif_path: String = "",
) -> Tuple[Bool, List[List[UInt32]], Int, Int]:
    """Captures a deterministic multi-angle 5-subframe TSR turntable burst.

    Optionally writes numbered PNG frames to `out_dir` and/or an animated GIF89a to `gif_path`.
    """
    var count = max(1, cfg.frame_count)
    var rstate_opt = app.resources.get_ptr_mut[RenderPluginStateResource]()
    if not rstate_opt:
        return (False, List[List[UInt32]](), 0, 0)

    var prev_override = rstate_opt.value()[unsafe_offset=0].editor_camera_override
    var prev_has = rstate_opt.value()[unsafe_offset=0].has_editor_camera
    var prev_cam = rstate_opt.value()[unsafe_offset=0].editor_camera.copy()

    if out_dir.byte_length() > 0:
        _ = make_dirs(out_dir)

    var frames = List[List[UInt32]](capacity=count)
    var cap_w = 0
    var cap_h = 0
    var ok_all = True
    var safe_dt = clamp_f32_from_f64(Float64(cfg.step_dt), 0.0, 1.0, Float32(1.0 / 24.0))

    for idx in range(count):
        var eye = compute_turntable_eye(cfg, idx)
        var rs_ptr = app.resources.get_ptr_mut[RenderPluginStateResource]()
        if rs_ptr:
            ref rs = rs_ptr.value()[unsafe_offset=0]
            rs.editor_camera_override = True
            rs.has_editor_camera = True
            rs.editor_camera = RenderCameraPacket(
                eye,
                cfg.target,
                Vec3(0.0, 1.0, 0.0),
                cfg.fov_deg,
                cfg.near_z,
                cfg.far_z,
                cfg.exposure,
                Float32(0.0),
            )
        var cap = execute_capture_subframes_pixels(app, safe_dt)
        if not cap[0]:
            ok_all = False
            break
        cap_w = cap[2]
        cap_h = cap[3]
        var frame_px = cap[1].copy()
        if out_dir.byte_length() > 0:
            var png_path = out_dir + "/frame_" + _format_frame_index(idx) + ".png"
            if not write_png(png_path, frame_px, cap_w, cap_h):
                ok_all = False
                break
        frames.append(frame_px^)

    var restore_ptr = app.resources.get_ptr_mut[RenderPluginStateResource]()
    if restore_ptr:
        ref rs = restore_ptr.value()[unsafe_offset=0]
        rs.editor_camera_override = prev_override
        rs.has_editor_camera = prev_has
        rs.editor_camera = prev_cam^

    if not ok_all or len(frames) == 0:
        return (False, List[List[UInt32]](), 0, 0)

    if gif_path.byte_length() > 0:
        var delay_cs = max(2, 100 // max(1, cfg.fps))
        if not write_animated_gif(gif_path, frames, cap_w, cap_h, delay_cs, 0):
            return (False, frames^, cap_w, cap_h)

    return (True, frames^, cap_w, cap_h)


# ---------------------------------------------------------------------------
# A/B Split-Wipe Comparison PNG Export Helper
# ---------------------------------------------------------------------------


def compose_ab_split_pixels(
    pixels_a: List[UInt32],
    pixels_b: List[UInt32],
    width: Int,
    height: Int,
    split_ratio: Float32 = 0.5,
    divider_width: Int = 2,
    divider_color: UInt32 = 0xFFFF8A2B,
) -> List[UInt32]:
    """Composes a side-by-side split-wipe image: left=`pixels_a`, right=`pixels_b`, with center divider."""
    if width <= 0 or height <= 0:
        return List[UInt32]()
    var total = width * height
    if len(pixels_a) < total or len(pixels_b) < total:
        return List[UInt32]()
    var safe_ratio = clamp_f32_from_f64(Float64(split_ratio), 0.0, 1.0, Float32(0.5))
    var split_x = max(0, min(width, Int(Float32(width) * safe_ratio + Float32(0.5))))
    var half_div = max(0, divider_width) // 2
    var div_lo = split_x - half_div
    var div_hi = div_lo + max(0, divider_width)

    var out = List[UInt32](length=total, fill=0)
    for y in range(height):
        var row_base = y * width
        for x in range(width):
            var idx = row_base + x
            if divider_width > 0 and x >= div_lo and x < div_hi:
                out[idx] = divider_color
            elif x < split_x:
                out[idx] = pixels_a[idx]
            else:
                out[idx] = pixels_b[idx]
    return out^


def write_ab_comparison_png(
    path: String,
    pixels_a: List[UInt32],
    pixels_b: List[UInt32],
    width: Int,
    height: Int,
    split_ratio: Float32 = 0.5,
    divider_width: Int = 2,
    divider_color: UInt32 = 0xFFFF8A2B,
    stamped: Bool = True,
) -> Bool:
    """Writes an A/B split-wipe comparison PNG (`left=A`, `right=B`) with optional build stamp."""
    var composed = compose_ab_split_pixels(
        pixels_a,
        pixels_b,
        width,
        height,
        split_ratio,
        divider_width,
        divider_color,
    )
    if len(composed) == 0:
        return False
    var pdir = parent_directory(path)
    if pdir.byte_length() > 0 and pdir != ".":
        _ = make_dirs(pdir)
    return write_png(path, composed, width, height, stamped)
