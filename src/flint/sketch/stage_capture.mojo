"""Headless Shots, CLI Flag Detection & Multi-Subframe TSR PNG Capture (`flint.sketch.stage_capture`).

Extracted from `flint.sketch.stage` to keep the stage facade modular. Provides:
- `detect_cli_and_headless`: parses `--shots`, `--headless-smoke`, `--out`, and display/headless env flags
- `sync_stage_time_to_renderer`: synchronizes sanitized stage time/dt to `RenderWorld` and Vulkan GPU slot
- `resolve_capture_step_time`: clamps capture `dt` and optional timeline `sample_time`
- `execute_capture_subframes`: runs 5-subframe TSR accumulation on Vulkan (or 1 frame on Tier 0),
  reads back pixels, ensures parent directories exist, and writes the output PNG
"""
from std.math import isfinite, max, min
from std.sys import argv
from flint.app import EngineApp, Resources
from flint.assets.image import write_png
from flint.platform.kms import on_virtual_console
from flint.platform.os import env_flag, env_value, make_dirs, parent_directory
from flint.render.plugin import RenderPluginStateResource
from flint.render.render_world import RenderWorld, ScalableRenderer
from flint.sketch.stage_camera import clamp_f32_from_f64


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


def execute_capture_subframes(
    mut app: EngineApp,
    step_dt: Float32,
    out_path: String,
) -> Bool:
    """Renders 5 TSR accumulation subframes on Vulkan (or 1 frame on Tier 0) and writes PNG."""
    var rend_opt = app.resources.get_ptr_mut[ScalableRenderer]()
    var render_state = app.resources.get_ptr[RenderPluginStateResource]()
    if not rend_opt or not render_state:
        return False
    ref ren = rend_opt.value()[unsafe_offset=0]
    ref stats = render_state.value()[]
    var previous_frames = stats.rendered_frames
    if ren.uses_vulkan():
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
        return False

    var px = ren.readback_pixels()
    var pdir = parent_directory(out_path)
    if pdir.byte_length() > 0 and pdir != ".":
        _ = make_dirs(pdir)
    return write_png(out_path, px, ren.width, ren.height)
