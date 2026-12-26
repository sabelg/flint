"""Flint Persistent Hot-Reload Sketch Host CLI (`build/flint-sketch-host`).

Loads a compiled `--emit shared-lib` guest sketch `.so` and keeps the Vulkan window,
`CameraRig`, and `TweakPanel` alive across hot-reloads, or renders a still or fixed-rate PNG sequence.
"""
from std.ffi import external_call
from web_scene import bake_web_scene
from web_clips import bake_skin_clips
from web_live import read_browser_input, send_browser_frame
from std.sys import argv
from flint.app import FixedTime
from flint.platform.kms import on_virtual_console
from flint.render.render_world import ScalableRenderer, RENDER_TIER_0_HEADLESS_SIMD, RENDER_TIER_2_AAA_VISBUFFER_RT
from flint.platform.os import (
    get_time, env_flag, env_value, file_mode, file_size, file_stamp, is_directory, list_directory,
    make_dirs, parent_directory, remove_file, rename_file,
)
from flint.sketch.host import SketchHostContext
from flint.sketch.stage import StageStateResource


def _print_help():
    print("Flint Sketch Host (Persistent Hot-Reload Runtime)")
    print("Usage: flint-sketch-host <guest.so> [options]")
    print("Options:")
    print("  --shots              Render headless PNG screenshot and exit")
    print("  --headless-smoke     Render smoke PNG screenshot and exit")
    print("  --frames N           Render N headless PNGs starting at time 0")
    print("  --fps N              Integer frame rate for --frames (default 24)")
    print("  --out <path>         PNG path for stills, new or empty directory for --frames")
    print("  --headless           Run persistent watch/step loop without a window")
    print("  --watch [path.so]    Watch shared library for atomic updates (default)")
    print("  -h, --help           Show this help message")


def _sleep_ms(ms: Int):
    if ms <= 0:
        return
    _ = external_call["usleep", Int32](UInt32(ms * 1000))


def _positive_integer(text: String, option: String) -> Int:
    var value = 0
    for byte in text.as_bytes():
        var digit = Int(byte) - 48
        if digit < 0 or digit > 9 or value > (Int.MAX - digit) // 10:
            value = 0
            break
        value = value * 10 + digit
    if value == 0:
        print("[Flint Sketch Host] ERROR: " + option + " requires a positive integer.")
        external_call["exit", NoneType](Int32(1))
    return value


def _configure_offline_clock(mut host: SketchHostContext, interval: Float32):
    # Interactive hitch limits would shorten offline animation at low frame rates.
    host.stage.app.config.max_frame_dt = max(host.stage.app.config.max_frame_dt, interval)
    var fixed = host.stage.app.resources.get_ptr_mut[FixedTime]()
    if fixed:
        ref clock = fixed.value()[]
        var ticks = Int(Float64(interval) / clock.dt_f64) + 2
        clock.max_steps_per_frame = max(clock.max_steps_per_frame, ticks)
        clock.max_accumulator = clock.dt_f64 * Float64(clock.max_steps_per_frame)


def _capture_frames(mut host: SketchHostContext, out_path: String, count: Int, fps: Int) -> Bool:
    var dest = String(out_path.rstrip("/"))
    if dest.byte_length() == 0 or (
        file_mode(dest) >= 0 and (not is_directory(dest) or len(list_directory(dest)) != 0)
    ):
        print("[Flint Sketch Host] ERROR: --frames requires a new or empty output directory.")
        return False

    # Publish the completed directory atomically, even if another export targets the same path.
    var parent = parent_directory(dest)
    if not make_dirs(parent):
        return False
    var template = parent + "/.flint-frames-XXXXXX"
    var buf = List[UInt8](template.as_bytes())
    buf.append(0)
    if external_call["mkdtemp", Int](buf.unsafe_ptr()) == 0:
        return False
    _ = buf.pop()
    var staging = String(unsafe_from_utf8=buf)

    var interval = Float32(1.0 / Float64(fps))
    var width = max(6, String(count - 1).byte_length())
    for frame in range(count):
        var number = String(frame)
        var name = "/frame-" + "0" * (width - number.byte_length()) + number + ".png"
        var sample = Float32(Float64(frame) / Float64(fps))
        if not host.capture_shot(staging + name, dt=0 if frame == 0 else interval, sample_time=sample):
            print("[Flint Sketch Host] ERROR: Failed writing " + dest + name)
            break
    else:
        if rename_file(staging, dest):
            print("[Flint Sketch Host] Wrote", count, "frames at", fps, "fps to", dest)
            return True

    for name in list_directory(staging):
        _ = remove_file(staging + "/" + name)
    _ = external_call["rmdir", Int32](staging.as_c_string_span())
    return False


def main():
    var args = argv()
    var so_path = String("")
    var watch_path = String("")
    var out_path = String("")
    var frames = 0
    var fps = 0
    var web_scene = False
    var web_runtime_scene = False
    var stream_fd = -1
    var shots_mode = False
    var headless_smoke = False
    var headless_arg = False

    var i = 1
    while i < len(args):
        var a = String(args[i])
        if a == "--help" or a == "-h":
            _print_help()
            return
        elif a == "--frames" or a == "--fps" or a.startswith("--frames=") or a.startswith("--fps="):
            var frame_option = a == "--frames" or a.startswith("--frames=")
            var option = String("--frames") if frame_option else String("--fps")
            var value = String()
            if a == option:
                if i + 1 < len(args):
                    i += 1
                    value = String(args[i])
            else:
                value = String(a[byte=option.byte_length()+1:])
            var parsed = _positive_integer(value, option)
            if frame_option:
                frames = parsed
            else:
                fps = parsed
        elif a == "--stream-fd" and i + 1 < len(args):
            i += 1
            stream_fd = _positive_integer(String(args[i]), a)
        elif a == "--web-scene" or a == "--web-runtime-scene":
            web_scene = True
            web_runtime_scene = a == "--web-runtime-scene"
        elif a == "--shots":
            shots_mode = True
        elif a == "--headless-smoke":
            headless_smoke = True
        elif a == "--headless":
            headless_arg = True
        elif a == "--out":
            if i + 1 >= len(args) or String(args[i + 1]).byte_length() == 0:
                print("[Flint Sketch Host] ERROR: --out requires a path.")
                external_call["exit", NoneType](Int32(1))
            out_path = String(args[i + 1])
            i += 1
        elif a.startswith("--out="):
            out_path = String(a[byte=6:])
            if out_path.byte_length() == 0:
                print("[Flint Sketch Host] ERROR: --out requires a path.")
                external_call["exit", NoneType](Int32(1))
        elif a == "--watch":
            if i + 1 < len(args) and not String(args[i + 1]).startswith("-"):
                watch_path = String(args[i + 1])
                i += 1
        elif a.startswith("-"):
            print("[Flint Sketch Host] ERROR: Unknown option: " + a)
            external_call["exit", NoneType](Int32(1))
        elif so_path.byte_length() == 0:
            so_path = a
        else:
            print("[Flint Sketch Host] ERROR: Unexpected positional argument: " + a)
            external_call["exit", NoneType](Int32(1))
        i += 1

    if (frames > 0 and (shots_mode or headless_smoke or watch_path.byte_length() > 0)) or (fps > 0 and frames == 0):
        print("[Flint Sketch Host] ERROR: Use --frames [--fps N] for a sequence, --shots for a still.")
        external_call["exit", NoneType](Int32(1))

    if web_scene and (frames <= 0 or not out_path):
        print("[Flint Sketch Host] --web-scene requires --frames and --out.")
        external_call["exit", NoneType](Int32(1))

    if so_path.byte_length() == 0 and watch_path.byte_length() > 0:
        so_path = watch_path
    if so_path.byte_length() == 0:
        print("[Flint Sketch Host] ERROR: Missing <guest.so> path.")
        external_call["exit", NoneType](Int32(1))
    if file_size(so_path) <= 0:
        print("[Flint Sketch Host] ERROR: Guest shared library not found or empty: " + so_path)
        external_call["exit", NoneType](Int32(1))

    if watch_path.byte_length() == 0:
        watch_path = so_path

    if out_path.byte_length() == 0 and frames > 0:
        out_path = "build/shots/flint_sketch_frames"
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
    var effective_headless = stream_fd >= 0 or headless_arg or frames > 0 or shots_mode or headless_smoke or no_display
    var init_w = 320 if effective_headless else 1280
    var init_h = 180 if effective_headless else 720

    var host = SketchHostContext(
        title="Flint Sketch",
        width=init_w,
        height=init_h,
        mood="golden_hour",
        headless=effective_headless,
        tier=RENDER_TIER_0_HEADLESS_SIMD if web_scene else RENDER_TIER_2_AAA_VISBUFFER_RT,
    )

    if web_scene:
        host.stage.app.resources.get_ptr_mut[ScalableRenderer]().value()[].texture_bake.enabled = True
    host.stage._state().asset_files.watching = not (frames > 0 or shots_mode or headless_smoke)
    if not host.load_or_reload(so_path):
        print("[Flint Sketch Host] ERROR: Initial guest load failed: " + host.hot_reload.last_error)
        host.shutdown()
        external_call["exit", NoneType](Int32(1))

    if frames > 0:
        _configure_offline_clock(host, Float32(1.0) / Float32(fps if fps > 0 else 24))
    if web_scene:
        var ok = bake_web_scene(host, out_path, frames, fps if fps > 0 else 24, allow_empty=web_runtime_scene)
        if ok and web_runtime_scene and env_flag("FLINT_EXPORT_SKIN_CLIPS"):
            ok = bake_skin_clips(host.stage, out_path + ".clips")
        host.shutdown()
        if not ok:
            external_call["exit", NoneType](Int32(1))
        return
    if frames > 0:
        var ok = _capture_frames(host, out_path, frames, fps if fps > 0 else 24)
        host.shutdown()
        if not ok:
            print("[Flint Sketch Host] ERROR: Failed exporting PNG sequence to " + out_path)
            external_call["exit", NoneType](Int32(1))
        return

    if shots_mode or headless_smoke:
        var ok = host.capture_shot(out_path, step_guest=True)
        host.shutdown()
        if not ok:
            print("[Flint Sketch Host] ERROR: Failed writing PNG shot to " + out_path)
            external_call["exit", NoneType](Int32(1))
        return

    var st_opt = host.stage.app.resources.get_ptr[StageStateResource]()
    if st_opt and not st_opt.value()[unsafe_offset=0].camera_explicitly_set:
        host.stage.frame_all()
    if not host.stage.app.started:
        host.stage.app.startup()

    var last_stamp = file_stamp(watch_path)
    var next_asset_poll = get_time()
    while True:
        if stream_fd >= 0 and not read_browser_input(stream_fd, host):
            break
        var assets_changed = False
        var now = get_time()
        if now >= next_asset_poll:
            assets_changed = host.stage._state().asset_files.changed()
            next_asset_poll = now + 0.1
        var cur_stamp = file_stamp(watch_path)
        if cur_stamp[0] > 0 and (assets_changed or cur_stamp != last_stamp):
            var ok = host.reload_assets(watch_path) if assets_changed and cur_stamp == last_stamp else host.load_or_reload(watch_path)
            if ok:
                last_stamp = cur_stamp
                print("[Flint Sketch Host] Hot-reloaded generation " + String(host.hot_reload.reload_generation))
            else:
                last_stamp = cur_stamp
                print("[Flint Sketch Host] Reload failed (previous sketch kept): " + host.hot_reload.last_error)

        if not host.step_one_frame():
            break

        if stream_fd >= 0:
            if not send_browser_frame(stream_fd, host):
                break
        elif effective_headless:
            _sleep_ms(16)

    host.shutdown()
