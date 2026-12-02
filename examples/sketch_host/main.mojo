"""Flint Persistent Hot-Reload Sketch Host CLI (`build/flint-sketch-host`).

Loads a compiled `--emit shared-lib` guest sketch `.so` and keeps the Vulkan window,
`CameraRig`, and `TweakPanel` alive across hot-reloads, or renders `--shots` / `--headless-smoke`.
"""
from std.ffi import external_call
from std.sys import argv
from flint.platform.kms import on_virtual_console
from flint.platform.os import env_flag, env_value, file_size, file_stamp
from flint.sketch.host import SketchHostContext
from flint.sketch.stage import StageStateResource


def _print_help():
    print("Flint Sketch Host (Persistent Hot-Reload Runtime)")
    print("Usage: flint-sketch-host <guest.so> [options]")
    print("Options:")
    print("  --shots              Render headless PNG screenshot and exit")
    print("  --headless-smoke     Render smoke PNG screenshot and exit")
    print("  --out <path.png>     Output path for --shots / --headless-smoke")
    print("  --headless           Run persistent watch/step loop without a window")
    print("  --watch [path.so]    Watch shared library for atomic updates (default)")
    print("  -h, --help           Show this help message")


def _sleep_ms(ms: Int):
    if ms <= 0:
        return
    _ = external_call["usleep", Int32](UInt32(ms * 1000))


def main():
    var args = argv()
    var so_path = String("")
    var watch_path = String("")
    var out_path = String("")
    var shots_mode = False
    var headless_smoke = False
    var headless_arg = False

    var i = 1
    while i < len(args):
        var a = String(args[i])
        if a == "--help" or a == "-h":
            _print_help()
            return
        elif a == "--shots":
            shots_mode = True
        elif a == "--headless-smoke":
            headless_smoke = True
        elif a == "--headless":
            headless_arg = True
        elif a == "--out":
            if i + 1 >= len(args):
                print("[Flint Sketch Host] ERROR: --out requires a file path.")
                external_call["exit", NoneType](Int32(1))
            out_path = String(args[i + 1])
            i += 1
        elif a.startswith("--out="):
            out_path = String(a[byte=6:])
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
    var init_w = 320 if effective_headless else 1280
    var init_h = 180 if effective_headless else 720

    var host = SketchHostContext(
        title="Flint Sketch",
        width=init_w,
        height=init_h,
        mood="golden_hour",
        headless=effective_headless,
    )

    if not host.load_or_reload(so_path):
        print("[Flint Sketch Host] ERROR: Initial guest load failed: " + host.hot_reload.last_error)
        host.shutdown()
        external_call["exit", NoneType](Int32(1))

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
    while True:
        var cur_stamp = file_stamp(watch_path)
        if cur_stamp[0] > 0 and (cur_stamp[0] != last_stamp[0] or cur_stamp[1] != last_stamp[1]):
            if host.load_or_reload(watch_path):
                last_stamp = cur_stamp
                print("[Flint Sketch Host] Hot-reloaded generation " + String(host.hot_reload.reload_generation))
            else:
                last_stamp = cur_stamp
                print("[Flint Sketch Host] Reload failed (previous sketch kept): " + host.hot_reload.last_error)

        if not host.step_one_frame():
            break

        if effective_headless:
            _sleep_ms(16)

    host.shutdown()
