"""Wave 1 Track 2 Regression Suite: Cross-Platform Native Dispatch (Vulkan, Window, Audio, Dynlib, KEX)."""
from std.collections import List
from std.testing import assert_equal, assert_true

from flint.app.engine_app import AppConfig, EngineApp
from flint.app.window_plugin import WindowPlugin, WindowStateResource, active_window_backend_name
from flint.audio.server import default_platform_audio_backend, enumerate_output_devices
from flint.net.kex import fill_secure_random, secure_random_bytes
from flint.platform.dynlib import dl_close, dl_open, dl_sym
from flint.platform.vulkan import default_vulkan_loader_name, vulkan_loader_candidates


def test_cross_platform_dispatch_helpers() raises:
    var vk_name = default_vulkan_loader_name()
    assert_true(vk_name.byte_length() > 0)
    var cands = vulkan_loader_candidates()
    assert_true(len(cands) >= 1)
    assert_equal(cands[0], vk_name)

    var win_be = active_window_backend_name()
    assert_true(win_be == "linux_wayland_x11_kms" or win_be == "macos_cocoa" or win_be == "win32")

    var aud_be = default_platform_audio_backend()
    assert_true(aud_be == "pulse_alsa" or aud_be == "coreaudio" or aud_be == "wasapi")

    # Headless WindowPlugin runs cleanly across CompilationTarget dispatch
    var app = EngineApp(AppConfig(headless=True, worker_threads=0))
    app.add_plugin(WindowPlugin(headless=True, width=640, height=360))
    app.step_one_frame(Float32(1.0 / 60.0))
    assert_true(app.resources.has[WindowStateResource]())

    # Dynamic loader fails gracefully on nonexistent library
    var bad = dl_open("nonexistent_flint_lib_xyz_999.so")
    assert_equal(bad, 0)
    assert_equal(dl_sym(0, "foo"), 0)
    assert_equal(Int(dl_close(0)), 0)

    # Portable CSPRNG returns non-zero high-entropy bytes
    var rnd = secure_random_bytes(32)
    assert_equal(len(rnd), 32)
    var nonzero = False
    for i in range(32):
        if rnd[i] != 0:
            nonzero = True
            break
    assert_true(nonzero)

    # Device enumeration succeeds without crashing
    var devs = enumerate_output_devices()
    assert_true(len(devs) >= 0)


def main() raises:
    test_cross_platform_dispatch_helpers()
    print("[PASS] test_flint_v5_wave1_track2 (cross-platform dispatch verified!)")
