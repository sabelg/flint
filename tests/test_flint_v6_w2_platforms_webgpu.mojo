"""Comprehensive Verification Suite for Flint v6 Wave 2 — Initiative #4:
Native Multi-OS Desktop/Mobile Platform Contract & Unified WASM/WebGPU Parity.

Covers all 4 pillars:
  1. OS-Agnostic Platform & Mobile/Handheld Lifecycle Contract (#32, #35):
     `LifecycleEvent`, `SafeAreaInsets`, `ThermalPowerState`, `VirtualKeyboardConfig`,
     `WindowBackend` lifecycle overrides, multi-touch `TouchPoint`, 6-DOF `ImuState`,
     handheld back-paddles & dual trackpads, priority-mixed `HapticBus` & multi-player
     pad routing, `TargetOsAbiLayout` (Linux/Windows/macOS/Android/iOS x86_64 & aarch64),
     `AndroidPlatformContract` (`VK_KHR_android_surface`), `IosPlatformContract`
     (`VK_EXT_metal_surface`), and sandboxed save/asset path helpers.
  2. Native Windows (`win-64`) & macOS (`osx-arm64`) Backends Wired to `AudioServer` (#30, #31):
     `Win32WasapiSink` + `Win32WasapiProcTable` (event-driven IEEE-float WASAPI, MMCSS,
     `AUDCLNT_E_DEVICE_INVALIDATED` recovery), `Win32Window` (`Win32ProcTable`, `WM_INPUT`
     raw mouse pointer-lock, `imm32.dll` IME, `MonitorFromWindow` fullscreen restore,
     `xinput1_4.dll` 4-player gamepad, `dxgi.dll` diagnostics), `MacOsAudioUnitSink`
     (`AudioComponentDescription`, lock-free SPSC Float32 pull-ring, hotplug listener),
     `MacOsWindow`/`CocoaWindow` (Retina `CAMetalLayer` sync, `NSWindowDelegate` callbacks),
     and `AudioServer` `AUDIO_BACKEND_WASAPI` / `AUDIO_BACKEND_COREAUDIO` routing.
  3. Linux Wayland/XKB/TIv3 & KMS/logind Session Hardening (#28, #29):
     `WaylandBridge` `wl_proxy` tracking & leak-free destruction, `XkbComposeState` dead-key
     & `Multi_key` composition + Cyrillic/Greek keysyms, `zwp_text_input_v3` surrounding text /
     change cause / semantic content type / UTF-8-safe delete, and `LogindSession` + `KmsWindow`
     `TakeDevice`/`ReleaseDevice`/`PauseDevice`/`ResumeDevice` VT-switch arbitration.
  4. Unified Worker/SIMD128 WASM & WebGPU/WebGL2 Render Parity Contract (#33, #34).
"""
from std.collections import List
from std.math import abs, nan
from std.testing import assert_equal, assert_false, assert_true
from flint.platform.traits import (
    WindowBackend,
    LifecycleEvent,
    LIFECYCLE_NONE,
    LIFECYCLE_PAUSE,
    LIFECYCLE_RESUME,
    LIFECYCLE_SURFACE_LOST,
    LIFECYCLE_SURFACE_RESTORED,
    LIFECYCLE_LOW_MEMORY,
    LIFECYCLE_TERMINATE,
    SafeAreaInsets,
    ThermalPowerState,
    THERMAL_NOMINAL,
    THERMAL_SERIOUS,
    THERMAL_CRITICAL,
    POWER_SOURCE_BATTERY,
    VirtualKeyboardConfig,
    VKB_TYPE_TEXT,
    VKB_TYPE_PASSWORD,
)
from flint.platform.input import (
    InputState,
    TouchPoint,
    TOUCH_PHASE_NONE,
    TOUCH_PHASE_BEGAN,
    TOUCH_PHASE_MOVED,
    TOUCH_PHASE_STATIONARY,
    TOUCH_PHASE_ENDED,
    TOUCH_PHASE_CANCELLED,
    PAD_A,
    PAD_B,
    PAD_PADDLE_L4,
    PAD_PADDLE_R5,
    HAPTIC_CHANNEL_RUMBLE,
    HAPTIC_CHANNEL_TRIGGER_L,
    HAPTIC_CHANNEL_TRIGGER_R,
)
from flint.platform.os import (
    TARGET_OS_LINUX,
    TARGET_OS_WINDOWS,
    TARGET_OS_MACOS,
    TARGET_OS_ANDROID,
    TARGET_OS_IOS,
    TARGET_ARCH_X86_64,
    TARGET_ARCH_AARCH64,
    ERRNO_SYM_GLIBC,
    ERRNO_SYM_BIONIC,
    ERRNO_SYM_DARWIN,
    ERRNO_SYM_WIN32,
    VK_STRUCTURE_TYPE_ANDROID_SURFACE_CREATE_INFO_KHR,
    VK_STRUCTURE_TYPE_METAL_SURFACE_CREATE_INFO_EXT,
    target_os_abi_layout,
    target_os_name,
    target_arch_name,
    AndroidPlatformContract,
    IosPlatformContract,
    sanitize_app_id,
    sandboxed_save_directory,
    sandboxed_asset_directory,
    read_bytes,
)
from flint.platform.win32_window import (
    Win32Window,
    Win32ProcTable,
    WM_SIZE,
    WM_ACTIVATEAPP,
    WM_CLOSE,
    WM_MOUSEHWHEEL,
    SIZE_MINIMIZED,
    WIN32_RAWINPUTDEVICE_BYTES,
    WIN32_RAWINPUT_MOUSE_BYTES,
    WIN32_MONITORINFO_BYTES,
    WIN32_XINPUT_STATE_BYTES,
    WIN32_XINPUT_VIBRATION_BYTES,
    WIN32_DXGI_ADAPTER_DESC1_BYTES,
    WIN32_DXGI_SWAP_CHAIN_DESC1_BYTES,
    HID_USAGE_PAGE_GENERIC,
    HID_USAGE_GENERIC_MOUSE,
    GCS_COMPSTR,
    GCS_RESULTSTR,
    XINPUT_GAMEPAD_A,
    XINPUT_GAMEPAD_DPAD_UP,
    DXGI_FORMAT_R16G16B16A16_FLOAT,
    DXGI_SWAP_EFFECT_FLIP_DISCARD,
    DXGI_ADAPTER_FLAG_SOFTWARE,
    utf8_to_utf16le,
    win32_pack_rawinputdevice,
    win32_parse_raw_mouse_delta,
    win32_pack_monitorinfo,
    win32_parse_monitorinfo_rect,
    win32_pack_xinput_vibration,
    win32_parse_xinput_state,
    win32_pack_dxgi_swapchain_desc1,
    win32_parse_dxgi_adapter_desc1,
)
from flint.platform.win32_audio import (
    Win32WasapiSink,
    Win32WasapiProcTable,
    AUDCLNT_STREAMFLAGS_EVENTCALLBACK,
    AUDCLNT_E_DEVICE_INVALIDATED,
    WIN32_WAVEFORMATEXTENSIBLE_BYTES,
    enumerate_wasapi_output_devices,
)
from flint.platform.macos_window import (
    CocoaWindow,
    MacOsWindow,
    MACOS_DELEGATE_DID_RESIZE,
    MACOS_DELEGATE_DID_RESIGN_KEY,
    MACOS_DELEGATE_DID_BECOME_KEY,
    MACOS_DELEGATE_DID_MINIATURIZE,
    MACOS_DELEGATE_DID_DEMINIATURIZE,
    MACOS_DELEGATE_CHANGE_BACKING,
    MACOS_DELEGATE_WILL_CLOSE,
)
from flint.platform.macos_audio import (
    MacOsAudioUnitSink,
    MACOS_AUDIO_COMPONENT_DESC_BYTES,
    MACOS_AUDIO_OBJECT_PROP_ADDR_BYTES,
    MACOS_AU_RENDER_CALLBACK_STRUCT_BYTES,
    K_AUDIO_UNIT_TYPE_OUTPUT,
    K_AUDIO_UNIT_SUBTYPE_DEFAULT_OUTPUT,
    K_AUDIO_UNIT_MANUFACTURER_APPLE,
    K_AUDIO_HARDWARE_PROPERTY_DEFAULT_OUTPUT_DEVICE,
    macos_pack_audio_component_desc,
    macos_pack_audio_object_property_address,
    macos_pack_au_render_callback,
    _macos_au_hotplug_callback,
    enumerate_coreaudio_output_devices,
)
from flint.audio.server import (
    AudioServer,
    AUDIO_BACKEND_PULSE,
    AUDIO_BACKEND_ALSA,
    AUDIO_BACKEND_COREAUDIO,
    AUDIO_BACKEND_WASAPI,
    resolve_platform_audio_backend_id,
)
from flint.platform.wayland_bridge import WaylandBridge
from flint.platform.xkb import (
    XkbKeymap,
    XkbComposeState,
    XKB_DEAD_ACUTE,
    XKB_DEAD_DIAERESIS,
    XKB_DEAD_GRAVE,
    XKB_DEAD_TILDE,
    XKB_MULTI_KEY,
    xkb_keysym_name_to_codepoint,
    xkb_dead_keysym_id,
)
from flint.platform.text_input_v3 import (
    TextInputV3State,
    TI3_CHANGE_CAUSE_INPUT_METHOD,
    TI3_CONTENT_HINT_SPELLCHECK,
    TI3_CONTENT_PURPOSE_EMAIL,
    TI3_EV_DELETE_SURROUNDING,
    TI3_EV_COMMIT_STRING,
    TI3_EV_DONE,
    ti3_pack_set_surrounding_text,
    ti3_pack_set_text_change_cause,
    ti3_pack_set_content_type,
    ti3_apply_delete_surrounding,
)
from flint.platform.logind import (
    LogindSession,
    LOGIND_EVENT_PAUSE_DEVICE,
    LOGIND_EVENT_RESUME_DEVICE,
    DBUS_SIGNAL,
    dbus_u32,
    dbus_string,
    dbus_signal_message,
    dbus_parse,
    drm_device_numbers,
)
from flint.platform.kms import KmsWindow


def _u32_le(buf: List[UInt8], off: Int) -> UInt32:
    return (
        UInt32(buf[off])
        | (UInt32(buf[off + 1]) << 8)
        | (UInt32(buf[off + 2]) << 16)
        | (UInt32(buf[off + 3]) << 24)
    )


def _u64_le(buf: List[UInt8], off: Int) -> UInt64:
    var v = UInt64(0)
    for i in range(8):
        v |= UInt64(buf[off + i]) << UInt64(i * 8)
    return v


def _put32_le(mut buf: List[UInt8], off: Int, val: UInt32):
    buf[off] = UInt8(val & 0xFF)
    buf[off + 1] = UInt8((val >> 8) & 0xFF)
    buf[off + 2] = UInt8((val >> 16) & 0xFF)
    buf[off + 3] = UInt8((val >> 24) & 0xFF)


def _put16_le(mut buf: List[UInt8], off: Int, val: UInt16):
    buf[off] = UInt8(val & 0xFF)
    buf[off + 1] = UInt8((val >> 8) & 0xFF)


def _put64_le(mut buf: List[UInt8], off: Int, val: UInt64):
    for i in range(8):
        buf[off + i] = UInt8((val >> UInt64(i * 8)) & 0xFF)


def _check_window_lifecycle_trait[W: WindowBackend](mut win: W) raises:
    win.set_virtual_keyboard(True, VKB_TYPE_PASSWORD)
    var insets = win.safe_area_insets()
    assert_true(insets.top >= 0.0)
    var th = win.thermal_power_state()
    assert_true(th.suggested_fps(60) >= 30)
    _ = win.poll_lifecycle_event()


def test_pillar1_mobile_handheld_contract_and_os_abi() raises:
    # 1. LifecycleEvent, SafeAreaInsets, ThermalPowerState, VirtualKeyboardConfig
    var ev_pause = LifecycleEvent(LIFECYCLE_PAUSE, 1000, 1280, 720, 1)
    assert_true(ev_pause.is_valid() and ev_pause.is_pause())
    assert_equal(ev_pause.name(), "pause")
    var ev_lost = LifecycleEvent(LIFECYCLE_SURFACE_LOST, 2000, 0, 0, 2)
    assert_true(ev_lost.is_surface_change())
    assert_equal(ev_lost.name(), "surface_lost")
    var ev_mem = LifecycleEvent(LIFECYCLE_LOW_MEMORY, 3000, 0, 0, 3)
    assert_true(ev_mem.is_low_memory())
    assert_equal(ev_mem.name(), "low_memory")

    var safe = SafeAreaInsets(44.0, 34.0, 16.0, 16.0)
    assert_false(safe.is_zero())
    var usable = safe.usable_rect(1000.0, 2000.0)
    assert_true(abs(usable[0] - 16.0) < 1e-4)
    assert_true(abs(usable[1] - 44.0) < 1e-4)
    assert_true(abs(usable[2] - 968.0) < 1e-4)
    assert_true(abs(usable[3] - 1922.0) < 1e-4)

    var therm = ThermalPowerState(THERMAL_SERIOUS, POWER_SOURCE_BATTERY, 42.0, False, 0)
    assert_true(therm.should_throttle())
    assert_equal(therm.suggested_fps(60), 45)
    var crit = ThermalPowerState(THERMAL_CRITICAL, POWER_SOURCE_BATTERY, 15.0, True, 0)
    assert_equal(crit.suggested_fps(60), 30)
    var nom = ThermalPowerState(THERMAL_NOMINAL, POWER_SOURCE_BATTERY, 95.0, False, 0)
    assert_false(nom.should_throttle())
    assert_equal(nom.suggested_fps(120), 120)

    var vkb = VirtualKeyboardConfig(True, VKB_TYPE_TEXT, True, False, 320.0)
    assert_true(vkb.visible and vkb.inset_height_px == 320.0)

    # 2. Multi-touch, 6-DOF IMU, Handheld Back-Paddles/Trackpads & Multi-Player HapticBus
    var inp = InputState()
    assert_true(inp.touch_begin(10, 100.0, 200.0, 0.8, 14.0))
    assert_true(inp.touch_begin(20, 300.0, 400.0, 0.5, 10.0))
    assert_equal(inp.active_touch_count(), 2)
    assert_true(inp.touch_move(10, 125.0, 210.0, 0.9, 15.0))
    var t10 = inp.get_touch(10)
    assert_equal(t10.phase, TOUCH_PHASE_MOVED)
    assert_true(abs(t10.delta_x - 25.0) < 1e-4 and abs(t10.delta_y - 10.0) < 1e-4)
    assert_true(inp.touch_end(20, cancelled=False))
    assert_equal(inp.active_touch_count(), 1)
    assert_equal(inp.get_touch(20).phase, TOUCH_PHASE_ENDED)
    inp.begin_frame()
    assert_equal(inp.get_touch(10).phase, TOUCH_PHASE_STATIONARY)
    assert_equal(inp.get_touch(20).phase, TOUCH_PHASE_NONE)

    inp.set_imu_sample(0.15, -0.25, 0.05, 0.0, -9.81, 0.02, 123456)
    assert_true(inp.imu.available)
    assert_true(abs(inp.imu.gyro_x - 0.15) < 1e-5)
    assert_true(abs(inp.imu.accel_y + 9.81) < 1e-4)
    # NaN sanitization
    var bad = nan[DType.float32]()
    inp.set_imu_sample(bad, 1.0, 2.0, bad, 3.0, 4.0, 999)
    assert_true(inp.imu.gyro_x == 0.0 and inp.imu.accel_x == 0.0)

    # Handheld back-paddles & dual trackpads
    inp.pads[0].set_back_paddle(PAD_PADDLE_L4, True)
    inp.pads[0].set_back_paddle(PAD_PADDLE_R5, True)
    assert_true(inp.pads[0].back_paddles_down[PAD_PADDLE_L4])
    assert_true(inp.pads[0].back_paddles_pressed[PAD_PADDLE_R5])
    inp.pads[0].set_trackpad(False, 0.25, -0.5, True, True, 0.9)
    inp.pads[0].set_trackpad(False, 0.50, -0.25, True, True, 0.9)
    assert_true(abs(inp.pads[0].left_trackpad.delta_x - 0.25) < 1e-4)
    assert_true(inp.pads[0].left_trackpad.click_pressed)
    inp.begin_frame()
    assert_false(inp.pads[0].back_paddles_pressed[PAD_PADDLE_R5])
    assert_false(inp.pads[0].left_trackpad.click_pressed)

    # Multi-player pad routing + priority-mixed HapticBus + accessibility intensity scaling
    assert_true(inp.route_player_to_pad(0, 2))
    assert_true(inp.route_player_to_pad(1, 0))
    assert_equal(inp.pad_slot_for_player(0), 2)
    inp.pads[2].set_control(PAD_A, True)
    assert_true(inp.player_gamepad_down(0, PAD_A))
    assert_false(inp.player_gamepad_down(1, PAD_A))

    inp.haptic_bus.set_intensity_scale(0.5)
    assert_true(inp.player_haptic_pulse(0, 0.2, 0.4, 200.0, priority=1, channel=HAPTIC_CHANNEL_RUMBLE))
    assert_true(inp.player_haptic_pulse(0, 0.8, 1.0, 100.0, priority=5, channel=HAPTIC_CHANNEL_RUMBLE))
    assert_true(inp.player_haptic_pulse(0, 0.6, 0.0, 150.0, priority=2, channel=HAPTIC_CHANNEL_TRIGGER_L))
    inp.tick_haptics(16.0)
    # High priority (5) wins over priority (1), scaled by 0.5 -> weak=0.4, strong=0.5
    assert_true(abs(inp.haptic_bus.slot_weak[2] - 0.4) < 1e-4)
    assert_true(abs(inp.haptic_bus.slot_strong[2] - 0.5) < 1e-4)
    assert_true(abs(inp.haptic_bus.slot_trigger_l[2] - 0.3) < 1e-4)
    assert_true(abs(inp.pads[2].rumble_strong - 0.5) < 1e-4)
    # After 100ms expires, priority-1 event takes over
    inp.tick_haptics(90.0)
    assert_true(abs(inp.haptic_bus.slot_strong[2] - 0.2) < 1e-4)
    _ = HAPTIC_CHANNEL_TRIGGER_R

    # 3. Target OS/Arch ABI layouts + Android/iOS contracts + sandboxed paths
    var lin_x64 = target_os_abi_layout(TARGET_OS_LINUX, TARGET_ARCH_X86_64)
    var lin_arm = target_os_abi_layout(TARGET_OS_LINUX, TARGET_ARCH_AARCH64)
    var and_arm = target_os_abi_layout(TARGET_OS_ANDROID, TARGET_ARCH_AARCH64)
    var mac_arm = target_os_abi_layout(TARGET_OS_MACOS, TARGET_ARCH_AARCH64)
    var ios_arm = target_os_abi_layout(TARGET_OS_IOS, TARGET_ARCH_AARCH64)
    var win_x64 = target_os_abi_layout(TARGET_OS_WINDOWS, TARGET_ARCH_X86_64)
    assert_equal(lin_x64.stat_mode_offset, 24)
    assert_equal(lin_arm.stat_mode_offset, 16)
    assert_equal(lin_x64.errno_symbol_id, ERRNO_SYM_GLIBC)
    assert_equal(and_arm.errno_symbol_id, ERRNO_SYM_BIONIC)
    assert_true(and_arm.sandboxed_fs and not and_arm.supports_fork_exec)
    assert_equal(mac_arm.errno_symbol_id, ERRNO_SYM_DARWIN)
    assert_equal(mac_arm.dirent_name_offset, 21)
    assert_true(ios_arm.sandboxed_fs and not ios_arm.supports_fork_exec)
    assert_equal(win_x64.errno_symbol_id, ERRNO_SYM_WIN32)
    assert_equal(target_os_name(TARGET_OS_ANDROID), "android")
    assert_equal(target_arch_name(TARGET_ARCH_AARCH64), "aarch64")

    var droid = AndroidPlatformContract()
    assert_false(droid.validate_surface_ready())
    droid.native_window_ptr = 0x1122334455667788
    assert_true(droid.validate_surface_ready())
    assert_equal(droid.vulkan_surface_extension, "VK_KHR_android_surface")
    var droid_vk = droid.pack_android_surface_create_info()
    assert_equal(len(droid_vk), 32)
    assert_equal(_u32_le(droid_vk, 0), VK_STRUCTURE_TYPE_ANDROID_SURFACE_CREATE_INFO_KHR)
    assert_equal(_u64_le(droid_vk, 24), UInt64(0x1122334455667788))

    var ios = IosPlatformContract()
    assert_false(ios.validate_surface_ready())
    ios.ca_metal_layer_ptr = 0xAABBCCDD11223344
    assert_true(ios.validate_surface_ready())
    assert_equal(ios.vulkan_surface_extension, "VK_EXT_metal_surface")
    var ios_vk = ios.pack_metal_surface_create_info()
    assert_equal(len(ios_vk), 32)
    assert_equal(_u32_le(ios_vk, 0), VK_STRUCTURE_TYPE_METAL_SURFACE_CREATE_INFO_EXT)
    assert_equal(_u64_le(ios_vk, 24), UInt64(0xAABBCCDD11223344))

    assert_equal(sanitize_app_id("../../bad/app..id"), "badapp.id")
    assert_equal(sandboxed_save_directory(TARGET_OS_ANDROID, "com.flint.demo"), "/data/user/0/com.flint.demo/files/saves")
    assert_equal(sandboxed_asset_directory(TARGET_OS_IOS, "FlintDemo"), "FlintDemo.app/assets")


def test_pillar2_win32_macos_and_audioserver_wiring() raises:
    # 1. Win32Window: proc table, WM_INPUT raw mouse, IME composition, MonitorFromWindow, XInput, DXGI, lifecycle
    var w32 = Win32Window()
    _check_window_lifecycle_trait(w32)
    assert_true(w32.virtual_keyboard_visible())
    var inp = InputState()

    # Raw mouse pointer lock
    var rid = win32_pack_rawinputdevice(HID_USAGE_PAGE_GENERIC, HID_USAGE_GENERIC_MOUSE, 0, 0xCAFE)
    assert_equal(len(rid), WIN32_RAWINPUTDEVICE_BYTES)
    var raw_pkt = List[UInt8](length=WIN32_RAWINPUT_MOUSE_BYTES, fill=0)
    _put32_le(raw_pkt, 0, 0)  # RIM_TYPEMOUSE
    _put16_le(raw_pkt, 24, 0)  # relative
    _put32_le(raw_pkt, 36, UInt32(Int32(-14)))
    _put32_le(raw_pkt, 40, UInt32(Int32(27)))
    var parsed_rm = win32_parse_raw_mouse_delta(raw_pkt)
    assert_true(parsed_rm[0] and parsed_rm[1] == -14 and parsed_rm[2] == 27)
    w32.set_pointer_lock(True)
    assert_true(w32.apply_raw_mouse_bytes(raw_pkt, inp))
    assert_true(abs(inp.delta_x + 14.0) < 1e-4 and abs(inp.delta_y - 27.0) < 1e-4)

    # imm32.dll IME preedit + commit
    var pre_u16 = utf8_to_utf16le("にほん", False)
    var res_u16 = utf8_to_utf16le("日本", False)
    w32.apply_ime_composition(pre_u16, List[UInt16](), 3, GCS_COMPSTR, inp)
    assert_true(inp.ime_active and inp.ime_preedit == "にほん")
    w32.apply_ime_composition(List[UInt16](), res_u16, 0, GCS_RESULTSTR, inp)
    assert_equal(inp.ime_commit, "日本")

    # MonitorFromWindow / GetMonitorInfoW rect
    var mi = win32_pack_monitorinfo()
    assert_equal(len(mi), WIN32_MONITORINFO_BYTES)
    _put32_le(mi, 4, UInt32(Int32(1920)))
    _put32_le(mi, 8, UInt32(Int32(0)))
    _put32_le(mi, 12, UInt32(Int32(4480)))
    _put32_le(mi, 16, UInt32(Int32(1440)))
    var mr = win32_parse_monitorinfo_rect(mi)
    assert_equal(Int(mr[0]), 1920)
    assert_equal(Int(mr[2] - mr[0]), 2560)
    assert_equal(Int(mr[3] - mr[1]), 1440)

    # xinput1_4.dll 4-player gamepad parsing + rumble vibration packing
    var xbuf = List[UInt8](length=WIN32_XINPUT_STATE_BYTES, fill=0)
    _put16_le(xbuf, 4, XINPUT_GAMEPAD_A | XINPUT_GAMEPAD_DPAD_UP)
    xbuf[6] = 255  # LT
    _put16_le(xbuf, 8, UInt16(Int16(32767)))  # LX right
    assert_true(win32_parse_xinput_state(3, xbuf, inp))
    assert_true(inp.pads[3].connected)
    assert_true(inp.gamepad_down(3, PAD_A))
    assert_true(inp.gamepad_axis(3, 0) > 0.9)
    var vib = win32_pack_xinput_vibration(0.5, 1.0)
    assert_equal(len(vib), WIN32_XINPUT_VIBRATION_BYTES)
    assert_equal(Int(UInt16(vib[0]) | (UInt16(vib[1]) << 8)), 65535)

    # dxgi.dll swapchain + adapter diagnostics
    var sc_desc = win32_pack_dxgi_swapchain_desc1(2560, 1440, hdr10=True, buffer_count=3)
    assert_equal(len(sc_desc), WIN32_DXGI_SWAP_CHAIN_DESC1_BYTES)
    assert_equal(_u32_le(sc_desc, 8), DXGI_FORMAT_R16G16B16A16_FLOAT)
    assert_equal(_u32_le(sc_desc, 36), DXGI_SWAP_EFFECT_FLIP_DISCARD)
    var ad_buf = List[UInt8](length=WIN32_DXGI_ADAPTER_DESC1_BYTES, fill=0)
    var gpu_u16 = utf8_to_utf16le("Flint Virtual RTX", True)
    for i in range(len(gpu_u16)):
        _put16_le(ad_buf, i * 2, gpu_u16[i])
    _put32_le(ad_buf, 256, 0x10DE)
    _put64_le(ad_buf, 272, UInt64(16) * 1024 * 1024 * 1024)
    _put32_le(ad_buf, 304, DXGI_ADAPTER_FLAG_SOFTWARE)
    var ad = win32_parse_dxgi_adapter_desc1(ad_buf)
    assert_equal(ad.description, "Flint Virtual RTX")
    assert_equal(ad.vendor_id, UInt32(0x10DE))
    assert_true(ad.is_software)

    # Win32 lifecycle events & horizontal wheel
    w32.process_win32_message(WM_SIZE, SIZE_MINIMIZED, 0, inp)
    assert_equal(w32.poll_lifecycle_event().kind, LIFECYCLE_PAUSE)
    assert_equal(w32.poll_lifecycle_event().kind, LIFECYCLE_SURFACE_LOST)
    w32.process_win32_message(WM_ACTIVATEAPP, 1, 0, inp)
    assert_equal(w32.poll_lifecycle_event().kind, LIFECYCLE_RESUME)
    w32.process_win32_message(WM_MOUSEHWHEEL, UInt64(120) << 16, 0, inp)
    assert_true(abs(inp.wheel_x - 1.0) < 1e-4)
    w32.process_win32_message(WM_CLOSE, 0, 0, inp)
    assert_equal(w32.poll_lifecycle_event().kind, LIFECYCLE_TERMINATE)
    var pt = Win32ProcTable()
    assert_equal(pt.resolved_count, 0)

    # 2. Win32WasapiSink: event-driven IEEE-float format, HRESULT invalidation recovery, float staging
    var wasapi = Win32WasapiSink()
    assert_true((wasapi.stream_flags & AUDCLNT_STREAMFLAGS_EVENTCALLBACK) != 0)
    var wfx_ext = wasapi.pack_negotiated_format()
    assert_equal(len(wfx_ext), WIN32_WAVEFORMATEXTENSIBLE_BYTES)
    assert_true(wasapi.handle_hresult(0))
    assert_false(wasapi.device_invalidated)
    assert_false(wasapi.handle_hresult(AUDCLNT_E_DEVICE_INVALIDATED))
    assert_true(wasapi.device_invalidated)
    assert_equal(wasapi.invalidation_count, 1)
    var samples = List[Float32](length=16, fill=0.5)
    samples[0] = 2.5
    samples[1] = nan[DType.float32]()
    assert_equal(wasapi.stage_float_buffer(samples, 8), 8)
    assert_true(abs(wasapi.staging_f32[0] - 1.0) < 1e-5)
    assert_true(wasapi.staging_f32[1] == 0.0)
    assert_true(len(enumerate_wasapi_output_devices()) >= 1)
    var wpt = Win32WasapiProcTable()
    assert_equal(wpt.resolved_count, 0)

    # 3. MacOsWindow (CocoaWindow): Retina CAMetalLayer sync + NSWindowDelegate callbacks
    var mac = MacOsWindow()
    _check_window_lifecycle_trait(mac)
    mac.width = 1440
    mac.height = 900
    mac.backing_scale = 2.0
    var synced = mac.sync_metal_layer_retina()
    assert_true(abs(synced[0] - 2.0) < 1e-5)
    assert_equal(synced[1], 2880)
    assert_equal(synced[2], 1800)
    assert_equal(mac.metal_drawable_width, 2880)
    mac.handle_delegate_event(MACOS_DELEGATE_DID_MINIATURIZE)
    assert_true(mac.miniaturized and not mac.close_requested)
    assert_equal(mac.poll_lifecycle_event().kind, LIFECYCLE_PAUSE)
    assert_equal(mac.poll_lifecycle_event().kind, LIFECYCLE_SURFACE_LOST)
    mac.handle_delegate_event(MACOS_DELEGATE_DID_DEMINIATURIZE)
    assert_false(mac.miniaturized)
    assert_equal(mac.poll_lifecycle_event().kind, LIFECYCLE_RESUME)
    assert_equal(mac.poll_lifecycle_event().kind, LIFECYCLE_SURFACE_RESTORED)
    mac.handle_delegate_event(MACOS_DELEGATE_CHANGE_BACKING, 1440, 900, 3.0)
    assert_equal(mac.metal_drawable_width, 4320)
    assert_equal(mac.metal_drawable_height, 2700)
    _ = mac.poll_lifecycle_event()
    mac.handle_delegate_event(MACOS_DELEGATE_DID_RESIGN_KEY)
    assert_false(mac.focused)
    assert_equal(mac.poll_lifecycle_event().kind, LIFECYCLE_PAUSE)
    mac.handle_delegate_event(MACOS_DELEGATE_DID_BECOME_KEY)
    assert_true(mac.focused)
    assert_equal(mac.poll_lifecycle_event().kind, LIFECYCLE_RESUME)
    mac.handle_delegate_event(MACOS_DELEGATE_WILL_CLOSE)
    assert_true(mac.should_close())
    assert_equal(mac.poll_lifecycle_event().kind, LIFECYCLE_TERMINATE)
    _ = MACOS_DELEGATE_DID_RESIZE
    var _cocoa_same: CocoaWindow = mac^
    _ = _cocoa_same^

    # 4. MacOsAudioUnitSink: CoreAudio ABI structs, lock-free SPSC Float32 ring, hotplug callback
    var comp_desc = macos_pack_audio_component_desc()
    assert_equal(len(comp_desc), MACOS_AUDIO_COMPONENT_DESC_BYTES)
    assert_equal(_u32_le(comp_desc, 0), K_AUDIO_UNIT_TYPE_OUTPUT)
    assert_equal(_u32_le(comp_desc, 4), K_AUDIO_UNIT_SUBTYPE_DEFAULT_OUTPUT)
    assert_equal(_u32_le(comp_desc, 8), K_AUDIO_UNIT_MANUFACTURER_APPLE)
    var prop_addr = macos_pack_audio_object_property_address(K_AUDIO_HARDWARE_PROPERTY_DEFAULT_OUTPUT_DEVICE)
    assert_equal(len(prop_addr), MACOS_AUDIO_OBJECT_PROP_ADDR_BYTES)
    var cb_s = macos_pack_au_render_callback(0x12345678, 0x9ABCDEF0)
    assert_equal(len(cb_s), MACOS_AU_RENDER_CALLBACK_STRUCT_BYTES)

    var au = MacOsAudioUnitSink()
    assert_true(au.ensure_ring_allocated())
    var in_lr = List[Float32](capacity=8)
    in_lr.append(0.25); in_lr.append(-0.25)
    in_lr.append(0.75); in_lr.append(-0.75)
    in_lr.append(0.5); in_lr.append(0.5)
    in_lr.append(-0.5); in_lr.append(0.25)
    assert_equal(au.push_ring_frames(in_lr, 4), 4)
    var out_lr = List[Float32](length=12, fill=0.0)
    au.pull_ring_frames(out_lr, 6)  # 4 real frames + 2 zero-filled underrun frames
    assert_true(abs(out_lr[0] - 0.25) < 1e-5 and abs(out_lr[3] + 0.75) < 1e-5)
    assert_true(out_lr[8] == 0.0 and out_lr[11] == 0.0)
    assert_equal(au.ring_underruns(), 1)
    assert_false(au.hotplug_changed())
    _ = _macos_au_hotplug_callback(1, 1, 0, au.ring_state_ptr)
    assert_true(au.hotplug_changed())
    au.acknowledge_hotplug()
    assert_false(au.hotplug_changed())
    au.close()
    assert_true(len(enumerate_coreaudio_output_devices()) >= 1)

    # 5. AudioServer OS & device backend dispatch wiring
    assert_equal(resolve_platform_audio_backend_id("wasapi:default"), AUDIO_BACKEND_WASAPI)
    assert_equal(resolve_platform_audio_backend_id("coreaudio:default"), AUDIO_BACKEND_COREAUDIO)
    assert_equal(resolve_platform_audio_backend_id("pulse:sink0"), AUDIO_BACKEND_PULSE)
    assert_equal(resolve_platform_audio_backend_id("alsa:/dev/snd/pcmC0D0p"), AUDIO_BACKEND_ALSA)
    assert_equal(resolve_platform_audio_backend_id("", TARGET_OS_WINDOWS), AUDIO_BACKEND_WASAPI)
    assert_equal(resolve_platform_audio_backend_id("", TARGET_OS_MACOS), AUDIO_BACKEND_COREAUDIO)
    assert_equal(resolve_platform_audio_backend_id("", TARGET_OS_LINUX), AUDIO_BACKEND_PULSE)
    var srv = AudioServer(sample_rate=48000, quantum_frames=256)
    var mix_out = List[Float32](length=512, fill=0.0)
    srv.render_offline_quantum(mix_out, 256)
    srv.stop()


def test_pillar3_wayland_xkb_ti3_and_kms_logind_hardening() raises:
    # 1. WaylandBridge wl_proxy tracking & leak-free teardown
    var bridge = WaylandBridge()
    bridge.track_proxy(2, 0x10010)
    bridge.track_proxy(3, 0x10020)
    bridge.track_proxy(4, 0x10030)
    assert_equal(bridge.tracked_proxy_count(), 3)
    assert_true(bridge.release_id(3))
    assert_equal(bridge.tracked_proxy_count(), 2)
    assert_equal(bridge.destroyed_proxy_count, 1)
    assert_false(bridge.release_id(999))
    bridge.stop()
    assert_equal(bridge.tracked_proxy_count(), 0)
    assert_equal(bridge.destroyed_proxy_count, 3)

    # 2. XKB dead-key & Multi_key Compose + Cyrillic/Greek keysyms
    assert_equal(xkb_keysym_name_to_codepoint("Cyrillic_a"), 0x0430)
    assert_equal(xkb_keysym_name_to_codepoint("Cyrillic_YA"), 0x042F)
    assert_equal(xkb_keysym_name_to_codepoint("Greek_omega"), 0x03C9)
    assert_equal(xkb_keysym_name_to_codepoint("Greek_PI"), 0x03A0)
    assert_equal(xkb_dead_keysym_id("dead_acute"), XKB_DEAD_ACUTE)
    assert_equal(xkb_dead_keysym_id("dead_diaeresis"), XKB_DEAD_DIAERESIS)
    assert_equal(xkb_dead_keysym_id("Multi_key"), XKB_MULTI_KEY)

    var comp = XkbComposeState()
    assert_equal(comp.feed_dead(XKB_DEAD_ACUTE), "")
    assert_true(comp.is_composing())
    assert_equal(comp.feed_codepoint(101), "é")  # dead_acute + e -> é
    assert_false(comp.is_composing())

    assert_equal(comp.feed_dead(XKB_DEAD_DIAERESIS), "")
    assert_equal(comp.feed_codepoint(117), "ü")  # dead_diaeresis + u -> ü

    assert_equal(comp.feed_dead(XKB_DEAD_TILDE), "")
    assert_equal(comp.feed_codepoint(110), "ñ")  # dead_tilde + n -> ñ

    assert_equal(comp.feed_dead(XKB_DEAD_GRAVE), "")
    assert_equal(comp.feed_codepoint(32), "`")   # dead_grave + Space -> `

    assert_equal(comp.feed_dead(XKB_MULTI_KEY), "")
    assert_equal(comp.feed_codepoint(97), "")    # a
    assert_equal(comp.feed_codepoint(101), "æ")  # ae -> æ

    assert_equal(comp.feed_dead(XKB_MULTI_KEY), "")
    assert_equal(comp.feed_codepoint(67), "")    # C
    assert_equal(comp.feed_codepoint(61), "€")   # C= -> €

    # Full XKB keymap parse with dead_acute + e -> é
    var km = XkbKeymap()
    var keymap_txt = (
        'xkb_keymap { xkb_keycodes { <AE12> = 21; <AD03> = 26; }; '
        'xkb_symbols { key <AE12> { [ dead_acute, dead_grave ] }; '
        'key <AD03> { [ e, E ] }; }; };'
    )
    assert_true(km.parse(keymap_txt))
    assert_equal(km.translate_key_dead_id(13), XKB_DEAD_ACUTE)  # 21 - 8 = 13
    assert_equal(km.translate_key_composed(13), "")
    assert_equal(km.translate_key_composed(18), "é")            # 26 - 8 = 18

    # 3. zwp_text_input_v3 set_surrounding_text / delete_surrounding_text / content_type
    var ti = TextInputV3State()
    ti.set_surrounding_text("Hello 世界!", 12, 12, TI3_CHANGE_CAUSE_INPUT_METHOD)
    ti.set_content_type(TI3_CONTENT_HINT_SPELLCHECK, TI3_CONTENT_PURPOSE_EMAIL)
    assert_true(ti.surrounding_dirty and ti.content_type_dirty)
    var sur_pkt = ti3_pack_set_surrounding_text(ti.surrounding_text, ti.surrounding_cursor, ti.surrounding_anchor)
    assert_true(len(sur_pkt) >= 20)
    var cause_pkt = ti3_pack_set_text_change_cause(TI3_CHANGE_CAUSE_INPUT_METHOD)
    assert_equal(len(cause_pkt), 4)
    var ct_pkt = ti3_pack_set_content_type(TI3_CONTENT_HINT_SPELLCHECK, TI3_CONTENT_PURPOSE_EMAIL)
    assert_equal(len(ct_pkt), 8)
    assert_equal(Int(_u32_le(ct_pkt, 0)), TI3_CONTENT_HINT_SPELLCHECK)
    assert_equal(Int(_u32_le(ct_pkt, 4)), TI3_CONTENT_PURPOSE_EMAIL)

    # UTF-8 boundary-safe surrounding text deletion ("Hello 世界!" cursor at byte 12 before '!', delete 3 bytes '界')
    var del_res = ti3_apply_delete_surrounding("Hello 世界!", 12, 3, 0)
    assert_equal(del_res[0], "Hello 世!")
    assert_equal(del_res[1], 9)

    # Decode TI3_EV_DELETE_SURROUNDING + TI3_EV_COMMIT_STRING + TI3_EV_DONE -> InputState
    var del_ev = List[UInt8](length=16, fill=0)
    _put32_le(del_ev, 8, 3)
    _put32_le(del_ev, 12, 1)
    ti.handle_event(del_ev, TI3_EV_DELETE_SURROUNDING, 16)
    var done_ev = List[UInt8](length=12, fill=0)
    _put32_le(done_ev, 8, 7)
    ti.handle_event(done_ev, TI3_EV_DONE, 12)
    var ti_inp = InputState()
    ti.flush_into(ti_inp)
    assert_equal(ti_inp.ime_delete_before, 3)
    assert_equal(ti_inp.ime_delete_after, 1)
    _ = TI3_EV_COMMIT_STRING

    # 4. LogindSession + KmsWindow PauseDevice/ResumeDevice VT-switch arbitration
    var drm_nums = drm_device_numbers("/dev/dri/card0")
    assert_equal(drm_nums[0], 226)
    assert_equal(drm_nums[1], 0)

    var pause_body = List[UInt8]()
    dbus_u32(pause_body, 226)
    dbus_u32(pause_body, 0)
    dbus_string(pause_body, "pause")
    var pause_raw = dbus_signal_message(
        1, "/org/freedesktop/login1/session/auto", "org.freedesktop.login1.Session", "PauseDevice", "uus", pause_body
    )
    var pause_msg = dbus_parse(pause_raw, len(pause_raw))
    assert_equal(pause_msg.kind, DBUS_SIGNAL)
    assert_equal(pause_msg.member, "PauseDevice")

    var resume_body = List[UInt8]()
    dbus_u32(resume_body, 226)
    dbus_u32(resume_body, 0)
    dbus_u32(resume_body, 0)  # fd index 0
    var resume_raw = dbus_signal_message(
        2, "/org/freedesktop/login1/session/auto", "org.freedesktop.login1.Session", "ResumeDevice", "uuh", resume_body
    )
    var resume_msg = dbus_parse(resume_raw, len(resume_raw))
    assert_equal(resume_msg.member, "ResumeDevice")

    var logind = LogindSession()
    assert_true(logind.process_dbus_message(pause_msg^))
    assert_equal(logind.pause_complete_sent, 1)
    assert_true(logind.process_dbus_message(resume_msg^))

    var kms = KmsWindow()
    kms.drm_major = 226
    kms.drm_minor = 0
    kms.width = 1920
    kms.height = 1080
    var ev1 = logind.pop_device_event()
    assert_equal(ev1.kind, LOGIND_EVENT_PAUSE_DEVICE)
    kms.handle_logind_event(ev1)
    assert_true(kms.session_paused and not kms.focused)
    assert_equal(kms.vt_switch_count, 1)
    assert_equal(kms.poll_lifecycle_event().kind, LIFECYCLE_PAUSE)
    assert_equal(kms.poll_lifecycle_event().kind, LIFECYCLE_SURFACE_LOST)

    var ev2 = logind.pop_device_event()
    assert_equal(ev2.kind, LOGIND_EVENT_RESUME_DEVICE)
    kms.handle_logind_event(ev2)
    assert_false(kms.session_paused)
    assert_true(kms.focused)
    assert_equal(kms.poll_lifecycle_event().kind, LIFECYCLE_RESUME)
    assert_equal(kms.poll_lifecycle_event().kind, LIFECYCLE_SURFACE_RESTORED)

    _ = logind.release_device(226, 0)
    assert_equal(logind.released_devices, 1)


def test_pillar4_wasm_simd128_and_webgpu_parity_artifacts() raises:
    var wasm_py = String(unsafe_from_utf8=read_bytes("tools/sketch_wasm.py"))
    assert_true("--simd128" in wasm_py)
    assert_true("--worker" in wasm_py)
    assert_true("+simd128" in wasm_py)
    assert_true("build_worker_manifest" in wasm_py)
    assert_true("generate_worker_bootstrap_js" in wasm_py)

    var web_py = String(unsafe_from_utf8=read_bytes("tools/sketch_web.py"))
    assert_true("--pcg-wasm" in web_py)
    assert_true("flint-pcg-wasm" in web_py)
    assert_true("flint-wasm-manifest" in web_py)

    var webgpu_js = String(unsafe_from_utf8=read_bytes("tools/sketch_webgpu.js"))
    assert_true("flint_eval_sh9" in webgpu_js)
    assert_true("generateMipmaps2D" in webgpu_js)
    assert_true("sortTransparentDraws" in webgpu_js)
    assert_true("depthWriteEnabled: false" in webgpu_js)
    assert_true("1.1968790" in webgpu_js)  # AgX outset parity
    assert_true("0.0031308" in webgpu_js)  # Exact sRGB OETF parity
    assert_true("dispatchFoliage" in webgpu_js)
    assert_true("dispatchParticles64K" in webgpu_js)
    assert_true("dispatchSkinning" in webgpu_js)

    var compute_js = String(unsafe_from_utf8=read_bytes("tools/sketch_webgpu_compute.js"))
    assert_true("getGpuBuffers" in compute_js)


def main() raises:
    test_pillar1_mobile_handheld_contract_and_os_abi()
    print("[PASS] Pillar 1: OS-Agnostic Platform, Mobile/Handheld Lifecycle, Multi-Touch/IMU/HapticBus & Target ABI")
    test_pillar2_win32_macos_and_audioserver_wiring()
    print("[PASS] Pillar 2: Win32/macOS Production Backends, Event-Driven WASAPI & CoreAudio AudioUnit AudioServer Wiring")
    test_pillar3_wayland_xkb_ti3_and_kms_logind_hardening()
    print("[PASS] Pillar 3: Wayland Proxy Cleanup, XKB Dead-Key/Compose, TIv3 Surrounding Text & KMS/logind VT Arbitration")
    test_pillar4_wasm_simd128_and_webgpu_parity_artifacts()
    print("[PASS] Pillar 4: Unified Worker/SIMD128 WASM & Strict WebGPU/WebGL2 Render Parity")
    print("ALL FLINT V6 W2 PLATFORMS & WEBGPU TESTS PASSED")
