"""Pure-Mojo iOS UIKit / CoreAnimation / CoreMotion / MoltenVK window backend (`ios_window.mojo`).

Zero C/C++ wrapper libraries: dynamically resolves `/usr/lib/libobjc.A.dylib`,
`UIKit.framework`, `QuartzCore.framework`, and `CoreMotion.framework` via `dl_open` / `dl_sym`
and invokes Objective-C selectors directly through `objc_msgSend`:
  - `UIApplication` / `UIScreen` / `UIWindow` / `UIView` + `UIEdgeInsets` safe-area insets
  - `CADisplayLink` frame pacing (`preferredFramesPerSecond`)
  - `CAMetalLayer` backing layer + MoltenVK `VK_EXT_metal_surface` swapchain attachment
  - `UITouch` multi-touch bridging into `InputState` (`touch_begin`/`touch_move`/`touch_end`)
  - `CMMotionManager` (CoreMotion accelerometer + gyroscope) bridging into `InputState.set_imu_sample`
  - `NSProcessInfo.thermalState` / `lowPowerModeEnabled` + `UIDevice.batteryLevel` -> `ThermalPowerState`
  - `LifecycleEvent` delivery (`pause`, `resume`, `surface_lost`, `surface_restored`, `low_memory`, `terminate`)
"""
from std.ffi import _Global
from std.atomic import Atomic, Ordering
from std.math import abs, max, min
from std.sys.info import CompilationTarget
from flint.platform.audio import configure_ios_audio_session, set_audio_session_active
from flint.platform.dynlib import dl_close, dl_open, dl_sym
from flint.platform.macos_window import (
    AppleGameControllerHub,
    AppleGamepadSnapshot,
    CocoaSize,
    apply_apple_gamepad_snapshot,
)
from flint.platform.input import (
    InputState,
    TOUCH_PHASE_BEGAN,
    TOUCH_PHASE_CANCELLED,
    TOUCH_PHASE_ENDED,
    TOUCH_PHASE_MOVED,
)
from flint.platform.os import (
    IosPlatformContract,
    TARGET_OS_IOS,
    get_time,
    os_virtual_alloc,
    sandboxed_save_directory,
)
from flint.platform.traits import (
    AUDIO_INTERRUPTION_BEGAN,
    AUDIO_INTERRUPTION_ENDED,
    AUDIO_INTERRUPTION_ENDED_NO_RESUME,
    LIFECYCLE_AUDIO_INTERRUPTION,
    LIFECYCLE_LOW_MEMORY,
    LIFECYCLE_PAUSE,
    LIFECYCLE_RESUME,
    LIFECYCLE_SURFACE_LOST,
    LIFECYCLE_SURFACE_RESTORED,
    LIFECYCLE_TERMINATE,
    LifecycleEvent,
    POWER_SOURCE_AC,
    POWER_SOURCE_BATTERY,
    POWER_SOURCE_CHARGING,
    SafeAreaInsets,
    THERMAL_CRITICAL,
    THERMAL_FAIR,
    THERMAL_NOMINAL,
    THERMAL_SERIOUS,
    ThermalPowerState,
    VKB_TYPE_EMAIL,
    VKB_TYPE_NUMERIC,
    VKB_TYPE_PASSWORD,
    VKB_TYPE_TEXT,
    VKB_TYPE_URL,
    VirtualKeyboardConfig,
    WindowBackend,
)
from flint.platform.vulkan import SwapchainHandle, VulkanGpu

# UIKit `UITouchPhase` constants (`UIKit/UITouch.h`).
comptime UI_TOUCH_PHASE_BEGAN: Int = 0
comptime UI_TOUCH_PHASE_MOVED: Int = 1
comptime UI_TOUCH_PHASE_STATIONARY: Int = 2
comptime UI_TOUCH_PHASE_ENDED: Int = 3
comptime UI_TOUCH_PHASE_CANCELLED: Int = 4

# `UIDeviceBatteryState` constants.
comptime UI_BATTERY_STATE_UNKNOWN: Int = 0
comptime UI_BATTERY_STATE_UNPLUGGED: Int = 1
comptime UI_BATTERY_STATE_CHARGING: Int = 2
comptime UI_BATTERY_STATE_FULL: Int = 3

# Process-global lock-free bridge slots for Objective-C `UIApplicationDelegate` & `UIView` responders.
comptime _IB_LIFECYCLE_WR: Int = 0
comptime _IB_LIFECYCLE_RD: Int = 1
comptime _IB_TOUCH_WR: Int = 2
comptime _IB_TOUCH_RD: Int = 3
comptime _IB_RESPONDER_TOUCH_CALLBACKS: Int = 4
comptime _IB_OBJC_SEL_REG: Int = 5
comptime _IB_OBJC_MSG_SEND: Int = 6
comptime _IB_OBJC_MSG_SEND_STRET: Int = 7
comptime _IB_BACKING_SCALE_X1000: Int = 8
comptime _IB_METAL_LAYER_CLS: Int = 9
comptime _IB_LIFECYCLE_RING_BASE: Int = 16
comptime _IB_LIFECYCLE_RING_CAP: Int = 64
comptime _IB_TOUCH_RING_BASE: Int = 96
comptime _IB_TOUCH_RING_CAP: Int = 32  # 6 Int64s per touch entry = 192 slots (96..287)
comptime _IB_KEY_TEXT_WR: Int = 290
comptime _IB_KEY_TEXT_RD: Int = 291
comptime _IB_KEY_DELETE_COUNT: Int = 292
comptime _IB_VKB_VISIBLE: Int = 293
comptime _IB_VKB_KEYBOARD_TYPE: Int = 294
comptime _IB_DISPLAY_LINK_TICKS: Int = 295
comptime _IB_KB_HEIGHT_PX_X1000: Int = 296
comptime _IB_KB_FRAME_NOTIFIED: Int = 297
comptime _IB_AUDIO_INTERRUPTED: Int = 298
comptime _IB_AUDIO_INTERRUPT_COUNT: Int = 299
comptime _IB_KEY_RING_BASE: Int = 300
comptime _IB_KEY_RING_CAP: Int = 128
comptime _IB_MAIN_ENTRY_FN: Int = 440
comptime _IB_MAIN_ENTRY_CTX: Int = 441
comptime _IB_DID_FINISH_LAUNCHING: Int = 442
comptime _IB_MAIN_ENTRY_INVOKED: Int = 443
comptime _IB_APP_MAIN_CALLED: Int = 444
comptime _IB_METAL_LAYER_PTR: Int = 445
comptime _IB_DRAWABLE_W: Int = 446
comptime _IB_DRAWABLE_H: Int = 447
comptime _IB_DRAWABLE_DIRTY: Int = 448
comptime _IB_LAST_TICK_NS: Int = 449
comptime _IB_TICK_FN: Int = 450
comptime _IB_TICK_CTX: Int = 451

# AVAudioSessionInterruptionType constants (`AVFAudio/AVAudioSessionTypes.h`).
comptime AV_AUDIO_INTERRUPTION_ENDED: Int = 0
comptime AV_AUDIO_INTERRUPTION_BEGAN: Int = 1

# UIKit `UIKeyboardType` constants (`UIKit/UITextInputTraits.h`).
comptime UI_KEYBOARD_TYPE_DEFAULT: Int = 0
comptime UI_KEYBOARD_TYPE_URL: Int = 3
comptime UI_KEYBOARD_TYPE_NUMBER_PAD: Int = 4
comptime UI_KEYBOARD_TYPE_EMAIL: Int = 7


@fieldwise_init
struct CAFrameRateRange(Copyable, ImplicitlyCopyable, Movable):
    """ABI-compatible 3xFloat32 struct matching QuartzCore `CAFrameRateRange` (iOS 15+ ProMotion 60-120 Hz)."""
    var minimum: Float32
    var maximum: Float32
    var preferred: Float32

    def __init__(out self):
        self.minimum = Float32(60.0)
        self.maximum = Float32(120.0)
        self.preferred = Float32(120.0)

    def clamped(self, display_max_fps: Float32 = Float32(120.0)) -> Self:
        var cap = max(Float32(30.0), min(Float32(120.0), display_max_fps))
        var hi = max(Float32(15.0), min(cap, self.maximum))
        var lo = max(Float32(15.0), min(hi, self.minimum))
        var pref = max(lo, min(hi, self.preferred))
        return Self(lo, hi, pref)

    @staticmethod
    def promotion_120() -> Self:
        return Self(Float32(60.0), Float32(120.0), Float32(120.0))

    @staticmethod
    def fixed_60() -> Self:
        return Self(Float32(60.0), Float32(60.0), Float32(60.0))

    @staticmethod
    def thermal_throttled(cap_fps: Int) -> Self:
        var c = Float32(max(15, min(120, cap_fps)))
        var lo = min(Float32(30.0), c)
        return Self(lo, c, c)


@fieldwise_init
struct CGPoint(Copyable, ImplicitlyCopyable, Movable):
    """ABI-compatible 2xFloat64 struct matching CoreGraphics `CGPoint`."""
    var x: Float64
    var y: Float64


@fieldwise_init
struct CGRect(Copyable, ImplicitlyCopyable, Movable):
    """ABI-compatible 4xFloat64 struct matching CoreGraphics `CGRect`."""
    var x: Float64
    var y: Float64
    var width: Float64
    var height: Float64


@fieldwise_init
struct UIEdgeInsets(Copyable, ImplicitlyCopyable, Movable):
    """ABI-compatible 4xFloat64 struct matching UIKit `UIEdgeInsets` (`top, left, bottom, right`)."""
    var top: Float64
    var left: Float64
    var bottom: Float64
    var right: Float64


@fieldwise_init
struct CMVec3(Copyable, ImplicitlyCopyable, Movable):
    """ABI-compatible 3xFloat64 struct matching CoreMotion `CMAcceleration` and `CMRotationRate`."""
    var x: Float64
    var y: Float64
    var z: Float64


def _init_ios_bridge_page() -> Int:
    var page = os_virtual_alloc(4096)
    if page != 0:
        var p = Pointer[Int64, origin=MutAnyOrigin](unsafe_from_address=page)
        for i in range(512):
            p[unsafe_offset=i] = Int64(0)
    return page


comptime _IOS_BRIDGE_GLOBAL = _Global["FLINT_IOS_RESPONDER_BRIDGE", _init_ios_bridge_page]


def _ios_bridge_addr() -> Int:
    try:
        return _IOS_BRIDGE_GLOBAL.get_or_create_ptr()[unsafe_offset=0]
    except:
        return 0


def _ib_store(slot: Int, val: Int64):
    var base = _ios_bridge_addr()
    if base == 0:
        return
    Pointer[Atomic[Int64], origin=MutAnyOrigin](unsafe_from_address=base + slot * 8)[
        unsafe_offset=0
    ].store[ordering=Ordering.RELEASE](val)


def _ib_load(slot: Int) -> Int64:
    var base = _ios_bridge_addr()
    if base == 0:
        return Int64(0)
    return Pointer[Atomic[Int64], origin=MutAnyOrigin](unsafe_from_address=base + slot * 8)[
        unsafe_offset=0
    ].load[ordering=Ordering.ACQUIRE]()


def _ib_push_lifecycle(kind: Int, reason_code: Int = 0):
    var wr = Int(_ib_load(_IB_LIFECYCLE_WR))
    var packed = (Int64(reason_code & 0xFFFFFFFF) << Int64(32)) | Int64(kind & 0xFFFFFFFF)
    _ib_store(_IB_LIFECYCLE_RING_BASE + (wr % _IB_LIFECYCLE_RING_CAP), packed)
    _ib_store(_IB_LIFECYCLE_WR, Int64(wr + 1))


def _ib_push_touch(touch_id: Int, ui_phase: Int, x: Float32, y: Float32, force: Float32, radius: Float32):
    var wr = Int(_ib_load(_IB_TOUCH_WR))
    var slot = _IB_TOUCH_RING_BASE + (wr % _IB_TOUCH_RING_CAP) * 6
    var xb = Int64(Pointer(to=x).unsafe_bitcast[UInt32]()[unsafe_offset=0])
    var yb = Int64(Pointer(to=y).unsafe_bitcast[UInt32]()[unsafe_offset=0])
    var fb = Int64(Pointer(to=force).unsafe_bitcast[UInt32]()[unsafe_offset=0])
    var rb = Int64(Pointer(to=radius).unsafe_bitcast[UInt32]()[unsafe_offset=0])
    _ib_store(slot + 0, Int64(touch_id))
    _ib_store(slot + 1, Int64(ui_phase))
    _ib_store(slot + 2, xb)
    _ib_store(slot + 3, yb)
    _ib_store(slot + 4, fb)
    _ib_store(slot + 5, rb)
    _ib_store(_IB_TOUCH_WR, Int64(wr + 1))


def ios_bridge_reset():
    """Resets process-global iOS ObjC responder bridge state (primarily for unit tests)."""
    var base = _ios_bridge_addr()
    if base == 0:
        return
    for i in range(512):
        _ib_store(i, Int64(0))


def register_ios_main_entry(fn_ptr: Int, user_ctx: Int = 0):
    """Registers the Pure-Mojo iOS app-entry callback invoked from `FlintIosAppDelegate`'s
    `application:didFinishLaunchingWithOptions:` and `run_ios_application_main` (#032)."""
    _ib_store(_IB_MAIN_ENTRY_FN, Int64(fn_ptr))
    _ib_store(_IB_MAIN_ENTRY_CTX, Int64(user_ctx))


def ios_main_entry_ptr() -> Int:
    """Returns the currently registered iOS app-entry function address (or 0)."""
    return Int(_ib_load(_IB_MAIN_ENTRY_FN))


def ios_did_finish_launching() -> Bool:
    """Returns True after `FlintIosAppDelegate application:didFinishLaunchingWithOptions:` fires."""
    return _ib_load(_IB_DID_FINISH_LAUNCHING) != Int64(0)


def ios_main_entry_invoked_count() -> Int:
    """Returns the number of times the registered iOS main entry callback was invoked."""
    return Int(_ib_load(_IB_MAIN_ENTRY_INVOKED))


def ios_application_main_call_count() -> Int:
    """Returns the number of times `run_ios_application_main` was entered."""
    return Int(_ib_load(_IB_APP_MAIN_CALLED))


def register_ios_tick_entry(fn_ptr: Int, user_ctx: Int = 0):
    """Registers the non-blocking per-vsync tick callback (`def(Float64, Int) thin abi("C") -> None`)
    invoked by `@export("flint_ios_tick")` from `FlintViewController`'s `CADisplayLink`."""
    _ib_store(_IB_TICK_FN, Int64(fn_ptr))
    _ib_store(_IB_TICK_CTX, Int64(user_ctx))


def ios_metal_layer_ptr() -> UInt64:
    """Returns the host `CAMetalLayer*` published by `flint_ios_main` (or 0)."""
    return UInt64(_ib_load(_IB_METAL_LAYER_PTR))


def ios_display_link_ticks() -> Int:
    """Returns the monotonic `CADisplayLink` tick count recorded in the iOS bridge."""
    return Int(_ib_load(_IB_DISPLAY_LINK_TICKS))


@export("flint_ios_main")
def flint_ios_main(metal_layer_ptr: UInt64) abi("C"):
    """Non-blocking C-ABI host entry invoked by `FlintViewController.viewDidAppear` with the
    backing `CAMetalLayer*`. Publishes the Metal layer into the lock-free bridge and runs any
    registered `register_ios_main_entry` setup callback without blocking UIKit's main thread."""
    if metal_layer_ptr != 0:
        _ib_store(_IB_METAL_LAYER_PTR, Int64(metal_layer_ptr))
    _ib_store(_IB_DID_FINISH_LAUNCHING, Int64(1))
    _ib_push_lifecycle(LIFECYCLE_SURFACE_RESTORED)
    var entry_fn = Int(_ib_load(_IB_MAIN_ENTRY_FN))
    if entry_fn != 0:
        _ib_store(_IB_MAIN_ENTRY_INVOKED, _ib_load(_IB_MAIN_ENTRY_INVOKED) + Int64(1))
        var ctx = Int(_ib_load(_IB_MAIN_ENTRY_CTX))
        if ctx == 0:
            ctx = Int(metal_layer_ptr)
        comptime IosMainFn = def(Int) thin abi("C") -> None
        Pointer(to=entry_fn).unsafe_bitcast[IosMainFn]()[unsafe_offset=0](ctx)


@export("flint_ios_tick")
def flint_ios_tick(timestamp_sec: Float64) abi("C"):
    """Non-blocking per-vsync C-ABI callback invoked from `CADisplayLink` via `WeakDisplayLinkProxy`."""
    _ib_store(_IB_DISPLAY_LINK_TICKS, _ib_load(_IB_DISPLAY_LINK_TICKS) + Int64(1))
    var ts_ns = Int64(timestamp_sec * 1_000_000_000.0) if timestamp_sec > Float64(0.0) else Int64(0)
    _ib_store(_IB_LAST_TICK_NS, ts_ns)
    var tick_fn = Int(_ib_load(_IB_TICK_FN))
    if tick_fn != 0:
        var ctx = Int(_ib_load(_IB_TICK_CTX))
        comptime IosTickFn = def(Float64, Int) thin abi("C") -> None
        Pointer(to=tick_fn).unsafe_bitcast[IosTickFn]()[unsafe_offset=0](timestamp_sec, ctx)


@export("flint_ios_on_drawable_resize")
def flint_ios_on_drawable_resize(width_px: Int32, height_px: Int32, scale: Float32) abi("C"):
    """C-ABI hook for `FlintMetalHostView.onDrawableResize` (`CAMetalLayer.drawableSize` & scale)."""
    var w = max(1, Int(width_px))
    var h = max(1, Int(height_px))
    var sc = max(Float32(1.0), min(Float32(4.0), scale))
    _ib_store(_IB_DRAWABLE_W, Int64(w))
    _ib_store(_IB_DRAWABLE_H, Int64(h))
    _ib_store(_IB_BACKING_SCALE_X1000, Int64(Int(sc * Float32(1000.0) + Float32(0.5))))
    _ib_store(_IB_DRAWABLE_DIRTY, Int64(1))
    _ib_push_lifecycle(LIFECYCLE_SURFACE_RESTORED, 1)


@export("flint_ios_on_ime_text_commit")
def flint_ios_on_ime_text_commit(utf8_ptr: UInt64, byte_len: Int32) abi("C"):
    """C-ABI hook for `FlintMetalHostView.onTextCommit` UTF-8 text delivery."""
    if utf8_ptr == 0:
        return
    var p = Pointer[UInt8, origin=ImmutAnyOrigin](unsafe_from_address=Int(utf8_ptr))
    if byte_len >= Int32(0):
        var n = min(_IB_KEY_RING_CAP, Int(byte_len))
        for i in range(n):
            _ib_push_key_byte(p[unsafe_offset=i])
    else:
        for i in range(_IB_KEY_RING_CAP):
            var b = p[unsafe_offset=i]
            if b == UInt8(0):
                break
            _ib_push_key_byte(b)


@export("flint_ios_on_ime_delete_backward")
def flint_ios_on_ime_delete_backward(count: Int32) abi("C"):
    """C-ABI hook for `FlintMetalHostView.onDeleteBackward` backspace events."""
    var n = Int(count)
    if n <= 0:
        return
    _ib_store(_IB_KEY_DELETE_COUNT, _ib_load(_IB_KEY_DELETE_COUNT) + Int64(n))


@export("flint_ios_on_keyboard_height")
def flint_ios_on_keyboard_height(height_px: Float32, visible: Int32) abi("C"):
    """C-ABI hook for `FlintViewController.handleKeyboardFrameChange` soft-keyboard height (px)."""
    ios_record_keyboard_frame_px(height_px, visible != Int32(0))


@export("flint_ios_on_audio_interruption")
def flint_ios_on_audio_interruption(began: Int32, should_resume: Int32) abi("C"):
    """C-ABI hook for `FlintViewController.handleAudioSessionInterruption` (`began` + `.shouldResume`)."""
    _ib_store(_IB_AUDIO_INTERRUPT_COUNT, _ib_load(_IB_AUDIO_INTERRUPT_COUNT) + Int64(1))
    if began != Int32(0):
        _ib_store(_IB_AUDIO_INTERRUPTED, Int64(1))
        _ib_push_lifecycle(LIFECYCLE_AUDIO_INTERRUPTION, AUDIO_INTERRUPTION_BEGAN)
    else:
        _ib_store(_IB_AUDIO_INTERRUPTED, Int64(0))
        var flag = AUDIO_INTERRUPTION_ENDED if should_resume != Int32(0) else AUDIO_INTERRUPTION_ENDED_NO_RESUME
        _ib_push_lifecycle(LIFECYCLE_AUDIO_INTERRUPTION, flag)


def _ib_push_key_byte(b: UInt8):
    var wr = Int(_ib_load(_IB_KEY_TEXT_WR))
    _ib_store(_IB_KEY_RING_BASE + (wr % _IB_KEY_RING_CAP), Int64(b))
    _ib_store(_IB_KEY_TEXT_WR, Int64(wr + 1))


def ios_vkb_input_type_to_ui_keyboard_type(input_type: Int) -> Int:
    """Maps Flint `VKB_TYPE_*` hints to UIKit `UIKeyboardType` enum values."""
    if input_type == VKB_TYPE_NUMERIC:
        return UI_KEYBOARD_TYPE_NUMBER_PAD
    if input_type == VKB_TYPE_EMAIL:
        return UI_KEYBOARD_TYPE_EMAIL
    if input_type == VKB_TYPE_URL:
        return UI_KEYBOARD_TYPE_URL
    return UI_KEYBOARD_TYPE_DEFAULT


def _ios_imp_can_become_first_responder(self_obj: UInt64, cmd: Int) abi("C") -> UInt8:
    """`-[FlintIosMetalView canBecomeFirstResponder]` returning `YES` so `UIKeyInput` opens the OSK."""
    _ = self_obj
    _ = cmd
    return UInt8(1)


def _ios_imp_has_text(self_obj: UInt64, cmd: Int) abi("C") -> UInt8:
    """`-[FlintIosMetalView hasText]` (`UIKeyInput`) returning `YES` so `deleteBackward` always fires."""
    _ = self_obj
    _ = cmd
    return UInt8(1)


def _ios_imp_insert_text(self_obj: UInt64, cmd: Int, ns_text: UInt64) abi("C"):
    """`-[FlintIosMetalView insertText:]` (`UIKeyInput`): reads `[ns_text UTF8String]` into the lock-free ring."""
    _ = self_obj
    _ = cmd
    if ns_text == 0:
        return
    var fn_sel = Int(_ib_load(_IB_OBJC_SEL_REG))
    var fn_msg = Int(_ib_load(_IB_OBJC_MSG_SEND))
    var cstr_addr = 0
    if fn_sel != 0 and fn_msg != 0:
        var sel_utf8 = _ios_bridge_sel(fn_sel, "UTF8String")
        if sel_utf8 != 0:
            comptime Msg0PtrFn = def(UInt64, Int) thin abi("C") -> Int
            cstr_addr = Pointer(to=fn_msg).unsafe_bitcast[Msg0PtrFn]()[unsafe_offset=0](ns_text, sel_utf8)
    elif ns_text > UInt64(255):
        cstr_addr = Int(ns_text)
    else:
        _ib_push_key_byte(UInt8(ns_text & UInt64(0xFF)))
        return
    if cstr_addr == 0:
        return
    var p = Pointer[UInt8, origin=ImmutAnyOrigin](unsafe_from_address=cstr_addr)
    for i in range(64):
        var b = p[unsafe_offset=i]
        if b == UInt8(0):
            break
        _ib_push_key_byte(b)


def _ios_imp_delete_backward(self_obj: UInt64, cmd: Int) abi("C"):
    """`-[FlintIosMetalView deleteBackward]` (`UIKeyInput`): queues a backspace event."""
    _ = self_obj
    _ = cmd
    _ib_store(_IB_KEY_DELETE_COUNT, _ib_load(_IB_KEY_DELETE_COUNT) + Int64(1))


def _ios_imp_keyboard_type(self_obj: UInt64, cmd: Int) abi("C") -> Int:
    """`-[FlintIosMetalView keyboardType]` (`UITextInputTraits`)."""
    _ = self_obj
    _ = cmd
    return ios_vkb_input_type_to_ui_keyboard_type(Int(_ib_load(_IB_VKB_KEYBOARD_TYPE)))


def _ios_imp_is_secure_text_entry(self_obj: UInt64, cmd: Int) abi("C") -> UInt8:
    """`-[FlintIosMetalView isSecureTextEntry]` (`UITextInputTraits`)."""
    _ = self_obj
    _ = cmd
    return UInt8(1) if Int(_ib_load(_IB_VKB_KEYBOARD_TYPE)) == VKB_TYPE_PASSWORD else UInt8(0)


def ios_bridge_bind_objc_runtime(
    fn_sel_reg: Int,
    fn_msg_send: Int,
    fn_msg_send_stret: Int = 0,
    backing_scale: Float32 = 1.0,
    metal_layer_cls: UInt64 = 0,
):
    """Binds ObjC runtime dispatch pointers & Retina scale into the lock-free responder bridge."""
    _ib_store(_IB_OBJC_SEL_REG, Int64(fn_sel_reg))
    _ib_store(_IB_OBJC_MSG_SEND, Int64(fn_msg_send))
    _ib_store(_IB_OBJC_MSG_SEND_STRET, Int64(fn_msg_send_stret))
    var scale_clamped = max(Float32(1.0), min(Float32(4.0), backing_scale))
    _ib_store(_IB_BACKING_SCALE_X1000, Int64(Int(scale_clamped * Float32(1000.0) + Float32(0.5))))
    if metal_layer_cls != 0:
        _ib_store(_IB_METAL_LAYER_CLS, Int64(metal_layer_cls))


def _ios_bridge_sel(fn_sel_reg: Int, name: String) -> Int:
    if fn_sel_reg == 0:
        return 0
    var owned = name
    comptime SelFn = def(Int) thin abi("C") -> Int
    var sel = Pointer(to=fn_sel_reg).unsafe_bitcast[SelFn]()[unsafe_offset=0](
        Int(owned.as_c_string_span().ptr())
    )
    _ = owned.byte_length()
    return sel


def _ios_imp_metal_view_layer_class(self_cls: UInt64, cmd: Int) abi("C") -> UInt64:
    """`+[FlintIosMetalView layerClass]` returning `CAMetalLayer` so `UIView.layer` is Metal-backed."""
    _ = self_cls
    _ = cmd
    return UInt64(_ib_load(_IB_METAL_LAYER_CLS))


def _ios_imp_app_did_finish_launching(
    self_obj: UInt64, cmd: Int, app: UInt64, launch_options: UInt64
) abi("C") -> UInt8:
    """`-[FlintIosAppDelegate application:didFinishLaunchingWithOptions:]`: invokes the registered
    Pure-Mojo iOS main entry callback and returns `YES` (#032)."""
    _ = self_obj
    _ = cmd
    _ = launch_options
    _ib_store(_IB_DID_FINISH_LAUNCHING, Int64(1))
    _ib_push_lifecycle(LIFECYCLE_RESUME)
    var entry_fn = Int(_ib_load(_IB_MAIN_ENTRY_FN))
    if entry_fn != 0:
        _ib_store(_IB_MAIN_ENTRY_INVOKED, _ib_load(_IB_MAIN_ENTRY_INVOKED) + Int64(1))
        var ctx = Int(_ib_load(_IB_MAIN_ENTRY_CTX))
        if ctx == 0:
            ctx = Int(app)
        comptime IosMainFn = def(Int) thin abi("C") -> None
        Pointer(to=entry_fn).unsafe_bitcast[IosMainFn]()[unsafe_offset=0](ctx)
    return UInt8(1)


def _ios_imp_app_will_resign_active(self_obj: UInt64, cmd: Int, app: UInt64) abi("C"):
    _ = self_obj
    _ = cmd
    _ = app
    _ib_push_lifecycle(LIFECYCLE_PAUSE)


def _ios_imp_app_did_become_active(self_obj: UInt64, cmd: Int, app: UInt64) abi("C"):
    _ = self_obj
    _ = cmd
    _ = app
    _ib_push_lifecycle(LIFECYCLE_RESUME)


def _ios_imp_app_did_enter_background(self_obj: UInt64, cmd: Int, app: UInt64) abi("C"):
    _ = self_obj
    _ = cmd
    _ = app
    _ib_push_lifecycle(LIFECYCLE_SURFACE_LOST)


def _ios_imp_app_will_enter_foreground(self_obj: UInt64, cmd: Int, app: UInt64) abi("C"):
    _ = self_obj
    _ = cmd
    _ = app
    _ib_push_lifecycle(LIFECYCLE_SURFACE_RESTORED)


def _ios_imp_app_memory_warning(self_obj: UInt64, cmd: Int, app: UInt64) abi("C"):
    _ = self_obj
    _ = cmd
    _ = app
    _ib_push_lifecycle(LIFECYCLE_LOW_MEMORY)


def _ios_imp_app_will_terminate(self_obj: UInt64, cmd: Int, app: UInt64) abi("C"):
    _ = self_obj
    _ = cmd
    _ = app
    _ib_push_lifecycle(LIFECYCLE_TERMINATE)


def _ios_imp_display_link_tick(self_obj: UInt64, cmd: Int, display_link: UInt64) abi("C"):
    """`-[FlintIosAppDelegate onDisplayLink:]` invoked on every `CADisplayLink` vsync tick (#032)."""
    _ = self_obj
    _ = cmd
    _ = display_link
    _ib_store(_IB_DISPLAY_LINK_TICKS, _ib_load(_IB_DISPLAY_LINK_TICKS) + Int64(1))


def _ios_bridge_nsstring(fn_sel: Int, fn_msg: Int, fn_get_cls: Int, text: String) -> UInt64:
    if fn_sel == 0 or fn_msg == 0 or fn_get_cls == 0:
        return UInt64(0)
    var cls_name = String("NSString")
    comptime ClsFn = def(Int) thin abi("C") -> UInt64
    var ns_cls = Pointer(to=fn_get_cls).unsafe_bitcast[ClsFn]()[unsafe_offset=0](
        Int(cls_name.as_c_string_span().ptr())
    )
    _ = cls_name.byte_length()
    if ns_cls == 0:
        return UInt64(0)
    var sel = _ios_bridge_sel(fn_sel, "stringWithUTF8String:")
    if sel == 0:
        return UInt64(0)
    var owned = text
    comptime Msg1PtrFn = def(UInt64, Int, Int) thin abi("C") -> UInt64
    var res = Pointer(to=fn_msg).unsafe_bitcast[Msg1PtrFn]()[unsafe_offset=0](
        ns_cls, sel, Int(owned.as_c_string_span().ptr())
    )
    _ = owned.byte_length()
    return res


def ios_record_keyboard_frame_px(inset_height_px: Float32, visible: Bool):
    """Publishes a live `UIKeyboardWillChangeFrameNotification` keyboard height into the lock-free bridge (#032)."""
    var h = max(Float32(0.0), inset_height_px) if visible else Float32(0.0)
    _ib_store(_IB_KB_HEIGHT_PX_X1000, Int64(Int(h * Float32(1000.0) + Float32(0.5))))
    _ib_store(_IB_VKB_VISIBLE, Int64(1 if (visible and h > Float32(0.0)) else 0))
    _ib_store(_IB_KB_FRAME_NOTIFIED, Int64(1))


def _ios_imp_keyboard_will_change_frame(self_obj: UInt64, cmd: Int, notif: UInt64) abi("C"):
    """`-[FlintIosAppDelegate onKeyboardWillChangeFrame:]` observer for `UIKeyboardWillChangeFrameNotification` (#032)."""
    _ = self_obj
    _ = cmd
    if notif == 0:
        return
    var fn_sel = Int(_ib_load(_IB_OBJC_SEL_REG))
    var fn_msg = Int(_ib_load(_IB_OBJC_MSG_SEND))
    var fn_stret = Int(_ib_load(_IB_OBJC_MSG_SEND_STRET))
    var scale_milli = Int(_ib_load(_IB_BACKING_SCALE_X1000))
    var scale = Float32(scale_milli) / Float32(1000.0) if scale_milli >= 1000 else Float32(1.0)
    if fn_sel == 0 or fn_msg == 0:
        return
    comptime Msg0Fn = def(UInt64, Int) thin abi("C") -> UInt64
    comptime Msg1U64Fn = def(UInt64, Int, UInt64) thin abi("C") -> UInt64
    var sel_ui = _ios_bridge_sel(fn_sel, "userInfo")
    var sel_obj = _ios_bridge_sel(fn_sel, "objectForKey:")
    var sel_rect = _ios_bridge_sel(fn_sel, "CGRectValue")
    if sel_ui == 0 or sel_obj == 0 or sel_rect == 0:
        return
    var user_info = Pointer(to=fn_msg).unsafe_bitcast[Msg0Fn]()[unsafe_offset=0](notif, sel_ui)
    if user_info == 0:
        return
    # Look up `UIKeyboardFrameEndUserInfoKey` (string literal value in UIKit).
    var objc_lib = dl_open("/usr/lib/libobjc.A.dylib")
    var fn_get_cls = dl_sym(objc_lib, "objc_getClass") if objc_lib != 0 else 0
    var key_ns = _ios_bridge_nsstring(fn_sel, fn_msg, fn_get_cls, "UIKeyboardFrameEndUserInfoKey")
    if objc_lib != 0:
        _ = dl_close(objc_lib)
    if key_ns == 0:
        return
    var val_obj = Pointer(to=fn_msg).unsafe_bitcast[Msg1U64Fn]()[unsafe_offset=0](user_info, sel_obj, key_ns)
    if val_obj == 0:
        return
    var kb_rect = CGRect(0.0, 0.0, 0.0, 0.0)
    comptime if CompilationTarget.is_x86():
        if fn_stret != 0:
            comptime StretRectFn = def(Int, UInt64, Int) thin abi("C") -> None
            Pointer(to=fn_stret).unsafe_bitcast[StretRectFn]()[unsafe_offset=0](
                Int(Pointer(to=kb_rect)), val_obj, sel_rect
            )
    else:
        comptime RectFn = def(UInt64, Int) thin abi("C") -> CGRect
        kb_rect = Pointer(to=fn_msg).unsafe_bitcast[RectFn]()[unsafe_offset=0](val_obj, sel_rect)
    var h_px = max(Float32(0.0), Float32(kb_rect.height) * scale)
    ios_record_keyboard_frame_px(h_px, h_px > Float32(0.0))


def _ios_imp_audio_session_interruption(self_obj: UInt64, cmd: Int, notif: UInt64) abi("C"):
    """`-[FlintIosAppDelegate onAudioSessionInterruption:]` observer for `AVAudioSessionInterruptionNotification` (#032)."""
    _ = self_obj
    _ = cmd
    var interruption_type = AV_AUDIO_INTERRUPTION_BEGAN
    if notif != 0:
        var fn_sel = Int(_ib_load(_IB_OBJC_SEL_REG))
        var fn_msg = Int(_ib_load(_IB_OBJC_MSG_SEND))
        if fn_sel != 0 and fn_msg != 0:
            comptime Msg0Fn = def(UInt64, Int) thin abi("C") -> UInt64
            comptime Msg1U64Fn = def(UInt64, Int, UInt64) thin abi("C") -> UInt64
            var sel_ui = _ios_bridge_sel(fn_sel, "userInfo")
            var sel_obj = _ios_bridge_sel(fn_sel, "objectForKey:")
            var sel_uint = _ios_bridge_sel(fn_sel, "unsignedIntegerValue")
            if sel_ui != 0 and sel_obj != 0 and sel_uint != 0:
                var user_info = Pointer(to=fn_msg).unsafe_bitcast[Msg0Fn]()[unsafe_offset=0](notif, sel_ui)
                if user_info != 0:
                    var objc_lib = dl_open("/usr/lib/libobjc.A.dylib")
                    var fn_get_cls = dl_sym(objc_lib, "objc_getClass") if objc_lib != 0 else 0
                    var key_ns = _ios_bridge_nsstring(fn_sel, fn_msg, fn_get_cls, "AVAudioSessionInterruptionTypeKey")
                    if objc_lib != 0:
                        _ = dl_close(objc_lib)
                    if key_ns != 0:
                        var num_obj = Pointer(to=fn_msg).unsafe_bitcast[Msg1U64Fn]()[unsafe_offset=0](
                            user_info, sel_obj, key_ns
                        )
                        if num_obj != 0:
                            interruption_type = Int(
                                Pointer(to=fn_msg).unsafe_bitcast[Msg0Fn]()[unsafe_offset=0](num_obj, sel_uint)
                            )
    _ib_store(_IB_AUDIO_INTERRUPT_COUNT, _ib_load(_IB_AUDIO_INTERRUPT_COUNT) + Int64(1))
    if interruption_type == AV_AUDIO_INTERRUPTION_BEGAN:
        _ib_store(_IB_AUDIO_INTERRUPTED, Int64(1))
        _ = set_audio_session_active(False)
        _ib_push_lifecycle(LIFECYCLE_AUDIO_INTERRUPTION, AUDIO_INTERRUPTION_BEGAN)
    else:
        _ib_store(_IB_AUDIO_INTERRUPTED, Int64(0))
        _ = set_audio_session_active(True)
        _ib_push_lifecycle(LIFECYCLE_AUDIO_INTERRUPTION, AUDIO_INTERRUPTION_ENDED)


def _ios_imp_touches_phase(self_obj: UInt64, touches_set: UInt64, ui_phase: Int):
    _ib_store(_IB_RESPONDER_TOUCH_CALLBACKS, _ib_load(_IB_RESPONDER_TOUCH_CALLBACKS) + Int64(1))
    if touches_set == 0:
        return
    var fn_sel = Int(_ib_load(_IB_OBJC_SEL_REG))
    var fn_msg = Int(_ib_load(_IB_OBJC_MSG_SEND))
    var scale_milli = Int(_ib_load(_IB_BACKING_SCALE_X1000))
    var scale = Float32(scale_milli) / Float32(1000.0) if scale_milli >= 1000 else Float32(1.0)
    if fn_sel != 0 and fn_msg != 0:
        comptime Msg0Fn = def(UInt64, Int) thin abi("C") -> UInt64
        comptime Msg1IntFn = def(UInt64, Int, Int) thin abi("C") -> UInt64
        comptime Msg1PtFn = def(UInt64, Int, UInt64) thin abi("C") -> CGPoint
        comptime Msg0F64Fn = def(UInt64, Int) thin abi("C") -> Float64
        var sel_all = _ios_bridge_sel(fn_sel, "allObjects")
        var sel_count = _ios_bridge_sel(fn_sel, "count")
        var sel_obj_at = _ios_bridge_sel(fn_sel, "objectAtIndex:")
        var sel_loc = _ios_bridge_sel(fn_sel, "locationInView:")
        var sel_phase = _ios_bridge_sel(fn_sel, "phase")
        var sel_force = _ios_bridge_sel(fn_sel, "force")
        var sel_radius = _ios_bridge_sel(fn_sel, "majorRadius")
        if sel_all != 0 and sel_count != 0 and sel_obj_at != 0 and sel_loc != 0:
            var arr = Pointer(to=fn_msg).unsafe_bitcast[Msg0Fn]()[unsafe_offset=0](touches_set, sel_all)
            if arr != 0:
                var n_touches = Int(Pointer(to=fn_msg).unsafe_bitcast[Msg0Fn]()[unsafe_offset=0](arr, sel_count))
                var cap = min(16, max(0, n_touches))
                for idx in range(cap):
                    var touch = Pointer(to=fn_msg).unsafe_bitcast[Msg1IntFn]()[unsafe_offset=0](arr, sel_obj_at, idx)
                    if touch == 0:
                        continue
                    var pt = Pointer(to=fn_msg).unsafe_bitcast[Msg1PtFn]()[unsafe_offset=0](touch, sel_loc, self_obj)
                    var t_phase = ui_phase
                    if sel_phase != 0:
                        var raw_phase = Int(Pointer(to=fn_msg).unsafe_bitcast[Msg0Fn]()[unsafe_offset=0](touch, sel_phase))
                        if raw_phase >= UI_TOUCH_PHASE_BEGAN and raw_phase <= UI_TOUCH_PHASE_CANCELLED:
                            t_phase = raw_phase
                    var eff_force = Float32(1.0)
                    if sel_force != 0:
                        var f_val = Pointer(to=fn_msg).unsafe_bitcast[Msg0F64Fn]()[unsafe_offset=0](touch, sel_force)
                        if f_val > Float64(0.0):
                            eff_force = Float32(f_val)
                    var eff_radius = Float32(16.0)
                    if sel_radius != 0:
                        var r_val = Pointer(to=fn_msg).unsafe_bitcast[Msg0F64Fn]()[unsafe_offset=0](touch, sel_radius)
                        if r_val > Float64(0.0):
                            eff_radius = Float32(r_val) * scale
                    var tid = Int(touch & UInt64(0x7FFFFFFF))
                    _ib_push_touch(tid, t_phase, Float32(pt.x) * scale, Float32(pt.y) * scale, eff_force, eff_radius)
                return
    var tid = Int(touches_set & UInt64(0x7FFFFFFF))
    _ib_push_touch(tid, ui_phase, Float32(0.0), Float32(0.0), Float32(1.0), Float32(16.0))


def _ios_imp_touches_began(self_obj: UInt64, cmd: Int, touches: UInt64, event: UInt64) abi("C"):
    _ = cmd
    _ = event
    _ios_imp_touches_phase(self_obj, touches, UI_TOUCH_PHASE_BEGAN)


def _ios_imp_touches_moved(self_obj: UInt64, cmd: Int, touches: UInt64, event: UInt64) abi("C"):
    _ = cmd
    _ = event
    _ios_imp_touches_phase(self_obj, touches, UI_TOUCH_PHASE_MOVED)


def _ios_imp_touches_ended(self_obj: UInt64, cmd: Int, touches: UInt64, event: UInt64) abi("C"):
    _ = cmd
    _ = event
    _ios_imp_touches_phase(self_obj, touches, UI_TOUCH_PHASE_ENDED)


def _ios_imp_touches_cancelled(self_obj: UInt64, cmd: Int, touches: UInt64, event: UInt64) abi("C"):
    _ = cmd
    _ = event
    _ios_imp_touches_phase(self_obj, touches, UI_TOUCH_PHASE_CANCELLED)


def _ios_fn_addr[F: AnyType](f: F) -> Int:
    return Pointer(to=f).unsafe_bitcast[Int]()[unsafe_offset=0]


@fieldwise_init
struct IosPendingTouch(Copyable, ImplicitlyCopyable, Movable):
    """Queued iOS `UITouch` sample (from UIKit responder or host test harness)."""
    var touch_id: Int
    var phase: Int
    var x: Float32
    var y: Float32
    var force: Float32
    var major_radius: Float32


def ui_touch_phase_to_flint(ui_phase: Int) -> Int:
    """Maps UIKit `UITouchPhase` to Flint `TOUCH_PHASE_*`."""
    if ui_phase == UI_TOUCH_PHASE_BEGAN:
        return TOUCH_PHASE_BEGAN
    if ui_phase == UI_TOUCH_PHASE_MOVED or ui_phase == UI_TOUCH_PHASE_STATIONARY:
        return TOUCH_PHASE_MOVED
    if ui_phase == UI_TOUCH_PHASE_ENDED:
        return TOUCH_PHASE_ENDED
    if ui_phase == UI_TOUCH_PHASE_CANCELLED:
        return TOUCH_PHASE_CANCELLED
    return TOUCH_PHASE_MOVED


struct IosWindow(WindowBackend):
    """Pure-Mojo iOS `UIApplication` + `CADisplayLink` + `CAMetalLayer` + `CMMotionManager` + `VK_EXT_metal_surface` backend."""
    var objc_lib: Int
    var uikit_lib: Int
    var quartz_lib: Int
    var coremotion_lib: Int
    var fn_get_class: Int
    var fn_sel_reg: Int
    var fn_msg_send: Int
    var fn_msg_send_stret: Int
    var fn_alloc_class_pair: Int
    var fn_reg_class_pair: Int
    var fn_class_add_method: Int
    var fn_object_get_class: Int
    var app_delegate_cls: UInt64
    var app_delegate_instance: UInt64
    var metal_view_cls: UInt64
    var ui_view_controller: UInt64
    var objc_responders_registered: Bool
    var notification_observers_registered: Bool
    var display_link_ticks: Int
    var keyboard_inset_from_notification: Bool
    var audio_interrupted: Bool
    var audio_interruption_count: Int
    var contract: IosPlatformContract
    var ui_application: UInt64
    var ui_screen: UInt64
    var ca_display_link: UInt64
    var cm_motion_manager: UInt64
    var preferred_fps: Int
    var max_display_fps: Int
    var promotion_enabled: Bool
    var frame_rate_range: CAFrameRateRange
    var vkb_responder_transitions: Int
    var pending_text_bytes: List[UInt8]
    var pending_delete_backwards: Int
    var width: Int
    var height: Int
    var backing_scale: Float32
    var scale_factor: Float32
    var swapchain_recreate_needed: Bool
    var resize_event_count: Int
    var game_controllers: AppleGameControllerHub
    var close_requested: Bool
    var paused: Bool
    var focused: Bool
    var initialized: Bool
    var gpu_swapchain: UInt64
    var safe_insets: SafeAreaInsets
    var thermal_state: ThermalPowerState
    var vkb: VirtualKeyboardConfig
    var clipboard_text: String
    var last_error: String
    var lifecycle_queue: List[LifecycleEvent]
    var pending_touches: List[IosPendingTouch]
    var last_accel_x: Float32
    var last_accel_y: Float32
    var last_accel_z: Float32
    var last_gyro_x: Float32
    var last_gyro_y: Float32
    var last_gyro_z: Float32
    var imu_dirty: Bool
    var imu_timestamp_ns: Int64
    var frames_presented: Int
    var pasteboard_get_count: Int
    var pasteboard_set_count: Int

    def __init__(out self):
        self.objc_lib = 0
        self.uikit_lib = 0
        self.quartz_lib = 0
        self.coremotion_lib = 0
        self.fn_get_class = 0
        self.fn_sel_reg = 0
        self.fn_msg_send = 0
        self.fn_msg_send_stret = 0
        self.fn_alloc_class_pair = 0
        self.fn_reg_class_pair = 0
        self.fn_class_add_method = 0
        self.fn_object_get_class = 0
        self.app_delegate_cls = 0
        self.app_delegate_instance = 0
        self.metal_view_cls = 0
        self.ui_view_controller = 0
        self.objc_responders_registered = False
        self.notification_observers_registered = False
        self.display_link_ticks = 0
        self.keyboard_inset_from_notification = False
        self.audio_interrupted = False
        self.audio_interruption_count = 0
        self.contract = IosPlatformContract()
        self.ui_application = 0
        self.ui_screen = 0
        self.ca_display_link = 0
        self.cm_motion_manager = 0
        self.preferred_fps = 60
        self.max_display_fps = 120
        self.promotion_enabled = False
        self.frame_rate_range = CAFrameRateRange.fixed_60()
        self.vkb_responder_transitions = 0
        self.pending_text_bytes = List[UInt8]()
        self.pending_delete_backwards = 0
        self.width = 1179
        self.height = 2556
        self.backing_scale = Float32(3.0)
        self.scale_factor = Float32(3.0)
        self.swapchain_recreate_needed = False
        self.resize_event_count = 0
        self.game_controllers = AppleGameControllerHub()
        self.close_requested = False
        self.paused = False
        self.focused = True
        self.initialized = False
        self.gpu_swapchain = 0
        self.safe_insets = SafeAreaInsets(59.0, 34.0, 0.0, 0.0)
        self.thermal_state = ThermalPowerState()
        self.vkb = VirtualKeyboardConfig()
        self.clipboard_text = ""
        self.last_error = ""
        self.lifecycle_queue = List[LifecycleEvent]()
        self.pending_touches = List[IosPendingTouch]()
        self.last_accel_x = 0.0
        self.last_accel_y = 0.0
        self.last_accel_z = -9.81
        self.last_gyro_x = 0.0
        self.last_gyro_y = 0.0
        self.last_gyro_z = 0.0
        self.imu_dirty = False
        self.imu_timestamp_ns = 0
        self.frames_presented = 0
        self.pasteboard_get_count = 0
        self.pasteboard_set_count = 0

    def __moveinit__(out self, deinit existing: Self):
        self.objc_lib = existing.objc_lib
        self.uikit_lib = existing.uikit_lib
        self.quartz_lib = existing.quartz_lib
        self.coremotion_lib = existing.coremotion_lib
        self.fn_get_class = existing.fn_get_class
        self.fn_sel_reg = existing.fn_sel_reg
        self.fn_msg_send = existing.fn_msg_send
        self.fn_msg_send_stret = existing.fn_msg_send_stret
        self.fn_alloc_class_pair = existing.fn_alloc_class_pair
        self.fn_reg_class_pair = existing.fn_reg_class_pair
        self.fn_class_add_method = existing.fn_class_add_method
        self.fn_object_get_class = existing.fn_object_get_class
        self.app_delegate_cls = existing.app_delegate_cls
        self.app_delegate_instance = existing.app_delegate_instance
        self.metal_view_cls = existing.metal_view_cls
        self.ui_view_controller = existing.ui_view_controller
        self.objc_responders_registered = existing.objc_responders_registered
        self.notification_observers_registered = existing.notification_observers_registered
        self.display_link_ticks = existing.display_link_ticks
        self.keyboard_inset_from_notification = existing.keyboard_inset_from_notification
        self.audio_interrupted = existing.audio_interrupted
        self.audio_interruption_count = existing.audio_interruption_count
        self.contract = existing.contract^
        self.ui_application = existing.ui_application
        self.ui_screen = existing.ui_screen
        self.ca_display_link = existing.ca_display_link
        self.cm_motion_manager = existing.cm_motion_manager
        self.preferred_fps = existing.preferred_fps
        self.max_display_fps = existing.max_display_fps
        self.promotion_enabled = existing.promotion_enabled
        self.frame_rate_range = existing.frame_rate_range
        self.vkb_responder_transitions = existing.vkb_responder_transitions
        self.pending_text_bytes = existing.pending_text_bytes^
        self.pending_delete_backwards = existing.pending_delete_backwards
        self.width = existing.width
        self.height = existing.height
        self.backing_scale = existing.backing_scale
        self.scale_factor = existing.scale_factor
        self.swapchain_recreate_needed = existing.swapchain_recreate_needed
        self.resize_event_count = existing.resize_event_count
        self.game_controllers = existing.game_controllers^
        self.close_requested = existing.close_requested
        self.paused = existing.paused
        self.focused = existing.focused
        self.initialized = existing.initialized
        self.gpu_swapchain = existing.gpu_swapchain
        self.safe_insets = existing.safe_insets
        self.thermal_state = existing.thermal_state
        self.vkb = existing.vkb
        self.clipboard_text = existing.clipboard_text^
        self.last_error = existing.last_error^
        self.lifecycle_queue = existing.lifecycle_queue^
        self.pending_touches = existing.pending_touches^
        self.last_accel_x = existing.last_accel_x
        self.last_accel_y = existing.last_accel_y
        self.last_accel_z = existing.last_accel_z
        self.last_gyro_x = existing.last_gyro_x
        self.last_gyro_y = existing.last_gyro_y
        self.last_gyro_z = existing.last_gyro_z
        self.imu_dirty = existing.imu_dirty
        self.imu_timestamp_ns = existing.imu_timestamp_ns
        self.frames_presented = existing.frames_presented
        self.pasteboard_get_count = existing.pasteboard_get_count
        self.pasteboard_set_count = existing.pasteboard_set_count
        existing.objc_lib = 0
        existing.uikit_lib = 0
        existing.quartz_lib = 0
        existing.coremotion_lib = 0
        existing.ca_display_link = 0
        existing.app_delegate_instance = 0
        existing.cm_motion_manager = 0
        existing.gpu_swapchain = 0

    def __deinit__(deinit self):
        self.shutdown()

    def _sel(self, name: String) -> Int:
        if self.fn_sel_reg == 0:
            return 0
        var owned = name
        comptime SelFn = def(Int) thin abi("C") -> Int
        return Pointer(to=self.fn_sel_reg).unsafe_bitcast[SelFn]()[unsafe_offset=0](
            Int(owned.as_c_string_span().ptr())
        )

    def _cls(self, name: String) -> UInt64:
        if self.fn_get_class == 0:
            return UInt64(0)
        var owned = name
        comptime ClsFn = def(Int) thin abi("C") -> UInt64
        return Pointer(to=self.fn_get_class).unsafe_bitcast[ClsFn]()[unsafe_offset=0](
            Int(owned.as_c_string_span().ptr())
        )

    def _msg0(self, target: UInt64, sel_name: String) -> UInt64:
        if self.fn_msg_send == 0 or target == 0:
            return UInt64(0)
        var sel = self._sel(sel_name)
        if sel == 0:
            return UInt64(0)
        comptime Msg0Fn = def(UInt64, Int) thin abi("C") -> UInt64
        return Pointer(to=self.fn_msg_send).unsafe_bitcast[Msg0Fn]()[unsafe_offset=0](target, sel)

    def _msg1_int(self, target: UInt64, sel_name: String, arg0: Int) -> UInt64:
        if self.fn_msg_send == 0 or target == 0:
            return UInt64(0)
        var sel = self._sel(sel_name)
        if sel == 0:
            return UInt64(0)
        comptime Msg1Fn = def(UInt64, Int, Int) thin abi("C") -> UInt64
        return Pointer(to=self.fn_msg_send).unsafe_bitcast[Msg1Fn]()[unsafe_offset=0](target, sel, arg0)

    def _msg0_f64(self, target: UInt64, sel_name: String) -> Float64:
        if self.fn_msg_send == 0 or target == 0:
            return Float64(0.0)
        var sel = self._sel(sel_name)
        if sel == 0:
            return Float64(0.0)
        comptime Msg0F64Fn = def(UInt64, Int) thin abi("C") -> Float64
        return Pointer(to=self.fn_msg_send).unsafe_bitcast[Msg0F64Fn]()[unsafe_offset=0](target, sel)

    def _msg0_f32(self, target: UInt64, sel_name: String) -> Float32:
        if self.fn_msg_send == 0 or target == 0:
            return Float32(0.0)
        var sel = self._sel(sel_name)
        if sel == 0:
            return Float32(0.0)
        comptime Msg0F32Fn = def(UInt64, Int) thin abi("C") -> Float32
        return Pointer(to=self.fn_msg_send).unsafe_bitcast[Msg0F32Fn]()[unsafe_offset=0](target, sel)

    def _msg1_u64(self, target: UInt64, sel_name: String, arg0: UInt64) -> UInt64:
        if self.fn_msg_send == 0 or target == 0:
            return UInt64(0)
        var sel = self._sel(sel_name)
        if sel == 0:
            return UInt64(0)
        comptime Msg1U64Fn = def(UInt64, Int, UInt64) thin abi("C") -> UInt64
        return Pointer(to=self.fn_msg_send).unsafe_bitcast[Msg1U64Fn]()[unsafe_offset=0](target, sel, arg0)

    def _msg2_u64_int(self, target: UInt64, sel_name: String, arg0: UInt64, arg1: Int) -> UInt64:
        if self.fn_msg_send == 0 or target == 0:
            return UInt64(0)
        var sel = self._sel(sel_name)
        if sel == 0:
            return UInt64(0)
        comptime Msg2Fn = def(UInt64, Int, UInt64, Int) thin abi("C") -> UInt64
        return Pointer(to=self.fn_msg_send).unsafe_bitcast[Msg2Fn]()[unsafe_offset=0](target, sel, arg0, arg1)

    def _msg2_u64_u64(self, target: UInt64, sel_name: String, arg0: UInt64, arg1: UInt64) -> UInt64:
        if self.fn_msg_send == 0 or target == 0:
            return UInt64(0)
        var sel = self._sel(sel_name)
        if sel == 0:
            return UInt64(0)
        comptime Msg2U64Fn = def(UInt64, Int, UInt64, UInt64) thin abi("C") -> UInt64
        return Pointer(to=self.fn_msg_send).unsafe_bitcast[Msg2U64Fn]()[unsafe_offset=0](target, sel, arg0, arg1)

    def _msg4_add_observer(
        self,
        center: UInt64,
        observer: UInt64,
        sel_cb: Int,
        notif_name: UInt64,
        obj: UInt64,
    ):
        if self.fn_msg_send == 0 or center == 0 or observer == 0 or sel_cb == 0 or notif_name == 0:
            return
        var sel = self._sel("addObserver:selector:name:object:")
        if sel == 0:
            return
        comptime AddObsFn = def(UInt64, Int, UInt64, Int, UInt64, UInt64) thin abi("C") -> None
        Pointer(to=self.fn_msg_send).unsafe_bitcast[AddObsFn]()[unsafe_offset=0](
            center, sel, observer, sel_cb, notif_name, obj
        )

    def _nsstring(self, text: String) -> UInt64:
        var ns_cls = self._cls("NSString")
        if ns_cls == 0:
            return UInt64(0)
        var owned = text
        var res = self._msg1_int(ns_cls, "stringWithUTF8String:", Int(owned.as_c_string_span().ptr()))
        _ = owned.byte_length()
        return res

    def _msg1_f64(self, target: UInt64, sel_name: String, arg0: Float64):
        if self.fn_msg_send == 0 or target == 0:
            return
        var sel = self._sel(sel_name)
        if sel == 0:
            return
        comptime Msg1F64Fn = def(UInt64, Int, Float64) thin abi("C") -> None
        Pointer(to=self.fn_msg_send).unsafe_bitcast[Msg1F64Fn]()[unsafe_offset=0](target, sel, arg0)

    def _msg1_cgrect(self, target: UInt64, sel_name: String, rect: CGRect) -> UInt64:
        if self.fn_msg_send == 0 or target == 0:
            return UInt64(0)
        var sel = self._sel(sel_name)
        if sel == 0:
            return UInt64(0)
        comptime Msg1RectFn = def(UInt64, Int, CGRect) thin abi("C") -> UInt64
        return Pointer(to=self.fn_msg_send).unsafe_bitcast[Msg1RectFn]()[unsafe_offset=0](target, sel, rect)

    def _msg1_framerate_range(self, target: UInt64, sel_name: String, rng: CAFrameRateRange):
        if self.fn_msg_send == 0 or target == 0:
            return
        var sel = self._sel(sel_name)
        if sel == 0:
            return
        comptime Msg1RangeFn = def(UInt64, Int, CAFrameRateRange) thin abi("C") -> None
        Pointer(to=self.fn_msg_send).unsafe_bitcast[Msg1RangeFn]()[unsafe_offset=0](target, sel, rng)

    def _msg0_cgrect(self, target: UInt64, sel_name: String) -> CGRect:
        if self.fn_msg_send == 0 or target == 0:
            return CGRect(0.0, 0.0, 0.0, 0.0)
        var sel = self._sel(sel_name)
        if sel == 0:
            return CGRect(0.0, 0.0, 0.0, 0.0)
        comptime if CompilationTarget.is_x86():
            if self.fn_msg_send_stret != 0:
                var out = CGRect(0.0, 0.0, 0.0, 0.0)
                comptime StretRectFn = def(Int, UInt64, Int) thin abi("C") -> None
                Pointer(to=self.fn_msg_send_stret).unsafe_bitcast[StretRectFn]()[unsafe_offset=0](
                    Int(Pointer(to=out)), target, sel
                )
                return out
            return CGRect(0.0, 0.0, 0.0, 0.0)
        else:
            comptime RectFn = def(UInt64, Int) thin abi("C") -> CGRect
            return Pointer(to=self.fn_msg_send).unsafe_bitcast[RectFn]()[unsafe_offset=0](target, sel)

    def _msg0_uiedgeinsets(self, target: UInt64, sel_name: String) -> UIEdgeInsets:
        if self.fn_msg_send == 0 or target == 0:
            return UIEdgeInsets(0.0, 0.0, 0.0, 0.0)
        var sel = self._sel(sel_name)
        if sel == 0:
            return UIEdgeInsets(0.0, 0.0, 0.0, 0.0)
        comptime if CompilationTarget.is_x86():
            if self.fn_msg_send_stret != 0:
                var out = UIEdgeInsets(0.0, 0.0, 0.0, 0.0)
                comptime StretInsFn = def(Int, UInt64, Int) thin abi("C") -> None
                Pointer(to=self.fn_msg_send_stret).unsafe_bitcast[StretInsFn]()[unsafe_offset=0](
                    Int(Pointer(to=out)), target, sel
                )
                return out
            return UIEdgeInsets(0.0, 0.0, 0.0, 0.0)
        else:
            comptime InsFn = def(UInt64, Int) thin abi("C") -> UIEdgeInsets
            return Pointer(to=self.fn_msg_send).unsafe_bitcast[InsFn]()[unsafe_offset=0](target, sel)

    def _load_ios_frameworks(mut self) -> Bool:
        if self.objc_lib != 0:
            return True
        # Load Darwin ObjC & UIKit frameworks dynamically without a macOS-only compile gate
        # so real iOS / iOS Simulator / Mac Catalyst / macOS Darwin targets all resolve cleanly (#032).
        self.objc_lib = dl_open("/usr/lib/libobjc.A.dylib")
        if self.objc_lib == 0:
            return False
        self.fn_get_class = dl_sym(self.objc_lib, "objc_getClass")
        self.fn_sel_reg = dl_sym(self.objc_lib, "sel_registerName")
        self.fn_msg_send = dl_sym(self.objc_lib, "objc_msgSend")
        self.fn_msg_send_stret = dl_sym(self.objc_lib, "objc_msgSend_stret")
        self.fn_alloc_class_pair = dl_sym(self.objc_lib, "objc_allocateClassPair")
        self.fn_reg_class_pair = dl_sym(self.objc_lib, "objc_registerClassPair")
        self.fn_class_add_method = dl_sym(self.objc_lib, "class_addMethod")
        self.fn_object_get_class = dl_sym(self.objc_lib, "object_getClass")
        self.uikit_lib = dl_open("/System/Library/Frameworks/UIKit.framework/UIKit")
        self.quartz_lib = dl_open("/System/Library/Frameworks/QuartzCore.framework/QuartzCore")
        self.coremotion_lib = dl_open("/System/Library/Frameworks/CoreMotion.framework/CoreMotion")
        var metal_cls = self._cls("CAMetalLayer")
        ios_bridge_bind_objc_runtime(
            self.fn_sel_reg,
            self.fn_msg_send,
            self.fn_msg_send_stret,
            self.backing_scale,
            metal_cls,
        )
        return self.fn_msg_send != 0 and self.uikit_lib != 0

    def _msg0_cmvec3(self, target: UInt64, sel_name: String) -> CMVec3:
        """Invokes an ObjC getter returning 3xFloat64 (`CMAcceleration` / `CMRotationRate`)."""
        if self.fn_msg_send == 0 or target == 0:
            return CMVec3(0.0, 0.0, 0.0)
        var sel = self._sel(sel_name)
        if sel == 0:
            return CMVec3(0.0, 0.0, 0.0)
        comptime if CompilationTarget.is_x86():
            if self.fn_msg_send_stret != 0:
                var out = CMVec3(0.0, 0.0, 0.0)
                comptime StretFn = def(Int, UInt64, Int) thin abi("C") -> None
                Pointer(to=self.fn_msg_send_stret).unsafe_bitcast[StretFn]()[unsafe_offset=0](
                    Int(Pointer(to=out)), target, sel
                )
                return out
            return CMVec3(0.0, 0.0, 0.0)
        else:
            comptime Vec3Fn = def(UInt64, Int) thin abi("C") -> CMVec3
            return Pointer(to=self.fn_msg_send).unsafe_bitcast[Vec3Fn]()[unsafe_offset=0](target, sel)

    def _add_objc_method(self, cls: UInt64, sel_name: String, imp_addr: Int, types: String) -> Bool:
        if cls == 0 or self.fn_class_add_method == 0 or imp_addr == 0:
            return False
        var sel = self._sel(sel_name)
        if sel == 0:
            return False
        var t_owned = types
        comptime AddMethodFn = def(UInt64, Int, Int, Int) thin abi("C") -> UInt8
        return Pointer(to=self.fn_class_add_method).unsafe_bitcast[AddMethodFn]()[unsafe_offset=0](
            cls, sel, imp_addr, Int(t_owned.as_c_string_span().ptr())
        ) != UInt8(0)

    def register_objc_responders(mut self) -> Bool:
        """Registers `FlintIosAppDelegate` (`UIApplicationDelegate`) and `FlintIosMetalView` (`UIView`)
        classes dynamically via `objc_allocateClassPair` + `class_addMethod` + `objc_registerClassPair`."""
        if self.objc_responders_registered:
            return True
        if self.fn_alloc_class_pair == 0 or self.fn_reg_class_pair == 0 or self.fn_class_add_method == 0:
            return False
        comptime AllocPairFn = def(UInt64, Int, Int) thin abi("C") -> UInt64
        comptime RegPairFn = def(UInt64) thin abi("C") -> None

        var existing_del = self._cls("FlintIosAppDelegate")
        if existing_del != 0:
            self.app_delegate_cls = existing_del
        else:
            var ns_obj = self._cls("NSObject")
            if ns_obj != 0:
                var del_name = String("FlintIosAppDelegate")
                var cls = Pointer(to=self.fn_alloc_class_pair).unsafe_bitcast[AllocPairFn]()[unsafe_offset=0](
                    ns_obj, Int(del_name.as_c_string_span().ptr()), 0
                )
                if cls != 0:
                    _ = self._add_objc_method(
                        cls,
                        "application:didFinishLaunchingWithOptions:",
                        _ios_fn_addr(_ios_imp_app_did_finish_launching),
                        "B@:@@",
                    )
                    _ = self._add_objc_method(cls, "applicationWillResignActive:", _ios_fn_addr(_ios_imp_app_will_resign_active), "v@:@")
                    _ = self._add_objc_method(cls, "applicationDidBecomeActive:", _ios_fn_addr(_ios_imp_app_did_become_active), "v@:@")
                    _ = self._add_objc_method(cls, "applicationDidEnterBackground:", _ios_fn_addr(_ios_imp_app_did_enter_background), "v@:@")
                    _ = self._add_objc_method(cls, "applicationWillEnterForeground:", _ios_fn_addr(_ios_imp_app_will_enter_foreground), "v@:@")
                    _ = self._add_objc_method(cls, "applicationDidReceiveMemoryWarning:", _ios_fn_addr(_ios_imp_app_memory_warning), "v@:@")
                    _ = self._add_objc_method(cls, "applicationWillTerminate:", _ios_fn_addr(_ios_imp_app_will_terminate), "v@:@")
                    _ = self._add_objc_method(cls, "onDisplayLink:", _ios_fn_addr(_ios_imp_display_link_tick), "v@:@")
                    _ = self._add_objc_method(cls, "onKeyboardWillChangeFrame:", _ios_fn_addr(_ios_imp_keyboard_will_change_frame), "v@:@")
                    _ = self._add_objc_method(cls, "onAudioSessionInterruption:", _ios_fn_addr(_ios_imp_audio_session_interruption), "v@:@")
                    Pointer(to=self.fn_reg_class_pair).unsafe_bitcast[RegPairFn]()[unsafe_offset=0](cls)
                    self.app_delegate_cls = cls

        var existing_view = self._cls("FlintIosMetalView")
        if existing_view != 0:
            self.metal_view_cls = existing_view
        else:
            var ui_view = self._cls("UIView")
            if ui_view != 0:
                var view_name = String("FlintIosMetalView")
                var vcls = Pointer(to=self.fn_alloc_class_pair).unsafe_bitcast[AllocPairFn]()[unsafe_offset=0](
                    ui_view, Int(view_name.as_c_string_span().ptr()), 0
                )
                if vcls != 0:
                    _ = self._add_objc_method(vcls, "touchesBegan:withEvent:", _ios_fn_addr(_ios_imp_touches_began), "v@:@@")
                    _ = self._add_objc_method(vcls, "touchesMoved:withEvent:", _ios_fn_addr(_ios_imp_touches_moved), "v@:@@")
                    _ = self._add_objc_method(vcls, "touchesEnded:withEvent:", _ios_fn_addr(_ios_imp_touches_ended), "v@:@@")
                    _ = self._add_objc_method(vcls, "touchesCancelled:withEvent:", _ios_fn_addr(_ios_imp_touches_cancelled), "v@:@@")
                    # UIKeyInput / UITextInputTraits soft-keyboard responder hooks
                    _ = self._add_objc_method(vcls, "canBecomeFirstResponder", _ios_fn_addr(_ios_imp_can_become_first_responder), "B@:")
                    _ = self._add_objc_method(vcls, "hasText", _ios_fn_addr(_ios_imp_has_text), "B@:")
                    _ = self._add_objc_method(vcls, "insertText:", _ios_fn_addr(_ios_imp_insert_text), "v@:@")
                    _ = self._add_objc_method(vcls, "deleteBackward", _ios_fn_addr(_ios_imp_delete_backward), "v@:")
                    _ = self._add_objc_method(vcls, "keyboardType", _ios_fn_addr(_ios_imp_keyboard_type), "q@:")
                    _ = self._add_objc_method(vcls, "isSecureTextEntry", _ios_fn_addr(_ios_imp_is_secure_text_entry), "B@:")
                    if self.fn_object_get_class != 0:
                        comptime ObjGetClsFn = def(UInt64) thin abi("C") -> UInt64
                        var metaclass = Pointer(to=self.fn_object_get_class).unsafe_bitcast[ObjGetClsFn]()[unsafe_offset=0](vcls)
                        if metaclass != 0:
                            var metal_cls = self._cls("CAMetalLayer")
                            if metal_cls != 0:
                                _ib_store(_IB_METAL_LAYER_CLS, Int64(metal_cls))
                            _ = self._add_objc_method(metaclass, "layerClass", _ios_fn_addr(_ios_imp_metal_view_layer_class), "#@:")
                    Pointer(to=self.fn_reg_class_pair).unsafe_bitcast[RegPairFn]()[unsafe_offset=0](vcls)
                    self.metal_view_cls = vcls

        self.objc_responders_registered = self.app_delegate_cls != 0 or self.metal_view_cls != 0
        return self.objc_responders_registered

    def poll_coremotion(mut self) -> Bool:
        """Polls `CMMotionManager.accelerometerData` and `.gyroData` directly through `objc_msgSend`."""
        if self.cm_motion_manager == 0 or self.fn_msg_send == 0:
            return False
        var got_any = False
        var acc_data = self._msg0(self.cm_motion_manager, "accelerometerData")
        if acc_data != 0:
            var acc = self._msg0_cmvec3(acc_data, "acceleration")
            # CoreMotion reports acceleration in g; convert to m/s^2 for Flint ImuState.
            self.last_accel_x = Float32(acc.x * 9.80665)
            self.last_accel_y = Float32(acc.y * 9.80665)
            self.last_accel_z = Float32(acc.z * 9.80665)
            var ts = self._msg0_f64(acc_data, "timestamp")
            if ts > Float64(0.0):
                self.imu_timestamp_ns = Int64(ts * 1_000_000_000.0)
            self.imu_dirty = True
            got_any = True
        var gyro_data = self._msg0(self.cm_motion_manager, "gyroData")
        if gyro_data != 0:
            var rot = self._msg0_cmvec3(gyro_data, "rotationRate")
            self.last_gyro_x = Float32(rot.x)
            self.last_gyro_y = Float32(rot.y)
            self.last_gyro_z = Float32(rot.z)
            var ts = self._msg0_f64(gyro_data, "timestamp")
            if ts > Float64(0.0):
                self.imu_timestamp_ns = Int64(ts * 1_000_000_000.0)
            self.imu_dirty = True
            got_any = True
        return got_any

    def sync_objc_responder_bridge(mut self):
        """Drains lifecycle & touch events queued by ObjC `UIApplicationDelegate` / `UIView` responders."""
        var lwr = Int(_ib_load(_IB_LIFECYCLE_WR))
        var lrd = Int(_ib_load(_IB_LIFECYCLE_RD))
        if lwr - lrd > _IB_LIFECYCLE_RING_CAP:
            lrd = lwr - _IB_LIFECYCLE_RING_CAP
        while lrd < lwr:
            var packed = _ib_load(_IB_LIFECYCLE_RING_BASE + (lrd % _IB_LIFECYCLE_RING_CAP))
            var kind = Int(packed & Int64(0xFFFFFFFF))
            var reason = Int((packed >> Int64(32)) & Int64(0xFFFFFFFF))
            if kind > 0:
                self.push_lifecycle_event(kind, self.width, self.height, reason)
            lrd += 1
        _ib_store(_IB_LIFECYCLE_RD, Int64(lrd))

        var twr = Int(_ib_load(_IB_TOUCH_WR))
        var trd = Int(_ib_load(_IB_TOUCH_RD))
        if twr - trd > _IB_TOUCH_RING_CAP:
            trd = twr - _IB_TOUCH_RING_CAP
        while trd < twr:
            var slot = _IB_TOUCH_RING_BASE + (trd % _IB_TOUCH_RING_CAP) * 6
            var tid = Int(_ib_load(slot + 0))
            var phase = Int(_ib_load(slot + 1))
            var xb = UInt32(_ib_load(slot + 2))
            var yb = UInt32(_ib_load(slot + 3))
            var fb = UInt32(_ib_load(slot + 4))
            var rb = UInt32(_ib_load(slot + 5))
            var x = Pointer(to=xb).unsafe_bitcast[Float32]()[unsafe_offset=0]
            var y = Pointer(to=yb).unsafe_bitcast[Float32]()[unsafe_offset=0]
            var f = Pointer(to=fb).unsafe_bitcast[Float32]()[unsafe_offset=0]
            var r = Pointer(to=rb).unsafe_bitcast[Float32]()[unsafe_offset=0]
            self.inject_ui_touch(tid, phase, x, y, f, r)
            trd += 1
        _ib_store(_IB_TOUCH_RD, Int64(trd))

        var kwr = Int(_ib_load(_IB_KEY_TEXT_WR))
        var krd = Int(_ib_load(_IB_KEY_TEXT_RD))
        if kwr - krd > _IB_KEY_RING_CAP:
            krd = kwr - _IB_KEY_RING_CAP
        while krd < kwr:
            var b = UInt8(_ib_load(_IB_KEY_RING_BASE + (krd % _IB_KEY_RING_CAP)) & Int64(0xFF))
            self.pending_text_bytes.append(b)
            krd += 1
        _ib_store(_IB_KEY_TEXT_RD, Int64(krd))
        var dels = Int(_ib_load(_IB_KEY_DELETE_COUNT))
        if dels > 0:
            self.pending_delete_backwards += dels
            _ib_store(_IB_KEY_DELETE_COUNT, Int64(0))
        self.display_link_ticks = Int(_ib_load(_IB_DISPLAY_LINK_TICKS))
        var host_layer = UInt64(_ib_load(_IB_METAL_LAYER_PTR))
        if host_layer != 0 and self.contract.ca_metal_layer_ptr == 0:
            self.contract.ca_metal_layer_ptr = host_layer
        if _ib_load(_IB_DRAWABLE_DIRTY) != Int64(0):
            _ib_store(_IB_DRAWABLE_DIRTY, Int64(0))
            var dw = Int(_ib_load(_IB_DRAWABLE_W))
            var dh = Int(_ib_load(_IB_DRAWABLE_H))
            var sc_milli = Int(_ib_load(_IB_BACKING_SCALE_X1000))
            var sc = max(Float32(1.0), min(Float32(4.0), Float32(sc_milli) / Float32(1000.0))) if sc_milli >= 1000 else self.backing_scale
            if dw > 0 and dh > 0:
                if dw != self.width or dh != self.height or abs(sc - self.backing_scale) > Float32(1.0e-3):
                    self.width = dw
                    self.height = dh
                    self.backing_scale = sc
                    self.scale_factor = sc
                    self.contract.backing_scale = sc
                    self.swapchain_recreate_needed = True
                    self.resize_event_count += 1
        if _ib_load(_IB_KB_FRAME_NOTIFIED) != Int64(0):
            var kb_h_px = Float32(_ib_load(_IB_KB_HEIGHT_PX_X1000)) / Float32(1000.0)
            var kb_vis = _ib_load(_IB_VKB_VISIBLE) != Int64(0) and kb_h_px > Float32(0.0)
            self.vkb.visible = kb_vis
            self.vkb.inset_height_px = kb_h_px if kb_vis else Float32(0.0)
            self.keyboard_inset_from_notification = True
        self.audio_interrupted = _ib_load(_IB_AUDIO_INTERRUPTED) != Int64(0)
        self.audio_interruption_count = Int(_ib_load(_IB_AUDIO_INTERRUPT_COUNT))

    def on_keyboard_frame_change(
        mut self,
        kb_y_pt: Float32,
        kb_height_pt: Float32,
        screen_height_pt: Float32 = Float32(0.0),
    ):
        """Applies a `UIKeyboardWillChangeFrameNotification` frame update (in UIKit points) to `self.vkb` (#032)."""
        var scale = max(Float32(1.0), self.backing_scale)
        var scr_h = screen_height_pt if screen_height_pt > Float32(0.0) else (Float32(self.height) / scale)
        var overlap_pt = max(Float32(0.0), min(kb_height_pt, scr_h - kb_y_pt))
        var inset_px = overlap_pt * scale
        var vis = inset_px > Float32(0.5)
        self.vkb.visible = vis
        self.vkb.inset_height_px = inset_px if vis else Float32(0.0)
        self.keyboard_inset_from_notification = True
        ios_record_keyboard_frame_px(self.vkb.inset_height_px, vis)

    def on_audio_session_interruption(mut self, interruption_type: Int, should_resume: Bool = True):
        """Handles an `AVAudioSessionInterruptionNotification` begin/end event deterministically (#032)."""
        self.audio_interruption_count += 1
        _ib_store(_IB_AUDIO_INTERRUPT_COUNT, Int64(self.audio_interruption_count))
        if interruption_type == AV_AUDIO_INTERRUPTION_BEGAN:
            self.audio_interrupted = True
            _ib_store(_IB_AUDIO_INTERRUPTED, Int64(1))
            _ = set_audio_session_active(False)
            self.push_lifecycle_event(
                LIFECYCLE_AUDIO_INTERRUPTION, self.width, self.height, AUDIO_INTERRUPTION_BEGAN
            )
        else:
            self.audio_interrupted = False
            _ib_store(_IB_AUDIO_INTERRUPTED, Int64(0))
            var flag = AUDIO_INTERRUPTION_ENDED if should_resume else AUDIO_INTERRUPTION_ENDED_NO_RESUME
            if should_resume:
                _ = set_audio_session_active(True)
            self.push_lifecycle_event(LIFECYCLE_AUDIO_INTERRUPTION, self.width, self.height, flag)

    def bind_uikit_surface(
        mut self,
        ui_window_ptr: UInt64,
        ui_view_ptr: UInt64,
        ca_metal_layer_ptr: UInt64,
        width: Int = 0,
        height: Int = 0,
        backing_scale: Float32 = 3.0,
    ):
        """Binds an existing UIKit `UIWindow`/`UIView`/`CAMetalLayer` host (e.g. from `UIApplicationDelegate`)."""
        var prev_w = self.width
        var prev_h = self.height
        var prev_s = self.backing_scale
        self.contract.ui_window_ptr = ui_window_ptr
        self.contract.ui_view_ptr = ui_view_ptr
        self.contract.ca_metal_layer_ptr = ca_metal_layer_ptr
        self.backing_scale = max(Float32(1.0), min(Float32(4.0), backing_scale))
        self.scale_factor = self.backing_scale
        self.contract.backing_scale = self.backing_scale
        if width > 0:
            self.width = width
        if height > 0:
            self.height = height
        if self.initialized and (
            self.width != prev_w
            or self.height != prev_h
            or abs(self.backing_scale - prev_s) > Float32(1.0e-3)
        ):
            self.swapchain_recreate_needed = True
            self.resize_event_count += 1
        if ca_metal_layer_ptr != 0:
            self.push_lifecycle_event(LIFECYCLE_SURFACE_RESTORED, self.width, self.height)

    def on_bounds_or_scale_changed(
        mut self,
        width_pt: Float64,
        height_pt: Float64,
        new_scale: Float32 = 0.0,
    ) -> Bool:
        """Applies a `UIWindow`/`UIView`/`CAMetalLayer` orientation/resize or `contentScaleFactor`
        change, updating `width`/`height`/`scale_factor` and flagging `swapchain_recreate_needed` (#032)."""
        if width_pt <= Float64(0.0) or height_pt <= Float64(0.0):
            return False
        var eff_scale = (
            max(Float32(1.0), min(Float32(4.0), new_scale))
            if new_scale >= Float32(1.0)
            else max(Float32(1.0), min(Float32(4.0), self.backing_scale))
        )
        var new_w = max(16, Int(width_pt * Float64(eff_scale) + Float64(0.5)))
        var new_h = max(16, Int(height_pt * Float64(eff_scale) + Float64(0.5)))
        if (
            new_w == self.width
            and new_h == self.height
            and abs(eff_scale - self.backing_scale) <= Float32(1.0e-3)
        ):
            return False
        self.width = new_w
        self.height = new_h
        self.backing_scale = eff_scale
        self.scale_factor = eff_scale
        self.contract.backing_scale = eff_scale
        if self.contract.ca_metal_layer_ptr != 0 and self.fn_msg_send != 0:
            self._msg1_f64(self.contract.ca_metal_layer_ptr, "setContentsScale:", Float64(eff_scale))
            var sel_ds = self._sel("setDrawableSize:")
            if sel_ds != 0:
                comptime SetSizeFn = def(UInt64, Int, CocoaSize) thin abi("C") -> None
                Pointer(to=self.fn_msg_send).unsafe_bitcast[SetSizeFn]()[unsafe_offset=0](
                    self.contract.ca_metal_layer_ptr,
                    sel_ds,
                    CocoaSize(Float64(new_w), Float64(new_h)),
                )
        self.swapchain_recreate_needed = True
        self.resize_event_count += 1
        self.push_lifecycle_event(LIFECYCLE_SURFACE_RESTORED, self.width, self.height, 1)
        return True

    def sync_drawable_bounds(mut self) -> Bool:
        """Checks live `UIWindow`/`UIView`/`CAMetalLayer` bounds & `contentScaleFactor` changes (#032)."""
        if self.fn_msg_send == 0 or self.uikit_lib == 0:
            return self.swapchain_recreate_needed
        var scale = Float32(self.backing_scale)
        var target = (
            self.contract.ui_view_ptr
            if self.contract.ui_view_ptr != 0
            else self.contract.ui_window_ptr
        )
        if target != 0:
            var csf = self._msg0_f64(target, "contentScaleFactor")
            if csf >= Float64(1.0) and csf <= Float64(4.0):
                scale = Float32(csf)
        elif self.contract.ca_metal_layer_ptr != 0:
            var cs = self._msg0_f64(self.contract.ca_metal_layer_ptr, "contentsScale")
            if cs >= Float64(1.0) and cs <= Float64(4.0):
                scale = Float32(cs)
        var bounds_target = (
            self.contract.ca_metal_layer_ptr
            if self.contract.ca_metal_layer_ptr != 0
            else target
        )
        if bounds_target != 0:
            var rect = self._msg0_cgrect(bounds_target, "bounds")
            if rect.width >= Float64(16.0) and rect.height >= Float64(16.0):
                _ = self.on_bounds_or_scale_changed(rect.width, rect.height, scale)
        return self.swapchain_recreate_needed

    def consume_swapchain_recreate(mut self) -> Bool:
        """Checks `UIWindow`/`CAMetalLayer` bounds & `contentScaleFactor` changes, updates
        `width`/`height`/`scale_factor`, and returns True once when MoltenVK swapchain recreation
        is required (#032)."""
        _ = self.sync_drawable_bounds()
        var needed = self.swapchain_recreate_needed
        self.swapchain_recreate_needed = False
        return needed

    def set_gamepad_rumble(
        mut self,
        low: Float32,
        high: Float32,
        duration_ms: Int = 150,
        slot: Int = 0,
    ) -> Bool:
        """Dispatches per-slot dual-motor rumble to an iOS `GCController` via `CoreHaptics` (#035)."""
        return self.game_controllers.set_rumble(low, high, duration_ms, slot)

    def stop_gamepad_rumble(mut self, slot: Int = 0):
        """Cleanly stops & tears down the per-slot `CHHapticEngine` handle for `slot` (#035)."""
        self.game_controllers.stop_and_release_slot_engine(slot)

    def gamepad_haptic_engine(self, slot: Int = 0) -> UInt64:
        """Returns the active per-slot `CHHapticEngine` handle (`slot_engines[slot]`, #035)."""
        return self.game_controllers.slot_engine(slot)

    def gamepad_vendor_id(self, slot: Int = 0) -> UInt16:
        """Returns the USB vendor ID for the controller in `slot` (#035)."""
        return self.game_controllers.slot_vendor_id(slot)

    def gamepad_product_name(self, slot: Int = 0) -> String:
        """Returns the product/vendor name for the controller in `slot` (#035)."""
        return self.game_controllers.slot_product_name(slot)

    def set_preferred_fps(mut self, fps: Int):
        """Updates `CADisplayLink.preferredFramesPerSecond` and `preferredFrameRateRange`."""
        var clamped = max(15, min(self.max_display_fps, fps))
        self.preferred_fps = clamped
        self.frame_rate_range = CAFrameRateRange(
            Float32(min(60, clamped)),
            Float32(clamped),
            Float32(clamped),
        ).clamped(Float32(self.max_display_fps))
        self.promotion_enabled = self.frame_rate_range.maximum > Float32(60.0)
        if self.ca_display_link != 0:
            self._apply_display_link_pacing()

    def _apply_display_link_pacing(self):
        if self.ca_display_link == 0 or self.fn_msg_send == 0:
            return
        var sel_range = self._sel("setPreferredFrameRateRange:")
        if sel_range != 0:
            var responds = self._msg1_int(self.ca_display_link, "respondsToSelector:", sel_range)
            if responds != 0:
                self._msg1_framerate_range(self.ca_display_link, "setPreferredFrameRateRange:", self.frame_rate_range)
                return
        _ = self._msg1_int(self.ca_display_link, "setPreferredFramesPerSecond:", self.preferred_fps)

    def set_preferred_frame_rate_range(
        mut self,
        min_fps: Float32 = Float32(60.0),
        max_fps: Float32 = Float32(120.0),
        preferred_fps: Float32 = Float32(120.0),
    ) -> CAFrameRateRange:
        """Sets `CADisplayLink.preferredFrameRateRange` (60-120 Hz ProMotion) clamped to display capability."""
        var rng = CAFrameRateRange(min_fps, max_fps, preferred_fps).clamped(Float32(self.max_display_fps))
        self.frame_rate_range = rng
        self.preferred_fps = Int(rng.preferred + Float32(0.5))
        self.promotion_enabled = rng.maximum > Float32(60.0)
        if self.ca_display_link != 0:
            self._apply_display_link_pacing()
        return rng

    def configure_promotion_pacing(
        mut self,
        enable_promotion: Bool = True,
        min_fps: Float32 = Float32(60.0),
        max_fps: Float32 = Float32(120.0),
    ) -> CAFrameRateRange:
        """Configures thermal-aware ProMotion 60-120 Hz frame pacing on `CADisplayLink`."""
        var target_max = max_fps if (enable_promotion and self.max_display_fps >= 120) else Float32(60.0)
        if self.thermal_state.should_throttle():
            var cap = self.thermal_state.suggested_fps(Int(target_max))
            var throttled = CAFrameRateRange.thermal_throttled(cap)
            return self.set_preferred_frame_rate_range(throttled.minimum, throttled.maximum, throttled.preferred)
        var target_min = min(min_fps, target_max)
        return self.set_preferred_frame_rate_range(target_min, target_max, target_max)

    def target_frame_interval_ms(self) -> Float32:
        """Returns the target frame interval in milliseconds for the active `CAFrameRateRange`."""
        var pref = max(Float32(15.0), self.frame_rate_range.preferred)
        return Float32(1000.0) / pref

    def attach_display_link(mut self, display_link_ptr: UInt64) -> Bool:
        """Attaches a `CADisplayLink` handle and immediately pushes the active `preferredFrameRateRange`."""
        self.ca_display_link = display_link_ptr
        if display_link_ptr == 0:
            return False
        self._apply_display_link_pacing()
        return True

    def inject_text_commit(mut self, text: String):
        """Queues UTF-8 text delivered by UIKit `UIKeyInput.insertText:` for draining into `InputState` (#032)."""
        for b in text.as_bytes():
            self.pending_text_bytes.append(b)

    def drain_text_input(mut self) -> String:
        """Drains UTF-8 text delivered by UIKit `UIKeyInput.insertText:` since the last call."""
        self.sync_objc_responder_bridge()
        if len(self.pending_text_bytes) == 0:
            return String()
        var out = String(unsafe_from_utf8=self.pending_text_bytes)
        self.pending_text_bytes.clear()
        return out^

    def drain_delete_backward_count(mut self) -> Int:
        """Drains the number of `UIKeyInput.deleteBackward` events queued since the last call."""
        self.sync_objc_responder_bridge()
        var cnt = self.pending_delete_backwards
        self.pending_delete_backwards = 0
        return cnt

    def push_lifecycle_event(mut self, kind: Int, width: Int = 0, height: Int = 0, reason_code: Int = 0):
        var ts = Int64(get_time() * 1_000_000_000.0)
        self.lifecycle_queue.append(LifecycleEvent(kind, ts, width, height, reason_code))
        if kind == LIFECYCLE_PAUSE:
            self.paused = True
            self.focused = False
        elif kind == LIFECYCLE_RESUME:
            self.paused = False
            self.focused = True
        elif kind == LIFECYCLE_SURFACE_LOST:
            self.gpu_swapchain = 0
        elif kind == LIFECYCLE_AUDIO_INTERRUPTION:
            if reason_code == AUDIO_INTERRUPTION_BEGAN:
                self.audio_interrupted = True
                self.paused = True
            else:
                self.audio_interrupted = False
                self.paused = False
        elif kind == LIFECYCLE_TERMINATE:
            self.close_requested = True

    def on_will_resign_active(mut self):
        self.push_lifecycle_event(LIFECYCLE_PAUSE, self.width, self.height)

    def on_did_become_active(mut self):
        self.push_lifecycle_event(LIFECYCLE_RESUME, self.width, self.height)

    def on_did_enter_background(mut self):
        self.push_lifecycle_event(LIFECYCLE_SURFACE_LOST, 0, 0)

    def on_will_enter_foreground(mut self):
        self.push_lifecycle_event(LIFECYCLE_SURFACE_RESTORED, self.width, self.height)

    def on_did_receive_memory_warning(mut self):
        self.push_lifecycle_event(LIFECYCLE_LOW_MEMORY, self.width, self.height, 1)

    def on_will_terminate(mut self):
        self.push_lifecycle_event(LIFECYCLE_TERMINATE, 0, 0)

    def set_safe_area_insets(mut self, top: Float32, bottom: Float32, left: Float32, right: Float32):
        self.safe_insets = SafeAreaInsets(top, bottom, left, right).clamped()

    def set_thermal_power_state(mut self, state: ThermalPowerState):
        self.thermal_state = state

    def inject_ui_touch(
        mut self,
        touch_id: Int,
        ui_phase: Int,
        x: Float32,
        y: Float32,
        force: Float32 = 1.0,
        major_radius: Float32 = 16.0,
    ):
        """Queues a `UITouch` event (converted from `UITouchPhase` to Flint `TOUCH_PHASE_*`)."""
        self.pending_touches.append(
            IosPendingTouch(touch_id, ui_touch_phase_to_flint(ui_phase), x, y, force, major_radius)
        )

    def inject_coremotion_sample(
        mut self,
        gx: Float32,
        gy: Float32,
        gz: Float32,
        ax: Float32,
        ay: Float32,
        az: Float32,
        timestamp_ns: Int64 = 0,
    ):
        """Stages a CoreMotion `CMDeviceMotion` / `CMAccelerometerData` + `CMGyroData` sample."""
        self.last_gyro_x = gx
        self.last_gyro_y = gy
        self.last_gyro_z = gz
        self.last_accel_x = ax
        self.last_accel_y = ay
        self.last_accel_z = az
        self.imu_timestamp_ns = timestamp_ns
        self.imu_dirty = True

    def refresh_thermal_and_battery(mut self):
        """Polls `NSProcessInfo.thermalState` / `lowPowerModeEnabled` and `UIDevice.batteryLevel` on iOS."""
        if self.fn_msg_send == 0 or self.uikit_lib == 0:
            return
        var pi_cls = self._cls("NSProcessInfo")
        if pi_cls != 0:
            var pi = self._msg0(pi_cls, "processInfo")
            if pi != 0:
                var ts = Int(self._msg0(pi, "thermalState"))
                if ts <= 0:
                    self.thermal_state.thermal_state = THERMAL_NOMINAL
                elif ts == 1:
                    self.thermal_state.thermal_state = THERMAL_FAIR
                elif ts == 2:
                    self.thermal_state.thermal_state = THERMAL_SERIOUS
                else:
                    self.thermal_state.thermal_state = THERMAL_CRITICAL
                self.thermal_state.low_power_mode = self._msg0(pi, "isLowPowerModeEnabled") != 0
        var dev_cls = self._cls("UIDevice")
        if dev_cls != 0:
            var dev = self._msg0(dev_cls, "currentDevice")
            if dev != 0:
                _ = self._msg1_int(dev, "setBatteryMonitoringEnabled:", 1)
                var lvl = self._msg0_f32(dev, "batteryLevel")
                if lvl >= Float32(0.0):
                    self.thermal_state.battery_percent = max(Float32(0.0), min(Float32(100.0), lvl * Float32(100.0)))
                var bstate = Int(self._msg0(dev, "batteryState"))
                if bstate == UI_BATTERY_STATE_CHARGING:
                    self.thermal_state.power_source = POWER_SOURCE_CHARGING
                elif bstate == UI_BATTERY_STATE_FULL:
                    self.thermal_state.power_source = POWER_SOURCE_AC
                elif bstate == UI_BATTERY_STATE_UNPLUGGED:
                    self.thermal_state.power_source = POWER_SOURCE_BATTERY

    def save_directory(self, app_id: String = "com.flint.app") -> String:
        return sandboxed_save_directory(TARGET_OS_IOS, app_id, self.contract.documents_save_path)

    def active(self) -> Bool:
        return self.initialized and not self.close_requested

    def presents_on_gpu(self) -> Bool:
        return self.gpu_swapchain != 0

    def refresh_safe_area_insets(mut self) -> Bool:
        """Queries `UIView.safeAreaInsets` (falling back to `UIWindow.safeAreaInsets`) into `self.safe_insets`."""
        if self.fn_msg_send == 0 or self.uikit_lib == 0:
            return False
        var target = self.contract.ui_view_ptr if self.contract.ui_view_ptr != 0 else self.contract.ui_window_ptr
        if target == 0:
            return False
        var insets = self._msg0_uiedgeinsets(target, "safeAreaInsets")
        var scale = max(Float32(1.0), self.backing_scale)
        self.set_safe_area_insets(
            Float32(insets.top) * scale,
            Float32(insets.bottom) * scale,
            Float32(insets.left) * scale,
            Float32(insets.right) * scale,
        )
        return True

    def initialize(mut self, width: Int, height: Int) -> Bool:
        """Initializes UIKit (`UIApplication`/`UIScreen`/`UIWindow`/`FlintIosMetalView`/`CAMetalLayer`),
        `UIView.safeAreaInsets`, `CADisplayLink`, `AVAudioSession`, and `CMMotionManager`."""
        self.width = max(16, width)
        self.height = max(16, height)
        self.close_requested = False
        self.initialized = True
        if self._load_ios_frameworks():
            var app_cls = self._cls("UIApplication")
            if app_cls != 0:
                self.ui_application = self._msg0(app_cls, "sharedApplication")
            var bounds = CGRect(
                0.0,
                0.0,
                Float64(self.width) / Float64(max(Float32(1.0), self.backing_scale)),
                Float64(self.height) / Float64(max(Float32(1.0), self.backing_scale)),
            )
            var scr_cls = self._cls("UIScreen")
            if scr_cls != 0:
                self.ui_screen = self._msg0(scr_cls, "mainScreen")
                if self.ui_screen != 0:
                    var scale = self._msg0_f64(self.ui_screen, "nativeScale")
                    if scale >= Float64(1.0) and scale <= Float64(4.0):
                        self.backing_scale = Float32(scale)
                        self.scale_factor = self.backing_scale
                        self.contract.backing_scale = self.backing_scale
                        ios_bridge_bind_objc_runtime(
                            self.fn_sel_reg,
                            self.fn_msg_send,
                            self.fn_msg_send_stret,
                            self.backing_scale,
                            self._cls("CAMetalLayer"),
                        )
                    var scr_bounds = self._msg0_cgrect(self.ui_screen, "bounds")
                    if scr_bounds.width >= 16.0 and scr_bounds.height >= 16.0:
                        bounds = scr_bounds
                        self.width = max(16, Int(scr_bounds.width * Float64(self.backing_scale) + 0.5))
                        self.height = max(16, Int(scr_bounds.height * Float64(self.backing_scale) + 0.5))
                    var scr_max_fps = Int(self._msg0(self.ui_screen, "maximumFramesPerSecond"))
                    if scr_max_fps >= 30 and scr_max_fps <= 120:
                        self.max_display_fps = scr_max_fps
                        _ = self.configure_promotion_pacing(scr_max_fps >= 120)
            _ = self.register_objc_responders()
            if self.contract.ui_window_ptr == 0:
                var win_cls = self._cls("UIWindow")
                if win_cls != 0:
                    var win_alloc = self._msg0(win_cls, "alloc")
                    if win_alloc != 0:
                        self.contract.ui_window_ptr = self._msg1_cgrect(win_alloc, "initWithFrame:", bounds)
            if self.contract.ui_view_ptr == 0:
                var view_cls = self.metal_view_cls if self.metal_view_cls != 0 else self._cls("UIView")
                if view_cls != 0:
                    var view_alloc = self._msg0(view_cls, "alloc")
                    if view_alloc != 0:
                        self.contract.ui_view_ptr = self._msg1_cgrect(view_alloc, "initWithFrame:", bounds)
            if self.contract.ui_view_ptr != 0:
                _ = self._msg1_int(self.contract.ui_view_ptr, "setMultipleTouchEnabled:", 1)
                self._msg1_f64(self.contract.ui_view_ptr, "setContentScaleFactor:", Float64(self.backing_scale))
                if self.contract.ca_metal_layer_ptr == 0:
                    self.contract.ca_metal_layer_ptr = self._msg0(self.contract.ui_view_ptr, "layer")
            if self.contract.ca_metal_layer_ptr == 0:
                var layer_cls = self._cls("CAMetalLayer")
                if layer_cls != 0:
                    self.contract.ca_metal_layer_ptr = self._msg0(layer_cls, "layer")
            if self.contract.ca_metal_layer_ptr != 0:
                self._msg1_f64(self.contract.ca_metal_layer_ptr, "setContentsScale:", Float64(self.backing_scale))
            if self.contract.ui_window_ptr != 0 and self.contract.ui_view_ptr != 0:
                var vc_cls = self._cls("UIViewController")
                if vc_cls != 0:
                    var vc_alloc = self._msg0(vc_cls, "alloc")
                    if vc_alloc != 0:
                        self.ui_view_controller = self._msg0(vc_alloc, "init")
                        if self.ui_view_controller != 0:
                            _ = self._msg1_u64(self.ui_view_controller, "setView:", self.contract.ui_view_ptr)
                            _ = self._msg1_u64(self.contract.ui_window_ptr, "setRootViewController:", self.ui_view_controller)
                else:
                    _ = self._msg1_u64(self.contract.ui_window_ptr, "addSubview:", self.contract.ui_view_ptr)
                _ = self._msg0(self.contract.ui_window_ptr, "makeKeyAndVisible")
            _ = self.refresh_safe_area_insets()
            var mm_cls = self._cls("CMMotionManager")
            if mm_cls != 0:
                var mm_alloc = self._msg0(mm_cls, "alloc")
                if mm_alloc != 0:
                    self.cm_motion_manager = self._msg0(mm_alloc, "init")
                    if self.cm_motion_manager != 0:
                        _ = self._msg0(self.cm_motion_manager, "startAccelerometerUpdates")
                        _ = self._msg0(self.cm_motion_manager, "startGyroUpdates")
            _ = configure_ios_audio_session()
            _ = set_audio_session_active(True)
            if self.app_delegate_instance == 0 and self.app_delegate_cls != 0:
                var del_alloc = self._msg0(self.app_delegate_cls, "alloc")
                if del_alloc != 0:
                    self.app_delegate_instance = self._msg0(del_alloc, "init")
            # Instantiate CADisplayLink bound to FlintIosAppDelegate.onDisplayLink: on NSRunLoop (#032).
            if self.ca_display_link == 0:
                var dl_cls = self._cls("CADisplayLink")
                var dl_target = (
                    self.app_delegate_instance
                    if self.app_delegate_instance != 0
                    else self.contract.ui_view_ptr
                )
                var sel_tick = self._sel("onDisplayLink:")
                if dl_cls != 0 and dl_target != 0 and sel_tick != 0:
                    var link = self._msg2_u64_int(
                        dl_cls, "displayLinkWithTarget:selector:", dl_target, sel_tick
                    )
                    if link != 0:
                        _ = self.attach_display_link(link)
                        var rl_cls = self._cls("NSRunLoop")
                        var main_rl = self._msg0(rl_cls, "mainRunLoop") if rl_cls != 0 else UInt64(0)
                        var common_mode = self._nsstring("kCFRunLoopCommonModes")
                        if main_rl != 0 and common_mode != 0:
                            _ = self._msg2_u64_u64(link, "addToRunLoop:forMode:", main_rl, common_mode)
            # Register UIKeyboardWillChangeFrameNotification & AVAudioSessionInterruptionNotification observers (#032).
            if self.app_delegate_instance != 0 and not self.notification_observers_registered:
                var nc_cls = self._cls("NSNotificationCenter")
                var center = self._msg0(nc_cls, "defaultCenter") if nc_cls != 0 else UInt64(0)
                if center != 0:
                    var kb_notif_name = self._nsstring("UIKeyboardWillChangeFrameNotification")
                    var sel_kb = self._sel("onKeyboardWillChangeFrame:")
                    if kb_notif_name != 0 and sel_kb != 0:
                        self._msg4_add_observer(
                            center, self.app_delegate_instance, sel_kb, kb_notif_name, UInt64(0)
                        )
                    var aud_notif_name = self._nsstring("AVAudioSessionInterruptionNotification")
                    var sel_aud = self._sel("onAudioSessionInterruption:")
                    if aud_notif_name != 0 and sel_aud != 0:
                        self._msg4_add_observer(
                            center, self.app_delegate_instance, sel_aud, aud_notif_name, UInt64(0)
                        )
                    self.notification_observers_registered = True
            self.refresh_thermal_and_battery()
            _ = self.game_controllers.initialize()
        return True

    def poll_events(mut self, mut input: InputState):
        if self.uikit_lib != 0:
            if not self.objc_responders_registered:
                _ = self.register_objc_responders()
            _ = self.sync_drawable_bounds()
            _ = self.refresh_safe_area_insets()
            _ = self.poll_coremotion()
            self.refresh_thermal_and_battery()
            # Apply thermal FPS cap to CADisplayLink (ProMotion range-aware) if attached.
            if self.thermal_state.should_throttle():
                _ = self.configure_promotion_pacing(self.promotion_enabled)
        _ = self.game_controllers.poll(input)
        self.sync_objc_responder_bridge()

        if len(self.pending_text_bytes) > 0:
            var txt = String(unsafe_from_utf8=self.pending_text_bytes)
            self.pending_text_bytes.clear()
            if txt.byte_length() > 0:
                input.push_text_utf8(txt)
                input.ime_commit += txt
        if self.pending_delete_backwards > 0:
            input.ime_delete_before += self.pending_delete_backwards
            input.set_key(259, True)  # KEY_BACKSPACE
            self.pending_delete_backwards = 0

        for i in range(len(self.pending_touches)):
            var te = self.pending_touches[i]
            if te.phase == TOUCH_PHASE_BEGAN:
                _ = input.touch_begin(te.touch_id, te.x, te.y, te.force, te.major_radius)
            elif te.phase == TOUCH_PHASE_MOVED:
                if not input.touch_move(te.touch_id, te.x, te.y, te.force, te.major_radius):
                    _ = input.touch_begin(te.touch_id, te.x, te.y, te.force, te.major_radius)
            elif te.phase == TOUCH_PHASE_ENDED:
                _ = input.touch_end(te.touch_id, cancelled=False)
            elif te.phase == TOUCH_PHASE_CANCELLED:
                _ = input.touch_end(te.touch_id, cancelled=True)
        self.pending_touches.clear()

        if self.imu_dirty:
            input.set_imu_sample(
                self.last_gyro_x,
                self.last_gyro_y,
                self.last_gyro_z,
                self.last_accel_x,
                self.last_accel_y,
                self.last_accel_z,
                self.imu_timestamp_ns,
            )
            self.imu_dirty = False

    def attach_vulkan(
        mut self,
        mut vk: VulkanGpu,
        width: Int = 0,
        height: Int = 0,
        prefer_mailbox: Bool = True,
        prefer_hdr10: Bool = False,
    ) -> SwapchainHandle:
        """Attaches iOS `CAMetalLayer` to MoltenVK via `VK_EXT_metal_surface` (`vkCreateMetalSurfaceEXT`)."""
        if not self.contract.validate_surface_ready() or vk.device == 0 or not vk.has_swapchain:
            self.last_error = "iOS CAMetalLayer or MoltenVK device unavailable"
            return SwapchainHandle()
        var sw = width if width > 0 else self.width
        var sh = height if height > 0 else self.height
        var sc = vk.attach_macos_surface(
            self.contract.ca_metal_layer_ptr,
            width=sw,
            height=sh,
            prefer_mailbox=prefer_mailbox,
            prefer_hdr10=prefer_hdr10,
        )
        self.gpu_swapchain = UInt64(sc.vk_swapchain)
        if sc.vk_swapchain != 0:
            self.width = sc.width
            self.height = sc.height
            self.swapchain_recreate_needed = False
        else:
            self.last_error = vk.error
        return sc^

    def detach_vulkan(mut self, mut vk: VulkanGpu) -> Bool:
        vk.close_swapchain()
        self.gpu_swapchain = 0
        return self.active()

    def present_argb(mut self, pixels: List[UInt32], width: Int, height: Int):
        if self.gpu_swapchain != 0 or width <= 0 or height <= 0 or len(pixels) < width * height:
            return
        self.frames_presented += 1

    def toggle_fullscreen(mut self):
        """iOS apps are always fullscreen within their window scene."""
        pass

    def should_close(self) -> Bool:
        return self.close_requested

    def framebuffer_size(self) -> Tuple[Int, Int]:
        return (max(1, self.width), max(1, self.height))

    def content_scale(self) -> Float32:
        return self.backing_scale

    def clipboard_get(mut self) -> String:
        """Reads UTF-8 text from UIKit `UIPasteboard.generalPasteboard.string` via ObjC `objc_msgSend`,
        falling back to cached `self.clipboard_text` when running off-iOS (#032)."""
        if self.fn_msg_send != 0 and self.fn_get_class != 0:
            var pb_cls = self._cls("UIPasteboard")
            if pb_cls != 0:
                var pb = self._msg0(pb_cls, "generalPasteboard")
                if pb != 0:
                    var ns_str = self._msg0(pb, "string")
                    if ns_str != 0:
                        var cstr_addr = Int(self._msg0(ns_str, "UTF8String"))
                        if cstr_addr != 0:
                            var out = List[UInt8]()
                            var p = Pointer[UInt8, origin=ImmutAnyOrigin](unsafe_from_address=cstr_addr)
                            for i in range(65536):
                                var b = p[unsafe_offset=i]
                                if b == UInt8(0):
                                    break
                                out.append(b)
                            self.clipboard_text = String(unsafe_from_utf8=out)
                            self.pasteboard_get_count += 1
        return self.clipboard_text

    def clipboard_set(mut self, text: String):
        """Writes UTF-8 text to UIKit `UIPasteboard.generalPasteboard.setString:` via ObjC `objc_msgSend`
        and updates the local fallback cache (#032)."""
        self.clipboard_text = text
        if self.fn_msg_send != 0 and self.fn_get_class != 0:
            var pb_cls = self._cls("UIPasteboard")
            if pb_cls != 0:
                var pb = self._msg0(pb_cls, "generalPasteboard")
                if pb != 0:
                    var ns_txt = self._nsstring(text)
                    if ns_txt != 0:
                        _ = self._msg1_u64(pb, "setString:", ns_txt)
                        self.pasteboard_set_count += 1

    def get_clipboard(mut self) -> String:
        """Convenience alias for `clipboard_get()` (`UIPasteboard` bridge, #032)."""
        return self.clipboard_get()

    def set_clipboard(mut self, text: String):
        """Convenience alias for `clipboard_set()` (`UIPasteboard` bridge, #032)."""
        self.clipboard_set(text)

    def poll_lifecycle_event(mut self) -> LifecycleEvent:
        if len(self.lifecycle_queue) == 0:
            return LifecycleEvent()
        var ev = self.lifecycle_queue[0]
        var next_q = List[LifecycleEvent](capacity=max(0, len(self.lifecycle_queue) - 1))
        for i in range(1, len(self.lifecycle_queue)):
            next_q.append(self.lifecycle_queue[i])
        self.lifecycle_queue = next_q^
        return ev

    def safe_area_insets(self) -> SafeAreaInsets:
        return self.safe_insets

    def thermal_power_state(self) -> ThermalPowerState:
        return self.thermal_state

    def set_virtual_keyboard(mut self, visible: Bool, input_type: Int = VKB_TYPE_TEXT):
        self.vkb.visible = visible
        self.vkb.input_type = input_type
        self.vkb.secure_entry = input_type == VKB_TYPE_PASSWORD
        if not visible:
            self.vkb.inset_height_px = Float32(0.0)
            _ib_store(_IB_KB_HEIGHT_PX_X1000, Int64(0))
        elif _ib_load(_IB_KB_FRAME_NOTIFIED) != Int64(0):
            # Live height delivered by UIKeyboardWillChangeFrameNotification (zero hardcoded ratio stub, #032).
            self.vkb.inset_height_px = Float32(_ib_load(_IB_KB_HEIGHT_PX_X1000)) / Float32(1000.0)
            self.keyboard_inset_from_notification = True
        _ib_store(_IB_VKB_VISIBLE, Int64(1 if visible else 0))
        _ib_store(_IB_VKB_KEYBOARD_TYPE, Int64(input_type))
        if self.contract.ui_view_ptr != 0 and self.fn_msg_send != 0:
            if visible:
                _ = self._msg0(self.contract.ui_view_ptr, "becomeFirstResponder")
            else:
                _ = self._msg0(self.contract.ui_view_ptr, "resignFirstResponder")
            self.vkb_responder_transitions += 1

    def virtual_keyboard_visible(self) -> Bool:
        return self.vkb.visible

    def shutdown(mut self):
        self.game_controllers.shutdown()
        if self.notification_observers_registered and self.app_delegate_instance != 0:
            var nc_cls = self._cls("NSNotificationCenter")
            var center = self._msg0(nc_cls, "defaultCenter") if nc_cls != 0 else UInt64(0)
            if center != 0:
                _ = self._msg1_u64(center, "removeObserver:", self.app_delegate_instance)
            self.notification_observers_registered = False
        if self.ca_display_link != 0:
            _ = self._msg0(self.ca_display_link, "invalidate")
            self.ca_display_link = 0
        if self.app_delegate_instance != 0:
            _ = self._msg0(self.app_delegate_instance, "release")
            self.app_delegate_instance = 0
        if self.cm_motion_manager != 0:
            _ = self._msg0(self.cm_motion_manager, "stopAccelerometerUpdates")
            _ = self._msg0(self.cm_motion_manager, "stopGyroUpdates")
            _ = self._msg0(self.cm_motion_manager, "release")
            self.cm_motion_manager = 0
        if self.coremotion_lib != 0:
            _ = dl_close(self.coremotion_lib)
            self.coremotion_lib = 0
        if self.quartz_lib != 0:
            _ = dl_close(self.quartz_lib)
            self.quartz_lib = 0
        if self.uikit_lib != 0:
            _ = dl_close(self.uikit_lib)
            self.uikit_lib = 0
        if self.objc_lib != 0:
            _ = dl_close(self.objc_lib)
            self.objc_lib = 0
        self.gpu_swapchain = 0
        self.initialized = False


def run_ios_application_main(
    argc: Int32 = Int32(0),
    argv_ptr: Int = 0,
    main_entry_fn: Int = 0,
    user_ctx: Int = 0,
    delegate_class_name: String = "FlintIosAppDelegate",
) -> Int32:
    """Pure-Mojo iOS `UIApplicationMain` / `FlintIosAppDelegate` ObjC runtime bootstrap (#032).

    Registers `main_entry_fn` (when non-zero) via `register_ios_main_entry`, dynamically registers
    the `FlintIosAppDelegate` & `FlintIosMetalView` Objective-C classes, and enters UIKit's
    `UIApplicationMain(argc, argv, nil, @"FlintIosAppDelegate")` when `UIKit.framework` is
    available. On non-iOS host harnesses without UIKit, executes the `didFinishLaunching`
    trampoline deterministically when an entry callback is registered (or returns `-1` if none).
    """
    if main_entry_fn != 0:
        register_ios_main_entry(main_entry_fn, user_ctx)
    _ib_store(_IB_APP_MAIN_CALLED, _ib_load(_IB_APP_MAIN_CALLED) + Int64(1))

    var bootstrap_win = IosWindow()
    if bootstrap_win._load_ios_frameworks():
        _ = bootstrap_win.register_objc_responders()
        var fn_ui_app_main = dl_sym(bootstrap_win.uikit_lib, "UIApplicationMain")
        if fn_ui_app_main != 0:
            var ns_del_name = bootstrap_win._nsstring(delegate_class_name)
            comptime UiAppMainFn = def(Int32, Int, UInt64, UInt64) thin abi("C") -> Int32
            var rc = Pointer(to=fn_ui_app_main).unsafe_bitcast[UiAppMainFn]()[unsafe_offset=0](
                argc, argv_ptr, UInt64(0), ns_del_name
            )
            bootstrap_win.shutdown()
            return rc
    bootstrap_win.shutdown()

    if ios_main_entry_ptr() != 0:
        _ = _ios_imp_app_did_finish_launching(UInt64(0), 0, UInt64(0), UInt64(0))
        return Int32(0)
    return Int32(-1)
