"""Pure-Mojo Android NDK window, input, asset, sensor, and Vulkan WSI backend (`android_window.mojo`).

Zero C/C++ wrapper libraries: talks directly to Android NDK shared libraries (`libandroid.so`)
via `dl_open` / `dl_sym` and Vulkan `VK_KHR_android_surface` (`vkCreateAndroidSurfaceKHR`) via
`VulkanGpu.instance_call`:
  - `ANativeActivity` / `ANativeWindow` geometry, buffer lock/post fallback, and surface lifecycle
  - `ALooper` non-blocking event polling (`ALooper_prepare` / `ALooper_pollOnce`)
  - `AInputQueue` / `AMotionEvent` / `AKeyEvent` multi-touch (`TouchPoint`) and Android keycode mapping
  - `AAssetManager` APK asset streaming (`read_asset_bytes`)
  - `ASensorManager` / `ASensorEventQueue` 6-DOF accelerometer + gyroscope (`ImuState`)
  - `SafeAreaInsets`, `ThermalPowerState`, `VirtualKeyboardConfig`, and `LifecycleEvent` delivery
"""
from std.ffi import external_call, _Global
from std.atomic import Atomic, Ordering
from std.math import isfinite, max, min
from std.sys.info import CompilationTarget
from flint.platform.dynlib import dl_close, dl_open, dl_sym
from flint.platform.input import (
    InputState,
    MAX_PADS,
    PAD_A,
    PAD_AXIS_DPAD_X,
    PAD_AXIS_DPAD_Y,
    PAD_AXIS_LEFT_X,
    PAD_AXIS_LEFT_Y,
    PAD_AXIS_LT,
    PAD_AXIS_RIGHT_X,
    PAD_AXIS_RIGHT_Y,
    PAD_AXIS_RT,
    PAD_B,
    PAD_BACK,
    PAD_DOWN,
    PAD_GUIDE,
    PAD_LB,
    PAD_LEFT,
    PAD_LEFT_STICK,
    PAD_LT,
    PAD_RB,
    PAD_RIGHT,
    PAD_RIGHT_STICK,
    PAD_RT,
    PAD_START,
    PAD_UP,
    PAD_X,
    PAD_Y,
    TOUCH_PHASE_BEGAN,
    TOUCH_PHASE_CANCELLED,
    TOUCH_PHASE_ENDED,
    TOUCH_PHASE_MOVED,
    VENDOR_ID_NINTENDO,
    VENDOR_ID_SONY,
)
from flint.platform.os import (
    AndroidPlatformContract,
    TARGET_OS_ANDROID,
    VK_STRUCTURE_TYPE_ANDROID_SURFACE_CREATE_INFO_KHR,
    current_target_os,
    get_time,
    os_join_thread,
    os_spawn_thread,
    os_virtual_alloc,
    read_bytes,
    read_stream,
    sandboxed_save_directory,
)
from flint.platform.traits import (
    AUDIO_INTERRUPTION_BEGAN,
    AUDIO_INTERRUPTION_ENDED,
    AUDIO_INTERRUPTION_ENDED_NO_RESUME,
    LIFECYCLE_AUDIO_INTERRUPTION,
    LIFECYCLE_LOW_MEMORY,
    LIFECYCLE_NONE,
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
    VKB_TYPE_TEXT,
    VirtualKeyboardConfig,
    WindowBackend,
)
from flint.platform.vulkan import (
    SwapchainHandle,
    VulkanGpu,
    call4,
    get32,
    get64,
    put32,
    put64,
)

# Android NDK constants (`android/input.h`, `android/looper.h`, `android/sensor.h`, `android/asset_manager.h`).
comptime AINPUT_EVENT_TYPE_KEY: Int32 = 1
comptime AINPUT_EVENT_TYPE_MOTION: Int32 = 2
comptime AMOTION_EVENT_ACTION_MASK: Int32 = 0xFF
comptime AMOTION_EVENT_ACTION_POINTER_INDEX_SHIFT: Int32 = 8
comptime AMOTION_EVENT_ACTION_DOWN: Int32 = 0
comptime AMOTION_EVENT_ACTION_UP: Int32 = 1
comptime AMOTION_EVENT_ACTION_MOVE: Int32 = 2
comptime AMOTION_EVENT_ACTION_CANCEL: Int32 = 3
comptime AMOTION_EVENT_ACTION_POINTER_DOWN: Int32 = 5
comptime AMOTION_EVENT_ACTION_POINTER_UP: Int32 = 6
comptime AKEY_EVENT_ACTION_DOWN: Int32 = 0
comptime AKEY_EVENT_ACTION_UP: Int32 = 1

# Android NDK Gamepad / Joystick input sources, motion axes & keycodes (`android/input.h`, `android/keycodes.h`, #035).
comptime AINPUT_SOURCE_DPAD: Int32 = 0x00000201
comptime AINPUT_SOURCE_GAMEPAD: Int32 = 0x00000401
comptime AINPUT_SOURCE_JOYSTICK: Int32 = 0x01000010

comptime AMOTION_EVENT_AXIS_X: Int32 = 0
comptime AMOTION_EVENT_AXIS_Y: Int32 = 1
comptime AMOTION_EVENT_AXIS_Z: Int32 = 11
comptime AMOTION_EVENT_AXIS_RZ: Int32 = 14
comptime AMOTION_EVENT_AXIS_HAT_X: Int32 = 15
comptime AMOTION_EVENT_AXIS_HAT_Y: Int32 = 16
comptime AMOTION_EVENT_AXIS_LTRIGGER: Int32 = 17
comptime AMOTION_EVENT_AXIS_RTRIGGER: Int32 = 18
comptime AMOTION_EVENT_AXIS_GAS: Int32 = 22
comptime AMOTION_EVENT_AXIS_BRAKE: Int32 = 23

comptime AKEYCODE_DPAD_UP: Int = 19
comptime AKEYCODE_DPAD_DOWN: Int = 20
comptime AKEYCODE_DPAD_LEFT: Int = 21
comptime AKEYCODE_DPAD_RIGHT: Int = 22
comptime AKEYCODE_BUTTON_A: Int = 96
comptime AKEYCODE_BUTTON_B: Int = 97
comptime AKEYCODE_BUTTON_X: Int = 99
comptime AKEYCODE_BUTTON_Y: Int = 100
comptime AKEYCODE_BUTTON_L1: Int = 102
comptime AKEYCODE_BUTTON_R1: Int = 103
comptime AKEYCODE_BUTTON_L2: Int = 104
comptime AKEYCODE_BUTTON_R2: Int = 105
comptime AKEYCODE_BUTTON_THUMBL: Int = 106
comptime AKEYCODE_BUTTON_THUMBR: Int = 107
comptime AKEYCODE_BUTTON_START: Int = 108
comptime AKEYCODE_BUTTON_SELECT: Int = 109
comptime AKEYCODE_BUTTON_MODE: Int = 110
comptime ALOOPER_PREPARE_ALLOW_NON_CALLBACKS: Int32 = 1
comptime ALOOPER_IDENT_INPUT: Int32 = 1
comptime ALOOPER_IDENT_SENSOR: Int32 = 2
comptime AASSET_MODE_BUFFER: Int32 = 3
comptime ASENSOR_TYPE_ACCELEROMETER: Int32 = 1
comptime ASENSOR_TYPE_GYROSCOPE: Int32 = 4
comptime ASENSOR_EVENT_BYTES: Int = 104  # `sizeof(ASensorEvent)` on LP64 NDK
comptime WINDOW_FORMAT_RGBA_8888: Int32 = 1
comptime ANATIVE_WINDOW_BUFFER_BYTES: Int = 48  # `sizeof(ANativeWindow_Buffer)` on LP64

# LP64 `ANativeActivity` / `ANativeActivityCallbacks` field offsets (`android/native_activity.h`).
comptime ANATIVE_ACTIVITY_OFF_CALLBACKS: Int = 0
comptime ANATIVE_ACTIVITY_OFF_VM: Int = 8
comptime ANATIVE_ACTIVITY_OFF_ENV: Int = 16
comptime ANATIVE_ACTIVITY_OFF_CLAZZ: Int = 24
comptime ANATIVE_ACTIVITY_OFF_INTERNAL_DATA_PATH: Int = 32
comptime ANATIVE_ACTIVITY_OFF_SDK_VERSION: Int = 48
comptime ANATIVE_ACTIVITY_OFF_INSTANCE: Int = 56
comptime ANATIVE_ACTIVITY_OFF_ASSET_MANAGER: Int = 64

# Standard JNI `JavaVM` / `JNIEnv` LP64 function-table indices (`jni.h`).
comptime JNI_OK: Int32 = 0
comptime JNI_VERSION_1_6: Int32 = 0x00010006
comptime JNI_VM_ATTACH_CURRENT_THREAD: Int = 4
comptime JNI_VM_DETACH_CURRENT_THREAD: Int = 5
comptime JNI_VM_GET_ENV: Int = 6
comptime JNI_ENV_FIND_CLASS: Int = 6
comptime JNI_ENV_EXCEPTION_CLEAR: Int = 17
comptime JNI_ENV_DELETE_LOCAL_REF: Int = 23
comptime JNI_ENV_GET_OBJECT_CLASS: Int = 31
comptime JNI_ENV_GET_METHOD_ID: Int = 33
comptime JNI_ENV_CALL_OBJECT_METHOD_A: Int = 36
comptime JNI_ENV_CALL_BOOLEAN_METHOD_A: Int = 39
comptime JNI_ENV_CALL_INT_METHOD_A: Int = 51
comptime JNI_ENV_CALL_VOID_METHOD_A: Int = 63
comptime JNI_ENV_GET_FIELD_ID: Int = 94
comptime JNI_ENV_GET_INT_FIELD: Int = 100
comptime JNI_ENV_GET_STATIC_METHOD_ID: Int = 113
comptime JNI_ENV_CALL_STATIC_OBJECT_METHOD_A: Int = 115
comptime JNI_ENV_NEW_STRING_UTF: Int = 167
comptime JNI_ENV_GET_STRING_UTF_CHARS: Int = 169
comptime JNI_ENV_RELEASE_STRING_UTF_CHARS: Int = 170
comptime JNI_ENV_GET_ARRAY_LENGTH: Int = 171
comptime JNI_ENV_GET_BYTE_ARRAY_REGION: Int = 200
comptime JNI_ENV_EXCEPTION_CHECK: Int = 228
comptime ANDROID_WINDOW_INSETS_TYPE_IME: Int32 = 8  # `WindowInsets.Type.ime()` (API 30+)
comptime ANATIVEACTIVITY_SHOW_SOFT_INPUT_IMPLICIT: Int32 = 1
comptime ANATIVEACTIVITY_HIDE_SOFT_INPUT_IMPLICIT_ONLY: Int32 = 1

# Android `AudioManager.AUDIOFOCUS_*` & `AMETA_*` constants.
comptime ANDROID_AUDIOFOCUS_GAIN: Int = 1
comptime ANDROID_AUDIOFOCUS_LOSS: Int = -1
comptime ANDROID_AUDIOFOCUS_LOSS_TRANSIENT: Int = -2
comptime ANDROID_AUDIOFOCUS_LOSS_TRANSIENT_CAN_DUCK: Int = -3
comptime AMETA_SHIFT_ON: Int = 1
comptime AMETA_CAPS_LOCK_ON: Int = 0x100000

comptime ANATIVE_CB_OFF_START: Int = 0
comptime ANATIVE_CB_OFF_RESUME: Int = 8
comptime ANATIVE_CB_OFF_SAVE_STATE: Int = 16
comptime ANATIVE_CB_OFF_PAUSE: Int = 24
comptime ANATIVE_CB_OFF_STOP: Int = 32
comptime ANATIVE_CB_OFF_DESTROY: Int = 40
comptime ANATIVE_CB_OFF_FOCUS_CHANGED: Int = 48
comptime ANATIVE_CB_OFF_WINDOW_CREATED: Int = 56
comptime ANATIVE_CB_OFF_WINDOW_RESIZED: Int = 64
comptime ANATIVE_CB_OFF_WINDOW_REDRAW: Int = 72
comptime ANATIVE_CB_OFF_WINDOW_DESTROYED: Int = 80
comptime ANATIVE_CB_OFF_INPUT_CREATED: Int = 88
comptime ANATIVE_CB_OFF_INPUT_DESTROYED: Int = 96
comptime ANATIVE_CB_OFF_CONTENT_RECT: Int = 104
comptime ANATIVE_CB_OFF_CONFIG_CHANGED: Int = 112
comptime ANATIVE_CB_OFF_LOW_MEMORY: Int = 120

# Process-global lock-free bridge slots (Int64 array in a 4 KiB page) for `ANativeActivity_onCreate`.
comptime _AB_ACTIVITY_PTR: Int = 0
comptime _AB_VM_PTR: Int = 1
comptime _AB_ASSET_MGR_PTR: Int = 2
comptime _AB_DATA_PATH_PTR: Int = 3
comptime _AB_SDK_VERSION: Int = 4
comptime _AB_WINDOW_PTR: Int = 5
comptime _AB_INPUT_QUEUE_PTR: Int = 6
comptime _AB_RECT_LEFT: Int = 7
comptime _AB_RECT_TOP: Int = 8
comptime _AB_RECT_RIGHT: Int = 9
comptime _AB_RECT_BOTTOM: Int = 10
comptime _AB_RECT_DIRTY: Int = 11
comptime _AB_HAS_FOCUS: Int = 12
comptime _AB_WINDOW_DIRTY: Int = 13
comptime _AB_INPUT_DIRTY: Int = 14
comptime _AB_LIFECYCLE_WR: Int = 15
comptime _AB_LIFECYCLE_RD: Int = 16
comptime _AB_BOUND_DIRTY: Int = 17
comptime _AB_ACTIVITY_CLAZZ: Int = 18
comptime _AB_IME_INSET_HEIGHT: Int = 19
comptime _AB_IME_VISIBLE: Int = 20
comptime _AB_IME_DIRTY: Int = 21
comptime _AB_AUDIO_INTERRUPTED: Int = 22
comptime _AB_AUDIO_INTERRUPT_COUNT: Int = 23
comptime _AB_IME_TEXT_WR: Int = 24
comptime _AB_IME_TEXT_RD: Int = 25
comptime _AB_IME_DELETE_COUNT: Int = 26
comptime _AB_LIFECYCLE_RING_BASE: Int = 32
comptime _AB_LIFECYCLE_RING_CAP: Int = 64
comptime _AB_IME_TEXT_RING_BASE: Int = 128
comptime _AB_IME_TEXT_RING_CAP: Int = 256
comptime _AB_MAIN_ENTRY_FN: Int = 390
comptime _AB_MAIN_ENTRY_CTX: Int = 391
comptime _AB_WORKER_THREAD_ID: Int = 392
comptime _AB_WORKER_RUNNING: Int = 393
comptime _AB_WORKER_CANCEL_REQ: Int = 394
comptime _AB_WORKER_SPAWN_COUNT: Int = 395
comptime _AB_WORKER_EXEC_COUNT: Int = 396
comptime _AB_WORKER_JOIN_COUNT: Int = 397


def _init_android_bridge_page() -> Int:
    var page = os_virtual_alloc(4096)
    if page != 0:
        var p = Pointer[Int64, origin=MutAnyOrigin](unsafe_from_address=page)
        for i in range(512):
            p[unsafe_offset=i] = Int64(0)
    return page


comptime _ANDROID_BRIDGE_GLOBAL = _Global["FLINT_ANDROID_ACTIVITY_BRIDGE", _init_android_bridge_page]


def _android_bridge_addr() -> Int:
    try:
        return _ANDROID_BRIDGE_GLOBAL.get_or_create_ptr()[unsafe_offset=0]
    except:
        return 0


def _ab_store(slot: Int, val: Int64):
    var base = _android_bridge_addr()
    if base == 0:
        return
    Pointer[Atomic[Int64], origin=MutAnyOrigin](unsafe_from_address=base + slot * 8)[
        unsafe_offset=0
    ].store[ordering=Ordering.RELEASE](val)


def _ab_load(slot: Int) -> Int64:
    var base = _android_bridge_addr()
    if base == 0:
        return Int64(0)
    return Pointer[Atomic[Int64], origin=MutAnyOrigin](unsafe_from_address=base + slot * 8)[
        unsafe_offset=0
    ].load[ordering=Ordering.ACQUIRE]()


def _ab_push_lifecycle(kind: Int, reason_code: Int = 0):
    var wr = Int(_ab_load(_AB_LIFECYCLE_WR))
    var idx = wr % _AB_LIFECYCLE_RING_CAP
    var packed = (Int64(reason_code & 0xFFFFFFFF) << Int64(32)) | Int64(kind & 0xFFFFFFFF)
    _ab_store(_AB_LIFECYCLE_RING_BASE + idx, packed)
    _ab_store(_AB_LIFECYCLE_WR, Int64(wr + 1))


def _ab_push_ime_byte(b: UInt8):
    var wr = Int(_ab_load(_AB_IME_TEXT_WR))
    _ab_store(_AB_IME_TEXT_RING_BASE + (wr % _AB_IME_TEXT_RING_CAP), Int64(b))
    _ab_store(_AB_IME_TEXT_WR, Int64(wr + 1))


def android_bridge_reset():
    """Resets process-global `ANativeActivity` bridge state (primarily for unit tests)."""
    _ = _android_join_worker_thread(request_cancel=True)
    var base = _android_bridge_addr()
    if base == 0:
        return
    for i in range(512):
        _ab_store(i, Int64(0))


def register_android_main_entry(fn_ptr: Int, user_ctx: Int = 0):
    """Registers the Pure-Mojo Android main loop entry (`def(Int) thin abi("C") -> None`)
    spawned on a dedicated native worker thread by `ANativeActivity_onCreate` (#032)."""
    _ab_store(_AB_MAIN_ENTRY_FN, Int64(fn_ptr))
    _ab_store(_AB_MAIN_ENTRY_CTX, Int64(user_ctx))


def android_main_entry_ptr() -> Int:
    """Returns the currently registered Android worker main entry address (or 0)."""
    return Int(_ab_load(_AB_MAIN_ENTRY_FN))


def android_worker_cancel_requested() -> Bool:
    """Returns True once `ANativeActivityCallbacks.onDestroy` has signaled worker shutdown."""
    return _ab_load(_AB_WORKER_CANCEL_REQ) != Int64(0)


def android_worker_is_running() -> Bool:
    """Returns True while the `ANativeActivity_onCreate` worker thread is executing."""
    return _ab_load(_AB_WORKER_RUNNING) != Int64(0)


def android_worker_stats() -> Tuple[Int, Int, Int]:
    """Returns `(spawn_count, exec_count, join_count)` for the Android worker trampoline (#032)."""
    return (
        Int(_ab_load(_AB_WORKER_SPAWN_COUNT)),
        Int(_ab_load(_AB_WORKER_EXEC_COUNT)),
        Int(_ab_load(_AB_WORKER_JOIN_COUNT)),
    )


def _resolve_android_main_entry() -> Int:
    """Resolves registered `register_android_main_entry` or exported `flint_android_main` symbol (#032)."""
    var reg = Int(_ab_load(_AB_MAIN_ENTRY_FN))
    if reg != 0:
        return reg
    comptime if CompilationTarget.is_linux() or CompilationTarget.is_macos():
        comptime _RawPtr = Pointer[NoneType, MutUntrackedOrigin]
        comptime _OptHandle = Optional[_RawPtr]
        var self_h = external_call["dlopen", _OptHandle](_OptHandle(None), Int32(2))
        if self_h:
            var h_addr = Int(self_h.value())
            var sym = dl_sym(h_addr, "flint_android_main")
            _ = dl_close(h_addr)
            return sym
    return 0


def _android_worker_thread_trampoline(arg: Int) abi("C") -> Int:
    """POSIX `pthread_create` worker-thread trampoline invoking the Android game entry (#032)."""
    _ab_store(_AB_WORKER_RUNNING, Int64(1))
    var entry_fn = Int(_ab_load(_AB_MAIN_ENTRY_FN))
    if entry_fn != 0:
        _ab_store(_AB_WORKER_EXEC_COUNT, _ab_load(_AB_WORKER_EXEC_COUNT) + Int64(1))
        comptime AndroidMainFn = def(Int) thin abi("C") -> None
        Pointer(to=entry_fn).unsafe_bitcast[AndroidMainFn]()[unsafe_offset=0](arg)
    _ab_store(_AB_WORKER_RUNNING, Int64(0))
    return 0


def _android_join_worker_thread(request_cancel: Bool = True) -> Bool:
    """Signals cancellation (optional) and cleanly joins the `ANativeActivity` worker thread (#032)."""
    if request_cancel:
        _ab_store(_AB_WORKER_CANCEL_REQ, Int64(1))
    var tid = UInt64(_ab_load(_AB_WORKER_THREAD_ID))
    if tid == UInt64(0):
        return False
    _ab_store(_AB_WORKER_THREAD_ID, Int64(0))
    var joined = os_join_thread(tid)
    _ab_store(_AB_WORKER_RUNNING, Int64(0))
    if joined:
        _ab_store(_AB_WORKER_JOIN_COUNT, _ab_load(_AB_WORKER_JOIN_COUNT) + Int64(1))
    return joined


def android_join_worker_thread(request_cancel: Bool = True) -> Bool:
    """Public helper to cancel and join the active `ANativeActivity_onCreate` worker thread."""
    return _android_join_worker_thread(request_cancel)


def _read_c_string_from_addr(addr: Int, max_len: Int = 1024) -> String:
    if addr == 0:
        return String()
    var out = List[UInt8]()
    var p = Pointer[UInt8, origin=ImmutAnyOrigin](unsafe_from_address=addr)
    for i in range(max_len):
        var b = p[unsafe_offset=i]
        if b == 0:
            break
        out.append(b)
    return String(unsafe_from_utf8=out)


def _android_cb_on_start(activity: UInt64) abi("C"):
    _ = activity
    _ab_push_lifecycle(LIFECYCLE_RESUME)


def _android_cb_on_resume(activity: UInt64) abi("C"):
    _ = activity
    _ab_push_lifecycle(LIFECYCLE_RESUME)


def _android_cb_on_pause(activity: UInt64) abi("C"):
    _ = activity
    _ab_push_lifecycle(LIFECYCLE_PAUSE)


def _android_cb_on_stop(activity: UInt64) abi("C"):
    _ = activity
    _ab_push_lifecycle(LIFECYCLE_PAUSE)


def _android_cb_on_destroy(activity: UInt64) abi("C"):
    _ = activity
    _ab_push_lifecycle(LIFECYCLE_TERMINATE)
    _ = _android_join_worker_thread(request_cancel=True)


def _android_cb_on_focus_changed(activity: UInt64, has_focus: Int32) abi("C"):
    _ = activity
    _ab_store(_AB_HAS_FOCUS, Int64(1 if has_focus != 0 else 0))


def _android_cb_on_native_window_created(activity: UInt64, window: UInt64) abi("C"):
    _ = activity
    _ab_store(_AB_WINDOW_PTR, Int64(window))
    _ab_store(_AB_WINDOW_DIRTY, _ab_load(_AB_WINDOW_DIRTY) | Int64(1))


def _android_cb_on_native_window_resized(activity: UInt64, window: UInt64) abi("C"):
    _ = activity
    _ab_store(_AB_WINDOW_PTR, Int64(window))
    _ab_store(_AB_WINDOW_DIRTY, _ab_load(_AB_WINDOW_DIRTY) | Int64(4))


def _android_cb_on_native_window_destroyed(activity: UInt64, window: UInt64) abi("C"):
    _ = activity
    _ = window
    _ab_store(_AB_WINDOW_PTR, Int64(0))
    _ab_store(_AB_WINDOW_DIRTY, _ab_load(_AB_WINDOW_DIRTY) | Int64(2))


def _android_cb_on_input_queue_created(activity: UInt64, queue: UInt64) abi("C"):
    _ = activity
    _ab_store(_AB_INPUT_QUEUE_PTR, Int64(queue))
    _ab_store(_AB_INPUT_DIRTY, _ab_load(_AB_INPUT_DIRTY) | Int64(1))


def _android_cb_on_input_queue_destroyed(activity: UInt64, queue: UInt64) abi("C"):
    _ = activity
    _ = queue
    _ab_store(_AB_INPUT_QUEUE_PTR, Int64(0))
    _ab_store(_AB_INPUT_DIRTY, _ab_load(_AB_INPUT_DIRTY) | Int64(2))


def _android_cb_on_content_rect_changed(activity: UInt64, rect_ptr: UInt64) abi("C"):
    _ = activity
    if rect_ptr == 0:
        return
    var rp = Pointer[Int32, origin=ImmutAnyOrigin](unsafe_from_address=Int(rect_ptr))
    _ab_store(_AB_RECT_LEFT, Int64(rp[unsafe_offset=0]))
    _ab_store(_AB_RECT_TOP, Int64(rp[unsafe_offset=1]))
    _ab_store(_AB_RECT_RIGHT, Int64(rp[unsafe_offset=2]))
    _ab_store(_AB_RECT_BOTTOM, Int64(rp[unsafe_offset=3]))
    _ab_store(_AB_RECT_DIRTY, Int64(1))


def _android_cb_on_low_memory(activity: UInt64) abi("C"):
    _ = activity
    _ab_push_lifecycle(LIFECYCLE_LOW_MEMORY)


def _fn_addr_1[F: AnyType](f: F) -> UInt64:
    return Pointer(to=f).unsafe_bitcast[UInt64]()[unsafe_offset=0]


@export("ANativeActivity_onCreate")
def ANativeActivity_onCreate(activity_ptr: UInt64, saved_state_ptr: UInt64, saved_state_size: Int) abi("C"):
    """Pure-Mojo Android NDK `ANativeActivity_onCreate` entry point: wires `ANativeActivityCallbacks`
    and publishes activity/VM/asset/safe-area/lifecycle state into the lock-free `AndroidWindow` bridge."""
    _ = saved_state_ptr
    _ = saved_state_size
    if activity_ptr == 0:
        return
    var act_addr = Int(activity_ptr)
    var cb_ptr = Int(Pointer[UInt64, origin=ImmutAnyOrigin](unsafe_from_address=act_addr + ANATIVE_ACTIVITY_OFF_CALLBACKS)[unsafe_offset=0])
    var vm_ptr = Pointer[UInt64, origin=ImmutAnyOrigin](unsafe_from_address=act_addr + ANATIVE_ACTIVITY_OFF_VM)[unsafe_offset=0]
    var clazz_ptr = Pointer[UInt64, origin=ImmutAnyOrigin](unsafe_from_address=act_addr + ANATIVE_ACTIVITY_OFF_CLAZZ)[unsafe_offset=0]
    var data_path_ptr = Pointer[UInt64, origin=ImmutAnyOrigin](unsafe_from_address=act_addr + ANATIVE_ACTIVITY_OFF_INTERNAL_DATA_PATH)[unsafe_offset=0]
    var sdk_ver = Int64(Pointer[Int32, origin=ImmutAnyOrigin](unsafe_from_address=act_addr + ANATIVE_ACTIVITY_OFF_SDK_VERSION)[unsafe_offset=0])
    var asset_mgr_ptr = Pointer[UInt64, origin=ImmutAnyOrigin](unsafe_from_address=act_addr + ANATIVE_ACTIVITY_OFF_ASSET_MANAGER)[unsafe_offset=0]

    var bridge_addr = _android_bridge_addr()
    Pointer[UInt64, origin=MutAnyOrigin](unsafe_from_address=act_addr + ANATIVE_ACTIVITY_OFF_INSTANCE)[unsafe_offset=0] = UInt64(bridge_addr)

    _ab_store(_AB_ACTIVITY_PTR, Int64(activity_ptr))
    _ab_store(_AB_VM_PTR, Int64(vm_ptr))
    _ab_store(_AB_ACTIVITY_CLAZZ, Int64(clazz_ptr))
    _ab_store(_AB_ASSET_MGR_PTR, Int64(asset_mgr_ptr))
    _ab_store(_AB_DATA_PATH_PTR, Int64(data_path_ptr))
    _ab_store(_AB_SDK_VERSION, sdk_ver if sdk_ver > 0 else Int64(33))
    _ab_store(_AB_BOUND_DIRTY, Int64(1))

    if cb_ptr != 0:
        Pointer[UInt64, origin=MutAnyOrigin](unsafe_from_address=cb_ptr + ANATIVE_CB_OFF_START)[unsafe_offset=0] = _fn_addr_1(_android_cb_on_start)
        Pointer[UInt64, origin=MutAnyOrigin](unsafe_from_address=cb_ptr + ANATIVE_CB_OFF_RESUME)[unsafe_offset=0] = _fn_addr_1(_android_cb_on_resume)
        Pointer[UInt64, origin=MutAnyOrigin](unsafe_from_address=cb_ptr + ANATIVE_CB_OFF_PAUSE)[unsafe_offset=0] = _fn_addr_1(_android_cb_on_pause)
        Pointer[UInt64, origin=MutAnyOrigin](unsafe_from_address=cb_ptr + ANATIVE_CB_OFF_STOP)[unsafe_offset=0] = _fn_addr_1(_android_cb_on_stop)
        Pointer[UInt64, origin=MutAnyOrigin](unsafe_from_address=cb_ptr + ANATIVE_CB_OFF_DESTROY)[unsafe_offset=0] = _fn_addr_1(_android_cb_on_destroy)
        Pointer[UInt64, origin=MutAnyOrigin](unsafe_from_address=cb_ptr + ANATIVE_CB_OFF_FOCUS_CHANGED)[unsafe_offset=0] = _fn_addr_1(_android_cb_on_focus_changed)
        Pointer[UInt64, origin=MutAnyOrigin](unsafe_from_address=cb_ptr + ANATIVE_CB_OFF_WINDOW_CREATED)[unsafe_offset=0] = _fn_addr_1(_android_cb_on_native_window_created)
        Pointer[UInt64, origin=MutAnyOrigin](unsafe_from_address=cb_ptr + ANATIVE_CB_OFF_WINDOW_RESIZED)[unsafe_offset=0] = _fn_addr_1(_android_cb_on_native_window_resized)
        Pointer[UInt64, origin=MutAnyOrigin](unsafe_from_address=cb_ptr + ANATIVE_CB_OFF_WINDOW_DESTROYED)[unsafe_offset=0] = _fn_addr_1(_android_cb_on_native_window_destroyed)
        Pointer[UInt64, origin=MutAnyOrigin](unsafe_from_address=cb_ptr + ANATIVE_CB_OFF_INPUT_CREATED)[unsafe_offset=0] = _fn_addr_1(_android_cb_on_input_queue_created)
        Pointer[UInt64, origin=MutAnyOrigin](unsafe_from_address=cb_ptr + ANATIVE_CB_OFF_INPUT_DESTROYED)[unsafe_offset=0] = _fn_addr_1(_android_cb_on_input_queue_destroyed)
        Pointer[UInt64, origin=MutAnyOrigin](unsafe_from_address=cb_ptr + ANATIVE_CB_OFF_CONTENT_RECT)[unsafe_offset=0] = _fn_addr_1(_android_cb_on_content_rect_changed)
        Pointer[UInt64, origin=MutAnyOrigin](unsafe_from_address=cb_ptr + ANATIVE_CB_OFF_LOW_MEMORY)[unsafe_offset=0] = _fn_addr_1(_android_cb_on_low_memory)

    # Launch the registered game main entry (or exported `flint_android_main`) on a dedicated
    # POSIX `pthread_create` worker thread so `ANativeActivity_onCreate` returns promptly to the
    # Android UI Looper while the game loop runs cleanly until `onDestroy` joins it (#032).
    var entry_fn = _resolve_android_main_entry()
    if entry_fn != 0:
        _ = _android_join_worker_thread(request_cancel=True)
        _ab_store(_AB_MAIN_ENTRY_FN, Int64(entry_fn))
        _ab_store(_AB_WORKER_CANCEL_REQ, Int64(0))
        var ctx_arg = Int(_ab_load(_AB_MAIN_ENTRY_CTX))
        if ctx_arg == 0:
            ctx_arg = Int(activity_ptr)
        var tramp_addr = Int(_fn_addr_1(_android_worker_thread_trampoline))
        var tid = os_spawn_thread(tramp_addr, ctx_arg)
        if tid != UInt64(0):
            _ab_store(_AB_WORKER_THREAD_ID, Int64(tid))
            _ab_store(_AB_WORKER_SPAWN_COUNT, _ab_load(_AB_WORKER_SPAWN_COUNT) + Int64(1))


@export("flint_android_on_window_insets_ime")
def flint_android_on_window_insets_ime(ime_height_px: Int32, ime_visible: Int32) abi("C"):
    """C-ABI hook for Android `View.OnApplyWindowInsetsListener` / `WindowInsets.Type.ime()` height propagation."""
    var h = Int64(ime_height_px) if ime_height_px > Int32(0) else Int64(0)
    var vis = Int64(1) if (ime_visible != Int32(0) or h > Int64(0)) else Int64(0)
    _ab_store(_AB_IME_INSET_HEIGHT, h)
    _ab_store(_AB_IME_VISIBLE, vis)
    _ab_store(_AB_IME_DIRTY, Int64(1))


@export("flint_android_on_audio_focus_change")
def flint_android_on_audio_focus_change(focus_change: Int32) abi("C"):
    """C-ABI hook for Android `AudioManager.OnAudioFocusChangeListener.onAudioFocusChange` (#032).

    Maps `AUDIOFOCUS_LOSS` (-1), `AUDIOFOCUS_LOSS_TRANSIENT` (-2), and
    `AUDIOFOCUS_LOSS_TRANSIENT_CAN_DUCK` (-3) to `LIFECYCLE_AUDIO_INTERRUPTION` began, and
    `AUDIOFOCUS_GAIN` (+1) to `LIFECYCLE_AUDIO_INTERRUPTION` ended so `GameRuntime` calls
    `AudioServer.on_audio_interruption_began()` / `on_audio_interruption_ended()`.
    """
    _ab_store(_AB_AUDIO_INTERRUPT_COUNT, _ab_load(_AB_AUDIO_INTERRUPT_COUNT) + Int64(1))
    if Int(focus_change) <= 0:
        _ab_store(_AB_AUDIO_INTERRUPTED, Int64(1))
        _ab_push_lifecycle(LIFECYCLE_AUDIO_INTERRUPTION, AUDIO_INTERRUPTION_BEGAN)
    else:
        _ab_store(_AB_AUDIO_INTERRUPTED, Int64(0))
        _ab_push_lifecycle(LIFECYCLE_AUDIO_INTERRUPTION, AUDIO_INTERRUPTION_ENDED)


@export("flint_android_on_ime_text_commit")
def flint_android_on_ime_text_commit(utf8_ptr: UInt64, byte_len: Int32) abi("C"):
    """C-ABI hook for Android IME `InputConnection.commitText` UTF-8 text delivery (#032)."""
    if utf8_ptr == 0:
        return
    var p = Pointer[UInt8, origin=ImmutAnyOrigin](unsafe_from_address=Int(utf8_ptr))
    if byte_len >= Int32(0):
        var n = min(256, Int(byte_len))
        for i in range(n):
            _ab_push_ime_byte(p[unsafe_offset=i])
    else:
        for i in range(256):
            var b = p[unsafe_offset=i]
            if b == UInt8(0):
                break
            _ab_push_ime_byte(b)


@export("flint_android_on_ime_delete_backward")
def flint_android_on_ime_delete_backward(count: Int32) abi("C"):
    """C-ABI hook for Android IME `InputConnection.deleteSurroundingText` / backspace (#032)."""
    var n = Int(count)
    if n <= 0:
        return
    _ab_store(_AB_IME_DELETE_COUNT, _ab_load(_AB_IME_DELETE_COUNT) + Int64(n))


@export("Java_com_flint_engine_FlintActivity_flint_1android_1on_1window_1insets_1ime")
def Java_com_flint_engine_FlintActivity_flint_1android_1on_1window_1insets_1ime(
    env: UInt64, clazz: UInt64, ime_height_px: Int32, ime_visible: Int32
) abi("C"):
    """JNI wrapper for `FlintActivity.flint_android_on_window_insets_ime(Int, Int)`."""
    _ = env
    _ = clazz
    flint_android_on_window_insets_ime(ime_height_px, ime_visible)


@export("Java_com_flint_engine_FlintActivity_flint_1android_1on_1audio_1focus_1change")
def Java_com_flint_engine_FlintActivity_flint_1android_1on_1audio_1focus_1change(
    env: UInt64, clazz: UInt64, focus_change: Int32
) abi("C"):
    """JNI wrapper for `FlintActivity.flint_android_on_audio_focus_change(Int)`."""
    _ = env
    _ = clazz
    flint_android_on_audio_focus_change(focus_change)


@export("Java_com_flint_engine_FlintActivity_flint_1android_1on_1ime_1text_1commit")
def Java_com_flint_engine_FlintActivity_flint_1android_1on_1ime_1text_1commit(
    env: UInt64, clazz: UInt64, utf8_arr: UInt64, byte_len: Int32
) abi("C"):
    """JNI wrapper for `FlintActivity.flint_android_on_ime_text_commit(ByteArray, Int)`.
    Copies UTF-8 bytes out of the JVM `jbyteArray` via `JNIEnv->GetArrayLength` +
    `JNIEnv->GetByteArrayRegion` with strict bounds clamping before forwarding to C-ABI."""
    _ = clazz
    if env == 0 or utf8_arr == 0:
        return
    var env_vtbl = _jni_vtbl_ptr(env)
    if env_vtbl == 0:
        return
    var fn_len = _jni_fn_at(env_vtbl, JNI_ENV_GET_ARRAY_LENGTH)
    var fn_reg = _jni_fn_at(env_vtbl, JNI_ENV_GET_BYTE_ARRAY_REGION)
    if fn_len == 0 or fn_reg == 0:
        return
    comptime GetArrLenFn = def(UInt64, UInt64) thin abi("C") -> Int32
    var arr_len = Int(Pointer(to=fn_len).unsafe_bitcast[GetArrLenFn]()[unsafe_offset=0](env, utf8_arr))
    _jni_clear_exception(env, env_vtbl)
    if arr_len <= 0:
        return
    var req = Int(byte_len) if byte_len >= Int32(0) else arr_len
    var n = min(256, min(arr_len, req))
    if n <= 0:
        return
    var buf = List[UInt8](length=n, fill=0)
    comptime GetByteRegFn = def(UInt64, UInt64, Int32, Int32, Int) thin abi("C") -> None
    Pointer(to=fn_reg).unsafe_bitcast[GetByteRegFn]()[unsafe_offset=0](
        env, utf8_arr, Int32(0), Int32(n), Int(buf.unsafe_ptr())
    )
    _jni_clear_exception(env, env_vtbl)
    flint_android_on_ime_text_commit(UInt64(Int(buf.unsafe_ptr())), Int32(n))
    _ = len(buf)


@export("Java_com_flint_engine_FlintActivity_flint_1android_1on_1ime_1delete_1backward")
def Java_com_flint_engine_FlintActivity_flint_1android_1on_1ime_1delete_1backward(
    env: UInt64, clazz: UInt64, count: Int32
) abi("C"):
    """JNI wrapper for `FlintActivity.flint_android_on_ime_delete_backward(Int)`."""
    _ = env
    _ = clazz
    flint_android_on_ime_delete_backward(count)


def _jni_vtbl_ptr(handle: UInt64) -> UInt64:
    if handle == 0:
        return UInt64(0)
    return Pointer[UInt64, origin=ImmutAnyOrigin](unsafe_from_address=Int(handle))[unsafe_offset=0]


def _jni_fn_at(vtbl: UInt64, slot: Int) -> Int:
    if vtbl == 0 or slot < 0:
        return 0
    return Int(Pointer[UInt64, origin=ImmutAnyOrigin](unsafe_from_address=Int(vtbl) + slot * 8)[unsafe_offset=0])


def _jni_attach_current_thread(java_vm: UInt64) -> Tuple[UInt64, Bool]:
    """Acquires `JNIEnv*` via `JavaVM->GetEnv` or `JavaVM->AttachCurrentThread`, returning `(env, did_attach)`."""
    if java_vm == 0:
        return (UInt64(0), False)
    var vm_vtbl = _jni_vtbl_ptr(java_vm)
    if vm_vtbl == 0:
        return (UInt64(0), False)
    var env_slot = List[UInt64](length=1, fill=UInt64(0))
    var fn_get_env = _jni_fn_at(vm_vtbl, JNI_VM_GET_ENV)
    if fn_get_env != 0:
        comptime GetEnvFn = def(UInt64, Int, Int32) thin abi("C") -> Int32
        var rc = Pointer(to=fn_get_env).unsafe_bitcast[GetEnvFn]()[unsafe_offset=0](
            java_vm, Int(env_slot.unsafe_ptr()), JNI_VERSION_1_6
        )
        var got_env = env_slot[0]
        if rc == JNI_OK and got_env != 0:
            return (got_env, False)
    env_slot[0] = UInt64(0)
    var fn_attach = _jni_fn_at(vm_vtbl, JNI_VM_ATTACH_CURRENT_THREAD)
    if fn_attach != 0:
        comptime AttachFn = def(UInt64, Int, Int) thin abi("C") -> Int32
        var rc = Pointer(to=fn_attach).unsafe_bitcast[AttachFn]()[unsafe_offset=0](
            java_vm, Int(env_slot.unsafe_ptr()), 0
        )
        var att_env = env_slot[0]
        if rc == JNI_OK and att_env != 0:
            return (att_env, True)
    return (UInt64(0), False)


def _jni_detach_if_attached(java_vm: UInt64, did_attach: Bool):
    if not did_attach or java_vm == 0:
        return
    var vm_vtbl = _jni_vtbl_ptr(java_vm)
    var fn_detach = _jni_fn_at(vm_vtbl, JNI_VM_DETACH_CURRENT_THREAD)
    if fn_detach != 0:
        comptime DetachFn = def(UInt64) thin abi("C") -> Int32
        _ = Pointer(to=fn_detach).unsafe_bitcast[DetachFn]()[unsafe_offset=0](java_vm)


def _jni_clear_exception(env: UInt64, env_vtbl: UInt64):
    var fn_chk = _jni_fn_at(env_vtbl, JNI_ENV_EXCEPTION_CHECK)
    if fn_chk == 0:
        return
    comptime ExcChkFn = def(UInt64) thin abi("C") -> UInt8
    if Pointer(to=fn_chk).unsafe_bitcast[ExcChkFn]()[unsafe_offset=0](env) != UInt8(0):
        var fn_clr = _jni_fn_at(env_vtbl, JNI_ENV_EXCEPTION_CLEAR)
        if fn_clr != 0:
            comptime ExcClrFn = def(UInt64) thin abi("C") -> None
            Pointer(to=fn_clr).unsafe_bitcast[ExcClrFn]()[unsafe_offset=0](env)


def _jni_del_local(env: UInt64, env_vtbl: UInt64, obj: UInt64):
    if obj == 0:
        return
    var fn_del = _jni_fn_at(env_vtbl, JNI_ENV_DELETE_LOCAL_REF)
    if fn_del != 0:
        comptime DelFn = def(UInt64, UInt64) thin abi("C") -> None
        Pointer(to=fn_del).unsafe_bitcast[DelFn]()[unsafe_offset=0](env, obj)


def _jni_get_object_class(env: UInt64, env_vtbl: UInt64, obj: UInt64) -> UInt64:
    if obj == 0:
        return UInt64(0)
    var fn_cls = _jni_fn_at(env_vtbl, JNI_ENV_GET_OBJECT_CLASS)
    if fn_cls == 0:
        return UInt64(0)
    comptime GetClsFn = def(UInt64, UInt64) thin abi("C") -> UInt64
    return Pointer(to=fn_cls).unsafe_bitcast[GetClsFn]()[unsafe_offset=0](env, obj)


def _jni_get_method_id(env: UInt64, env_vtbl: UInt64, cls: UInt64, name: String, sig: String) -> UInt64:
    if cls == 0:
        return UInt64(0)
    var fn_mid = _jni_fn_at(env_vtbl, JNI_ENV_GET_METHOD_ID)
    if fn_mid == 0:
        return UInt64(0)
    var n_owned = name
    var s_owned = sig
    comptime GetMidFn = def(UInt64, UInt64, Int, Int) thin abi("C") -> UInt64
    var mid = Pointer(to=fn_mid).unsafe_bitcast[GetMidFn]()[unsafe_offset=0](
        env, cls, Int(n_owned.as_c_string_span().ptr()), Int(s_owned.as_c_string_span().ptr())
    )
    _ = n_owned.byte_length()
    _ = s_owned.byte_length()
    return mid


def _jni_get_field_id(env: UInt64, env_vtbl: UInt64, cls: UInt64, name: String, sig: String) -> UInt64:
    if cls == 0:
        return UInt64(0)
    var fn_fid = _jni_fn_at(env_vtbl, JNI_ENV_GET_FIELD_ID)
    if fn_fid == 0:
        return UInt64(0)
    var n_owned = name
    var s_owned = sig
    comptime GetFidFn = def(UInt64, UInt64, Int, Int) thin abi("C") -> UInt64
    var fid = Pointer(to=fn_fid).unsafe_bitcast[GetFidFn]()[unsafe_offset=0](
        env, cls, Int(n_owned.as_c_string_span().ptr()), Int(s_owned.as_c_string_span().ptr())
    )
    _ = n_owned.byte_length()
    _ = s_owned.byte_length()
    return fid


def _jni_new_string_utf(env: UInt64, env_vtbl: UInt64, text: String) -> UInt64:
    var fn_str = _jni_fn_at(env_vtbl, JNI_ENV_NEW_STRING_UTF)
    if fn_str == 0:
        return UInt64(0)
    var owned = text
    comptime NewStrFn = def(UInt64, Int) thin abi("C") -> UInt64
    var s = Pointer(to=fn_str).unsafe_bitcast[NewStrFn]()[unsafe_offset=0](
        env, Int(owned.as_c_string_span().ptr())
    )
    _ = owned.byte_length()
    return s


def _jni_call_obj_a(env: UInt64, env_vtbl: UInt64, obj: UInt64, mid: UInt64, args_ptr: Int) -> UInt64:
    if obj == 0 or mid == 0:
        return UInt64(0)
    var fn_call = _jni_fn_at(env_vtbl, JNI_ENV_CALL_OBJECT_METHOD_A)
    if fn_call == 0:
        return UInt64(0)
    comptime CallObjAFn = def(UInt64, UInt64, UInt64, Int) thin abi("C") -> UInt64
    return Pointer(to=fn_call).unsafe_bitcast[CallObjAFn]()[unsafe_offset=0](env, obj, mid, args_ptr)


def _jni_call_bool_a(env: UInt64, env_vtbl: UInt64, obj: UInt64, mid: UInt64, args_ptr: Int) -> Bool:
    if obj == 0 or mid == 0:
        return False
    var fn_call = _jni_fn_at(env_vtbl, JNI_ENV_CALL_BOOLEAN_METHOD_A)
    if fn_call == 0:
        return False
    comptime CallBoolAFn = def(UInt64, UInt64, UInt64, Int) thin abi("C") -> UInt8
    return Pointer(to=fn_call).unsafe_bitcast[CallBoolAFn]()[unsafe_offset=0](env, obj, mid, args_ptr) != UInt8(0)


def _jni_get_int_field(env: UInt64, env_vtbl: UInt64, obj: UInt64, fid: UInt64) -> Int32:
    if obj == 0 or fid == 0:
        return Int32(0)
    var fn_gf = _jni_fn_at(env_vtbl, JNI_ENV_GET_INT_FIELD)
    if fn_gf == 0:
        return Int32(0)
    comptime GetIntFieldFn = def(UInt64, UInt64, UInt64) thin abi("C") -> Int32
    return Pointer(to=fn_gf).unsafe_bitcast[GetIntFieldFn]()[unsafe_offset=0](env, obj, fid)


def _jni_find_class(env: UInt64, env_vtbl: UInt64, name: String) -> UInt64:
    var fn_fc = _jni_fn_at(env_vtbl, JNI_ENV_FIND_CLASS)
    if fn_fc == 0:
        return UInt64(0)
    var owned = name
    comptime FindClsFn = def(UInt64, Int) thin abi("C") -> UInt64
    var cls = Pointer(to=fn_fc).unsafe_bitcast[FindClsFn]()[unsafe_offset=0](
        env, Int(owned.as_c_string_span().ptr())
    )
    _ = owned.byte_length()
    return cls


def _jni_get_static_method_id(env: UInt64, env_vtbl: UInt64, cls: UInt64, name: String, sig: String) -> UInt64:
    if cls == 0:
        return UInt64(0)
    var fn_mid = _jni_fn_at(env_vtbl, JNI_ENV_GET_STATIC_METHOD_ID)
    if fn_mid == 0:
        return UInt64(0)
    var n_owned = name
    var s_owned = sig
    comptime GetSMidFn = def(UInt64, UInt64, Int, Int) thin abi("C") -> UInt64
    var mid = Pointer(to=fn_mid).unsafe_bitcast[GetSMidFn]()[unsafe_offset=0](
        env, cls, Int(n_owned.as_c_string_span().ptr()), Int(s_owned.as_c_string_span().ptr())
    )
    _ = n_owned.byte_length()
    _ = s_owned.byte_length()
    return mid


def _jni_call_static_obj_a(env: UInt64, env_vtbl: UInt64, cls: UInt64, mid: UInt64, args_ptr: Int) -> UInt64:
    if cls == 0 or mid == 0:
        return UInt64(0)
    var fn_call = _jni_fn_at(env_vtbl, JNI_ENV_CALL_STATIC_OBJECT_METHOD_A)
    if fn_call == 0:
        return UInt64(0)
    comptime CallSObjAFn = def(UInt64, UInt64, UInt64, Int) thin abi("C") -> UInt64
    return Pointer(to=fn_call).unsafe_bitcast[CallSObjAFn]()[unsafe_offset=0](env, cls, mid, args_ptr)


def _jni_call_int_a(env: UInt64, env_vtbl: UInt64, obj: UInt64, mid: UInt64, args_ptr: Int) -> Int32:
    if obj == 0 or mid == 0:
        return Int32(0)
    var fn_call = _jni_fn_at(env_vtbl, JNI_ENV_CALL_INT_METHOD_A)
    if fn_call == 0:
        return Int32(0)
    comptime CallIntAFn = def(UInt64, UInt64, UInt64, Int) thin abi("C") -> Int32
    return Pointer(to=fn_call).unsafe_bitcast[CallIntAFn]()[unsafe_offset=0](env, obj, mid, args_ptr)


def _jni_call_void_a(env: UInt64, env_vtbl: UInt64, obj: UInt64, mid: UInt64, args_ptr: Int) -> Bool:
    if obj == 0 or mid == 0:
        return False
    var fn_call = _jni_fn_at(env_vtbl, JNI_ENV_CALL_VOID_METHOD_A)
    if fn_call == 0:
        return False
    comptime CallVoidAFn = def(UInt64, UInt64, UInt64, Int) thin abi("C") -> None
    Pointer(to=fn_call).unsafe_bitcast[CallVoidAFn]()[unsafe_offset=0](env, obj, mid, args_ptr)
    return True


def _jni_read_jstring_utf8(env: UInt64, env_vtbl: UInt64, jstr: UInt64, max_len: Int = 65536) -> Tuple[Bool, String]:
    if jstr == 0:
        return (False, String())
    var fn_get = _jni_fn_at(env_vtbl, JNI_ENV_GET_STRING_UTF_CHARS)
    var fn_rel = _jni_fn_at(env_vtbl, JNI_ENV_RELEASE_STRING_UTF_CHARS)
    if fn_get == 0:
        return (False, String())
    comptime GetUtfFn = def(UInt64, UInt64, Int) thin abi("C") -> Int
    comptime RelUtfFn = def(UInt64, UInt64, Int) thin abi("C") -> None
    var cstr_addr = Pointer(to=fn_get).unsafe_bitcast[GetUtfFn]()[unsafe_offset=0](env, jstr, 0)
    if cstr_addr == 0:
        return (False, String())
    var text = _read_c_string_from_addr(cstr_addr, max_len)
    if fn_rel != 0:
        Pointer(to=fn_rel).unsafe_bitcast[RelUtfFn]()[unsafe_offset=0](env, jstr, cstr_addr)
    return (True, text^)


def encode_unicode_codepoint_utf8(cp: Int, mut dst: List[UInt8]) -> Bool:
    """Encodes a printable Unicode scalar value (`0x20..0x10FFFF`, excluding UTF-16 surrogates) as UTF-8."""
    if cp < 0x20 or cp > 0x10FFFF or (cp >= 0xD800 and cp <= 0xDFFF):
        return False
    if cp < 0x80:
        dst.append(UInt8(cp))
    elif cp < 0x800:
        dst.append(UInt8(0xC0 | (cp >> 6)))
        dst.append(UInt8(0x80 | (cp & 0x3F)))
    elif cp < 0x10000:
        dst.append(UInt8(0xE0 | (cp >> 12)))
        dst.append(UInt8(0x80 | ((cp >> 6) & 0x3F)))
        dst.append(UInt8(0x80 | (cp & 0x3F)))
    else:
        dst.append(UInt8(0xF0 | (cp >> 18)))
        dst.append(UInt8(0x80 | ((cp >> 12) & 0x3F)))
        dst.append(UInt8(0x80 | ((cp >> 6) & 0x3F)))
        dst.append(UInt8(0x80 | (cp & 0x3F)))
    return True


def android_keycode_to_unicode_fallback(keycode: Int, meta_state: Int = 0) -> Int:
    """Fallback ASCII codepoint mapping for hardware `AKeyEvent` when JNI `KeyCharacterMap` is unavailable."""
    var shift = (meta_state & (AMETA_SHIFT_ON | AMETA_CAPS_LOCK_ON)) != 0
    if keycode >= 29 and keycode <= 54:  # AKEYCODE_A..Z
        return (65 if shift else 97) + (keycode - 29)
    if keycode >= 7 and keycode <= 16:  # AKEYCODE_0..9
        return 48 + (keycode - 7)
    if keycode == 62:  # SPACE
        return 32
    if keycode == 55:  # COMMA
        return 60 if shift else 44
    if keycode == 56:  # PERIOD
        return 62 if shift else 46
    if keycode == 69:  # MINUS
        return 95 if shift else 45
    if keycode == 70:  # EQUALS
        return 43 if shift else 61
    return 0


@fieldwise_init
struct PendingTouchEvent(Copyable, ImplicitlyCopyable, Movable):
    """Queued touch event from Android `AInputQueue` or synthetic host test harness."""
    var touch_id: Int
    var phase: Int
    var x: Float32
    var y: Float32
    var pressure: Float32
    var radius_px: Float32


def android_keycode_to_flint_key(keycode: Int) -> Int:
    """Maps Android `AKEYCODE_*` codes to Flint `InputState` physical key slots."""
    if keycode >= 29 and keycode <= 54:  # AKEYCODE_A..Z
        return 65 + (keycode - 29)
    if keycode >= 7 and keycode <= 16:  # AKEYCODE_0..9
        return 48 + (keycode - 7)
    if keycode == 4 or keycode == 111:  # BACK / ESCAPE
        return 256
    if keycode == 19:  # DPAD_UP
        return 265
    if keycode == 20:  # DPAD_DOWN
        return 264
    if keycode == 21:  # DPAD_LEFT
        return 263
    if keycode == 22:  # DPAD_RIGHT
        return 262
    if keycode == 61:  # TAB
        return 258
    if keycode == 62:  # SPACE
        return 32
    if keycode == 66:  # ENTER
        return 257
    if keycode == 67:  # DEL / BACKSPACE
        return 259
    return -1


@fieldwise_init
struct AndroidGamepadEvent(Copyable, ImplicitlyCopyable, Movable):
    """Queued Android `AInputEvent` gamepad axis or button sample (#035)."""
    var slot: Int
    var is_axis: Bool
    var code: Int32
    var value: Float32
    var down: Bool


def android_keycode_to_pad_control(keycode: Int, include_dpad: Bool = False) -> Int:
    """Maps Android `AKEYCODE_BUTTON_*` (and optionally `AKEYCODE_DPAD_*`) to Flint `PAD_*` (#035)."""
    if keycode == AKEYCODE_BUTTON_A:
        return PAD_A
    if keycode == AKEYCODE_BUTTON_B:
        return PAD_B
    if keycode == AKEYCODE_BUTTON_X:
        return PAD_X
    if keycode == AKEYCODE_BUTTON_Y:
        return PAD_Y
    if keycode == AKEYCODE_BUTTON_L1:
        return PAD_LB
    if keycode == AKEYCODE_BUTTON_R1:
        return PAD_RB
    if keycode == AKEYCODE_BUTTON_L2:
        return PAD_LT
    if keycode == AKEYCODE_BUTTON_R2:
        return PAD_RT
    if keycode == AKEYCODE_BUTTON_THUMBL:
        return PAD_LEFT_STICK
    if keycode == AKEYCODE_BUTTON_THUMBR:
        return PAD_RIGHT_STICK
    if keycode == AKEYCODE_BUTTON_START:
        return PAD_START
    if keycode == AKEYCODE_BUTTON_SELECT:
        return PAD_BACK
    if keycode == AKEYCODE_BUTTON_MODE:
        return PAD_GUIDE
    if include_dpad:
        if keycode == AKEYCODE_DPAD_UP:
            return PAD_UP
        if keycode == AKEYCODE_DPAD_DOWN:
            return PAD_DOWN
        if keycode == AKEYCODE_DPAD_LEFT:
            return PAD_LEFT
        if keycode == AKEYCODE_DPAD_RIGHT:
            return PAD_RIGHT
    return -1


def android_motion_axis_to_pad_axis(android_axis: Int32) -> Int:
    """Maps Android `AMOTION_EVENT_AXIS_*` constants to Flint `PAD_AXIS_*` indices (#035)."""
    if android_axis == AMOTION_EVENT_AXIS_X:
        return PAD_AXIS_LEFT_X
    if android_axis == AMOTION_EVENT_AXIS_Y:
        return PAD_AXIS_LEFT_Y
    if android_axis == AMOTION_EVENT_AXIS_Z:
        return PAD_AXIS_RIGHT_X
    if android_axis == AMOTION_EVENT_AXIS_RZ:
        return PAD_AXIS_RIGHT_Y
    if android_axis == AMOTION_EVENT_AXIS_LTRIGGER or android_axis == AMOTION_EVENT_AXIS_BRAKE:
        return PAD_AXIS_LT
    if android_axis == AMOTION_EVENT_AXIS_RTRIGGER or android_axis == AMOTION_EVENT_AXIS_GAS:
        return PAD_AXIS_RT
    if android_axis == AMOTION_EVENT_AXIS_HAT_X:
        return PAD_AXIS_DPAD_X
    if android_axis == AMOTION_EVENT_AXIS_HAT_Y:
        return PAD_AXIS_DPAD_Y
    return -1


def apply_android_gamepad_axis(
    mut input: InputState,
    slot: Int,
    android_axis: Int32,
    value: Float32,
) -> Bool:
    """Applies one Android `AMotionEvent_getAxisValue` sample to `InputState.pads[slot]` (#035)."""
    if slot < 0 or slot >= MAX_PADS or slot >= len(input.pads):
        return False
    var pad_axis = android_motion_axis_to_pad_axis(android_axis)
    if pad_axis < 0:
        return False
    var safe_v = value if isfinite(value) else Float32(0.0)
    var raw: Int
    if pad_axis == PAD_AXIS_LT or pad_axis == PAD_AXIS_RT:
        raw = Int(max(Float32(0.0), min(Float32(1.0), safe_v)) * Float32(32767.0))
    else:
        raw = Int(max(Float32(-1.0), min(Float32(1.0), safe_v)) * Float32(32767.0))
    var dz_l = input.deadzone_left
    var dz_r = input.deadzone_right
    ref pad = input.pads[slot]
    pad.connected = True
    pad.apply_event_with(2, pad_axis, raw, input.pad_map, input.toggle_pads, dz_l, dz_r)
    return True


def apply_android_gamepad_button(
    mut input: InputState,
    slot: Int,
    keycode: Int,
    down: Bool,
    include_dpad: Bool = False,
) -> Bool:
    """Applies one Android `AKeyEvent` gamepad button to `InputState.pads[slot]` (#035)."""
    if slot < 0 or slot >= MAX_PADS or slot >= len(input.pads):
        return False
    var ctrl = android_keycode_to_pad_control(keycode, include_dpad=include_dpad)
    if ctrl < 0:
        return False
    ref pad = input.pads[slot]
    pad.connected = True
    pad.set_mapped(ctrl, down, input.pad_map, input.toggle_pads)
    return True


def _parse_int_from_ascii(data: List[UInt8]) -> Int:
    var sign = 1
    var val = 0
    var seen = False
    for i in range(len(data)):
        var b = Int(data[i])
        if not seen and (b == 32 or b == 9 or b == 10 or b == 13):
            continue
        if not seen and b == 45:
            sign = -1
            seen = True
            continue
        if b >= 48 and b <= 57:
            val = val * 10 + (b - 48)
            seen = True
        else:
            break
    return sign * val if seen else -1


def _read_f32_le(buf: List[UInt8], offset: Int) -> Float32:
    var bits = (
        UInt32(buf[offset])
        | (UInt32(buf[offset + 1]) << 8)
        | (UInt32(buf[offset + 2]) << 16)
        | (UInt32(buf[offset + 3]) << 24)
    )
    return Pointer(to=bits).unsafe_bitcast[Float32]()[unsafe_offset=0]


comptime ANDROID_RUMBLE_TARGET_NONE: Int = 0
comptime ANDROID_RUMBLE_TARGET_CONTROLLER: Int = 1
comptime ANDROID_RUMBLE_TARGET_PHONE_FALLBACK: Int = 2


struct AndroidWindow(WindowBackend):
    """Pure-Mojo Android NDK `ANativeActivity` + `ALooper` + `AInputQueue` + `ASensorManager` + `VK_KHR_android_surface` backend."""
    var lib_android: Int
    var contract: AndroidPlatformContract
    var looper_ptr: UInt64
    var input_queue_ptr: UInt64
    var sensor_manager_ptr: UInt64
    var sensor_queue_ptr: UInt64
    var accel_sensor_ptr: UInt64
    var gyro_sensor_ptr: UInt64
    var width: Int
    var height: Int
    var density_scale: Float32
    var close_requested: Bool
    var paused: Bool
    var focused: Bool
    var initialized: Bool
    var vk_surface: Int
    var gpu_swapchain: UInt64
    var safe_insets: SafeAreaInsets
    var thermal_state: ThermalPowerState
    var vkb: VirtualKeyboardConfig
    var clipboard_text: String
    var last_error: String
    var lifecycle_queue: List[LifecycleEvent]
    var pending_touches: List[PendingTouchEvent]
    var pending_keys: List[Int]
    var pending_key_down: List[Bool]
    var pending_text_bytes: List[UInt8]
    var pending_delete_backwards: Int
    var pending_gamepad_events: List[AndroidGamepadEvent]
    var last_accel_x: Float32
    var last_accel_y: Float32
    var last_accel_z: Float32
    var last_gyro_x: Float32
    var last_gyro_y: Float32
    var last_gyro_z: Float32
    var imu_dirty: Bool
    var imu_timestamp_ns: Int64
    var frames_presented: Int

    # Resolved `libandroid.so` function addresses (0 when running off-Android or unavailable).
    var fn_nw_get_width: Int
    var fn_nw_get_height: Int
    var fn_nw_set_geom: Int
    var fn_nw_lock: Int
    var fn_nw_unlock_post: Int
    var fn_looper_prepare: Int
    var fn_looper_for_thread: Int
    var fn_looper_poll_once: Int
    var fn_iq_attach_looper: Int
    var fn_iq_detach_looper: Int
    var fn_iq_get_event: Int
    var fn_iq_pre_dispatch: Int
    var fn_iq_finish_event: Int
    var fn_ie_get_type: Int
    var fn_ie_get_source: Int
    var fn_me_get_action: Int
    var fn_me_get_ptr_count: Int
    var fn_me_get_ptr_id: Int
    var fn_me_get_x: Int
    var fn_me_get_y: Int
    var fn_me_get_pressure: Int
    var fn_me_get_size: Int
    var fn_me_get_axis_value: Int
    var fn_ke_get_action: Int
    var fn_ke_get_keycode: Int
    var fn_ke_get_meta_state: Int
    var fn_ie_get_device_id: Int
    var fn_am_open: Int
    var fn_asset_len: Int
    var fn_asset_read: Int
    var fn_asset_close: Int
    var fn_sm_get_instance: Int
    var fn_sm_get_default: Int
    var fn_sm_create_queue: Int
    var fn_sm_destroy_queue: Int
    var fn_sq_enable: Int
    var fn_sq_set_rate: Int
    var fn_sq_get_events: Int
    var fn_show_soft_input: Int
    var fn_hide_soft_input: Int
    var activity_clazz_ptr: UInt64
    var jni_ime_dispatch_count: Int
    var jni_last_attached: Bool
    var ime_inset_from_window_insets: Bool
    var audio_interrupted: Bool
    var audio_interruption_count: Int
    var swapchain_needs_recreate: Bool
    var resize_event_count: Int
    var jni_clipboard_get_count: Int
    var jni_clipboard_set_count: Int
    var jni_vibrator_dispatch_count: Int
    var controller_vibrator_dispatch_count: Int
    var phone_vibrator_fallback_count: Int
    var last_rumble_target_kind: Int
    var last_rumble_device_id: Int
    var rumble_dispatch_count: Int
    var last_rumble_low: Float32
    var last_rumble_high: Float32
    var last_rumble_duration_ms: Int
    var gamepad_device_ids: Array[Int, MAX_PADS]
    var gamepad_connected: Array[Bool, MAX_PADS]
    var gamepad_vendor_ids: Array[UInt16, MAX_PADS]
    var gamepad_product_names: List[String]
    var slot_rumble_low: Array[Float32, MAX_PADS]
    var slot_rumble_high: Array[Float32, MAX_PADS]
    var slot_rumble_duration_ms: Array[Int, MAX_PADS]

    def __init__(out self):
        self.lib_android = 0
        self.contract = AndroidPlatformContract()
        self.looper_ptr = 0
        self.input_queue_ptr = 0
        self.sensor_manager_ptr = 0
        self.sensor_queue_ptr = 0
        self.accel_sensor_ptr = 0
        self.gyro_sensor_ptr = 0
        self.width = 1080
        self.height = 2400
        self.density_scale = Float32(2.75)
        self.close_requested = False
        self.paused = False
        self.focused = True
        self.initialized = False
        self.vk_surface = 0
        self.gpu_swapchain = 0
        self.safe_insets = SafeAreaInsets()
        self.thermal_state = ThermalPowerState()
        self.vkb = VirtualKeyboardConfig()
        self.clipboard_text = ""
        self.last_error = ""
        self.lifecycle_queue = List[LifecycleEvent]()
        self.pending_touches = List[PendingTouchEvent]()
        self.pending_keys = List[Int]()
        self.pending_key_down = List[Bool]()
        self.pending_text_bytes = List[UInt8]()
        self.pending_delete_backwards = 0
        self.pending_gamepad_events = List[AndroidGamepadEvent]()
        self.last_accel_x = 0.0
        self.last_accel_y = 0.0
        self.last_accel_z = 9.81
        self.last_gyro_x = 0.0
        self.last_gyro_y = 0.0
        self.last_gyro_z = 0.0
        self.imu_dirty = False
        self.imu_timestamp_ns = 0
        self.frames_presented = 0
        self.fn_nw_get_width = 0
        self.fn_nw_get_height = 0
        self.fn_nw_set_geom = 0
        self.fn_nw_lock = 0
        self.fn_nw_unlock_post = 0
        self.fn_looper_prepare = 0
        self.fn_looper_for_thread = 0
        self.fn_looper_poll_once = 0
        self.fn_iq_attach_looper = 0
        self.fn_iq_detach_looper = 0
        self.fn_iq_get_event = 0
        self.fn_iq_pre_dispatch = 0
        self.fn_iq_finish_event = 0
        self.fn_ie_get_type = 0
        self.fn_ie_get_source = 0
        self.fn_me_get_action = 0
        self.fn_me_get_ptr_count = 0
        self.fn_me_get_ptr_id = 0
        self.fn_me_get_x = 0
        self.fn_me_get_y = 0
        self.fn_me_get_pressure = 0
        self.fn_me_get_size = 0
        self.fn_me_get_axis_value = 0
        self.fn_ke_get_action = 0
        self.fn_ke_get_keycode = 0
        self.fn_ke_get_meta_state = 0
        self.fn_ie_get_device_id = 0
        self.fn_am_open = 0
        self.fn_asset_len = 0
        self.fn_asset_read = 0
        self.fn_asset_close = 0
        self.fn_sm_get_instance = 0
        self.fn_sm_get_default = 0
        self.fn_sm_create_queue = 0
        self.fn_sm_destroy_queue = 0
        self.fn_sq_enable = 0
        self.fn_sq_set_rate = 0
        self.fn_sq_get_events = 0
        self.fn_show_soft_input = 0
        self.fn_hide_soft_input = 0
        self.activity_clazz_ptr = 0
        self.jni_ime_dispatch_count = 0
        self.jni_last_attached = False
        self.ime_inset_from_window_insets = False
        self.audio_interrupted = False
        self.audio_interruption_count = 0
        self.swapchain_needs_recreate = False
        self.resize_event_count = 0
        self.jni_clipboard_get_count = 0
        self.jni_clipboard_set_count = 0
        self.jni_vibrator_dispatch_count = 0
        self.controller_vibrator_dispatch_count = 0
        self.phone_vibrator_fallback_count = 0
        self.last_rumble_target_kind = ANDROID_RUMBLE_TARGET_NONE
        self.last_rumble_device_id = -1
        self.rumble_dispatch_count = 0
        self.last_rumble_low = Float32(0.0)
        self.last_rumble_high = Float32(0.0)
        self.last_rumble_duration_ms = 0
        self.gamepad_device_ids = Array[Int, MAX_PADS](fill=-1)
        self.gamepad_connected = Array[Bool, MAX_PADS](fill=False)
        self.gamepad_vendor_ids = Array[UInt16, MAX_PADS](fill=UInt16(0))
        self.gamepad_product_names = List[String](capacity=MAX_PADS)
        for _ in range(MAX_PADS):
            self.gamepad_product_names.append(String())
        self.slot_rumble_low = Array[Float32, MAX_PADS](fill=Float32(0.0))
        self.slot_rumble_high = Array[Float32, MAX_PADS](fill=Float32(0.0))
        self.slot_rumble_duration_ms = Array[Int, MAX_PADS](fill=0)

    def __moveinit__(out self, deinit existing: Self):
        self.lib_android = existing.lib_android
        self.contract = existing.contract^
        self.looper_ptr = existing.looper_ptr
        self.input_queue_ptr = existing.input_queue_ptr
        self.sensor_manager_ptr = existing.sensor_manager_ptr
        self.sensor_queue_ptr = existing.sensor_queue_ptr
        self.accel_sensor_ptr = existing.accel_sensor_ptr
        self.gyro_sensor_ptr = existing.gyro_sensor_ptr
        self.width = existing.width
        self.height = existing.height
        self.density_scale = existing.density_scale
        self.close_requested = existing.close_requested
        self.paused = existing.paused
        self.focused = existing.focused
        self.initialized = existing.initialized
        self.vk_surface = existing.vk_surface
        self.gpu_swapchain = existing.gpu_swapchain
        self.safe_insets = existing.safe_insets
        self.thermal_state = existing.thermal_state
        self.vkb = existing.vkb
        self.clipboard_text = existing.clipboard_text^
        self.last_error = existing.last_error^
        self.lifecycle_queue = existing.lifecycle_queue^
        self.pending_touches = existing.pending_touches^
        self.pending_keys = existing.pending_keys^
        self.pending_key_down = existing.pending_key_down^
        self.pending_text_bytes = existing.pending_text_bytes^
        self.pending_delete_backwards = existing.pending_delete_backwards
        self.pending_gamepad_events = existing.pending_gamepad_events^
        self.last_accel_x = existing.last_accel_x
        self.last_accel_y = existing.last_accel_y
        self.last_accel_z = existing.last_accel_z
        self.last_gyro_x = existing.last_gyro_x
        self.last_gyro_y = existing.last_gyro_y
        self.last_gyro_z = existing.last_gyro_z
        self.imu_dirty = existing.imu_dirty
        self.imu_timestamp_ns = existing.imu_timestamp_ns
        self.frames_presented = existing.frames_presented
        self.fn_nw_get_width = existing.fn_nw_get_width
        self.fn_nw_get_height = existing.fn_nw_get_height
        self.fn_nw_set_geom = existing.fn_nw_set_geom
        self.fn_nw_lock = existing.fn_nw_lock
        self.fn_nw_unlock_post = existing.fn_nw_unlock_post
        self.fn_looper_prepare = existing.fn_looper_prepare
        self.fn_looper_for_thread = existing.fn_looper_for_thread
        self.fn_looper_poll_once = existing.fn_looper_poll_once
        self.fn_iq_attach_looper = existing.fn_iq_attach_looper
        self.fn_iq_detach_looper = existing.fn_iq_detach_looper
        self.fn_iq_get_event = existing.fn_iq_get_event
        self.fn_iq_pre_dispatch = existing.fn_iq_pre_dispatch
        self.fn_iq_finish_event = existing.fn_iq_finish_event
        self.fn_ie_get_type = existing.fn_ie_get_type
        self.fn_ie_get_source = existing.fn_ie_get_source
        self.fn_me_get_action = existing.fn_me_get_action
        self.fn_me_get_ptr_count = existing.fn_me_get_ptr_count
        self.fn_me_get_ptr_id = existing.fn_me_get_ptr_id
        self.fn_me_get_x = existing.fn_me_get_x
        self.fn_me_get_y = existing.fn_me_get_y
        self.fn_me_get_pressure = existing.fn_me_get_pressure
        self.fn_me_get_size = existing.fn_me_get_size
        self.fn_me_get_axis_value = existing.fn_me_get_axis_value
        self.fn_ke_get_action = existing.fn_ke_get_action
        self.fn_ke_get_keycode = existing.fn_ke_get_keycode
        self.fn_ke_get_meta_state = existing.fn_ke_get_meta_state
        self.fn_ie_get_device_id = existing.fn_ie_get_device_id
        self.fn_am_open = existing.fn_am_open
        self.fn_asset_len = existing.fn_asset_len
        self.fn_asset_read = existing.fn_asset_read
        self.fn_asset_close = existing.fn_asset_close
        self.fn_sm_get_instance = existing.fn_sm_get_instance
        self.fn_sm_get_default = existing.fn_sm_get_default
        self.fn_sm_create_queue = existing.fn_sm_create_queue
        self.fn_sm_destroy_queue = existing.fn_sm_destroy_queue
        self.fn_sq_enable = existing.fn_sq_enable
        self.fn_sq_set_rate = existing.fn_sq_set_rate
        self.fn_sq_get_events = existing.fn_sq_get_events
        self.fn_show_soft_input = existing.fn_show_soft_input
        self.fn_hide_soft_input = existing.fn_hide_soft_input
        self.activity_clazz_ptr = existing.activity_clazz_ptr
        self.jni_ime_dispatch_count = existing.jni_ime_dispatch_count
        self.jni_last_attached = existing.jni_last_attached
        self.ime_inset_from_window_insets = existing.ime_inset_from_window_insets
        self.audio_interrupted = existing.audio_interrupted
        self.audio_interruption_count = existing.audio_interruption_count
        self.swapchain_needs_recreate = existing.swapchain_needs_recreate
        self.resize_event_count = existing.resize_event_count
        self.jni_clipboard_get_count = existing.jni_clipboard_get_count
        self.jni_clipboard_set_count = existing.jni_clipboard_set_count
        self.jni_vibrator_dispatch_count = existing.jni_vibrator_dispatch_count
        self.controller_vibrator_dispatch_count = existing.controller_vibrator_dispatch_count
        self.phone_vibrator_fallback_count = existing.phone_vibrator_fallback_count
        self.last_rumble_target_kind = existing.last_rumble_target_kind
        self.last_rumble_device_id = existing.last_rumble_device_id
        self.rumble_dispatch_count = existing.rumble_dispatch_count
        self.last_rumble_low = existing.last_rumble_low
        self.last_rumble_high = existing.last_rumble_high
        self.last_rumble_duration_ms = existing.last_rumble_duration_ms
        self.gamepad_device_ids = existing.gamepad_device_ids
        self.gamepad_connected = existing.gamepad_connected
        self.gamepad_vendor_ids = existing.gamepad_vendor_ids
        self.gamepad_product_names = existing.gamepad_product_names^
        self.slot_rumble_low = existing.slot_rumble_low
        self.slot_rumble_high = existing.slot_rumble_high
        self.slot_rumble_duration_ms = existing.slot_rumble_duration_ms
        existing.lib_android = 0
        existing.sensor_queue_ptr = 0
        existing.input_queue_ptr = 0
        existing.gpu_swapchain = 0

    def __deinit__(deinit self):
        self.shutdown()

    def _load_ndk_symbols(mut self) -> Bool:
        if self.lib_android != 0:
            return True
        self.lib_android = dl_open("libandroid.so")
        if self.lib_android == 0:
            return False
        self.fn_nw_get_width = dl_sym(self.lib_android, "ANativeWindow_getWidth")
        self.fn_nw_get_height = dl_sym(self.lib_android, "ANativeWindow_getHeight")
        self.fn_nw_set_geom = dl_sym(self.lib_android, "ANativeWindow_setBuffersGeometry")
        self.fn_nw_lock = dl_sym(self.lib_android, "ANativeWindow_lock")
        self.fn_nw_unlock_post = dl_sym(self.lib_android, "ANativeWindow_unlockAndPost")
        self.fn_looper_prepare = dl_sym(self.lib_android, "ALooper_prepare")
        self.fn_looper_for_thread = dl_sym(self.lib_android, "ALooper_forThread")
        self.fn_looper_poll_once = dl_sym(self.lib_android, "ALooper_pollOnce")
        self.fn_iq_attach_looper = dl_sym(self.lib_android, "AInputQueue_attachLooper")
        self.fn_iq_detach_looper = dl_sym(self.lib_android, "AInputQueue_detachLooper")
        self.fn_iq_get_event = dl_sym(self.lib_android, "AInputQueue_getEvent")
        self.fn_iq_pre_dispatch = dl_sym(self.lib_android, "AInputQueue_preDispatchEvent")
        self.fn_iq_finish_event = dl_sym(self.lib_android, "AInputQueue_finishEvent")
        self.fn_ie_get_type = dl_sym(self.lib_android, "AInputEvent_getType")
        self.fn_ie_get_source = dl_sym(self.lib_android, "AInputEvent_getSource")
        self.fn_me_get_action = dl_sym(self.lib_android, "AMotionEvent_getAction")
        self.fn_me_get_ptr_count = dl_sym(self.lib_android, "AMotionEvent_getPointerCount")
        self.fn_me_get_ptr_id = dl_sym(self.lib_android, "AMotionEvent_getPointerId")
        self.fn_me_get_x = dl_sym(self.lib_android, "AMotionEvent_getX")
        self.fn_me_get_y = dl_sym(self.lib_android, "AMotionEvent_getY")
        self.fn_me_get_pressure = dl_sym(self.lib_android, "AMotionEvent_getPressure")
        self.fn_me_get_size = dl_sym(self.lib_android, "AMotionEvent_getSize")
        self.fn_me_get_axis_value = dl_sym(self.lib_android, "AMotionEvent_getAxisValue")
        self.fn_ke_get_action = dl_sym(self.lib_android, "AKeyEvent_getAction")
        self.fn_ke_get_keycode = dl_sym(self.lib_android, "AKeyEvent_getKeyCode")
        self.fn_ke_get_meta_state = dl_sym(self.lib_android, "AKeyEvent_getMetaState")
        self.fn_ie_get_device_id = dl_sym(self.lib_android, "AInputEvent_getDeviceId")
        self.fn_am_open = dl_sym(self.lib_android, "AAssetManager_open")
        self.fn_asset_len = dl_sym(self.lib_android, "AAsset_getLength")
        self.fn_asset_read = dl_sym(self.lib_android, "AAsset_read")
        self.fn_asset_close = dl_sym(self.lib_android, "AAsset_close")
        self.fn_sm_get_instance = dl_sym(self.lib_android, "ASensorManager_getInstance")
        self.fn_sm_get_default = dl_sym(self.lib_android, "ASensorManager_getDefaultSensor")
        self.fn_sm_create_queue = dl_sym(self.lib_android, "ASensorManager_createEventQueue")
        self.fn_sm_destroy_queue = dl_sym(self.lib_android, "ASensorManager_destroyEventQueue")
        self.fn_sq_enable = dl_sym(self.lib_android, "ASensorEventQueue_enableSensor")
        self.fn_sq_set_rate = dl_sym(self.lib_android, "ASensorEventQueue_setEventRate")
        self.fn_sq_get_events = dl_sym(self.lib_android, "ASensorEventQueue_getEvents")
        self.fn_show_soft_input = dl_sym(self.lib_android, "ANativeActivity_showSoftInput")
        self.fn_hide_soft_input = dl_sym(self.lib_android, "ANativeActivity_hideSoftInput")
        return True

    def bind_native_activity(
        mut self,
        activity_ptr: UInt64,
        java_vm_ptr: UInt64 = 0,
        asset_manager_ptr: UInt64 = 0,
        internal_data_path: String = "",
        api_level: Int = 33,
        activity_clazz_ptr: UInt64 = 0,
    ):
        """Binds `ANativeActivity`, `JavaVM`, `jobject clazz`, and `AAssetManager` handles from `ANativeActivity_onCreate`."""
        self.contract.native_activity_ptr = activity_ptr
        self.contract.java_vm_ptr = java_vm_ptr
        self.contract.asset_manager_ptr = asset_manager_ptr
        self.contract.api_level = api_level
        if activity_clazz_ptr != 0:
            self.activity_clazz_ptr = activity_clazz_ptr
        if internal_data_path.byte_length() > 0:
            self.contract.internal_data_path = internal_data_path

    def on_native_window_created(mut self, native_window_ptr: UInt64, width: Int = 0, height: Int = 0):
        """Handles `ANativeActivityCallbacks.onNativeWindowCreated` and enqueues `LIFECYCLE_SURFACE_RESTORED`."""
        self.contract.native_window_ptr = native_window_ptr
        var w = width
        var h = height
        if native_window_ptr != 0 and self.fn_nw_get_width != 0 and self.fn_nw_get_height != 0:
            comptime GetDimFn = def(UInt64) thin abi("C") -> Int32
            var nw = Int(Pointer(to=self.fn_nw_get_width).unsafe_bitcast[GetDimFn]()[unsafe_offset=0](native_window_ptr))
            var nh = Int(Pointer(to=self.fn_nw_get_height).unsafe_bitcast[GetDimFn]()[unsafe_offset=0](native_window_ptr))
            if nw > 0 and nh > 0:
                w = nw
                h = nh
        if w > 0:
            self.width = w
        if h > 0:
            self.height = h
        self.push_lifecycle_event(LIFECYCLE_SURFACE_RESTORED, self.width, self.height)

    def on_native_window_resized(mut self, native_window_ptr: UInt64 = 0, width: Int = 0, height: Int = 0):
        """Handles `ANativeActivityCallbacks.onNativeWindowResized`: refreshes `ANativeWindow`
        dimensions, flags `swapchain_needs_recreate = True`, and enqueues `LIFECYCLE_SURFACE_RESTORED`
        with `reason_code = 1` so `GameRuntime` cleanly recreates the Vulkan swapchain (#032)."""
        if native_window_ptr != 0:
            self.contract.native_window_ptr = native_window_ptr
        var nw_ptr = self.contract.native_window_ptr
        var w = width
        var h = height
        if nw_ptr != 0 and self.fn_nw_get_width != 0 and self.fn_nw_get_height != 0:
            comptime GetDimFn = def(UInt64) thin abi("C") -> Int32
            var nw = Int(Pointer(to=self.fn_nw_get_width).unsafe_bitcast[GetDimFn]()[unsafe_offset=0](nw_ptr))
            var nh = Int(Pointer(to=self.fn_nw_get_height).unsafe_bitcast[GetDimFn]()[unsafe_offset=0](nw_ptr))
            if nw > 0 and nh > 0:
                w = nw
                h = nh
        if w > 0:
            self.width = w
        if h > 0:
            self.height = h
        self.swapchain_needs_recreate = True
        self.resize_event_count += 1
        self.push_lifecycle_event(LIFECYCLE_SURFACE_RESTORED, self.width, self.height, 1)

    def consume_swapchain_recreate(mut self) -> Bool:
        """Returns True once when an `ANativeWindow` resize/rotation requires Vulkan swapchain recreation."""
        var needed = self.swapchain_needs_recreate
        self.swapchain_needs_recreate = False
        return needed

    def on_native_window_destroyed(mut self):
        """Handles `ANativeActivityCallbacks.onNativeWindowDestroyed` and enqueues `LIFECYCLE_SURFACE_LOST`."""
        self.contract.native_window_ptr = 0
        self.gpu_swapchain = 0
        self.push_lifecycle_event(LIFECYCLE_SURFACE_LOST, 0, 0)

    def attach_input_queue(mut self, queue_ptr: UInt64):
        """Attaches an Android `AInputQueue*` to the current `ALooper`."""
        if self.input_queue_ptr != 0 and self.fn_iq_detach_looper != 0:
            comptime DetachFn = def(UInt64) thin abi("C") -> None
            Pointer(to=self.fn_iq_detach_looper).unsafe_bitcast[DetachFn]()[unsafe_offset=0](self.input_queue_ptr)
        self.input_queue_ptr = queue_ptr
        if queue_ptr != 0 and self.looper_ptr != 0 and self.fn_iq_attach_looper != 0:
            comptime AttachFn = def(UInt64, UInt64, Int32, Int, Int) thin abi("C") -> None
            Pointer(to=self.fn_iq_attach_looper).unsafe_bitcast[AttachFn]()[unsafe_offset=0](
                queue_ptr, self.looper_ptr, ALOOPER_IDENT_INPUT, 0, 0
            )

    def push_lifecycle_event(mut self, kind: Int, width: Int = 0, height: Int = 0, reason_code: Int = 0):
        var ts = Int64(get_time() * 1_000_000_000.0)
        self.lifecycle_queue.append(LifecycleEvent(kind, ts, width, height, reason_code))
        if kind == LIFECYCLE_PAUSE:
            self.paused = True
            self.focused = False
        elif kind == LIFECYCLE_RESUME:
            self.paused = False
            self.focused = True
        elif kind == LIFECYCLE_AUDIO_INTERRUPTION:
            if reason_code == AUDIO_INTERRUPTION_BEGAN:
                self.audio_interrupted = True
            else:
                self.audio_interrupted = False
        elif kind == LIFECYCLE_TERMINATE:
            self.close_requested = True

    def on_audio_focus_change(mut self, focus_change: Int):
        """Handles an Android `AudioManager.OnAudioFocusChangeListener` transition deterministically (#032)."""
        self.audio_interruption_count += 1
        _ab_store(_AB_AUDIO_INTERRUPT_COUNT, Int64(self.audio_interruption_count))
        if focus_change <= 0:
            self.audio_interrupted = True
            _ab_store(_AB_AUDIO_INTERRUPTED, Int64(1))
            self.push_lifecycle_event(
                LIFECYCLE_AUDIO_INTERRUPTION, self.width, self.height, AUDIO_INTERRUPTION_BEGAN
            )
        else:
            self.audio_interrupted = False
            _ab_store(_AB_AUDIO_INTERRUPTED, Int64(0))
            self.push_lifecycle_event(
                LIFECYCLE_AUDIO_INTERRUPTION, self.width, self.height, AUDIO_INTERRUPTION_ENDED
            )

    def on_pause(mut self):
        self.push_lifecycle_event(LIFECYCLE_PAUSE, self.width, self.height)

    def on_resume(mut self):
        self.push_lifecycle_event(LIFECYCLE_RESUME, self.width, self.height)

    def on_low_memory(mut self, level: Int = 1):
        self.push_lifecycle_event(LIFECYCLE_LOW_MEMORY, self.width, self.height, level)

    def on_terminate(mut self):
        self.push_lifecycle_event(LIFECYCLE_TERMINATE, 0, 0)

    def set_safe_area_insets(mut self, top: Float32, bottom: Float32, left: Float32, right: Float32):
        self.safe_insets = SafeAreaInsets(top, bottom, left, right).clamped()

    def set_thermal_power_state(mut self, state: ThermalPowerState):
        self.thermal_state = state

    def refresh_thermal_power_sysfs(mut self):
        """Refreshes battery & thermal headroom from Android/Linux `/sys/class/` when readable."""
        comptime if CompilationTarget.is_linux():
            var cap_bytes = read_stream("/sys/class/power_supply/battery/capacity", 64)
            if len(cap_bytes) > 0:
                var pct = _parse_int_from_ascii(cap_bytes)
                if pct >= 0 and pct <= 100:
                    self.thermal_state.battery_percent = Float32(pct)
                    self.thermal_state.power_source = POWER_SOURCE_BATTERY
                    if pct <= 15:
                        self.thermal_state.low_power_mode = True
            var temp_bytes = read_stream("/sys/class/thermal/thermal_zone0/temp", 64)
            if len(temp_bytes) > 0:
                var mc = _parse_int_from_ascii(temp_bytes)
                if mc >= 85000:
                    self.thermal_state.thermal_state = THERMAL_CRITICAL
                elif mc >= 72000:
                    self.thermal_state.thermal_state = THERMAL_SERIOUS
                elif mc >= 58000:
                    self.thermal_state.thermal_state = THERMAL_FAIR
                elif mc > 0:
                    self.thermal_state.thermal_state = THERMAL_NOMINAL

    def inject_touch_event(
        mut self,
        touch_id: Int,
        phase: Int,
        x: Float32,
        y: Float32,
        pressure: Float32 = 1.0,
        radius_px: Float32 = 16.0,
    ):
        """Queues a touch sample (from JNI/NDK or host unit tests) for delivery on next `poll_events`."""
        self.pending_touches.append(PendingTouchEvent(touch_id, phase, x, y, pressure, radius_px))

    def inject_imu_sample(
        mut self,
        gx: Float32,
        gy: Float32,
        gz: Float32,
        ax: Float32,
        ay: Float32,
        az: Float32,
        timestamp_ns: Int64 = 0,
    ):
        """Stages a 6-DOF gyroscope/accelerometer sample for delivery into `InputState.set_imu_sample`."""
        self.last_gyro_x = gx
        self.last_gyro_y = gy
        self.last_gyro_z = gz
        self.last_accel_x = ax
        self.last_accel_y = ay
        self.last_accel_z = az
        self.imu_timestamp_ns = timestamp_ns
        self.imu_dirty = True

    def read_asset_bytes(mut self, rel_path: String) -> List[UInt8]:
        """Reads an asset from APK `AAssetManager` when bound, or falls back to local filesystem in host mode."""
        if rel_path.byte_length() == 0:
            return List[UInt8]()
        if self.contract.asset_manager_ptr != 0 and self.fn_am_open != 0 and self.fn_asset_len != 0 and self.fn_asset_read != 0 and self.fn_asset_close != 0:
            var path_owned = rel_path
            comptime OpenAssetFn = def(UInt64, Int, Int32) thin abi("C") -> UInt64
            comptime LenAssetFn = def(UInt64) thin abi("C") -> Int64
            comptime ReadAssetFn = def(UInt64, Int, Int) thin abi("C") -> Int32
            comptime CloseAssetFn = def(UInt64) thin abi("C") -> None
            var asset = Pointer(to=self.fn_am_open).unsafe_bitcast[OpenAssetFn]()[unsafe_offset=0](
                self.contract.asset_manager_ptr,
                Int(path_owned.as_c_string_span().ptr()),
                AASSET_MODE_BUFFER,
            )
            if asset == 0:
                return List[UInt8]()
            var size = Int(Pointer(to=self.fn_asset_len).unsafe_bitcast[LenAssetFn]()[unsafe_offset=0](asset))
            var out = List[UInt8]()
            if size > 0 and size <= 256 * 1024 * 1024:
                out = List[UInt8](length=size, fill=0)
                var got = Int(Pointer(to=self.fn_asset_read).unsafe_bitcast[ReadAssetFn]()[unsafe_offset=0](
                    asset, Int(out.unsafe_ptr()), size
                ))
                if got < 0:
                    out.clear()
                elif got < size:
                    out.resize(got, 0)
            Pointer(to=self.fn_asset_close).unsafe_bitcast[CloseAssetFn]()[unsafe_offset=0](asset)
            return out^
        return read_bytes(rel_path)

    def save_directory(self, app_id: String = "com.flint.app") -> String:
        return sandboxed_save_directory(TARGET_OS_ANDROID, app_id, self.contract.internal_data_path)

    def active(self) -> Bool:
        return self.initialized and not self.close_requested

    def presents_on_gpu(self) -> Bool:
        return self.gpu_swapchain != 0

    def sync_native_activity_bridge(mut self):
        """Drains pending `ANativeActivity_onCreate` / `ANativeActivityCallbacks` updates
        (surface lifecycle, input queue, content-rect safe-area insets, and lifecycle ring)."""
        if _ab_load(_AB_BOUND_DIRTY) != 0:
            _ab_store(_AB_BOUND_DIRTY, Int64(0))
            var act = UInt64(_ab_load(_AB_ACTIVITY_PTR))
            var vm = UInt64(_ab_load(_AB_VM_PTR))
            var clazz = UInt64(_ab_load(_AB_ACTIVITY_CLAZZ))
            var am = UInt64(_ab_load(_AB_ASSET_MGR_PTR))
            var data_path = _read_c_string_from_addr(Int(_ab_load(_AB_DATA_PATH_PTR)))
            var sdk = Int(_ab_load(_AB_SDK_VERSION))
            self.bind_native_activity(act, vm, am, data_path, sdk if sdk > 0 else 33, clazz)

        var win_dirty = _ab_load(_AB_WINDOW_DIRTY)
        if win_dirty != 0:
            _ab_store(_AB_WINDOW_DIRTY, Int64(0))
            var nw_ptr = UInt64(_ab_load(_AB_WINDOW_PTR))
            if (win_dirty & Int64(2)) != 0 and nw_ptr == 0:
                self.on_native_window_destroyed()
            elif (win_dirty & Int64(1)) != 0:
                self.on_native_window_created(nw_ptr)
            elif (win_dirty & Int64(4)) != 0:
                self.on_native_window_resized(nw_ptr)

        var iq_dirty = _ab_load(_AB_INPUT_DIRTY)
        if iq_dirty != 0:
            _ab_store(_AB_INPUT_DIRTY, Int64(0))
            self.attach_input_queue(UInt64(_ab_load(_AB_INPUT_QUEUE_PTR)))

        if _ab_load(_AB_RECT_DIRTY) != 0:
            _ab_store(_AB_RECT_DIRTY, Int64(0))
            var left = Float32(max(Int64(0), _ab_load(_AB_RECT_LEFT)))
            var top = Float32(max(Int64(0), _ab_load(_AB_RECT_TOP)))
            var right_edge = Int(_ab_load(_AB_RECT_RIGHT))
            var bottom_edge = Int(_ab_load(_AB_RECT_BOTTOM))
            var right = Float32(max(0, self.width - right_edge)) if right_edge > 0 else Float32(0.0)
            var bottom = Float32(max(0, self.height - bottom_edge)) if bottom_edge > 0 else Float32(0.0)
            self.set_safe_area_insets(top, bottom, left, right)

        if _ab_load(_AB_IME_DIRTY) != 0:
            _ab_store(_AB_IME_DIRTY, Int64(0))
            var ime_h = Float32(max(Int64(0), _ab_load(_AB_IME_INSET_HEIGHT)))
            var ime_vis = _ab_load(_AB_IME_VISIBLE) != Int64(0)
            self.on_window_insets_changed(ime_h, ime_vis)

        var wr = Int(_ab_load(_AB_LIFECYCLE_WR))
        var rd = Int(_ab_load(_AB_LIFECYCLE_RD))
        if wr - rd > _AB_LIFECYCLE_RING_CAP:
            rd = wr - _AB_LIFECYCLE_RING_CAP
        while rd < wr:
            var packed = _ab_load(_AB_LIFECYCLE_RING_BASE + (rd % _AB_LIFECYCLE_RING_CAP))
            var kind = Int(packed & Int64(0xFFFFFFFF))
            var reason = Int((packed >> Int64(32)) & Int64(0xFFFFFFFF))
            if kind != LIFECYCLE_NONE:
                self.push_lifecycle_event(kind, self.width, self.height, reason)
            rd += 1
        _ab_store(_AB_LIFECYCLE_RD, Int64(rd))

        var twr = Int(_ab_load(_AB_IME_TEXT_WR))
        var trd = Int(_ab_load(_AB_IME_TEXT_RD))
        if twr - trd > _AB_IME_TEXT_RING_CAP:
            trd = twr - _AB_IME_TEXT_RING_CAP
        while trd < twr:
            var b = UInt8(_ab_load(_AB_IME_TEXT_RING_BASE + (trd % _AB_IME_TEXT_RING_CAP)) & Int64(0xFF))
            self.pending_text_bytes.append(b)
            trd += 1
        _ab_store(_AB_IME_TEXT_RD, Int64(trd))
        var dels = Int(_ab_load(_AB_IME_DELETE_COUNT))
        if dels > 0:
            self.pending_delete_backwards += dels
            _ab_store(_AB_IME_DELETE_COUNT, Int64(0))
        self.audio_interrupted = _ab_load(_AB_AUDIO_INTERRUPTED) != Int64(0)
        self.audio_interruption_count = Int(_ab_load(_AB_AUDIO_INTERRUPT_COUNT))

    def map_keycode_to_unicode_jni(mut self, device_id: Int, keycode: Int, meta_state: Int) -> Int:
        """Maps an Android `AKeyEvent` `(device_id, keycode, meta_state)` to a Unicode scalar via JNI
        `KeyCharacterMap.load(deviceId).getUnicodeChar(keycode, metaState)` (#032)."""
        if self.contract.java_vm_ptr == 0 or keycode <= 0:
            return 0
        var att = _jni_attach_current_thread(self.contract.java_vm_ptr)
        var env = att[0]
        var did_attach = att[1]
        self.jni_last_attached = did_attach
        if env == 0:
            return 0
        var env_vtbl = _jni_vtbl_ptr(env)
        var codepoint = 0
        if env_vtbl != 0:
            var kcm_cls = _jni_find_class(env, env_vtbl, "android/view/KeyCharacterMap")
            if kcm_cls != 0:
                var mid_load = _jni_get_static_method_id(
                    env, env_vtbl, kcm_cls, "load", "(I)Landroid/view/KeyCharacterMap;"
                )
                var load_args = List[Int64](length=1, fill=Int64(device_id))
                var kcm = _jni_call_static_obj_a(env, env_vtbl, kcm_cls, mid_load, Int(load_args.unsafe_ptr()))
                _ = len(load_args)
                if kcm != 0:
                    var mid_uc = _jni_get_method_id(env, env_vtbl, kcm_cls, "getUnicodeChar", "(II)I")
                    var uc_args = List[Int64](length=2, fill=Int64(0))
                    uc_args[0] = Int64(keycode)
                    uc_args[1] = Int64(meta_state)
                    var raw_cp = Int(_jni_call_int_a(env, env_vtbl, kcm, mid_uc, Int(uc_args.unsafe_ptr())))
                    _ = len(uc_args)
                    # Mask out Android KeyCharacterMap.COMBINING_ACCENT (0x80000000) dead-key bit
                    if raw_cp > 0 and (raw_cp & 0x7FFFFFFF) >= 0x20:
                        codepoint = raw_cp & 0x7FFFFFFF
                    _jni_del_local(env, env_vtbl, kcm)
                _jni_del_local(env, env_vtbl, kcm_cls)
            _jni_clear_exception(env, env_vtbl)
        _jni_detach_if_attached(self.contract.java_vm_ptr, did_attach)
        return codepoint

    def initialize(mut self, width: Int, height: Int) -> Bool:
        """Initializes `ALooper`, `ASensorManager` (accelerometer + gyroscope), and NDK symbol table."""
        self.width = max(16, width)
        self.height = max(16, height)
        self.close_requested = False
        self.initialized = True
        self.sync_native_activity_bridge()
        if self._load_ndk_symbols():
            if self.fn_looper_for_thread != 0:
                comptime ForThreadFn = def() thin abi("C") -> UInt64
                self.looper_ptr = Pointer(to=self.fn_looper_for_thread).unsafe_bitcast[ForThreadFn]()[unsafe_offset=0]()
            if self.looper_ptr == 0 and self.fn_looper_prepare != 0:
                comptime PrepareFn = def(Int32) thin abi("C") -> UInt64
                self.looper_ptr = Pointer(to=self.fn_looper_prepare).unsafe_bitcast[PrepareFn]()[unsafe_offset=0](
                    ALOOPER_PREPARE_ALLOW_NON_CALLBACKS
                )
            if self.looper_ptr != 0 and self.fn_sm_get_instance != 0 and self.fn_sm_create_queue != 0:
                comptime GetMgrFn = def() thin abi("C") -> UInt64
                comptime GetDefFn = def(UInt64, Int32) thin abi("C") -> UInt64
                comptime CreateQFn = def(UInt64, UInt64, Int32, Int, Int) thin abi("C") -> UInt64
                comptime EnableFn = def(UInt64, UInt64) thin abi("C") -> Int32
                comptime RateFn = def(UInt64, UInt64, Int32) thin abi("C") -> Int32
                self.sensor_manager_ptr = Pointer(to=self.fn_sm_get_instance).unsafe_bitcast[GetMgrFn]()[unsafe_offset=0]()
                if self.sensor_manager_ptr != 0:
                    self.sensor_queue_ptr = Pointer(to=self.fn_sm_create_queue).unsafe_bitcast[CreateQFn]()[unsafe_offset=0](
                        self.sensor_manager_ptr, self.looper_ptr, ALOOPER_IDENT_SENSOR, 0, 0
                    )
                    if self.sensor_queue_ptr != 0 and self.fn_sm_get_default != 0:
                        self.accel_sensor_ptr = Pointer(to=self.fn_sm_get_default).unsafe_bitcast[GetDefFn]()[unsafe_offset=0](
                            self.sensor_manager_ptr, ASENSOR_TYPE_ACCELEROMETER
                        )
                        self.gyro_sensor_ptr = Pointer(to=self.fn_sm_get_default).unsafe_bitcast[GetDefFn]()[unsafe_offset=0](
                            self.sensor_manager_ptr, ASENSOR_TYPE_GYROSCOPE
                        )
                        if self.accel_sensor_ptr != 0 and self.fn_sq_enable != 0:
                            _ = Pointer(to=self.fn_sq_enable).unsafe_bitcast[EnableFn]()[unsafe_offset=0](
                                self.sensor_queue_ptr, self.accel_sensor_ptr
                            )
                            if self.fn_sq_set_rate != 0:
                                _ = Pointer(to=self.fn_sq_set_rate).unsafe_bitcast[RateFn]()[unsafe_offset=0](
                                    self.sensor_queue_ptr, self.accel_sensor_ptr, Int32(16667)
                                )
                        if self.gyro_sensor_ptr != 0 and self.fn_sq_enable != 0:
                            _ = Pointer(to=self.fn_sq_enable).unsafe_bitcast[EnableFn]()[unsafe_offset=0](
                                self.sensor_queue_ptr, self.gyro_sensor_ptr
                            )
                            if self.fn_sq_set_rate != 0:
                                _ = Pointer(to=self.fn_sq_set_rate).unsafe_bitcast[RateFn]()[unsafe_offset=0](
                                    self.sensor_queue_ptr, self.gyro_sensor_ptr, Int32(16667)
                                )
        self.refresh_thermal_power_sysfs()
        return True

    def _drain_ndk_input_queue(mut self):
        if self.input_queue_ptr == 0 or self.fn_iq_get_event == 0 or self.fn_ie_get_type == 0:
            return
        comptime GetEvFn = def(UInt64, Int) thin abi("C") -> Int32
        comptime PreDispFn = def(UInt64, UInt64) thin abi("C") -> Int32
        comptime FinishFn = def(UInt64, UInt64, Int32) thin abi("C") -> None
        comptime GetTypeFn = def(UInt64) thin abi("C") -> Int32
        comptime MotionI32Fn = def(UInt64) thin abi("C") -> Int32
        comptime MotionPtrI32Fn = def(UInt64, Int) thin abi("C") -> Int32
        comptime MotionPtrF32Fn = def(UInt64, Int) thin abi("C") -> Float32
        for _ in range(64):
            var ev_ptr = UInt64(0)
            var rc = Pointer(to=self.fn_iq_get_event).unsafe_bitcast[GetEvFn]()[unsafe_offset=0](
                self.input_queue_ptr, Int(Pointer(to=ev_ptr))
            )
            if rc < 0 or ev_ptr == 0:
                break
            if self.fn_iq_pre_dispatch != 0:
                if Pointer(to=self.fn_iq_pre_dispatch).unsafe_bitcast[PreDispFn]()[unsafe_offset=0](
                    self.input_queue_ptr, ev_ptr
                ) != 0:
                    continue
            var handled = Int32(0)
            var ev_type = Pointer(to=self.fn_ie_get_type).unsafe_bitcast[GetTypeFn]()[unsafe_offset=0](ev_ptr)
            var ev_source = (
                Pointer(to=self.fn_ie_get_source).unsafe_bitcast[GetTypeFn]()[unsafe_offset=0](ev_ptr)
                if self.fn_ie_get_source != 0
                else Int32(0)
            )
            var is_joystick_motion = (ev_source & AINPUT_SOURCE_JOYSTICK) == AINPUT_SOURCE_JOYSTICK
            var ev_dev_id = (
                Int(Pointer(to=self.fn_ie_get_device_id).unsafe_bitcast[MotionI32Fn]()[unsafe_offset=0](ev_ptr))
                if self.fn_ie_get_device_id != 0
                else -1
            )
            if ev_type == AINPUT_EVENT_TYPE_MOTION and is_joystick_motion and self.fn_me_get_axis_value != 0:
                var pad_slot = self.resolve_gamepad_slot_for_device(ev_dev_id)
                comptime MotionAxisFn = def(UInt64, Int32, Int) thin abi("C") -> Float32
                var axes_to_poll = Array[Int32, 8](fill=Int32(0))
                axes_to_poll[0] = AMOTION_EVENT_AXIS_X
                axes_to_poll[1] = AMOTION_EVENT_AXIS_Y
                axes_to_poll[2] = AMOTION_EVENT_AXIS_Z
                axes_to_poll[3] = AMOTION_EVENT_AXIS_RZ
                axes_to_poll[4] = AMOTION_EVENT_AXIS_LTRIGGER
                axes_to_poll[5] = AMOTION_EVENT_AXIS_RTRIGGER
                axes_to_poll[6] = AMOTION_EVENT_AXIS_HAT_X
                axes_to_poll[7] = AMOTION_EVENT_AXIS_HAT_Y
                for ai in range(8):
                    var ax_code = axes_to_poll[ai]
                    var ax_val = Pointer(to=self.fn_me_get_axis_value).unsafe_bitcast[MotionAxisFn]()[unsafe_offset=0](
                        ev_ptr, ax_code, 0
                    )
                    self.pending_gamepad_events.append(AndroidGamepadEvent(pad_slot, True, ax_code, ax_val, False))
                handled = Int32(1)
            elif ev_type == AINPUT_EVENT_TYPE_MOTION and self.fn_me_get_action != 0 and self.fn_me_get_ptr_count != 0:
                var raw_act = Pointer(to=self.fn_me_get_action).unsafe_bitcast[MotionI32Fn]()[unsafe_offset=0](ev_ptr)
                var act = raw_act & AMOTION_EVENT_ACTION_MASK
                var act_idx = Int((raw_act >> AMOTION_EVENT_ACTION_POINTER_INDEX_SHIFT) & 0xFF)
                var count = Int(Pointer(to=self.fn_me_get_ptr_count).unsafe_bitcast[MotionI32Fn]()[unsafe_offset=0](ev_ptr))
                for pi in range(count):
                    var pid = pi
                    if self.fn_me_get_ptr_id != 0:
                        pid = Int(Pointer(to=self.fn_me_get_ptr_id).unsafe_bitcast[MotionPtrI32Fn]()[unsafe_offset=0](ev_ptr, pi))
                    var tx = Float32(0.0)
                    var ty = Float32(0.0)
                    var tp = Float32(1.0)
                    var tr = Float32(16.0)
                    if self.fn_me_get_x != 0:
                        tx = Pointer(to=self.fn_me_get_x).unsafe_bitcast[MotionPtrF32Fn]()[unsafe_offset=0](ev_ptr, pi)
                    if self.fn_me_get_y != 0:
                        ty = Pointer(to=self.fn_me_get_y).unsafe_bitcast[MotionPtrF32Fn]()[unsafe_offset=0](ev_ptr, pi)
                    if self.fn_me_get_pressure != 0:
                        tp = Pointer(to=self.fn_me_get_pressure).unsafe_bitcast[MotionPtrF32Fn]()[unsafe_offset=0](ev_ptr, pi)
                    if self.fn_me_get_size != 0:
                        tr = max(Float32(4.0), Pointer(to=self.fn_me_get_size).unsafe_bitcast[MotionPtrF32Fn]()[unsafe_offset=0](ev_ptr, pi) * Float32(32.0))
                    var phase = TOUCH_PHASE_MOVED
                    if act == AMOTION_EVENT_ACTION_DOWN or (act == AMOTION_EVENT_ACTION_POINTER_DOWN and pi == act_idx):
                        phase = TOUCH_PHASE_BEGAN
                    elif act == AMOTION_EVENT_ACTION_UP or (act == AMOTION_EVENT_ACTION_POINTER_UP and pi == act_idx):
                        phase = TOUCH_PHASE_ENDED
                    elif act == AMOTION_EVENT_ACTION_CANCEL:
                        phase = TOUCH_PHASE_CANCELLED
                    self.pending_touches.append(PendingTouchEvent(pid, phase, tx, ty, tp, tr))
                handled = Int32(1)
            elif ev_type == AINPUT_EVENT_TYPE_KEY and self.fn_ke_get_action != 0 and self.fn_ke_get_keycode != 0:
                var kact = Pointer(to=self.fn_ke_get_action).unsafe_bitcast[MotionI32Fn]()[unsafe_offset=0](ev_ptr)
                var kcode = Int(Pointer(to=self.fn_ke_get_keycode).unsafe_bitcast[MotionI32Fn]()[unsafe_offset=0](ev_ptr))
                var from_gamepad = (
                    (ev_source & AINPUT_SOURCE_GAMEPAD) == AINPUT_SOURCE_GAMEPAD
                    or (ev_source & AINPUT_SOURCE_DPAD) == AINPUT_SOURCE_DPAD
                )
                if android_keycode_to_pad_control(kcode, include_dpad=from_gamepad) >= 0:
                    var pad_slot = self.resolve_gamepad_slot_for_device(ev_dev_id)
                    self.pending_gamepad_events.append(
                        AndroidGamepadEvent(pad_slot, False, Int32(kcode), Float32(0.0), kact == AKEY_EVENT_ACTION_DOWN)
                    )
                    handled = Int32(1)
                var flint_k = android_keycode_to_flint_key(kcode)
                if flint_k >= 0:
                    self.pending_keys.append(flint_k)
                    self.pending_key_down.append(kact == AKEY_EVENT_ACTION_DOWN)
                    handled = Int32(1)
                if kact == AKEY_EVENT_ACTION_DOWN:
                    if kcode == 67:  # AKEYCODE_DEL
                        self.pending_delete_backwards += 1
                        handled = Int32(1)
                    else:
                        var meta = (
                            Int(Pointer(to=self.fn_ke_get_meta_state).unsafe_bitcast[MotionI32Fn]()[unsafe_offset=0](ev_ptr))
                            if self.fn_ke_get_meta_state != 0
                            else 0
                        )
                        var dev_id = (
                            Int(Pointer(to=self.fn_ie_get_device_id).unsafe_bitcast[MotionI32Fn]()[unsafe_offset=0](ev_ptr))
                            if self.fn_ie_get_device_id != 0
                            else -1
                        )
                        var cp = self.map_keycode_to_unicode_jni(dev_id, kcode, meta)
                        if cp == 0 and self.contract.java_vm_ptr == 0:
                            cp = android_keycode_to_unicode_fallback(kcode, meta)
                        if cp > 0 and encode_unicode_codepoint_utf8(cp, self.pending_text_bytes):
                            handled = Int32(1)
            if self.fn_iq_finish_event != 0:
                Pointer(to=self.fn_iq_finish_event).unsafe_bitcast[FinishFn]()[unsafe_offset=0](
                    self.input_queue_ptr, ev_ptr, handled
                )

    def _drain_ndk_sensors(mut self):
        if self.sensor_queue_ptr == 0 or self.fn_sq_get_events == 0:
            return
        comptime GetSensorsFn = def(UInt64, Int, Int) thin abi("C") -> Int32
        var buf = List[UInt8](length=ASENSOR_EVENT_BYTES * 8, fill=0)
        var n = Int(Pointer(to=self.fn_sq_get_events).unsafe_bitcast[GetSensorsFn]()[unsafe_offset=0](
            self.sensor_queue_ptr, Int(buf.unsafe_ptr()), 8
        ))
        for i in range(max(0, min(8, n))):
            var base = i * ASENSOR_EVENT_BYTES
            # `ASensorEvent` LP64 layout: version(0), sensor(4), type(8), reserved0(12), timestamp(16..23), data[0..2](24..35)
            var stype = Int32(
                UInt32(buf[base + 8])
                | (UInt32(buf[base + 9]) << 8)
                | (UInt32(buf[base + 10]) << 16)
                | (UInt32(buf[base + 11]) << 24)
            )
            var ts = Int64(0)
            for b in range(8):
                ts |= Int64(buf[base + 16 + b]) << Int64(b * 8)
            var x = _read_f32_le(buf, base + 24)
            var y = _read_f32_le(buf, base + 28)
            var z = _read_f32_le(buf, base + 32)
            if stype == ASENSOR_TYPE_ACCELEROMETER:
                self.last_accel_x = x
                self.last_accel_y = y
                self.last_accel_z = z
                self.imu_timestamp_ns = ts
                self.imu_dirty = True
            elif stype == ASENSOR_TYPE_GYROSCOPE:
                self.last_gyro_x = x
                self.last_gyro_y = y
                self.last_gyro_z = z
                self.imu_timestamp_ns = ts
                self.imu_dirty = True
        _ = buf^

    def poll_events(mut self, mut input: InputState):
        self.sync_native_activity_bridge()
        if self.looper_ptr != 0 and self.fn_looper_poll_once != 0:
            comptime PollOnceFn = def(Int32, Int, Int, Int) thin abi("C") -> Int32
            for _ in range(8):
                var ident = Pointer(to=self.fn_looper_poll_once).unsafe_bitcast[PollOnceFn]()[unsafe_offset=0](
                    Int32(0), 0, 0, 0
                )
                if ident < 0:
                    break
                if ident == ALOOPER_IDENT_INPUT:
                    self._drain_ndk_input_queue()
                elif ident == ALOOPER_IDENT_SENSOR:
                    self._drain_ndk_sensors()
        else:
            self._drain_ndk_input_queue()
            self._drain_ndk_sensors()

        for i in range(len(self.pending_touches)):
            var te = self.pending_touches[i]
            if te.phase == TOUCH_PHASE_BEGAN:
                _ = input.touch_begin(te.touch_id, te.x, te.y, te.pressure, te.radius_px)
            elif te.phase == TOUCH_PHASE_MOVED:
                if not input.touch_move(te.touch_id, te.x, te.y, te.pressure, te.radius_px):
                    _ = input.touch_begin(te.touch_id, te.x, te.y, te.pressure, te.radius_px)
            elif te.phase == TOUCH_PHASE_ENDED:
                _ = input.touch_end(te.touch_id, cancelled=False)
            elif te.phase == TOUCH_PHASE_CANCELLED:
                _ = input.touch_end(te.touch_id, cancelled=True)
        self.pending_touches.clear()

        for i in range(len(self.pending_keys)):
            input.set_key(self.pending_keys[i], self.pending_key_down[i])
        self.pending_keys.clear()
        self.pending_key_down.clear()

        for i in range(len(self.pending_gamepad_events)):
            var ge = self.pending_gamepad_events[i]
            if ge.slot >= 0 and ge.slot < MAX_PADS:
                self.gamepad_connected[ge.slot] = True
            if ge.is_axis:
                _ = apply_android_gamepad_axis(input, ge.slot, ge.code, ge.value)
            else:
                _ = apply_android_gamepad_button(input, ge.slot, Int(ge.code), ge.down, include_dpad=True)
        self.pending_gamepad_events.clear()

        for slot in range(min(MAX_PADS, len(input.pads))):
            if self.gamepad_connected[slot]:
                input.pads[slot].connected = True
                if self.gamepad_vendor_ids[slot] != UInt16(0):
                    input.pads[slot].vendor_id = self.gamepad_vendor_ids[slot]
                    input.pads[slot].sony_layout = (self.gamepad_vendor_ids[slot] == VENDOR_ID_SONY)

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
        """Creates a `VK_KHR_android_surface` (`vkCreateAndroidSurfaceKHR`) and Vulkan swapchain for `ANativeWindow*`."""
        if not self.contract.validate_surface_ready() or vk.device == 0 or not vk.has_swapchain:
            self.last_error = "Android ANativeWindow or Vulkan device unavailable"
            return SwapchainHandle()
        var fn_create = vk.instance_call("vkCreateAndroidSurfaceKHR")
        if fn_create == 0:
            self.last_error = "vkCreateAndroidSurfaceKHR not available in Vulkan instance"
            return SwapchainHandle()
        vk.rewind()
        var info = vk.scratch(32)
        put32(info, VK_STRUCTURE_TYPE_ANDROID_SURFACE_CREATE_INFO_KHR)
        put64(info + 8, 0)
        put32(info + 16, 0)
        put64(info + 24, Int(self.contract.native_window_ptr))
        var slot = vk.scratch(8)
        if not vk.check(call4(fn_create, vk.instance, info, 0, slot), "vkCreateAndroidSurfaceKHR"):
            self.last_error = vk.error
            return SwapchainHandle()
        vk.surface = get64(slot)
        self.vk_surface = vk.surface
        var supported = vk.scratch(8)
        if not vk.check(
            call4(vk.instance_call("vkGetPhysicalDeviceSurfaceSupportKHR"), vk.physical, Int(vk.family), vk.surface, supported),
            "vkGetPhysicalDeviceSurfaceSupportKHR",
        ):
            self.last_error = vk.error
            return SwapchainHandle()
        if get32(supported) == 0:
            self.last_error = "Vulkan queue cannot present to Android ANativeWindow"
            return SwapchainHandle()
        vk.rewind()
        for _ in range(2):
            vk.acquire_semaphores.append(vk.create_binary_semaphore())
        var sw = width if width > 0 else self.width
        var sh = height if height > 0 else self.height
        if not vk.create_swapchain(sw, sh, prefer_mailbox=prefer_mailbox, prefer_hdr10=prefer_hdr10):
            self.last_error = vk.error
            return SwapchainHandle()
        self.gpu_swapchain = UInt64(vk.swapchain)
        self.width = vk.swapchain_width
        self.height = vk.swapchain_height
        self.swapchain_needs_recreate = False
        return SwapchainHandle(
            vk.surface,
            vk.swapchain,
            vk.swapchain_width,
            vk.swapchain_height,
            vk.swapchain_format,
            vk.swapchain_color_space,
            vk.swapchain_present_mode,
            len(vk.images),
            vk.is_hdr,
        )

    def detach_vulkan(mut self, mut vk: VulkanGpu) -> Bool:
        vk.close_swapchain()
        self.gpu_swapchain = 0
        self.vk_surface = 0
        return self.active()

    def present_argb(mut self, pixels: List[UInt32], width: Int, height: Int):
        """CPU software-present fallback via `ANativeWindow_lock` / `ANativeWindow_unlockAndPost`."""
        if self.gpu_swapchain != 0 or width <= 0 or height <= 0 or len(pixels) < width * height:
            return
        if self.contract.native_window_ptr != 0 and self.fn_nw_lock != 0 and self.fn_nw_unlock_post != 0:
            if self.fn_nw_set_geom != 0:
                comptime SetGeomFn = def(UInt64, Int32, Int32, Int32) thin abi("C") -> Int32
                _ = Pointer(to=self.fn_nw_set_geom).unsafe_bitcast[SetGeomFn]()[unsafe_offset=0](
                    self.contract.native_window_ptr, Int32(width), Int32(height), WINDOW_FORMAT_RGBA_8888
                )
            var buf = List[UInt8](length=ANATIVE_WINDOW_BUFFER_BYTES, fill=0)
            comptime LockFn = def(UInt64, Int, Int) thin abi("C") -> Int32
            comptime UnlockFn = def(UInt64) thin abi("C") -> Int32
            if Pointer(to=self.fn_nw_lock).unsafe_bitcast[LockFn]()[unsafe_offset=0](
                self.contract.native_window_ptr, Int(buf.unsafe_ptr()), 0
            ) == 0:
                var bw = Int(UInt32(buf[0]) | (UInt32(buf[1]) << 8) | (UInt32(buf[2]) << 16) | (UInt32(buf[3]) << 24))
                var bh = Int(UInt32(buf[4]) | (UInt32(buf[5]) << 8) | (UInt32(buf[6]) << 16) | (UInt32(buf[7]) << 24))
                var stride = Int(UInt32(buf[8]) | (UInt32(buf[9]) << 8) | (UInt32(buf[10]) << 16) | (UInt32(buf[11]) << 24))
                var bits_addr = 0
                for b in range(8):
                    bits_addr |= Int(buf[16 + b]) << (b * 8)
                if bits_addr != 0 and bw > 0 and bh > 0 and stride >= bw:
                    var cw = min(width, bw)
                    var ch = min(height, bh)
                    for y in range(ch):
                        for x in range(cw):
                            var argb = pixels[y * width + x]
                            var r = (argb >> 16) & 0xFF
                            var g = (argb >> 8) & 0xFF
                            var bl = argb & 0xFF
                            var abgr = UInt32(0xFF000000) | (bl << 16) | (g << 8) | r
                            Pointer[UInt32, origin=MutAnyOrigin](
                                unsafe_from_address=bits_addr + (y * stride + x) * 4
                            )[unsafe_offset=0] = abgr
                _ = Pointer(to=self.fn_nw_unlock_post).unsafe_bitcast[UnlockFn]()[unsafe_offset=0](
                    self.contract.native_window_ptr
                )
            _ = buf^
        self.frames_presented += 1

    def toggle_fullscreen(mut self):
        """Android activities are always fullscreen/immersive."""
        pass

    def should_close(self) -> Bool:
        return self.close_requested

    def framebuffer_size(self) -> Tuple[Int, Int]:
        return (max(1, self.width), max(1, self.height))

    def content_scale(self) -> Float32:
        return self.density_scale

    def clipboard_get(mut self) -> String:
        """Reads UTF-8 text from Android `ClipboardManager.getPrimaryClip()` via JNI (falling back
        to the cached in-process `clipboard_text` when running without a live `JavaVM`, #032)."""
        if self.contract.java_vm_ptr != 0 and self.activity_clazz_ptr != 0:
            var att = _jni_attach_current_thread(self.contract.java_vm_ptr)
            var env = att[0]
            var did_attach = att[1]
            self.jni_last_attached = did_attach
            if env != 0:
                var env_vtbl = _jni_vtbl_ptr(env)
                if env_vtbl != 0:
                    var act_cls = _jni_get_object_class(env, env_vtbl, self.activity_clazz_ptr)
                    var mid_get_svc = _jni_get_method_id(
                        env, env_vtbl, act_cls, "getSystemService", "(Ljava/lang/String;)Ljava/lang/Object;"
                    )
                    var svc_name = _jni_new_string_utf(env, env_vtbl, "clipboard")
                    var svc_args = List[Int64](length=1, fill=Int64(svc_name))
                    var cm = _jni_call_obj_a(
                        env, env_vtbl, self.activity_clazz_ptr, mid_get_svc, Int(svc_args.unsafe_ptr())
                    )
                    _ = len(svc_args)
                    if cm != 0:
                        var cm_cls = _jni_get_object_class(env, env_vtbl, cm)
                        var mid_has = _jni_get_method_id(env, env_vtbl, cm_cls, "hasPrimaryClip", "()Z")
                        var has_clip = True if mid_has == 0 else _jni_call_bool_a(env, env_vtbl, cm, mid_has, 0)
                        if has_clip:
                            var mid_get = _jni_get_method_id(
                                env, env_vtbl, cm_cls, "getPrimaryClip", "()Landroid/content/ClipData;"
                            )
                            var clip = _jni_call_obj_a(env, env_vtbl, cm, mid_get, 0)
                            if clip != 0:
                                var clip_cls = _jni_get_object_class(env, env_vtbl, clip)
                                var mid_cnt = _jni_get_method_id(env, env_vtbl, clip_cls, "getItemCount", "()I")
                                var cnt = Int(_jni_call_int_a(env, env_vtbl, clip, mid_cnt, 0)) if mid_cnt != 0 else 1
                                if cnt > 0:
                                    var mid_item = _jni_get_method_id(
                                        env, env_vtbl, clip_cls, "getItemAt", "(I)Landroid/content/ClipData$Item;"
                                    )
                                    var idx_args = List[Int64](length=1, fill=Int64(0))
                                    var item = _jni_call_obj_a(
                                        env, env_vtbl, clip, mid_item, Int(idx_args.unsafe_ptr())
                                    )
                                    _ = len(idx_args)
                                    if item != 0:
                                        var item_cls = _jni_get_object_class(env, env_vtbl, item)
                                        var mid_txt = _jni_get_method_id(
                                            env, env_vtbl, item_cls, "getText", "()Ljava/lang/CharSequence;"
                                        )
                                        var cs = _jni_call_obj_a(env, env_vtbl, item, mid_txt, 0)
                                        if cs != 0:
                                            var cs_cls = _jni_get_object_class(env, env_vtbl, cs)
                                            var mid_str = _jni_get_method_id(
                                                env, env_vtbl, cs_cls, "toString", "()Ljava/lang/String;"
                                            )
                                            var jstr = _jni_call_obj_a(env, env_vtbl, cs, mid_str, 0)
                                            if jstr != 0:
                                                var got = _jni_read_jstring_utf8(env, env_vtbl, jstr)
                                                if got[0]:
                                                    self.clipboard_text = got[1]
                                                    self.jni_clipboard_get_count += 1
                                                _jni_del_local(env, env_vtbl, jstr)
                                            _jni_del_local(env, env_vtbl, cs_cls)
                                            _jni_del_local(env, env_vtbl, cs)
                                        _jni_del_local(env, env_vtbl, item_cls)
                                        _jni_del_local(env, env_vtbl, item)
                                _jni_del_local(env, env_vtbl, clip_cls)
                                _jni_del_local(env, env_vtbl, clip)
                        _jni_del_local(env, env_vtbl, cm_cls)
                        _jni_del_local(env, env_vtbl, cm)
                    _jni_clear_exception(env, env_vtbl)
                    _jni_del_local(env, env_vtbl, svc_name)
                    _jni_del_local(env, env_vtbl, act_cls)
                _jni_detach_if_attached(self.contract.java_vm_ptr, did_attach)
        return self.clipboard_text

    def clipboard_set(mut self, text: String):
        """Writes UTF-8 text to Android `ClipboardManager.setPrimaryClip(ClipData.newPlainText(...))`
        via JNI and updates the local fallback cache (#032)."""
        self.clipboard_text = text
        if self.contract.java_vm_ptr != 0 and self.activity_clazz_ptr != 0:
            var att = _jni_attach_current_thread(self.contract.java_vm_ptr)
            var env = att[0]
            var did_attach = att[1]
            self.jni_last_attached = did_attach
            if env != 0:
                var env_vtbl = _jni_vtbl_ptr(env)
                if env_vtbl != 0:
                    var act_cls = _jni_get_object_class(env, env_vtbl, self.activity_clazz_ptr)
                    var mid_get_svc = _jni_get_method_id(
                        env, env_vtbl, act_cls, "getSystemService", "(Ljava/lang/String;)Ljava/lang/Object;"
                    )
                    var svc_name = _jni_new_string_utf(env, env_vtbl, "clipboard")
                    var svc_args = List[Int64](length=1, fill=Int64(svc_name))
                    var cm = _jni_call_obj_a(
                        env, env_vtbl, self.activity_clazz_ptr, mid_get_svc, Int(svc_args.unsafe_ptr())
                    )
                    _ = len(svc_args)
                    if cm != 0:
                        var clip_cls = _jni_find_class(env, env_vtbl, "android/content/ClipData")
                        var mid_plain = _jni_get_static_method_id(
                            env,
                            env_vtbl,
                            clip_cls,
                            "newPlainText",
                            "(Ljava/lang/CharSequence;Ljava/lang/CharSequence;)Landroid/content/ClipData;",
                        )
                        var jlabel = _jni_new_string_utf(env, env_vtbl, "flint")
                        var jtext = _jni_new_string_utf(env, env_vtbl, text)
                        var plain_args = List[Int64](length=2, fill=Int64(0))
                        plain_args[0] = Int64(jlabel)
                        plain_args[1] = Int64(jtext)
                        var clip = _jni_call_static_obj_a(
                            env, env_vtbl, clip_cls, mid_plain, Int(plain_args.unsafe_ptr())
                        )
                        _ = len(plain_args)
                        if clip != 0:
                            var cm_cls = _jni_get_object_class(env, env_vtbl, cm)
                            var mid_set = _jni_get_method_id(
                                env, env_vtbl, cm_cls, "setPrimaryClip", "(Landroid/content/ClipData;)V"
                            )
                            var set_args = List[Int64](length=1, fill=Int64(clip))
                            if _jni_call_void_a(env, env_vtbl, cm, mid_set, Int(set_args.unsafe_ptr())):
                                self.jni_clipboard_set_count += 1
                            _ = len(set_args)
                            _jni_del_local(env, env_vtbl, cm_cls)
                            _jni_del_local(env, env_vtbl, clip)
                        _jni_del_local(env, env_vtbl, jtext)
                        _jni_del_local(env, env_vtbl, jlabel)
                        _jni_del_local(env, env_vtbl, clip_cls)
                        _jni_del_local(env, env_vtbl, cm)
                    _jni_clear_exception(env, env_vtbl)
                    _jni_del_local(env, env_vtbl, svc_name)
                    _jni_del_local(env, env_vtbl, act_cls)
                _jni_detach_if_attached(self.contract.java_vm_ptr, did_attach)

    def get_clipboard(mut self) -> String:
        """Convenience alias for `clipboard_get()` (`ClipboardManager` JNI bridge, #032)."""
        return self.clipboard_get()

    def set_clipboard(mut self, text: String):
        """Convenience alias for `clipboard_set()` (`ClipboardManager` JNI bridge, #032)."""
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

    def on_window_insets_changed(
        mut self,
        ime_bottom_px: Float32,
        ime_visible: Bool,
        nav_bottom_px: Float32 = Float32(-1.0),
        status_top_px: Float32 = Float32(-1.0),
        cutout_left_px: Float32 = Float32(-1.0),
        cutout_right_px: Float32 = Float32(-1.0),
    ):
        """Propagates Android `WindowInsets` (`WindowInsets.Type.ime()` & system bars) into `vkb` & `safe_insets`."""
        var clamped_ime = max(Float32(0.0), min(Float32(self.height), ime_bottom_px))
        self.vkb.visible = ime_visible or clamped_ime > Float32(0.0)
        self.vkb.inset_height_px = clamped_ime if self.vkb.visible else Float32(0.0)
        self.ime_inset_from_window_insets = True
        if nav_bottom_px >= Float32(0.0) or status_top_px >= Float32(0.0) or cutout_left_px >= Float32(0.0) or cutout_right_px >= Float32(0.0):
            var top = status_top_px if status_top_px >= Float32(0.0) else self.safe_insets.top
            var bot = nav_bottom_px if nav_bottom_px >= Float32(0.0) else self.safe_insets.bottom
            var left = cutout_left_px if cutout_left_px >= Float32(0.0) else self.safe_insets.left
            var right = cutout_right_px if cutout_right_px >= Float32(0.0) else self.safe_insets.right
            self.set_safe_area_insets(top, bot, left, right)

    def dispatch_jni_soft_keyboard(mut self, visible: Bool) -> Bool:
        """Dispatches soft-keyboard show/hide via JNI `AttachCurrentThread` -> `InputMethodManager`
        (`showSoftInput` / `hideSoftInputFromWindow`), falling back to `ANativeActivity_showSoftInput`."""
        if self.contract.java_vm_ptr != 0 and self.activity_clazz_ptr != 0:
            var att = _jni_attach_current_thread(self.contract.java_vm_ptr)
            var env = att[0]
            var did_attach = att[1]
            self.jni_last_attached = did_attach
            if env != 0:
                var env_vtbl = _jni_vtbl_ptr(env)
                var dispatched = False
                if env_vtbl != 0:
                    var act_cls = _jni_get_object_class(env, env_vtbl, self.activity_clazz_ptr)
                    var mid_get_svc = _jni_get_method_id(
                        env, env_vtbl, act_cls, "getSystemService", "(Ljava/lang/String;)Ljava/lang/Object;"
                    )
                    var mid_get_win = _jni_get_method_id(
                        env, env_vtbl, act_cls, "getWindow", "()Landroid/view/Window;"
                    )
                    var svc_name = _jni_new_string_utf(env, env_vtbl, "input_method")
                    var svc_args = List[Int64](length=1, fill=Int64(svc_name))
                    var imm = _jni_call_obj_a(env, env_vtbl, self.activity_clazz_ptr, mid_get_svc, Int(svc_args.unsafe_ptr()))
                    var win = _jni_call_obj_a(env, env_vtbl, self.activity_clazz_ptr, mid_get_win, 0)
                    _ = len(svc_args)
                    var win_cls = _jni_get_object_class(env, env_vtbl, win)
                    var mid_decor = _jni_get_method_id(env, env_vtbl, win_cls, "getDecorView", "()Landroid/view/View;")
                    var decor = _jni_call_obj_a(env, env_vtbl, win, mid_decor, 0)
                    var imm_cls = _jni_get_object_class(env, env_vtbl, imm)
                    if imm != 0 and decor != 0 and imm_cls != 0:
                        if visible:
                            var mid_show = _jni_get_method_id(
                                env, env_vtbl, imm_cls, "showSoftInput", "(Landroid/view/View;I)Z"
                            )
                            var show_args = List[Int64](length=2, fill=Int64(0))
                            show_args[0] = Int64(decor)
                            show_args[1] = Int64(0)
                            _ = _jni_call_bool_a(env, env_vtbl, imm, mid_show, Int(show_args.unsafe_ptr()))
                            _ = len(show_args)
                            dispatched = mid_show != 0
                        else:
                            var view_cls = _jni_get_object_class(env, env_vtbl, decor)
                            var mid_tok = _jni_get_method_id(
                                env, env_vtbl, view_cls, "getWindowToken", "()Landroid/os/IBinder;"
                            )
                            var tok = _jni_call_obj_a(env, env_vtbl, decor, mid_tok, 0)
                            var mid_hide = _jni_get_method_id(
                                env, env_vtbl, imm_cls, "hideSoftInputFromWindow", "(Landroid/os/IBinder;I)Z"
                            )
                            var hide_args = List[Int64](length=2, fill=Int64(0))
                            hide_args[0] = Int64(tok)
                            hide_args[1] = Int64(0)
                            _ = _jni_call_bool_a(env, env_vtbl, imm, mid_hide, Int(hide_args.unsafe_ptr()))
                            _ = len(hide_args)
                            _jni_del_local(env, env_vtbl, tok)
                            _jni_del_local(env, env_vtbl, view_cls)
                            dispatched = mid_hide != 0
                    _jni_clear_exception(env, env_vtbl)
                    _jni_del_local(env, env_vtbl, imm_cls)
                    _jni_del_local(env, env_vtbl, decor)
                    _jni_del_local(env, env_vtbl, win_cls)
                    _jni_del_local(env, env_vtbl, win)
                    _jni_del_local(env, env_vtbl, imm)
                    _jni_del_local(env, env_vtbl, svc_name)
                    _jni_del_local(env, env_vtbl, act_cls)
                _jni_detach_if_attached(self.contract.java_vm_ptr, did_attach)
                if dispatched:
                    self.jni_ime_dispatch_count += 1
                    return True
        if self.contract.native_activity_ptr != 0:
            if visible and self.fn_show_soft_input != 0:
                comptime ShowSoftFn = def(UInt64, Int32) thin abi("C") -> None
                Pointer(to=self.fn_show_soft_input).unsafe_bitcast[ShowSoftFn]()[unsafe_offset=0](
                    self.contract.native_activity_ptr, ANATIVEACTIVITY_SHOW_SOFT_INPUT_IMPLICIT
                )
                self.jni_ime_dispatch_count += 1
                return True
            if not visible and self.fn_hide_soft_input != 0:
                comptime HideSoftFn = def(UInt64, Int32) thin abi("C") -> None
                Pointer(to=self.fn_hide_soft_input).unsafe_bitcast[HideSoftFn]()[unsafe_offset=0](
                    self.contract.native_activity_ptr, ANATIVEACTIVITY_HIDE_SOFT_INPUT_IMPLICIT_ONLY
                )
                self.jni_ime_dispatch_count += 1
                return True
        return False

    def query_window_insets_ime_jni(mut self) -> Bool:
        """Queries `decorView.getRootWindowInsets().getInsets(WindowInsets.Type.ime()).bottom` via JNI
        and propagates the live IME height into `self.vkb`."""
        if self.contract.java_vm_ptr == 0 or self.activity_clazz_ptr == 0:
            return False
        var att = _jni_attach_current_thread(self.contract.java_vm_ptr)
        var env = att[0]
        var did_attach = att[1]
        self.jni_last_attached = did_attach
        if env == 0:
            return False
        var env_vtbl = _jni_vtbl_ptr(env)
        var ok = False
        if env_vtbl != 0:
            var act_cls = _jni_get_object_class(env, env_vtbl, self.activity_clazz_ptr)
            var mid_win = _jni_get_method_id(env, env_vtbl, act_cls, "getWindow", "()Landroid/view/Window;")
            var win = _jni_call_obj_a(env, env_vtbl, self.activity_clazz_ptr, mid_win, 0)
            var win_cls = _jni_get_object_class(env, env_vtbl, win)
            var mid_dec = _jni_get_method_id(env, env_vtbl, win_cls, "getDecorView", "()Landroid/view/View;")
            var decor = _jni_call_obj_a(env, env_vtbl, win, mid_dec, 0)
            var view_cls = _jni_get_object_class(env, env_vtbl, decor)
            var mid_rwi = _jni_get_method_id(
                env, env_vtbl, view_cls, "getRootWindowInsets", "()Landroid/view/WindowInsets;"
            )
            var rwi = _jni_call_obj_a(env, env_vtbl, decor, mid_rwi, 0)
            if rwi != 0:
                var rwi_cls = _jni_get_object_class(env, env_vtbl, rwi)
                var mid_get_ins = _jni_get_method_id(
                    env, env_vtbl, rwi_cls, "getInsets", "(I)Landroid/graphics/Insets;"
                )
                var mid_is_vis = _jni_get_method_id(env, env_vtbl, rwi_cls, "isVisible", "(I)Z")
                var type_arg = List[Int64](length=1, fill=Int64(ANDROID_WINDOW_INSETS_TYPE_IME))
                var ins = _jni_call_obj_a(env, env_vtbl, rwi, mid_get_ins, Int(type_arg.unsafe_ptr()))
                var vis = _jni_call_bool_a(env, env_vtbl, rwi, mid_is_vis, Int(type_arg.unsafe_ptr()))
                _ = len(type_arg)
                if ins != 0:
                    var ins_cls = _jni_get_object_class(env, env_vtbl, ins)
                    var fid_bot = _jni_get_field_id(env, env_vtbl, ins_cls, "bottom", "I")
                    var bot_px = Int(_jni_get_int_field(env, env_vtbl, ins, fid_bot))
                    self.on_window_insets_changed(Float32(max(0, bot_px)), vis or bot_px > 0)
                    _jni_del_local(env, env_vtbl, ins_cls)
                    _jni_del_local(env, env_vtbl, ins)
                    ok = True
                _jni_del_local(env, env_vtbl, rwi_cls)
                _jni_del_local(env, env_vtbl, rwi)
            _jni_clear_exception(env, env_vtbl)
            _jni_del_local(env, env_vtbl, view_cls)
            _jni_del_local(env, env_vtbl, decor)
            _jni_del_local(env, env_vtbl, win_cls)
            _jni_del_local(env, env_vtbl, win)
            _jni_del_local(env, env_vtbl, act_cls)
        _jni_detach_if_attached(self.contract.java_vm_ptr, did_attach)
        return ok

    def set_virtual_keyboard(mut self, visible: Bool, input_type: Int = VKB_TYPE_TEXT):
        self.vkb.visible = visible
        self.vkb.input_type = input_type
        if not visible:
            self.vkb.inset_height_px = Float32(0.0)
            self.ime_inset_from_window_insets = False
        elif not self.ime_inset_from_window_insets or self.vkb.inset_height_px <= Float32(0.0):
            self.vkb.inset_height_px = Float32(self.height) * Float32(0.32)
        _ = self.dispatch_jni_soft_keyboard(visible)
        if visible:
            _ = self.query_window_insets_ime_jni()

    def inject_text_commit(mut self, text: String):
        """Queues UTF-8 text delivered by Android IME `InputConnection.commitText` for `InputState` (#032)."""
        for b in text.as_bytes():
            self.pending_text_bytes.append(b)

    def inject_delete_backward(mut self, count: Int = 1):
        """Queues Android IME `deleteSurroundingText` / backspace events (#032)."""
        if count > 0:
            self.pending_delete_backwards += count

    def set_gamepad_slot_metadata(
        mut self,
        slot: Int,
        vendor_id: UInt16,
        product_name: String,
        device_id: Int = -1,
        connected: Bool = True,
    ):
        """Records multi-slot Android gamepad metadata (`vendor_id`, `product_name`, `device_id`, #035)."""
        if slot < 0 or slot >= MAX_PADS:
            return
        while len(self.gamepad_product_names) < MAX_PADS:
            self.gamepad_product_names.append(String())
        self.gamepad_connected[slot] = connected
        if not connected:
            self.gamepad_vendor_ids[slot] = UInt16(0)
            self.gamepad_product_names[slot] = String()
            self.gamepad_device_ids[slot] = -1
            return
        var eff_vid = vendor_id
        if eff_vid == UInt16(0):
            var low = product_name.lower()
            if "dualsense" in low or "dualshock" in low or "playstation" in low or "sony" in low:
                eff_vid = VENDOR_ID_SONY
            elif "nintendo" in low or "switch" in low or "joy-con" in low or "joycon" in low:
                eff_vid = VENDOR_ID_NINTENDO
            elif "xbox" in low or "microsoft" in low:
                eff_vid = UInt16(0x045E)
        self.gamepad_vendor_ids[slot] = eff_vid
        self.gamepad_product_names[slot] = product_name
        if device_id >= 0:
            self.gamepad_device_ids[slot] = device_id

    def _query_input_device_metadata_jni(mut self, device_id: Int, slot: Int):
        """Queries `InputDevice.getDevice(deviceId).getVendorId()` and `.getName()` via JNI (#035)."""
        if self.contract.java_vm_ptr == 0 or device_id < 0 or slot < 0 or slot >= MAX_PADS:
            return
        var att = _jni_attach_current_thread(self.contract.java_vm_ptr)
        var env = att[0]
        var did_attach = att[1]
        self.jni_last_attached = did_attach
        if env != 0:
            var env_vtbl = _jni_vtbl_ptr(env)
            if env_vtbl != 0:
                var dev_cls = _jni_find_class(env, env_vtbl, "android/view/InputDevice")
                var mid_get = _jni_get_static_method_id(
                    env, env_vtbl, dev_cls, "getDevice", "(I)Landroid/view/InputDevice;"
                )
                var dev_args = List[Int64](length=1, fill=Int64(device_id))
                var dev_obj = _jni_call_static_obj_a(
                    env, env_vtbl, dev_cls, mid_get, Int(dev_args.unsafe_ptr())
                )
                _ = len(dev_args)
                if dev_obj != 0:
                    var vid = UInt16(0)
                    var pname = String()
                    var mid_vid = _jni_get_method_id(env, env_vtbl, dev_cls, "getVendorId", "()I")
                    if mid_vid != 0:
                        vid = UInt16(Int(_jni_call_int_a(env, env_vtbl, dev_obj, mid_vid, 0)) & 0xFFFF)
                    var mid_name = _jni_get_method_id(env, env_vtbl, dev_cls, "getName", "()Ljava/lang/String;")
                    if mid_name != 0:
                        var jname = _jni_call_obj_a(env, env_vtbl, dev_obj, mid_name, 0)
                        if jname != 0:
                            var got = _jni_read_jstring_utf8(env, env_vtbl, jname, 256)
                            if got[0]:
                                pname = got[1]
                            _jni_del_local(env, env_vtbl, jname)
                    self.set_gamepad_slot_metadata(slot, vid, pname, device_id=device_id, connected=True)
                    _jni_del_local(env, env_vtbl, dev_obj)
                _jni_clear_exception(env, env_vtbl)
                _jni_del_local(env, env_vtbl, dev_cls)
            _jni_detach_if_attached(self.contract.java_vm_ptr, did_attach)

    def resolve_gamepad_slot_for_device(mut self, device_id: Int) -> Int:
        """Maps an Android `AInputEvent_getDeviceId` to a stable slot `0..MAX_PADS-1` (#035)."""
        if device_id < 0:
            self.gamepad_connected[0] = True
            return 0
        for s in range(MAX_PADS):
            if self.gamepad_device_ids[s] == device_id:
                self.gamepad_connected[s] = True
                return s
        for s in range(MAX_PADS):
            if self.gamepad_device_ids[s] < 0 and not self.gamepad_connected[s]:
                self.gamepad_device_ids[s] = device_id
                self.gamepad_connected[s] = True
                self._query_input_device_metadata_jni(device_id, s)
                return s
        return device_id % MAX_PADS

    def gamepad_vendor_id(self, slot: Int = 0) -> UInt16:
        if slot < 0 or slot >= MAX_PADS:
            return UInt16(0)
        return self.gamepad_vendor_ids[slot]

    def gamepad_product_name(self, slot: Int = 0) -> String:
        if slot < 0 or slot >= len(self.gamepad_product_names):
            return String()
        return self.gamepad_product_names[slot]

    def connected_gamepad_count(self) -> Int:
        var cnt = 0
        for s in range(MAX_PADS):
            if self.gamepad_connected[s]:
                cnt += 1
        return cnt

    def inject_gamepad_axis(mut self, android_axis: Int32, value: Float32, slot: Int = 0):
        """Queues an Android `AMotionEvent` gamepad axis sample for delivery on next `poll_events` (#035)."""
        self.pending_gamepad_events.append(AndroidGamepadEvent(slot, True, android_axis, value, False))

    def inject_gamepad_button(mut self, keycode: Int, down: Bool, slot: Int = 0):
        """Queues an Android `AKeyEvent` gamepad button transition for delivery on next `poll_events` (#035)."""
        self.pending_gamepad_events.append(AndroidGamepadEvent(slot, False, Int32(keycode), Float32(0.0), down))

    def set_gamepad_rumble(mut self, low: Float32, high: Float32, duration_ms: Int = 150, slot: Int = 0) -> Bool:
        """Triggers per-controller Android haptic feedback via JNI
        `InputDevice.getDevice(gamepad_device_ids[slot]).getVibratorManager()` (API 31+) /
        `getVibrator()`, falling back to `Context.getSystemService("vibrator")` ONLY when no
        controller vibrator exists, and tracking `last_rumble_target_kind` (#035)."""
        if slot < 0 or slot >= MAX_PADS:
            return False
        var c_low = max(Float32(0.0), min(Float32(1.0), low)) if isfinite(low) else Float32(0.0)
        var c_high = max(Float32(0.0), min(Float32(1.0), high)) if isfinite(high) else Float32(0.0)
        var c_dur = max(0, min(5000, duration_ms))
        self.last_rumble_low = c_low
        self.last_rumble_high = c_high
        self.last_rumble_duration_ms = c_dur
        self.slot_rumble_low[slot] = c_low
        self.slot_rumble_high[slot] = c_high
        self.slot_rumble_duration_ms[slot] = c_dur
        self.rumble_dispatch_count += 1
        var dev_id = self.gamepad_device_ids[slot]
        self.last_rumble_device_id = dev_id
        self.last_rumble_target_kind = ANDROID_RUMBLE_TARGET_NONE
        var strength = max(c_low, c_high)
        if self.contract.java_vm_ptr == 0:
            return False
        var att = _jni_attach_current_thread(self.contract.java_vm_ptr)
        var env = att[0]
        var did_attach = att[1]
        self.jni_last_attached = did_attach
        var dispatched = False
        var target_kind = ANDROID_RUMBLE_TARGET_NONE
        if env != 0:
            var env_vtbl = _jni_vtbl_ptr(env)
            if env_vtbl != 0:
                var vib = UInt64(0)
                # 1. Prefer per-controller vibrator via InputDevice.getDevice(deviceId) (#035)
                if dev_id >= 0:
                    var dev_cls = _jni_find_class(env, env_vtbl, "android/view/InputDevice")
                    if dev_cls != 0:
                        var mid_get = _jni_get_static_method_id(
                            env, env_vtbl, dev_cls, "getDevice", "(I)Landroid/view/InputDevice;"
                        )
                        var dev_args = List[Int64](length=1, fill=Int64(dev_id))
                        var dev_obj = _jni_call_static_obj_a(
                            env, env_vtbl, dev_cls, mid_get, Int(dev_args.unsafe_ptr())
                        )
                        _ = len(dev_args)
                        if dev_obj != 0:
                            # API 31+: InputDevice.getVibratorManager().getDefaultVibrator()
                            if self.contract.api_level >= 31:
                                var mid_vmgr = _jni_get_method_id(
                                    env, env_vtbl, dev_cls, "getVibratorManager", "()Landroid/os/VibratorManager;"
                                )
                                if mid_vmgr != 0:
                                    var vib_mgr = _jni_call_obj_a(env, env_vtbl, dev_obj, mid_vmgr, 0)
                                    if vib_mgr != 0:
                                        var vmgr_cls = _jni_get_object_class(env, env_vtbl, vib_mgr)
                                        var mid_def_vib = _jni_get_method_id(
                                            env, env_vtbl, vmgr_cls, "getDefaultVibrator", "()Landroid/os/Vibrator;"
                                        )
                                        if mid_def_vib != 0:
                                            var cand_vib = _jni_call_obj_a(env, env_vtbl, vib_mgr, mid_def_vib, 0)
                                            if cand_vib != 0:
                                                var cv_cls = _jni_get_object_class(env, env_vtbl, cand_vib)
                                                var mid_has = _jni_get_method_id(
                                                    env, env_vtbl, cv_cls, "hasVibrator", "()Z"
                                                )
                                                var has_v = True
                                                if mid_has != 0:
                                                    has_v = _jni_call_bool_a(env, env_vtbl, cand_vib, mid_has, 0)
                                                _jni_del_local(env, env_vtbl, cv_cls)
                                                if has_v:
                                                    vib = cand_vib
                                                    target_kind = ANDROID_RUMBLE_TARGET_CONTROLLER
                                                else:
                                                    _jni_del_local(env, env_vtbl, cand_vib)
                                        _jni_del_local(env, env_vtbl, vmgr_cls)
                                        _jni_del_local(env, env_vtbl, vib_mgr)
                            # API < 31 or fallback when getVibratorManager() unavailable: InputDevice.getVibrator()
                            if vib == 0:
                                var mid_get_vib = _jni_get_method_id(
                                    env, env_vtbl, dev_cls, "getVibrator", "()Landroid/os/Vibrator;"
                                )
                                if mid_get_vib != 0:
                                    var cand_vib = _jni_call_obj_a(env, env_vtbl, dev_obj, mid_get_vib, 0)
                                    if cand_vib != 0:
                                        var cv_cls = _jni_get_object_class(env, env_vtbl, cand_vib)
                                        var mid_has = _jni_get_method_id(
                                            env, env_vtbl, cv_cls, "hasVibrator", "()Z"
                                        )
                                        var has_v = True
                                        if mid_has != 0:
                                            has_v = _jni_call_bool_a(env, env_vtbl, cand_vib, mid_has, 0)
                                        _jni_del_local(env, env_vtbl, cv_cls)
                                        if has_v:
                                            vib = cand_vib
                                            target_kind = ANDROID_RUMBLE_TARGET_CONTROLLER
                                        else:
                                            _jni_del_local(env, env_vtbl, cand_vib)
                            _jni_del_local(env, env_vtbl, dev_obj)
                        _jni_del_local(env, env_vtbl, dev_cls)
                        _jni_clear_exception(env, env_vtbl)

                # 2. Fallback to phone Vibrator service ONLY when no controller vibrator exists (#035)
                if vib == 0 and self.activity_clazz_ptr != 0:
                    var act_cls = _jni_get_object_class(env, env_vtbl, self.activity_clazz_ptr)
                    var mid_get_svc = _jni_get_method_id(
                        env, env_vtbl, act_cls, "getSystemService", "(Ljava/lang/String;)Ljava/lang/Object;"
                    )
                    var svc_name = _jni_new_string_utf(env, env_vtbl, "vibrator")
                    var svc_args = List[Int64](length=1, fill=Int64(svc_name))
                    vib = _jni_call_obj_a(
                        env, env_vtbl, self.activity_clazz_ptr, mid_get_svc, Int(svc_args.unsafe_ptr())
                    )
                    _ = len(svc_args)
                    if vib != 0:
                        target_kind = ANDROID_RUMBLE_TARGET_PHONE_FALLBACK
                    _jni_del_local(env, env_vtbl, svc_name)
                    _jni_del_local(env, env_vtbl, act_cls)

                # 3. Dispatch vibrate / cancel on the resolved Vibrator handle
                if vib != 0:
                    var vib_cls = _jni_get_object_class(env, env_vtbl, vib)
                    if c_dur <= 0 or strength <= Float32(1.0e-4):
                        var mid_cancel = _jni_get_method_id(env, env_vtbl, vib_cls, "cancel", "()V")
                        if _jni_call_void_a(env, env_vtbl, vib, mid_cancel, 0):
                            dispatched = True
                    else:
                        var amp = max(1, min(255, Int(strength * Float32(255.0) + Float32(0.5))))
                        var used_effect = False
                        if self.contract.api_level >= 26:
                            var ve_cls = _jni_find_class(env, env_vtbl, "android/os/VibrationEffect")
                            if ve_cls != 0:
                                var mid_one = _jni_get_static_method_id(
                                    env,
                                    env_vtbl,
                                    ve_cls,
                                    "createOneShot",
                                    "(JI)Landroid/os/VibrationEffect;",
                                )
                                var one_args = List[Int64](length=2, fill=Int64(0))
                                one_args[0] = Int64(c_dur)
                                one_args[1] = Int64(amp)
                                var effect = _jni_call_static_obj_a(
                                    env, env_vtbl, ve_cls, mid_one, Int(one_args.unsafe_ptr())
                                )
                                _ = len(one_args)
                                if effect != 0:
                                    var mid_vib_eff = _jni_get_method_id(
                                        env,
                                        env_vtbl,
                                        vib_cls,
                                        "vibrate",
                                        "(Landroid/os/VibrationEffect;)V",
                                    )
                                    var eff_args = List[Int64](length=1, fill=Int64(effect))
                                    if _jni_call_void_a(env, env_vtbl, vib, mid_vib_eff, Int(eff_args.unsafe_ptr())):
                                        dispatched = True
                                        used_effect = True
                                    _ = len(eff_args)
                                    _jni_del_local(env, env_vtbl, effect)
                                _jni_del_local(env, env_vtbl, ve_cls)
                        if not used_effect:
                            var mid_vib_ms = _jni_get_method_id(env, env_vtbl, vib_cls, "vibrate", "(J)V")
                            var ms_args = List[Int64](length=1, fill=Int64(c_dur))
                            if _jni_call_void_a(env, env_vtbl, vib, mid_vib_ms, Int(ms_args.unsafe_ptr())):
                                dispatched = True
                            _ = len(ms_args)
                    _jni_del_local(env, env_vtbl, vib_cls)
                    _jni_del_local(env, env_vtbl, vib)
                _jni_clear_exception(env, env_vtbl)
            _jni_detach_if_attached(self.contract.java_vm_ptr, did_attach)
        if dispatched:
            self.jni_vibrator_dispatch_count += 1
            self.last_rumble_target_kind = target_kind
            if target_kind == ANDROID_RUMBLE_TARGET_CONTROLLER:
                self.controller_vibrator_dispatch_count += 1
            elif target_kind == ANDROID_RUMBLE_TARGET_PHONE_FALLBACK:
                self.phone_vibrator_fallback_count += 1
        return dispatched

    def drain_text_input(mut self) -> String:
        """Drains UTF-8 text committed by Android IME since the last call (#032)."""
        self.sync_native_activity_bridge()
        if len(self.pending_text_bytes) == 0:
            return String()
        var out = String(unsafe_from_utf8=self.pending_text_bytes)
        self.pending_text_bytes.clear()
        return out^

    def drain_delete_backward_count(mut self) -> Int:
        """Drains queued Android IME delete-backward counts since the last call (#032)."""
        self.sync_native_activity_bridge()
        var cnt = self.pending_delete_backwards
        self.pending_delete_backwards = 0
        return cnt

    def virtual_keyboard_visible(self) -> Bool:
        return self.vkb.visible

    def shutdown(mut self):
        if self.sensor_queue_ptr != 0 and self.sensor_manager_ptr != 0 and self.fn_sm_destroy_queue != 0:
            comptime DestroyQFn = def(UInt64, UInt64) thin abi("C") -> Int32
            _ = Pointer(to=self.fn_sm_destroy_queue).unsafe_bitcast[DestroyQFn]()[unsafe_offset=0](
                self.sensor_manager_ptr, self.sensor_queue_ptr
            )
            self.sensor_queue_ptr = 0
        if self.input_queue_ptr != 0 and self.fn_iq_detach_looper != 0:
            comptime DetachFn = def(UInt64) thin abi("C") -> None
            Pointer(to=self.fn_iq_detach_looper).unsafe_bitcast[DetachFn]()[unsafe_offset=0](self.input_queue_ptr)
            self.input_queue_ptr = 0
        if self.lib_android != 0:
            _ = dl_close(self.lib_android)
            self.lib_android = 0
        self.gpu_swapchain = 0
        self.vk_surface = 0
        self.initialized = False
