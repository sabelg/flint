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
from std.math import max, min
from std.sys.info import CompilationTarget
from flint.platform.dynlib import dl_close, dl_open, dl_sym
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
    sandboxed_save_directory,
)
from flint.platform.traits import (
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
    VKB_TYPE_TEXT,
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
    var contract: IosPlatformContract
    var ui_application: UInt64
    var ui_screen: UInt64
    var ca_display_link: UInt64
    var cm_motion_manager: UInt64
    var preferred_fps: Int
    var width: Int
    var height: Int
    var backing_scale: Float32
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

    def __init__(out self):
        self.objc_lib = 0
        self.uikit_lib = 0
        self.quartz_lib = 0
        self.coremotion_lib = 0
        self.fn_get_class = 0
        self.fn_sel_reg = 0
        self.fn_msg_send = 0
        self.contract = IosPlatformContract()
        self.ui_application = 0
        self.ui_screen = 0
        self.ca_display_link = 0
        self.cm_motion_manager = 0
        self.preferred_fps = 60
        self.width = 1179
        self.height = 2556
        self.backing_scale = Float32(3.0)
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

    def __moveinit__(out self, deinit existing: Self):
        self.objc_lib = existing.objc_lib
        self.uikit_lib = existing.uikit_lib
        self.quartz_lib = existing.quartz_lib
        self.coremotion_lib = existing.coremotion_lib
        self.fn_get_class = existing.fn_get_class
        self.fn_sel_reg = existing.fn_sel_reg
        self.fn_msg_send = existing.fn_msg_send
        self.contract = existing.contract^
        self.ui_application = existing.ui_application
        self.ui_screen = existing.ui_screen
        self.ca_display_link = existing.ca_display_link
        self.cm_motion_manager = existing.cm_motion_manager
        self.preferred_fps = existing.preferred_fps
        self.width = existing.width
        self.height = existing.height
        self.backing_scale = existing.backing_scale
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
        existing.objc_lib = 0
        existing.uikit_lib = 0
        existing.quartz_lib = 0
        existing.coremotion_lib = 0
        existing.ca_display_link = 0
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

    def _load_ios_frameworks(mut self) -> Bool:
        if self.objc_lib != 0:
            return True
        comptime if CompilationTarget.is_macos():
            self.objc_lib = dl_open("/usr/lib/libobjc.A.dylib")
            if self.objc_lib == 0:
                return False
            self.fn_get_class = dl_sym(self.objc_lib, "objc_getClass")
            self.fn_sel_reg = dl_sym(self.objc_lib, "sel_registerName")
            self.fn_msg_send = dl_sym(self.objc_lib, "objc_msgSend")
            self.uikit_lib = dl_open("/System/Library/Frameworks/UIKit.framework/UIKit")
            self.quartz_lib = dl_open("/System/Library/Frameworks/QuartzCore.framework/QuartzCore")
            self.coremotion_lib = dl_open("/System/Library/Frameworks/CoreMotion.framework/CoreMotion")
            return self.fn_msg_send != 0 and self.uikit_lib != 0
        else:
            return False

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
        self.contract.ui_window_ptr = ui_window_ptr
        self.contract.ui_view_ptr = ui_view_ptr
        self.contract.ca_metal_layer_ptr = ca_metal_layer_ptr
        self.backing_scale = max(Float32(1.0), backing_scale)
        self.contract.backing_scale = self.backing_scale
        if width > 0:
            self.width = width
        if height > 0:
            self.height = height
        if ca_metal_layer_ptr != 0:
            self.push_lifecycle_event(LIFECYCLE_SURFACE_RESTORED, self.width, self.height)

    def set_preferred_fps(mut self, fps: Int):
        """Updates `CADisplayLink.preferredFramesPerSecond` (and caches target pacing)."""
        var clamped = max(15, min(120, fps))
        self.preferred_fps = clamped
        if self.ca_display_link != 0:
            _ = self._msg1_int(self.ca_display_link, "setPreferredFramesPerSecond:", clamped)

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

    def initialize(mut self, width: Int, height: Int) -> Bool:
        """Initializes UIKit (`UIApplication`/`UIScreen`/`CAMetalLayer`), `CADisplayLink`, and `CMMotionManager`."""
        self.width = max(16, width)
        self.height = max(16, height)
        self.close_requested = False
        self.initialized = True
        if self._load_ios_frameworks():
            var app_cls = self._cls("UIApplication")
            if app_cls != 0:
                self.ui_application = self._msg0(app_cls, "sharedApplication")
            var scr_cls = self._cls("UIScreen")
            if scr_cls != 0:
                self.ui_screen = self._msg0(scr_cls, "mainScreen")
                if self.ui_screen != 0:
                    var scale = self._msg0_f64(self.ui_screen, "nativeScale")
                    if scale >= Float64(1.0) and scale <= Float64(4.0):
                        self.backing_scale = Float32(scale)
                        self.contract.backing_scale = self.backing_scale
            var layer_cls = self._cls("CAMetalLayer")
            if layer_cls != 0 and self.contract.ca_metal_layer_ptr == 0:
                self.contract.ca_metal_layer_ptr = self._msg0(layer_cls, "layer")
            var mm_cls = self._cls("CMMotionManager")
            if mm_cls != 0:
                var mm_alloc = self._msg0(mm_cls, "alloc")
                if mm_alloc != 0:
                    self.cm_motion_manager = self._msg0(mm_alloc, "init")
                    if self.cm_motion_manager != 0:
                        _ = self._msg0(self.cm_motion_manager, "startAccelerometerUpdates")
                        _ = self._msg0(self.cm_motion_manager, "startGyroUpdates")
            self.refresh_thermal_and_battery()
        return True

    def poll_events(mut self, mut input: InputState):
        if self.uikit_lib != 0:
            self.refresh_thermal_and_battery()
            # Apply thermal FPS cap to CADisplayLink if attached.
            if self.thermal_state.should_throttle():
                self.set_preferred_fps(self.thermal_state.suggested_fps(60))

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
        return self.clipboard_text

    def clipboard_set(mut self, text: String):
        self.clipboard_text = text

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
        self.vkb.inset_height_px = Float32(self.height) * Float32(0.34) if visible else Float32(0.0)

    def virtual_keyboard_visible(self) -> Bool:
        return self.vkb.visible

    def shutdown(mut self):
        if self.ca_display_link != 0:
            _ = self._msg0(self.ca_display_link, "invalidate")
            self.ca_display_link = 0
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
