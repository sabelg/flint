"""Flint v5 Window Plugin (`flint.app.window_plugin`).

Provides:
- `WindowStateResource`: RAII `Resource` managing `WaylandWindow` (with X11/KMS
  fallback when `not headless`; zero OS FDs opened when `headless=True`), resize/
  focus/scale tracking, and clean shutdown requests.
- `WindowPlugin`: `EnginePlugin` initializing the window in `STAGE_STARTUP`,
  polling window events into `InputStateResource` in `STAGE_FIRST` (before
  `InputPlugin` consumes `InputState`), and tearing down cleanly in `STAGE_SHUTDOWN`.
"""
from std.sys.defines import is_defined
from std.sys.info import CompilationTarget
from flint.app.engine_app import (
    EngineApp,
    EnginePlugin,
    Resource,
    Resources,
    STAGE_FIRST,
    STAGE_SHUTDOWN,
    STAGE_STARTUP,
)
from flint.core.jobs import JobPool
from flint.ecs.world import ParallelCommands, World, comp_hash64
from flint.input.plugin import InputStateResource, ensure_headless_input_swap_hook
from flint.platform.android_window import AndroidWindow
from flint.platform.ios_window import IosWindow
from flint.platform.macos_window import CocoaWindow
from flint.platform.os import os_sleep_ms
from flint.platform.text_input_v3 import TI3_CHANGE_CAUSE_OTHER
from flint.platform.vulkan import VulkanGpu
from flint.platform.wayland import CURSOR_SHAPE_DEFAULT, WaylandWindow
from flint.platform.win32_window import Win32Window

comptime _TARGET_IS_ANDROID: Bool = is_defined["__ANDROID__"]() or is_defined["FLINT_TARGET_ANDROID"]()
comptime _TARGET_IS_IOS: Bool = is_defined["TARGET_OS_IPHONE"]() or is_defined["FLINT_TARGET_IOS"]()


def active_window_backend_name() -> String:
    """Returns the native windowing backend selected for the active `CompilationTarget`."""
    comptime if _TARGET_IS_IOS:
        return "ios_uikit"
    elif _TARGET_IS_ANDROID:
        return "android_native"
    elif CompilationTarget.is_macos():
        return "macos_cocoa"
    elif CompilationTarget.is_linux():
        return "linux_wayland_x11_kms"
    else:
        return "win32"


struct WindowStateResource(Resource, Movable):
    """Non-`Copyable` RAII `Resource` holding OS window handle and resize/close state."""
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.app.WindowStateResource")
    var headless: Bool
    var gpu_surface: Bool
    var width: Int
    var height: Int
    var title: String
    var close_requested: Bool
    var resized: Bool
    var content_scale: Float32
    var focused: Bool
    var initialized: Bool
    var windows: List[WaylandWindow]
    var macos_windows: List[CocoaWindow]
    var win32_windows: List[Win32Window]
    var android_windows: List[AndroidWindow]
    var ios_windows: List[IosWindow]
    # IME request from the app's UI: a text field has keyboard focus, with its caret rectangle in
    # framebuffer pixels. Sent to the backend (`WaylandWindow.set_text_input`) on every poll.
    var text_input_wanted: Bool
    var text_input_rect: Tuple[Float32, Float32, Float32, Float32]
    # Cursor shape (`wp_cursor_shape_device_v1`), IME surrounding text & semantic content type.
    var cursor_shape: Int
    var cursor_shape_dirty: Bool
    var text_input_surrounding_text: String
    var text_input_surrounding_cursor_byte: Int
    var text_input_surrounding_anchor_byte: Int
    var text_input_surrounding_cause: Int
    var text_input_surrounding_dirty: Bool
    var text_input_content_hint: Int
    var text_input_content_purpose: Int
    var text_input_content_type_dirty: Bool

    def __init__(
        out self,
        headless: Bool = False,
        width: Int = 1280,
        height: Int = 720,
        title: String = "Flint v5",
        gpu_surface: Bool = False,
    ):
        self.headless = headless
        self.gpu_surface = gpu_surface
        self.width = width
        self.height = height
        self.title = title
        self.close_requested = False
        self.resized = False
        self.content_scale = Float32(1.0)
        self.focused = True
        self.initialized = False
        self.windows = List[WaylandWindow]()
        self.macos_windows = List[CocoaWindow]()
        self.win32_windows = List[Win32Window]()
        self.android_windows = List[AndroidWindow]()
        self.ios_windows = List[IosWindow]()
        self.text_input_wanted = False
        self.text_input_rect = (Float32(0.0), Float32(0.0), Float32(1.0), Float32(1.0))
        self.cursor_shape = CURSOR_SHAPE_DEFAULT
        self.cursor_shape_dirty = False
        self.text_input_surrounding_text = String()
        self.text_input_surrounding_cursor_byte = 0
        self.text_input_surrounding_anchor_byte = 0
        self.text_input_surrounding_cause = TI3_CHANGE_CAUSE_OTHER
        self.text_input_surrounding_dirty = False
        self.text_input_content_hint = 0
        self.text_input_content_purpose = 0
        self.text_input_content_type_dirty = False

    def set_text_input(mut self, wanted: Bool, x: Float32 = 0.0, y: Float32 = 0.0, w: Float32 = 1.0, h: Float32 = 1.0):
        """Asks for the platform IME while a text field has keyboard focus (caret in framebuffer px)."""
        self.text_input_wanted = wanted
        if wanted:
            self.text_input_rect = (x, y, w, h)

    def set_cursor_shape(mut self, shape: Int = CURSOR_SHAPE_DEFAULT):
        """Queues a pointer cursor shape update (flushed to `WaylandWindow` in `_sys_window_poll`)."""
        var eff = shape if shape > 0 else CURSOR_SHAPE_DEFAULT
        if eff != self.cursor_shape:
            self.cursor_shape = eff
            self.cursor_shape_dirty = True

    def set_text_input_surrounding(
        mut self,
        text: String,
        cursor_byte: Int,
        anchor_byte: Int,
        cause: Int = TI3_CHANGE_CAUSE_OTHER,
    ):
        """Queues IME surrounding-text & change-cause state (flushed in `_sys_window_poll`)."""
        if (
            text != self.text_input_surrounding_text
            or cursor_byte != self.text_input_surrounding_cursor_byte
            or anchor_byte != self.text_input_surrounding_anchor_byte
            or cause != self.text_input_surrounding_cause
        ):
            self.text_input_surrounding_text = text
            self.text_input_surrounding_cursor_byte = cursor_byte
            self.text_input_surrounding_anchor_byte = anchor_byte
            self.text_input_surrounding_cause = cause
            self.text_input_surrounding_dirty = True

    def set_text_input_content_type(mut self, hint: Int, purpose: Int):
        """Queues IME semantic content type (hint, purpose) (flushed in `_sys_window_poll`)."""
        if hint != self.text_input_content_hint or purpose != self.text_input_content_purpose:
            self.text_input_content_hint = hint
            self.text_input_content_purpose = purpose
            self.text_input_content_type_dirty = True

    def has_native_window(self) -> Bool:
        """True when an OS window handle is active on the current target platform."""
        comptime if _TARGET_IS_IOS:
            return len(self.ios_windows) > 0
        elif _TARGET_IS_ANDROID:
            return len(self.android_windows) > 0
        elif CompilationTarget.is_macos():
            return len(self.macos_windows) > 0
        elif CompilationTarget.is_linux():
            return len(self.windows) > 0
        else:
            return len(self.win32_windows) > 0

    def framebuffer_size(self) -> Tuple[Int, Int]:
        """Returns the current physical framebuffer `(width, height)` across all targets."""
        comptime if _TARGET_IS_IOS:
            if len(self.ios_windows) > 0:
                return self.ios_windows[0].framebuffer_size()
        elif _TARGET_IS_ANDROID:
            if len(self.android_windows) > 0:
                return self.android_windows[0].framebuffer_size()
        elif CompilationTarget.is_macos():
            if len(self.macos_windows) > 0:
                return self.macos_windows[0].framebuffer_size()
        elif CompilationTarget.is_linux():
            if len(self.windows) > 0:
                return self.windows[0].framebuffer_size()
        else:
            if len(self.win32_windows) > 0:
                return self.win32_windows[0].framebuffer_size()
        return (max(1, self.width), max(1, self.height))

    def present_pixels(mut self, mut pixels: List[UInt32], width: Int, height: Int):
        """Cross-OS software/readback presentation across Desktop & Mobile targets."""
        comptime if _TARGET_IS_IOS:
            if len(self.ios_windows) > 0:
                self.ios_windows[0].present_argb(pixels, width, height)
        elif _TARGET_IS_ANDROID:
            if len(self.android_windows) > 0:
                self.android_windows[0].present_argb(pixels, width, height)
        elif CompilationTarget.is_macos():
            if len(self.macos_windows) > 0:
                self.macos_windows[0].present_argb(pixels, width, height)
        elif CompilationTarget.is_linux():
            if len(self.windows) > 0:
                self.windows[0].present(pixels, width, height)
        else:
            if len(self.win32_windows) > 0:
                self.win32_windows[0].present_argb(pixels, width, height)

    def detach_vulkan(mut self, mut vk: VulkanGpu) -> Bool:
        """Detaches any active Vulkan swapchain from the platform window across Desktop & Mobile."""
        comptime if _TARGET_IS_IOS:
            if len(self.ios_windows) > 0:
                return self.ios_windows[0].detach_vulkan(vk)
        elif _TARGET_IS_ANDROID:
            if len(self.android_windows) > 0:
                return self.android_windows[0].detach_vulkan(vk)
        elif CompilationTarget.is_macos():
            if len(self.macos_windows) > 0:
                return self.macos_windows[0].detach_vulkan(vk)
        elif CompilationTarget.is_linux():
            if len(self.windows) > 0:
                return self.windows[0].detach_vulkan(vk)
        else:
            if len(self.win32_windows) > 0:
                return self.win32_windows[0].detach_vulkan(vk)
        return False

    def clipboard_get(mut self) -> String:
        """Reads UTF-8 text from the native OS clipboard across Desktop & Mobile."""
        comptime if _TARGET_IS_IOS:
            if len(self.ios_windows) > 0:
                return self.ios_windows[0].clipboard_get()
        elif _TARGET_IS_ANDROID:
            if len(self.android_windows) > 0:
                return self.android_windows[0].clipboard_get()
        elif CompilationTarget.is_macos():
            if len(self.macos_windows) > 0:
                return self.macos_windows[0].clipboard_get()
        elif CompilationTarget.is_linux():
            if len(self.windows) > 0:
                return self.windows[0].clipboard_get()
        else:
            if len(self.win32_windows) > 0:
                return self.win32_windows[0].clipboard_get()
        return String()

    def clipboard_set(mut self, text: String):
        """Writes UTF-8 text to the native OS clipboard across Desktop & Mobile."""
        comptime if _TARGET_IS_IOS:
            if len(self.ios_windows) > 0:
                self.ios_windows[0].clipboard_set(text)
        elif _TARGET_IS_ANDROID:
            if len(self.android_windows) > 0:
                self.android_windows[0].clipboard_set(text)
        elif CompilationTarget.is_macos():
            if len(self.macos_windows) > 0:
                self.macos_windows[0].clipboard_set(text)
        elif CompilationTarget.is_linux():
            if len(self.windows) > 0:
                self.windows[0].clipboard_set(text)
        else:
            if len(self.win32_windows) > 0:
                self.win32_windows[0].clipboard_set(text)

    def clear_close_request(mut self):
        """Cancels a pending close request on both the resource and the underlying native OS window."""
        self.close_requested = False
        comptime if _TARGET_IS_IOS:
            if len(self.ios_windows) > 0:
                self.ios_windows[0].close_requested = False
        elif _TARGET_IS_ANDROID:
            if len(self.android_windows) > 0:
                self.android_windows[0].close_requested = False
        elif CompilationTarget.is_macos():
            if len(self.macos_windows) > 0:
                self.macos_windows[0].close_requested = False
        elif CompilationTarget.is_linux():
            if len(self.windows) > 0:
                self.windows[0].close_requested = False
                self.windows[0].x11.close_requested = False
                self.windows[0].kms.close_requested = False
        else:
            if len(self.win32_windows) > 0:
                self.win32_windows[0].close_requested = False

    def wait_events(mut self, timeout_ms: Int) -> Bool:
        """Blocks up to `timeout_ms` waiting for OS window events (idle/unfocused power saving)."""
        comptime if CompilationTarget.is_macos():
            if len(self.macos_windows) > 0:
                return self.macos_windows[0].wait_events(timeout_ms)
        elif CompilationTarget.is_linux():
            if len(self.windows) > 0:
                return self.windows[0].wait_events(timeout_ms)
        else:
            if len(self.win32_windows) > 0 and timeout_ms > 0:
                os_sleep_ms(min(timeout_ms, 100))
                return False
        if timeout_ms > 0:
            os_sleep_ms(min(timeout_ms, 100))
        return False

    def wait_for_frame(mut self, max_wait_ms: Int = 17):
        """Paces non-zero-copy software frames across Wayland/X11/KMS, Cocoa, and Win32."""
        comptime if CompilationTarget.is_macos():
            if len(self.macos_windows) > 0:
                self.macos_windows[0].wait_for_frame(max_wait_ms)
                return
        elif CompilationTarget.is_linux():
            if len(self.windows) > 0:
                self.windows[0].wait_for_frame(max_wait_ms)
                return
        else:
            if max_wait_ms > 0:
                os_sleep_ms(min(max_wait_ms, 33))
                return

    def request_close(mut self):
        self.close_requested = True

    def is_open(self) -> Bool:
        return self.initialized and (not self.close_requested)

    def shutdown(mut self):
        for i in range(len(self.windows)):
            self.windows[i].shutdown()
        self.windows.clear()
        for i in range(len(self.macos_windows)):
            self.macos_windows[i].shutdown()
        self.macos_windows.clear()
        for i in range(len(self.win32_windows)):
            self.win32_windows[i].shutdown()
        self.win32_windows.clear()
        for i in range(len(self.android_windows)):
            self.android_windows[i].shutdown()
        self.android_windows.clear()
        for i in range(len(self.ios_windows)):
            self.ios_windows[i].shutdown()
        self.ios_windows.clear()
        self.initialized = False

    def __deinit__(deinit self):
        self.shutdown()


def _sys_window_startup(
    _world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    ref resources = res_ptr[unsafe_offset=0]
    var win_opt = resources.get_ptr_mut[WindowStateResource]()
    if not win_opt:
        return
    ref win_res = win_opt.value()[unsafe_offset=0]
    if win_res.headless or win_res.initialized:
        return
    comptime if _TARGET_IS_IOS:
        var win = IosWindow()
        if win.initialize(win_res.width, win_res.height):
            var fb = win.framebuffer_size()
            if fb[0] > 0 and fb[1] > 0:
                win_res.width = fb[0]
                win_res.height = fb[1]
            win_res.content_scale = win.content_scale()
            win_res.focused = win.focused
            win_res.ios_windows.append(win^)
            win_res.initialized = True
            var in_opt = resources.get_ptr_mut[InputStateResource]()
            if in_opt:
                in_opt.value()[unsafe_offset=0].has_os_window = True
    elif _TARGET_IS_ANDROID:
        var win = AndroidWindow()
        if win.initialize(win_res.width, win_res.height):
            var fb = win.framebuffer_size()
            if fb[0] > 0 and fb[1] > 0:
                win_res.width = fb[0]
                win_res.height = fb[1]
            win_res.content_scale = win.content_scale()
            win_res.focused = win.focused
            win_res.android_windows.append(win^)
            win_res.initialized = True
            var in_opt = resources.get_ptr_mut[InputStateResource]()
            if in_opt:
                in_opt.value()[unsafe_offset=0].has_os_window = True
    elif CompilationTarget.is_macos():
        var win = CocoaWindow()
        win.window_title = win_res.title
        if win.initialize(win_res.width, win_res.height, win_res.title):
            var fb = win.framebuffer_size()
            if fb[0] > 0 and fb[1] > 0:
                win_res.width = fb[0]
                win_res.height = fb[1]
            win_res.content_scale = win.content_scale()
            win_res.focused = win.focused
            win_res.macos_windows.append(win^)
            win_res.initialized = True
            var in_opt = resources.get_ptr_mut[InputStateResource]()
            if in_opt:
                in_opt.value()[unsafe_offset=0].has_os_window = True
    elif CompilationTarget.is_linux():
        var win = WaylandWindow()
        win.window_title = win_res.title
        if win_res.gpu_surface:
            win.enable_vulkan_bridge()
        if win.initialize(win_res.width, win_res.height):
            var fb = win.framebuffer_size()
            if fb[0] > 0 and fb[1] > 0:
                win_res.width = fb[0]
                win_res.height = fb[1]
            win_res.content_scale = win.content_scale()
            win_res.focused = win.focused
            win_res.windows.append(win^)
            win_res.initialized = True
            var in_opt = resources.get_ptr_mut[InputStateResource]()
            if in_opt:
                in_opt.value()[unsafe_offset=0].has_os_window = True
    else:
        var win = Win32Window()
        win.window_title = win_res.title
        if win.initialize(win_res.width, win_res.height, win_res.title):
            var fb = win.framebuffer_size()
            if fb[0] > 0 and fb[1] > 0:
                win_res.width = fb[0]
                win_res.height = fb[1]
            win_res.content_scale = win.content_scale()
            win_res.focused = win.focused
            win_res.win32_windows.append(win^)
            win_res.initialized = True
            var in_opt = resources.get_ptr_mut[InputStateResource]()
            if in_opt:
                in_opt.value()[unsafe_offset=0].has_os_window = True


def _sys_window_poll(
    _world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    ref resources = res_ptr[unsafe_offset=0]
    var win_opt = resources.get_ptr_mut[WindowStateResource]()
    var in_opt = resources.get_ptr_mut[InputStateResource]()
    if not win_opt:
        return
    ref win_res = win_opt.value()[unsafe_offset=0]
    win_res.resized = False
    comptime if _TARGET_IS_IOS:
        if len(win_res.ios_windows) == 0:
            if in_opt:
                in_opt.value()[unsafe_offset=0].has_os_window = False
            return
        ref win = win_res.ios_windows[0]
        if in_opt:
            in_opt.value()[unsafe_offset=0].has_os_window = True
            ref input_state = in_opt.value()[unsafe_offset=0].input
            input_state.begin_frame()
            win.set_virtual_keyboard(win_res.text_input_wanted)
            win.poll_events(input_state)
        var fb = win.framebuffer_size()
        if fb[0] > 0 and fb[1] > 0 and (fb[0] != win_res.width or fb[1] != win_res.height):
            win_res.width = fb[0]
            win_res.height = fb[1]
            win_res.resized = True
        win_res.content_scale = win.content_scale()
        win_res.focused = win.focused
        if win.should_close():
            win_res.close_requested = True
    elif _TARGET_IS_ANDROID:
        if len(win_res.android_windows) == 0:
            if in_opt:
                in_opt.value()[unsafe_offset=0].has_os_window = False
            return
        ref win = win_res.android_windows[0]
        if in_opt:
            in_opt.value()[unsafe_offset=0].has_os_window = True
            ref input_state = in_opt.value()[unsafe_offset=0].input
            input_state.begin_frame()
            win.set_virtual_keyboard(win_res.text_input_wanted)
            win.poll_events(input_state)
        var fb = win.framebuffer_size()
        if fb[0] > 0 and fb[1] > 0 and (fb[0] != win_res.width or fb[1] != win_res.height):
            win_res.width = fb[0]
            win_res.height = fb[1]
            win_res.resized = True
        win_res.content_scale = win.content_scale()
        win_res.focused = win.focused
        if win.should_close():
            win_res.close_requested = True
    elif CompilationTarget.is_macos():
        if len(win_res.macos_windows) == 0:
            if in_opt:
                in_opt.value()[unsafe_offset=0].has_os_window = False
            return
        ref win = win_res.macos_windows[0]
        if in_opt:
            in_opt.value()[unsafe_offset=0].has_os_window = True
            ref input_state = in_opt.value()[unsafe_offset=0].input
            input_state.begin_frame()
            win.set_text_input(
                win_res.text_input_wanted,
                win_res.text_input_rect[0],
                win_res.text_input_rect[1],
                win_res.text_input_rect[2],
                win_res.text_input_rect[3],
            )
            if win_res.cursor_shape_dirty:
                _ = win.set_cursor_shape(win_res.cursor_shape)
                win_res.cursor_shape_dirty = False
            win.poll_events(input_state)
        var fb = win.framebuffer_size()
        if fb[0] > 0 and fb[1] > 0 and (fb[0] != win_res.width or fb[1] != win_res.height):
            win_res.width = fb[0]
            win_res.height = fb[1]
            win_res.resized = True
        win_res.content_scale = win.content_scale()
        win_res.focused = win.focused
        if win.should_close():
            win_res.close_requested = True
    elif CompilationTarget.is_linux():
        if len(win_res.windows) == 0:
            if in_opt:
                in_opt.value()[unsafe_offset=0].has_os_window = False
            return
        ref win = win_res.windows[0]
        if in_opt:
            in_opt.value()[unsafe_offset=0].has_os_window = True
            ref input_state = in_opt.value()[unsafe_offset=0].input
            input_state.begin_frame()
            win.set_text_input(
                win_res.text_input_wanted,
                win_res.text_input_rect[0],
                win_res.text_input_rect[1],
                win_res.text_input_rect[2],
                win_res.text_input_rect[3],
            )
            if win_res.cursor_shape_dirty:
                _ = win.set_cursor_shape(win_res.cursor_shape)
                win_res.cursor_shape_dirty = False
            if win_res.text_input_surrounding_dirty:
                win.set_text_input_surrounding(
                    win_res.text_input_surrounding_text,
                    win_res.text_input_surrounding_cursor_byte,
                    win_res.text_input_surrounding_anchor_byte,
                    win_res.text_input_surrounding_cause,
                )
                win_res.text_input_surrounding_dirty = False
            if win_res.text_input_content_type_dirty:
                win.set_text_input_content_type(
                    win_res.text_input_content_hint,
                    win_res.text_input_content_purpose,
                )
                win_res.text_input_content_type_dirty = False
            win.poll_events(input_state)
        var fb = win.framebuffer_size()
        if fb[0] > 0 and fb[1] > 0 and (fb[0] != win_res.width or fb[1] != win_res.height):
            win_res.width = fb[0]
            win_res.height = fb[1]
            win_res.resized = True
        win_res.content_scale = win.content_scale()
        win_res.focused = win.focused
        if win.should_close():
            win_res.close_requested = True
    else:
        if len(win_res.win32_windows) == 0:
            if in_opt:
                in_opt.value()[unsafe_offset=0].has_os_window = False
            return
        ref win = win_res.win32_windows[0]
        if in_opt:
            in_opt.value()[unsafe_offset=0].has_os_window = True
            ref input_state = in_opt.value()[unsafe_offset=0].input
            input_state.begin_frame()
            win.set_text_input(
                win_res.text_input_wanted,
                win_res.text_input_rect[0],
                win_res.text_input_rect[1],
                win_res.text_input_rect[2],
                win_res.text_input_rect[3],
            )
            if win_res.cursor_shape_dirty:
                _ = win.set_cursor_shape(win_res.cursor_shape)
                win_res.cursor_shape_dirty = False
            win.poll_events(input_state)
        var fb = win.framebuffer_size()
        if fb[0] > 0 and fb[1] > 0 and (fb[0] != win_res.width or fb[1] != win_res.height):
            win_res.width = fb[0]
            win_res.height = fb[1]
            win_res.resized = True
        win_res.content_scale = win.content_scale()
        win_res.focused = win.focused
        if win.should_close():
            win_res.close_requested = True


def _sys_window_shutdown(
    _world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    ref resources = res_ptr[unsafe_offset=0]
    var win_opt = resources.get_ptr_mut[WindowStateResource]()
    if win_opt:
        win_opt.value()[unsafe_offset=0].shutdown()
    var in_opt = resources.get_ptr_mut[InputStateResource]()
    if in_opt:
        in_opt.value()[unsafe_offset=0].has_os_window = False


def _has_window_system(app: EngineApp, stage: Int, name: StaticString) -> Bool:
    ref sys = app.schedule.stages[stage].systems
    for i in range(len(sys)):
        if sys[i].name == name:
            return True
    return False


struct WindowPlugin(EnginePlugin, Copyable, ImplicitlyCopyable, Movable):
    """Registers window lifecycle and `STAGE_FIRST` event polling into `EngineApp`."""
    var headless: Bool
    var gpu_surface: Bool
    var width: Int
    var height: Int
    var title: String

    def __init__(
        out self,
        headless: Bool = False,
        width: Int = 1280,
        height: Int = 720,
        title: String = "Flint v5",
        gpu_surface: Bool = False,
    ):
        self.headless = headless
        self.gpu_surface = gpu_surface
        self.width = width
        self.height = height
        self.title = title

    def build(self, mut app: EngineApp):
        var eff_headless = self.headless or app.config.headless
        if not app.resources.has[WindowStateResource]():
            app.insert_resource[WindowStateResource](
                WindowStateResource(eff_headless, self.width, self.height, self.title, self.gpu_surface)
            )
        if not app.resources.has[InputStateResource]():
            app.insert_resource[InputStateResource](InputStateResource())

        ensure_headless_input_swap_hook(app)

        if not _has_window_system(app, STAGE_STARTUP, "flint.app.window_startup"):
            _ = app.add_system(
                STAGE_STARTUP,
                "flint.app.window_startup",
                _sys_window_startup,
                exclusive=True,
            )
        if not _has_window_system(app, STAGE_FIRST, "flint.app.window_poll"):
            var win_poll_id = app.add_system(
                STAGE_FIRST,
                "flint.app.window_poll",
                _sys_window_poll,
                exclusive=True,
            )
            # Ensure `flint.app.window_poll` precedes `flint.input.update` in `STAGE_FIRST`
            # even if `InputPlugin` was added before `WindowPlugin`, while preserving any
            # systems registered after `flint.input.update` (e.g., dependent systems).
            ref st_first = app.schedule.stages[STAGE_FIRST]
            var found_inp_idx = -1
            for i in range(len(st_first.systems) - 1):
                if st_first.systems[i].name == "flint.input.update":
                    found_inp_idx = i
                    break
            if found_inp_idx >= 0:
                var last_idx = len(st_first.systems) - 1
                var win_desc = st_first.systems[last_idx].copy()
                var k = last_idx
                while k > found_inp_idx:
                    st_first.systems[k] = st_first.systems[k - 1].copy()
                    k -= 1
                st_first.systems[found_inp_idx] = win_desc^
                st_first.systems[found_inp_idx + 1].explicit_after.append(win_poll_id)
                st_first.dirty = True
        if not _has_window_system(app, STAGE_SHUTDOWN, "flint.app.window_shutdown"):
            _ = app.add_system(
                STAGE_SHUTDOWN,
                "flint.app.window_shutdown",
                _sys_window_shutdown,
                exclusive=True,
            )
