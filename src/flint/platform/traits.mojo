"""Cross-platform backend traits and mobile/handheld lifecycle contracts for Flint Engine.

Game logic and render-graph code depend on these traits rather than OS-specific
sockets or device files, allowing native Wayland/X11/KMS/ALSA/Pulse on Linux,
Win32/WASAPI on Windows, Cocoa/CoreAudio on macOS, headless CI backends, and
Android/iOS/handheld lifecycle & safe-area contracts with zero C wrapper libraries.
"""
from flint.platform.input import InputState

# App & surface lifecycle event kinds (desktop suspend/VT-switch + mobile foreground/background).
comptime LIFECYCLE_NONE: Int = 0
comptime LIFECYCLE_PAUSE: Int = 1
comptime LIFECYCLE_RESUME: Int = 2
comptime LIFECYCLE_SURFACE_LOST: Int = 3
comptime LIFECYCLE_SURFACE_RESTORED: Int = 4
comptime LIFECYCLE_LOW_MEMORY: Int = 5
comptime LIFECYCLE_TERMINATE: Int = 6
comptime LIFECYCLE_AUDIO_INTERRUPTION: Int = 7

# Audio interruption payload flags stored in `LifecycleEvent.reason_code` for `LIFECYCLE_AUDIO_INTERRUPTION`.
comptime AUDIO_INTERRUPTION_ENDED: Int = 0
comptime AUDIO_INTERRUPTION_BEGAN: Int = 1
comptime AUDIO_INTERRUPTION_ENDED_NO_RESUME: Int = 2

# Thermal throttling tiers (aligned with Android PowerManager / iOS ProcessInfo.ThermalState).
comptime THERMAL_NOMINAL: Int = 0
comptime THERMAL_FAIR: Int = 1
comptime THERMAL_SERIOUS: Int = 2
comptime THERMAL_CRITICAL: Int = 3

# Power source states for handheld / mobile / laptop adaptive frame pacing.
comptime POWER_SOURCE_UNKNOWN: Int = 0
comptime POWER_SOURCE_AC: Int = 1
comptime POWER_SOURCE_BATTERY: Int = 2
comptime POWER_SOURCE_CHARGING: Int = 3

# Virtual keyboard input hints (mobile / handheld / Steam Deck OSK).
comptime VKB_TYPE_TEXT: Int = 0
comptime VKB_TYPE_NUMERIC: Int = 1
comptime VKB_TYPE_EMAIL: Int = 2
comptime VKB_TYPE_URL: Int = 3
comptime VKB_TYPE_PASSWORD: Int = 4


@fieldwise_init
struct LifecycleEvent(Copyable, ImplicitlyCopyable, Movable):
    """OS lifecycle transition delivered by a `WindowBackend` (pause/resume/surface-loss/low-memory)."""
    var kind: Int
    var timestamp_ns: Int64
    var width: Int
    var height: Int
    var reason_code: Int

    def __init__(out self):
        self.kind = LIFECYCLE_NONE
        self.timestamp_ns = 0
        self.width = 0
        self.height = 0
        self.reason_code = 0

    def is_valid(self) -> Bool:
        return self.kind != LIFECYCLE_NONE

    def is_pause(self) -> Bool:
        return self.kind == LIFECYCLE_PAUSE

    def is_resume(self) -> Bool:
        return self.kind == LIFECYCLE_RESUME

    def is_surface_change(self) -> Bool:
        return self.kind == LIFECYCLE_SURFACE_LOST or self.kind == LIFECYCLE_SURFACE_RESTORED

    def is_low_memory(self) -> Bool:
        return self.kind == LIFECYCLE_LOW_MEMORY

    def is_terminate(self) -> Bool:
        return self.kind == LIFECYCLE_TERMINATE

    def is_audio_interruption(self) -> Bool:
        return self.kind == LIFECYCLE_AUDIO_INTERRUPTION

    def is_audio_interruption_began(self) -> Bool:
        return self.kind == LIFECYCLE_AUDIO_INTERRUPTION and self.reason_code == AUDIO_INTERRUPTION_BEGAN

    def is_audio_interruption_ended(self) -> Bool:
        return self.kind == LIFECYCLE_AUDIO_INTERRUPTION and self.reason_code != AUDIO_INTERRUPTION_BEGAN

    def should_resume_audio(self) -> Bool:
        return self.kind == LIFECYCLE_AUDIO_INTERRUPTION and self.reason_code == AUDIO_INTERRUPTION_ENDED

    def name(self) -> String:
        if self.kind == LIFECYCLE_PAUSE:
            return "pause"
        if self.kind == LIFECYCLE_RESUME:
            return "resume"
        if self.kind == LIFECYCLE_SURFACE_LOST:
            return "surface_lost"
        if self.kind == LIFECYCLE_SURFACE_RESTORED:
            return "surface_restored"
        if self.kind == LIFECYCLE_LOW_MEMORY:
            return "low_memory"
        if self.kind == LIFECYCLE_TERMINATE:
            return "terminate"
        if self.kind == LIFECYCLE_AUDIO_INTERRUPTION:
            return "audio_interruption"
        return "none"


@fieldwise_init
struct SafeAreaInsets(Copyable, ImplicitlyCopyable, Movable):
    """Display cutout / notch / rounded-corner / home-indicator safe-area insets in logical pixels."""
    var top: Float32
    var bottom: Float32
    var left: Float32
    var right: Float32

    def __init__(out self):
        self.top = 0.0
        self.bottom = 0.0
        self.left = 0.0
        self.right = 0.0

    def is_zero(self) -> Bool:
        return self.top <= 0.0 and self.bottom <= 0.0 and self.left <= 0.0 and self.right <= 0.0

    def clamped(self) -> SafeAreaInsets:
        return SafeAreaInsets(
            max(Float32(0.0), self.top),
            max(Float32(0.0), self.bottom),
            max(Float32(0.0), self.left),
            max(Float32(0.0), self.right),
        )

    def usable_rect(self, viewport_w: Float32, viewport_h: Float32) -> Tuple[Float32, Float32, Float32, Float32]:
        """Returns `(x, y, width, height)` inside the safe area for a viewport of `(viewport_w, viewport_h)`."""
        var c = self.clamped()
        var x = min(max(Float32(0.0), viewport_w), c.left)
        var y = min(max(Float32(0.0), viewport_h), c.top)
        var w = max(Float32(0.0), viewport_w - c.left - c.right)
        var h = max(Float32(0.0), viewport_h - c.top - c.bottom)
        return (x, y, w, h)


@fieldwise_init
struct ThermalPowerState(Copyable, ImplicitlyCopyable, Movable):
    """Thermal headroom & battery/power telemetry for mobile and handheld frame-rate/quality scaling."""
    var thermal_state: Int
    var power_source: Int
    var battery_percent: Float32
    var low_power_mode: Bool
    var recommended_fps_cap: Int

    def __init__(out self):
        self.thermal_state = THERMAL_NOMINAL
        self.power_source = POWER_SOURCE_AC
        self.battery_percent = 100.0
        self.low_power_mode = False
        self.recommended_fps_cap = 0  # 0 = uncapped / display native

    def should_throttle(self) -> Bool:
        return self.thermal_state >= THERMAL_SERIOUS or self.low_power_mode

    def suggested_fps(self, default_fps: Int = 60) -> Int:
        var base = max(1, default_fps)
        if self.recommended_fps_cap > 0:
            return min(base, self.recommended_fps_cap)
        if self.thermal_state >= THERMAL_CRITICAL:
            return min(base, 30)
        if self.thermal_state >= THERMAL_SERIOUS or self.low_power_mode:
            return min(base, 45)
        return base


@fieldwise_init
struct VirtualKeyboardConfig(Copyable, ImplicitlyCopyable, Movable):
    """On-screen virtual keyboard state & configuration for mobile / handheld targets."""
    var visible: Bool
    var input_type: Int
    var autocorrect: Bool
    var secure_entry: Bool
    var inset_height_px: Float32

    def __init__(out self):
        self.visible = False
        self.input_type = VKB_TYPE_TEXT
        self.autocorrect = True
        self.secure_entry = False
        self.inset_height_px = 0.0


trait WindowBackend(Movable, Deinitable):
    def initialize(mut self, width: Int, height: Int) -> Bool: ...
    def poll_events(mut self, mut input: InputState): ...
    def present_argb(mut self, pixels: List[UInt32], width: Int, height: Int): ...
    def toggle_fullscreen(mut self): ...
    def should_close(self) -> Bool: ...
    def framebuffer_size(self) -> Tuple[Int, Int]: ...
    def content_scale(self) -> Float32: ...
    def clipboard_get(mut self) -> String: ...
    def clipboard_set(mut self, text: String): ...
    def shutdown(mut self): ...

    # v6 Mobile / Handheld & Suspend Lifecycle Contract (default no-op implementations for desktop/mock backends).
    def poll_lifecycle_event(mut self) -> LifecycleEvent:
        return LifecycleEvent()

    def safe_area_insets(self) -> SafeAreaInsets:
        return SafeAreaInsets()

    def thermal_power_state(self) -> ThermalPowerState:
        return ThermalPowerState()

    def set_virtual_keyboard(mut self, visible: Bool, input_type: Int = VKB_TYPE_TEXT):
        _ = visible
        _ = input_type

    def virtual_keyboard_visible(self) -> Bool:
        return False


trait AudioBackend(Movable, Deinitable):
    def initialize(mut self) -> Bool: ...
    def trigger(mut self, clip_id: Int, pitch: Float32, gain: Float32): ...
    def set_ambient_drone(mut self, level: Float32): ...
    def pump(mut self, master_gain: Float32): ...
    def shutdown(mut self): ...
