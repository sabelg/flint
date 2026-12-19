"""Explicit keyboard, mouse, and Evdev gamepad state."""
from std.ffi import external_call
from std.math import isfinite, sqrt
from flint.platform.os import close_fd

# Named pad controls. The first eleven match the Linux xpad joystick layout, and the
# rest are built from axes so menus and actions can treat them as plain buttons.
comptime PAD_A: Int = 0
comptime PAD_B: Int = 1
comptime PAD_X: Int = 2
comptime PAD_Y: Int = 3
comptime PAD_LB: Int = 4
comptime PAD_RB: Int = 5
comptime PAD_BACK: Int = 6
comptime PAD_START: Int = 7
comptime PAD_GUIDE: Int = 8
comptime PAD_LEFT_STICK: Int = 9
comptime PAD_RIGHT_STICK: Int = 10
comptime PAD_UP: Int = 16
comptime PAD_DOWN: Int = 17
comptime PAD_LEFT: Int = 18
comptime PAD_RIGHT: Int = 19
comptime PAD_LT: Int = 20
comptime PAD_RT: Int = 21
comptime PAD_STICK_UP: Int = 22
comptime PAD_STICK_DOWN: Int = 23
comptime PAD_STICK_LEFT: Int = 24
comptime PAD_STICK_RIGHT: Int = 25
comptime PAD_CONTROLS: Int = 26
comptime PAD_AXIS_LEFT_X: Int = 0
comptime PAD_AXIS_LEFT_Y: Int = 1
comptime PAD_AXIS_LT: Int = 2
comptime PAD_AXIS_RIGHT_X: Int = 3
comptime PAD_AXIS_RIGHT_Y: Int = 4
comptime PAD_AXIS_RT: Int = 5
comptime PAD_AXIS_DPAD_X: Int = 6
comptime PAD_AXIS_DPAD_Y: Int = 7
comptime PAD_DEADZONE: Float32 = 0.12
comptime PAD_DIRECTION: Float32 = 0.6
comptime MAX_PADS: Int = 4
comptime VENDOR_ID_SONY: UInt16 = 0x054C
comptime VENDOR_ID_NINTENDO: UInt16 = 0x057E
comptime ENODEV: Int32 = 19
comptime EV_FF: Int = 0x15
comptime FF_RUMBLE: Int = 0x50
comptime EVIOCSFF: UInt64 = 0x40304580
comptime EVIOCRMFF: UInt64 = 0x40044581
comptime KEY_SLOTS: Int = 512
# Package 3.15: holding a mash-to-hold key repeats its press every this many ticks.
comptime MASH_REPEAT_TICKS: Int = 8
# Typematic key repeat when the platform leaves it to the client (Wayland `wl_keyboard.repeat_info`).
comptime KEY_REPEAT_DELAY_MS: Int = 600
comptime KEY_REPEAT_RATE_HZ: Int = 25
comptime KEY_REPEAT_MAX_PER_FRAME: Int = 8
# `last_mouse_x/y` once the pointer has left the window: far outside every widget and viewport.
comptime POINTER_OUTSIDE: Float32 = -1.0e6

# Multi-touch tracking (mobile / touchscreen / handheld).
comptime MAX_TOUCH_POINTS: Int = 10
comptime TOUCH_PHASE_NONE: Int = 0
comptime TOUCH_PHASE_BEGAN: Int = 1
comptime TOUCH_PHASE_MOVED: Int = 2
comptime TOUCH_PHASE_STATIONARY: Int = 3
comptime TOUCH_PHASE_ENDED: Int = 4
comptime TOUCH_PHASE_CANCELLED: Int = 5

# Handheld back-paddles (Steam Deck / ROG Ally / Elite / DualSense Edge).
comptime PAD_PADDLE_L4: Int = 0
comptime PAD_PADDLE_R4: Int = 1
comptime PAD_PADDLE_L5: Int = 2
comptime PAD_PADDLE_R5: Int = 3
comptime PAD_BACK_PADDLES: Int = 4

# Priority-mixed HapticBus channels.
comptime HAPTIC_CHANNEL_RUMBLE: Int = 0
comptime HAPTIC_CHANNEL_TRIGGER_L: Int = 1
comptime HAPTIC_CHANNEL_TRIGGER_R: Int = 2
comptime HAPTIC_CHANNEL_HD_TRANSIENT: Int = 3
comptime HAPTIC_MAX_EVENTS: Int = 16


@fieldwise_init
struct TouchPoint(Copyable, ImplicitlyCopyable, Movable):
    """Single active or ending multi-touch contact point."""
    var id: Int
    var active: Bool
    var phase: Int
    var x: Float32
    var y: Float32
    var start_x: Float32
    var start_y: Float32
    var delta_x: Float32
    var delta_y: Float32
    var pressure: Float32
    var radius_px: Float32

    def __init__(out self):
        self.id = -1
        self.active = False
        self.phase = TOUCH_PHASE_NONE
        self.x = 0.0
        self.y = 0.0
        self.start_x = 0.0
        self.start_y = 0.0
        self.delta_x = 0.0
        self.delta_y = 0.0
        self.pressure = 0.0
        self.radius_px = 0.0


@fieldwise_init
struct ImuState(Copyable, ImplicitlyCopyable, Movable):
    """6-DOF Inertial Measurement Unit sample (gyroscope in rad/s, accelerometer in m/s^2)."""
    var available: Bool
    var gyro_x: Float32
    var gyro_y: Float32
    var gyro_z: Float32
    var accel_x: Float32
    var accel_y: Float32
    var accel_z: Float32
    var timestamp_ns: Int64

    def __init__(out self):
        self.available = False
        self.gyro_x = 0.0
        self.gyro_y = 0.0
        self.gyro_z = 0.0
        self.accel_x = 0.0
        self.accel_y = 0.0
        self.accel_z = 0.0
        self.timestamp_ns = 0

    def set_sample(
        mut self,
        gx: Float32,
        gy: Float32,
        gz: Float32,
        ax: Float32,
        ay: Float32,
        az: Float32,
        timestamp_ns: Int64 = 0,
    ):
        self.available = True
        self.gyro_x = gx if isfinite(gx) else Float32(0.0)
        self.gyro_y = gy if isfinite(gy) else Float32(0.0)
        self.gyro_z = gz if isfinite(gz) else Float32(0.0)
        self.accel_x = ax if isfinite(ax) else Float32(0.0)
        self.accel_y = ay if isfinite(ay) else Float32(0.0)
        self.accel_z = az if isfinite(az) else Float32(0.0)
        self.timestamp_ns = timestamp_ns

    def reset(mut self):
        self.available = False
        self.gyro_x = 0.0
        self.gyro_y = 0.0
        self.gyro_z = 0.0
        self.accel_x = 0.0
        self.accel_y = 0.0
        self.accel_z = 0.0
        self.timestamp_ns = 0


@fieldwise_init
struct TrackpadState(Copyable, ImplicitlyCopyable, Movable):
    """Capacitive handheld / controller trackpad state in normalized [-1, 1] coordinates."""
    var touched: Bool
    var clicked: Bool
    var click_pressed: Bool
    var x: Float32
    var y: Float32
    var delta_x: Float32
    var delta_y: Float32
    var pressure: Float32

    def __init__(out self):
        self.touched = False
        self.clicked = False
        self.click_pressed = False
        self.x = 0.0
        self.y = 0.0
        self.delta_x = 0.0
        self.delta_y = 0.0
        self.pressure = 0.0

    def update(mut self, x: Float32, y: Float32, touched: Bool, clicked: Bool, pressure: Float32 = 1.0):
        var cx = max(Float32(-1.0), min(Float32(1.0), x)) if isfinite(x) else Float32(0.0)
        var cy = max(Float32(-1.0), min(Float32(1.0), y)) if isfinite(y) else Float32(0.0)
        if touched and self.touched:
            self.delta_x += cx - self.x
            self.delta_y += cy - self.y
        else:
            self.delta_x = 0.0
            self.delta_y = 0.0
        if clicked and not self.clicked:
            self.click_pressed = True
        self.touched = touched
        self.clicked = clicked
        self.x = cx
        self.y = cy
        self.pressure = max(Float32(0.0), min(Float32(1.0), pressure)) if (touched and isfinite(pressure)) else Float32(0.0)

    def begin_frame(mut self):
        self.click_pressed = False
        self.delta_x = 0.0
        self.delta_y = 0.0

    def clear(mut self):
        self.touched = False
        self.clicked = False
        self.click_pressed = False
        self.x = 0.0
        self.y = 0.0
        self.delta_x = 0.0
        self.delta_y = 0.0
        self.pressure = 0.0


@fieldwise_init
struct HapticEvent(Copyable, ImplicitlyCopyable, Movable):
    """One active haptic impulse on the priority-mixed `HapticBus`."""
    var active: Bool
    var pad_slot: Int
    var channel: Int
    var priority: Int
    var weak_motor: Float32
    var strong_motor: Float32
    var remaining_ms: Float32
    var total_ms: Float32

    def __init__(out self):
        self.active = False
        self.pad_slot = 0
        self.channel = HAPTIC_CHANNEL_RUMBLE
        self.priority = 0
        self.weak_motor = 0.0
        self.strong_motor = 0.0
        self.remaining_ms = 0.0
        self.total_ms = 0.0


struct HapticBus(Copyable, Movable):
    """Priority-mixed multi-device haptic scheduler with accessibility intensity scaling."""
    var events: List[HapticEvent]
    var intensity_scale: Float32
    var muted: Bool
    var slot_weak: Array[Float32, MAX_PADS]
    var slot_strong: Array[Float32, MAX_PADS]
    var slot_trigger_l: Array[Float32, MAX_PADS]
    var slot_trigger_r: Array[Float32, MAX_PADS]

    def __init__(out self):
        self.events = List[HapticEvent](length=HAPTIC_MAX_EVENTS, fill=HapticEvent())
        self.intensity_scale = 1.0
        self.muted = False
        self.slot_weak = Array[Float32, MAX_PADS](fill=0.0)
        self.slot_strong = Array[Float32, MAX_PADS](fill=0.0)
        self.slot_trigger_l = Array[Float32, MAX_PADS](fill=0.0)
        self.slot_trigger_r = Array[Float32, MAX_PADS](fill=0.0)

    def set_intensity_scale(mut self, scale: Float32):
        self.intensity_scale = max(Float32(0.0), min(Float32(1.0), scale)) if isfinite(scale) else Float32(1.0)

    def enqueue(
        mut self,
        pad_slot: Int,
        weak_motor: Float32,
        strong_motor: Float32,
        duration_ms: Float32 = 120.0,
        priority: Int = 1,
        channel: Int = HAPTIC_CHANNEL_RUMBLE,
    ) -> Bool:
        if pad_slot < 0 or pad_slot >= MAX_PADS or duration_ms <= Float32(0.0) or not isfinite(duration_ms):
            return False
        var w = max(Float32(0.0), min(Float32(1.0), weak_motor)) if isfinite(weak_motor) else Float32(0.0)
        var s = max(Float32(0.0), min(Float32(1.0), strong_motor)) if isfinite(strong_motor) else Float32(0.0)
        # Choose first free slot, otherwise evict lowest-priority active event if new priority >= lowest.
        var target = -1
        var lowest_prio = priority + 1
        var lowest_idx = -1
        for i in range(len(self.events)):
            if not self.events[i].active:
                target = i
                break
            if self.events[i].priority < lowest_prio:
                lowest_prio = self.events[i].priority
                lowest_idx = i
        if target < 0:
            if lowest_idx >= 0 and priority >= lowest_prio:
                target = lowest_idx
            else:
                return False
        self.events[target] = HapticEvent(True, pad_slot, channel, priority, w, s, duration_ms, duration_ms)
        return True

    def tick(mut self, dt_ms: Float32):
        var step = max(Float32(0.0), dt_ms) if isfinite(dt_ms) else Float32(0.0)
        var best_prio_rumble = Array[Int, MAX_PADS](fill=-1000000)
        for p in range(MAX_PADS):
            self.slot_weak[p] = 0.0
            self.slot_strong[p] = 0.0
            self.slot_trigger_l[p] = 0.0
            self.slot_trigger_r[p] = 0.0
        var scale = Float32(0.0) if self.muted else max(Float32(0.0), min(Float32(1.0), self.intensity_scale))
        for i in range(len(self.events)):
            if not self.events[i].active:
                continue
            self.events[i].remaining_ms -= step
            if self.events[i].remaining_ms <= Float32(0.0):
                self.events[i].active = False
                continue
            var slot = self.events[i].pad_slot
            if slot < 0 or slot >= MAX_PADS:
                continue
            var ch = self.events[i].channel
            var w = self.events[i].weak_motor * scale
            var s = self.events[i].strong_motor * scale
            if ch == HAPTIC_CHANNEL_TRIGGER_L:
                self.slot_trigger_l[slot] = max(self.slot_trigger_l[slot], max(w, s))
            elif ch == HAPTIC_CHANNEL_TRIGGER_R:
                self.slot_trigger_r[slot] = max(self.slot_trigger_r[slot], max(w, s))
            else:
                if self.events[i].priority > best_prio_rumble[slot]:
                    best_prio_rumble[slot] = self.events[i].priority
                    self.slot_weak[slot] = w
                    self.slot_strong[slot] = s
                elif self.events[i].priority == best_prio_rumble[slot]:
                    self.slot_weak[slot] = min(Float32(1.0), max(self.slot_weak[slot], w))
                    self.slot_strong[slot] = min(Float32(1.0), max(self.slot_strong[slot], s))

    def active_count(self) -> Int:
        var n = 0
        for i in range(len(self.events)):
            if self.events[i].active:
                n += 1
        return n

    def clear(mut self):
        for i in range(len(self.events)):
            self.events[i].active = False
        for p in range(MAX_PADS):
            self.slot_weak[p] = 0.0
            self.slot_strong[p] = 0.0
            self.slot_trigger_l[p] = 0.0
            self.slot_trigger_r[p] = 0.0


def is_modifier_key(key: Int) -> Bool:
    """Shift, Ctrl, Alt and Super (GLFW 340-347) and the lock keys never repeat."""
    return (key >= 340 and key <= 347) or key == 280 or key == 281 or key == 282


def layout_shortcut_code(physical: Int, base_codepoint: Int) -> Int:
    """The key code a shortcut sees for the key at `physical` (a US-position GLFW code) when the
    active layout prints `base_codepoint` there unshifted: Latin letters become their letter
    (`Ctrl+Z` is the key labelled Z on AZERTY or QWERTZ), US punctuation and digits become their
    own GLFW code, and anything else (Cyrillic, dead keys, `&` on AZERTY digits) keeps the
    physical position as the fallback. Keys outside the printable block never move."""
    if physical < 32 or physical > 96:
        return physical
    var cp = base_codepoint
    if cp >= 97 and cp <= 122:
        return cp - 32
    if cp >= 65 and cp <= 90:
        return cp
    if cp == 32 or cp == 39 or (cp >= 44 and cp <= 57) or cp == 59 or cp == 61 or (cp >= 91 and cp <= 93) or cp == 96:
        return cp
    return physical


def remappable_control(control: Int) -> Bool:
    """Pad controls the bindings may move (package 3.15): the face buttons,
    shoulders, triggers, Back and the left stick's click. Start, Guide, the
    d-pad and the stick directions always mean themselves (menus need them)."""
    return (control >= PAD_A and control <= PAD_BACK) or control == PAD_LEFT_STICK or control == PAD_LT or control == PAD_RT


def identity_map(count: Int) -> List[Int]:
    if count <= 0:
        return List[Int]()
    var out = List[Int](capacity=count)
    for index in range(count):
        out.append(index)
    return out^


struct PadState(Copyable, Movable):
    var fd: Int
    var connected: Bool
    var ff_fd: Int
    var ff_writable: Bool
    var owns_ff_fd: Bool
    var evdev_hub_owned: Bool
    var sony_layout: Bool
    var vendor_id: UInt16
    var axes: List[Float32]
    var raw_axes: List[Float32]
    var down: List[Bool]
    var pressed: List[Bool]
    var physical: List[Bool]  # package 3.15: the physical controls held (before the pad map)
    var latched: List[Bool]   # logical controls a toggle holds down
    var mash_ticks: List[Int] # logical controls: ticks held since the last press
    var ff_effect_id: Int
    var lt_axis_min: Int
    var lt_axis_max: Int
    var lt_bipolar: Bool
    var rt_axis_min: Int
    var rt_axis_max: Int
    var rt_bipolar: Bool
    # v6 Handheld & 6-DOF motion extensions (Steam Deck / ROG Ally / DualSense / Switch Pro)
    var back_paddles_down: Array[Bool, PAD_BACK_PADDLES]
    var back_paddles_pressed: Array[Bool, PAD_BACK_PADDLES]
    var left_trackpad: TrackpadState
    var right_trackpad: TrackpadState
    var imu: ImuState
    var rumble_weak: Float32
    var rumble_strong: Float32
    var trigger_l_force: Float32
    var trigger_r_force: Float32

    def __init__(out self):
        self.fd = -1
        self.connected = False
        self.ff_fd = -1
        self.ff_writable = False
        self.owns_ff_fd = False
        self.evdev_hub_owned = False
        self.ff_effect_id = -1
        self.sony_layout = False
        self.vendor_id = UInt16(0)
        self.axes = List[Float32](length=8, fill=0)
        self.raw_axes = List[Float32](length=8, fill=0)
        self.down = List[Bool](length=PAD_CONTROLS, fill=False)
        self.pressed = List[Bool](length=PAD_CONTROLS, fill=False)
        self.physical = List[Bool](length=PAD_CONTROLS, fill=False)
        self.latched = List[Bool](length=PAD_CONTROLS, fill=False)
        self.mash_ticks = List[Int](length=PAD_CONTROLS, fill=0)
        self.lt_axis_min = 0
        self.lt_axis_max = 32767
        self.lt_bipolar = False
        self.rt_axis_min = 0
        self.rt_axis_max = 32767
        self.rt_bipolar = False
        self.back_paddles_down = Array[Bool, PAD_BACK_PADDLES](fill=False)
        self.back_paddles_pressed = Array[Bool, PAD_BACK_PADDLES](fill=False)
        self.left_trackpad = TrackpadState()
        self.right_trackpad = TrackpadState()
        self.imu = ImuState()
        self.rumble_weak = 0.0
        self.rumble_strong = 0.0
        self.trigger_l_force = 0.0
        self.trigger_r_force = 0.0

    def set_adaptive_triggers(mut self, left_force: Float32, right_force: Float32):
        """Sets normalized `[0..1]` adaptive trigger resistance forces (for DualSense / hidraw)."""
        self.trigger_l_force = max(Float32(0.0), min(Float32(1.0), left_force)) if isfinite(left_force) else Float32(0.0)
        self.trigger_r_force = max(Float32(0.0), min(Float32(1.0), right_force)) if isfinite(right_force) else Float32(0.0)

    def set_back_paddle(mut self, paddle: Int, down: Bool):
        if paddle < 0 or paddle >= PAD_BACK_PADDLES:
            return
        if down and not self.back_paddles_down[paddle]:
            self.back_paddles_pressed[paddle] = True
        self.back_paddles_down[paddle] = down

    def set_trackpad(
        mut self,
        is_right: Bool,
        x: Float32,
        y: Float32,
        touched: Bool,
        clicked: Bool,
        pressure: Float32 = 1.0,
    ):
        if is_right:
            self.right_trackpad.update(x, y, touched, clicked, pressure)
        else:
            self.left_trackpad.update(x, y, touched, clicked, pressure)

    def set_imu(
        mut self,
        gx: Float32,
        gy: Float32,
        gz: Float32,
        ax: Float32,
        ay: Float32,
        az: Float32,
        timestamp_ns: Int64 = 0,
    ):
        self.imu.set_sample(gx, gy, gz, ax, ay, az, timestamp_ns)

    def configure_trigger_axis(mut self, axis: Int, min_val: Int, max_val: Int):
        if axis == PAD_AXIS_LT:
            self.lt_axis_min = min_val
            self.lt_axis_max = max(min_val + 1, max_val)
            self.lt_bipolar = min_val < 0
        elif axis == PAD_AXIS_RT:
            self.rt_axis_min = min_val
            self.rt_axis_max = max(min_val + 1, max_val)
            self.rt_bipolar = min_val < 0

    def set_control(mut self, control: Int, down: Bool):
        if control < 0 or control >= len(self.down):
            return
        if down and not self.down[control]:
            self.pressed[control] = True
        self.down[control] = down

    def mapped_button(self, number: Int) -> Int:
        """The named control for a raw button number, or -1 if it has none."""
        if not self.sony_layout:
            return number if (number >= 0 and number <= PAD_RIGHT_STICK) else -1
        if number == 0:
            return PAD_A
        if number == 1:
            return PAD_B
        if number == 2:
            return PAD_Y
        if number == 3:
            return PAD_X
        if number == 4:
            return PAD_LB
        if number == 5:
            return PAD_RB
        if number == 8:
            return PAD_BACK
        if number == 9:
            return PAD_START
        if number == 10:
            return PAD_GUIDE
        if number == 11:
            return PAD_LEFT_STICK
        if number == 12:
            return PAD_RIGHT_STICK
        return -1  # 6 and 7 repeat the triggers, which also arrive as axes.

    def set_mapped(mut self, control: Int, down: Bool, pad_map: List[Int], toggle: List[Bool]):
        """A physical control through the pad map (package 3.15): a toggled
        logical control flips its latch on each physical press and ignores
        releases; controls that never remap set themselves."""
        if control < 0 or control >= PAD_CONTROLS:
            return
        if not remappable_control(control):
            self.set_control(control, down)
            return
        var logical = pad_map[control] if (control < len(pad_map) and pad_map[control] >= 0 and pad_map[control] < PAD_CONTROLS) else control
        var was = self.physical[control]
        self.physical[control] = down
        if logical >= 0 and logical < len(toggle) and toggle[logical]:
            if down and not was:
                self.latched[logical] = not self.latched[logical]
                self.set_control(logical, self.latched[logical])
            return
        self.set_control(logical, down)

    def apply_event(mut self, kind: Int, number: Int, raw_value: Int):
        """One Linux joystick event: kind 1 is a button and kind 2 is an axis.
        No remapping, no toggles, the default dead zone."""
        self.apply_event_with(kind, number, raw_value, identity_map(PAD_CONTROLS), List[Bool](length=PAD_CONTROLS, fill=False), PAD_DEADZONE, PAD_DEADZONE)

    def apply_event_with(mut self, kind: Int, number: Int, raw_value: Int, pad_map: List[Int], toggle: List[Bool], deadzone_left: Float32, deadzone_right: Float32):
        """One event through the bindings (package 3.15): the pad map and
        toggles for buttons and triggers, a dead zone per stick."""
        var dz_l = max(Float32(0.0), min(Float32(0.95), deadzone_left)) if isfinite(deadzone_left) else PAD_DEADZONE
        var dz_r = max(Float32(0.0), min(Float32(0.95), deadzone_right)) if isfinite(deadzone_right) else PAD_DEADZONE
        if kind == 1:
            var control = self.mapped_button(number)
            if control >= 0:
                self.set_mapped(control, raw_value != 0, pad_map, toggle)
        elif kind == 2 and number >= 0 and number < len(self.axes) and number < len(self.raw_axes):
            if number == PAD_AXIS_LT or number == PAD_AXIS_RT:
                var trig: Float32
                if number == PAD_AXIS_LT:
                    if raw_value < 0 and not self.lt_bipolar:
                        self.lt_bipolar = True
                        self.lt_axis_min = -32767
                        self.lt_axis_max = 32767
                    if self.lt_bipolar:
                        var span = Float32(max(1, self.lt_axis_max - self.lt_axis_min))
                        trig = max(Float32(0.0), min(Float32(1.0), Float32(raw_value - self.lt_axis_min) / span))
                    else:
                        var span = Float32(max(1, self.lt_axis_max - self.lt_axis_min))
                        trig = max(Float32(0.0), min(Float32(1.0), Float32(raw_value - self.lt_axis_min) / span))
                else:
                    if raw_value < 0 and not self.rt_bipolar:
                        self.rt_bipolar = True
                        self.rt_axis_min = -32767
                        self.rt_axis_max = 32767
                    if self.rt_bipolar:
                        var span = Float32(max(1, self.rt_axis_max - self.rt_axis_min))
                        trig = max(Float32(0.0), min(Float32(1.0), Float32(raw_value - self.rt_axis_min) / span))
                    else:
                        var span = Float32(max(1, self.rt_axis_max - self.rt_axis_min))
                        trig = max(Float32(0.0), min(Float32(1.0), Float32(raw_value - self.rt_axis_min) / span))
                self.axes[number] = trig
                self.raw_axes[number] = trig
                if number == PAD_AXIS_LT:
                    self.set_mapped(PAD_LT, trig > 0.1, pad_map, toggle)
                elif number == PAD_AXIS_RT:
                    self.set_mapped(PAD_RT, trig > 0.1, pad_map, toggle)
            elif number == PAD_AXIS_LEFT_X or number == PAD_AXIS_LEFT_Y:
                var val = max(Float32(-1.0), min(Float32(1.0), Float32(raw_value) / 32767.0))
                self.raw_axes[number] = val
                var rx = self.raw_axes[PAD_AXIS_LEFT_X]
                var ry = self.raw_axes[PAD_AXIS_LEFT_Y]
                var r = sqrt(rx * rx + ry * ry)
                if r < dz_l:
                    self.axes[PAD_AXIS_LEFT_X] = 0.0
                    self.axes[PAD_AXIS_LEFT_Y] = 0.0
                else:
                    var scale = min(Float32(1.0), (r - dz_l) / max(Float32(0.0001), Float32(1.0) - dz_l)) / max(r, Float32(1e-6))
                    self.axes[PAD_AXIS_LEFT_X] = rx * scale
                    self.axes[PAD_AXIS_LEFT_Y] = ry * scale
                self.set_control(PAD_STICK_LEFT, self.axes[PAD_AXIS_LEFT_X] < -PAD_DIRECTION)
                self.set_control(PAD_STICK_RIGHT, self.axes[PAD_AXIS_LEFT_X] > PAD_DIRECTION)
                self.set_control(PAD_STICK_UP, self.axes[PAD_AXIS_LEFT_Y] < -PAD_DIRECTION)
                self.set_control(PAD_STICK_DOWN, self.axes[PAD_AXIS_LEFT_Y] > PAD_DIRECTION)
            elif number == PAD_AXIS_RIGHT_X or number == PAD_AXIS_RIGHT_Y:
                var val = max(Float32(-1.0), min(Float32(1.0), Float32(raw_value) / 32767.0))
                self.raw_axes[number] = val
                var rx = self.raw_axes[PAD_AXIS_RIGHT_X]
                var ry = self.raw_axes[PAD_AXIS_RIGHT_Y]
                var r = sqrt(rx * rx + ry * ry)
                if r < dz_r:
                    self.axes[PAD_AXIS_RIGHT_X] = 0.0
                    self.axes[PAD_AXIS_RIGHT_Y] = 0.0
                else:
                    var scale = min(Float32(1.0), (r - dz_r) / max(Float32(0.0001), Float32(1.0) - dz_r)) / max(r, Float32(1e-6))
                    self.axes[PAD_AXIS_RIGHT_X] = rx * scale
                    self.axes[PAD_AXIS_RIGHT_Y] = ry * scale
            elif number == PAD_AXIS_DPAD_X:
                var value = Float32(raw_value) / 32767.0
                self.axes[number] = 0 if abs(value) < PAD_DEADZONE else value
                self.raw_axes[number] = value
                self.set_control(PAD_LEFT, value < -0.5)
                self.set_control(PAD_RIGHT, value > 0.5)
            elif number == PAD_AXIS_DPAD_Y:
                var value = Float32(raw_value) / 32767.0
                self.axes[number] = 0 if abs(value) < PAD_DEADZONE else value
                self.raw_axes[number] = value
                self.set_control(PAD_UP, value < -0.5)
                self.set_control(PAD_DOWN, value > 0.5)
            else:
                var value = Float32(raw_value) / 32767.0
                self.axes[number] = value
                self.raw_axes[number] = value

    def clear(mut self):
        self.ff_effect_id = -1
        self.lt_axis_min = 0
        self.lt_axis_max = 32767
        self.lt_bipolar = False
        self.rt_axis_min = 0
        self.rt_axis_max = 32767
        self.rt_bipolar = False
        for index in range(len(self.axes)):
            self.axes[index] = 0
            self.raw_axes[index] = 0
        for index in range(PAD_CONTROLS):
            self.down[index] = False
            self.physical[index] = False
            self.latched[index] = False
            self.mash_ticks[index] = 0
            self.pressed[index] = False
        for p in range(PAD_BACK_PADDLES):
            self.back_paddles_down[p] = False
            self.back_paddles_pressed[p] = False
        self.left_trackpad.clear()
        self.right_trackpad.clear()
        self.imu.reset()
        self.rumble_weak = 0.0
        self.rumble_strong = 0.0

    def set_rumble(mut self, weak_motor: Float32, strong_motor: Float32, duration_ms: Int = 1000):
        var s_in = max(Float32(0.0), min(Float32(1.0), strong_motor)) if isfinite(strong_motor) else Float32(0.0)
        var w_in = max(Float32(0.0), min(Float32(1.0), weak_motor)) if isfinite(weak_motor) else Float32(0.0)
        self.rumble_weak = w_in
        self.rumble_strong = s_in
        # When `EvdevHub` owns this slot, delta-gated `EvdevHub.flush_haptics` is the single EVIOCSFF writer (#035).
        if self.evdev_hub_owned or self.ff_fd < 0 or not self.ff_writable:
            return
        var effect = List[UInt8](length=48, fill=0)
        # type = FF_RUMBLE (0x0050)
        effect[0] = 0x50
        effect[1] = 0x00
        # id
        var id_val = Int16(self.ff_effect_id)
        effect[2] = UInt8(id_val & 0xFF)
        effect[3] = UInt8((id_val >> 8) & 0xFF)
        # replay.length at offset 10 in Linux struct ff_effect
        var len_val = UInt16(min(65535, max(0, duration_ms)))
        effect[10] = UInt8(len_val & 0xFF)
        effect[11] = UInt8((len_val >> 8) & 0xFF)
        # strong magnitude
        var strong_mag = UInt16(min(65535, max(0, Int(s_in * 65535.0))))
        effect[16] = UInt8(strong_mag & 0xFF)
        effect[17] = UInt8((strong_mag >> 8) & 0xFF)
        # weak magnitude
        var weak_mag = UInt16(min(65535, max(0, Int(w_in * 65535.0))))
        effect[18] = UInt8(weak_mag & 0xFF)
        effect[19] = UInt8((weak_mag >> 8) & 0xFF)

        var ret = external_call["ioctl", Int32](Int32(self.ff_fd), EVIOCSFF, effect.unsafe_ptr())
        if ret == 0:
            var new_id = Int(Int16(UInt16(effect[2]) | (UInt16(effect[3]) << 8)))
            self.ff_effect_id = new_id
            var play_ev = List[UInt8](length=24, fill=0)
            play_ev[16] = 0x15
            play_ev[18] = UInt8(new_id & 0xFF)
            play_ev[19] = UInt8((new_id >> 8) & 0xFF)
            play_ev[20] = 1
            _ = external_call["write", Int64](Int32(self.ff_fd), play_ev.unsafe_ptr(), Int64(24))

    def stop_rumble(mut self):
        self.rumble_weak = Float32(0.0)
        self.rumble_strong = Float32(0.0)
        if self.evdev_hub_owned:
            return
        if self.ff_fd >= 0 and self.ff_writable and self.ff_effect_id >= 0:
            var stop_ev = List[UInt8](length=24, fill=0)
            stop_ev[16] = 0x15
            stop_ev[18] = UInt8(self.ff_effect_id & 0xFF)
            stop_ev[19] = UInt8((self.ff_effect_id >> 8) & 0xFF)
            stop_ev[20] = 0
            _ = external_call["write", Int64](Int32(self.ff_fd), stop_ev.unsafe_ptr(), Int64(24))


struct InputState(Copyable, Movable):
    var keys: List[Bool]
    var pressed: List[Bool]
    var released: List[Bool]
    var mouse: List[Bool]
    var mouse_pressed_state: List[Bool]
    var mouse_released_state: List[Bool]
    var mouse_click_state: Array[Bool, 3]
    var mouse_dragged: Array[Bool, 3]
    var mouse_press_x: Array[Float32, 3]
    var mouse_press_y: Array[Float32, 3]
    var delta_x: Float32
    var delta_y: Float32
    var wheel: Float32
    var last_mouse_x: Float32
    var last_mouse_y: Float32
    var has_mouse_position: Bool
    var pads: List[PadState]
    # Package 3.15: the bindings, applied before anything reads or records
    # the input, so the simulation and a recording only see logical keys
    # (the default layout) whatever the player bound.
    var key_map: List[Int]        # physical key -> logical key
    var pad_map: List[Int]        # physical pad control -> logical control
    var toggle_keys: List[Bool]   # by logical key: a press holds it, the next lets go
    var toggle_pads: List[Bool]   # by logical control
    var mash_keys: List[Bool]     # by logical key: held, it presses again every MASH_REPEAT_TICKS
    var mash_pads: List[Bool]     # by logical control
    var physical_keys: List[Bool] # physical keys held
    var key_latched: List[Bool]   # logical keys a toggle holds down
    var key_mash_ticks: List[Int] # logical keys: ticks held since the last press
    var deadzone_left: Float32
    var deadzone_right: Float32
    var mouse_extra_down: Array[Bool, 8]
    var text_input_utf8: String
    var dropped_files: List[String]
    var ime_preedit: String
    var ime_cursor_cp: Int
    var ime_sel_len: Int
    var ime_active: Bool
    var ime_commit: String
    # IME `delete_surrounding_text` this frame: UTF-8 bytes to remove before / after the caret
    # (applied before `ime_commit` is inserted). Cleared by `begin_frame`.
    var ime_delete_before: Int
    var ime_delete_after: Int
    # Typematic key repeat (`key_pressed_or_repeat`): the last non-modifier key pressed repeats after
    # `repeat_delay_ms`, `repeat_rate_hz` times a second while it is held. Rate 0 turns synthesis off
    # (repeat disabled, or the platform sends its own repeat presses, as X11 does).
    var repeat_rate_hz: Int
    var repeat_delay_ms: Int
    var repeat_key: Int           # logical key being repeated, -1 when none
    var repeat_text: String       # the text its press typed, typed again on every repeat
    var repeat_next_at: Float64   # when it next repeats; < 0 until the first tick after the press
    var repeat_fired_key: Int     # logical key that repeated this frame, -1 when none
    var repeat_fired_count: Int
    # Shortcuts on the active keyboard layout: physical GLFW code -> code that prints there
    # (`layout_shortcut_code`). Empty means US positions. Only used while `layout_shortcuts` is set.
    var layout_shortcuts: Bool
    var layout_key_map: List[Int]
    # v6 Multi-touch, 6-DOF IMU, HapticBus, and multi-player pad routing
    var touches: List[TouchPoint]
    var imu: ImuState
    var haptic_bus: HapticBus
    var player_pad_routing: Array[Int, MAX_PADS]
    var wheel_x: Float32

    def __init__(out self):
        self.keys = List[Bool](length=512, fill=False)
        self.pressed = List[Bool](length=512, fill=False)
        self.released = List[Bool](length=512, fill=False)
        self.mouse = List[Bool](length=3, fill=False)
        self.mouse_pressed_state = List[Bool](length=3, fill=False)
        self.mouse_released_state = List[Bool](length=3, fill=False)
        self.mouse_click_state = Array[Bool, 3](fill=False)
        self.mouse_dragged = Array[Bool, 3](fill=False)
        self.mouse_press_x = Array[Float32, 3](fill=0)
        self.mouse_press_y = Array[Float32, 3](fill=0)
        self.delta_x = 0
        self.delta_y = 0
        self.wheel = 0
        self.last_mouse_x = 0
        self.last_mouse_y = 0
        self.has_mouse_position = False
        self.pads = List[PadState](length=MAX_PADS, fill=PadState())
        self.key_map = identity_map(KEY_SLOTS)
        self.pad_map = identity_map(PAD_CONTROLS)
        self.toggle_keys = List[Bool](length=KEY_SLOTS, fill=False)
        self.toggle_pads = List[Bool](length=PAD_CONTROLS, fill=False)
        self.mash_keys = List[Bool](length=KEY_SLOTS, fill=False)
        self.mash_pads = List[Bool](length=PAD_CONTROLS, fill=False)
        self.physical_keys = List[Bool](length=KEY_SLOTS, fill=False)
        self.key_latched = List[Bool](length=KEY_SLOTS, fill=False)
        self.key_mash_ticks = List[Int](length=KEY_SLOTS, fill=0)
        self.deadzone_left = PAD_DEADZONE
        self.deadzone_right = PAD_DEADZONE
        self.mouse_extra_down = Array[Bool, 8](fill=False)
        self.text_input_utf8 = String()
        self.dropped_files = List[String]()
        self.ime_preedit = String()
        self.ime_cursor_cp = 0
        self.ime_sel_len = 0
        self.ime_active = False
        self.ime_commit = String()
        self.ime_delete_before = 0
        self.ime_delete_after = 0
        self.repeat_rate_hz = KEY_REPEAT_RATE_HZ
        self.repeat_delay_ms = KEY_REPEAT_DELAY_MS
        self.repeat_key = -1
        self.repeat_text = String()
        self.repeat_next_at = -1.0
        self.repeat_fired_key = -1
        self.repeat_fired_count = 0
        self.layout_shortcuts = False
        self.layout_key_map = List[Int]()
        self.touches = List[TouchPoint](length=MAX_TOUCH_POINTS, fill=TouchPoint())
        self.imu = ImuState()
        self.haptic_bus = HapticBus()
        self.player_pad_routing = Array[Int, MAX_PADS](fill=0)
        for p in range(MAX_PADS):
            self.player_pad_routing[p] = p
        self.wheel_x = 0.0

    def begin_frame(mut self):
        for index in range(512):
            self.pressed[index] = False
            self.released[index] = False
        for index in range(3):
            self.mouse_pressed_state[index] = False
            self.mouse_released_state[index] = False
            self.mouse_click_state[index] = False
        for pad in range(MAX_PADS):
            for index in range(PAD_CONTROLS):
                self.pads[pad].pressed[index] = False
            for p in range(PAD_BACK_PADDLES):
                self.pads[pad].back_paddles_pressed[p] = False
            self.pads[pad].left_trackpad.begin_frame()
            self.pads[pad].right_trackpad.begin_frame()
        for t in range(len(self.touches)):
            self.touches[t].delta_x = 0.0
            self.touches[t].delta_y = 0.0
            if self.touches[t].phase == TOUCH_PHASE_ENDED or self.touches[t].phase == TOUCH_PHASE_CANCELLED:
                self.touches[t] = TouchPoint()
            elif self.touches[t].active:
                self.touches[t].phase = TOUCH_PHASE_STATIONARY
        self.delta_x = 0
        self.delta_y = 0
        self.wheel = 0
        self.wheel_x = 0.0
        self.text_input_utf8 = String()
        self.dropped_files.clear()
        self.ime_commit = String()
        self.ime_delete_before = 0
        self.ime_delete_after = 0
        self.repeat_fired_key = -1
        self.repeat_fired_count = 0

    def set_repeat_info(mut self, rate_hz: Int, delay_ms: Int):
        """`wl_keyboard.repeat_info`: repeats per second (0 = no synthesized repeat) and the delay before the first."""
        self.repeat_rate_hz = max(0, min(1000, rate_hz))
        self.repeat_delay_ms = max(0, min(10000, delay_ms))
        if self.repeat_rate_hz == 0:
            self.repeat_key = -1

    def set_repeat_text(mut self, physical: Int, text: String):
        """The text the press of `physical` typed, so its synthesized repeats type it again."""
        if physical < 0 or physical >= KEY_SLOTS:
            return
        var key = self.key_map[self._layout_code(physical)]
        if key >= 0 and key == self.repeat_key:
            self.repeat_text = text

    def tick_key_repeat(mut self, now: Float64):
        """Once per poll, after the frame's key events: fires the held key's repeats that are due."""
        if self.repeat_rate_hz <= 0 or self.repeat_key < 0:
            return
        if not self.keys[self.repeat_key]:
            self.repeat_key = -1
            return
        if self.repeat_next_at < 0.0:
            self.repeat_next_at = now + Float64(self.repeat_delay_ms) * 0.001
            return
        var interval = 1.0 / Float64(self.repeat_rate_hz)
        var fired = 0
        while now >= self.repeat_next_at and fired < KEY_REPEAT_MAX_PER_FRAME:
            fired += 1
            self.repeat_next_at += interval
        if now >= self.repeat_next_at:
            self.repeat_next_at = now + interval  # a long stall: no burst of stale repeats
        if fired > 0:
            self._fire_repeat(self.repeat_key, fired, True)

    def _fire_repeat(mut self, key: Int, count: Int, retype: Bool):
        self.repeat_fired_key = key
        self.repeat_fired_count += count
        if retype and self.repeat_text.byte_length() > 0:
            for _ in range(count):
                self.text_input_utf8 += self.repeat_text

    def key_repeated(self, key: Int) -> Bool:
        """True when `key` is held and auto-repeated this frame (not on its first press)."""
        return key >= 0 and key == self.repeat_fired_key and self.repeat_fired_count > 0

    def key_pressed_or_repeat(self, key: Int) -> Bool:
        """A press or a typematic repeat of `key` this frame: for text editing and list navigation."""
        return self.key_pressed(key) or self.key_repeated(key)

    def set_layout_key_map(mut self, var layout_map: List[Int]):
        """Installs the layout's shortcut table (`layout_shortcut_code` per physical code; empty = US
        positions). Keys held under the old table are let go first, so none stays stuck down."""
        if len(layout_map) != KEY_SLOTS and len(layout_map) != 0:
            return
        if len(layout_map) == len(self.layout_key_map):
            var same = True
            for i in range(len(layout_map)):
                if layout_map[i] != self.layout_key_map[i]:
                    same = False
                    break
            if same:
                return
        if self.layout_shortcuts:
            self.release_held()
        self.layout_key_map = layout_map^

    def _layout_code(self, physical: Int) -> Int:
        if self.layout_shortcuts and len(self.layout_key_map) == KEY_SLOTS:
            var code = self.layout_key_map[physical]
            if code >= 0 and code < KEY_SLOTS:
                return code
        return physical

    def pointer_left(mut self):
        """The pointer left the window: no hover anywhere until it comes back."""
        self.has_mouse_position = False
        for i in range(3):
            self.mouse_dragged[i] = True
        self.last_mouse_x = POINTER_OUTSIDE
        self.last_mouse_y = POINTER_OUTSIDE

    def pointer_entered(mut self, x: Float32, y: Float32):
        """The pointer came (back) in at `x, y`: a position, not a jump, so no delta."""
        self.last_mouse_x = x
        self.last_mouse_y = y
        self.has_mouse_position = True

    def push_text_utf8(mut self, text: String):
        self.text_input_utf8 += text

    def set_ime_preedit(mut self, preedit: String, cursor_cp: Int = -1, sel_len: Int = 0):
        self.ime_preedit = preedit
        self.ime_active = preedit.byte_length() > 0
        if cursor_cp < 0:
            var cp_count = 0
            for b in preedit.as_bytes():
                if (Int(b) & 0xC0) != 0x80:
                    cp_count += 1
            self.ime_cursor_cp = cp_count
        else:
            self.ime_cursor_cp = cursor_cp
        self.ime_sel_len = max(0, sel_len)

    def commit_ime_preedit(mut self, text: String):
        self.ime_commit += text
        self.ime_preedit = String()
        self.ime_cursor_cp = 0
        self.ime_sel_len = 0
        self.ime_active = False

    def delete_ime_surrounding(mut self, before_bytes: Int, after_bytes: Int):
        """IME `delete_surrounding_text`: UTF-8 bytes around the caret to remove before the commit."""
        self.ime_delete_before += max(0, before_bytes)
        self.ime_delete_after += max(0, after_bytes)

    def clear_ime_preedit(mut self):
        self.ime_preedit = String()
        self.ime_cursor_cp = 0
        self.ime_sel_len = 0
        self.ime_active = False
        self.ime_commit = String()
        self.ime_delete_before = 0
        self.ime_delete_after = 0

    def push_dropped_file(mut self, path: String):
        self.dropped_files.append(path)

    def mute(mut self):
        """Nothing is held and nothing happened. The console does this every frame it
        is open, before any tick, so the simulation and a recording both see silence."""
        self.begin_frame()
        self.clear_ime_preedit()
        for index in range(512):
            self.keys[index] = False
            self.physical_keys[index] = False
            self.key_latched[index] = False
            self.key_mash_ticks[index] = 0
        for index in range(3):
            self.mouse[index] = False
        for index in range(8):
            self.mouse_extra_down[index] = False
        for pad in range(MAX_PADS):
            self.pads[pad].clear()
        self.repeat_key = -1

    def set_mapping(mut self, var key_map: List[Int], var pad_map: List[Int], var toggle_keys: List[Bool], var toggle_pads: List[Bool], var mash_keys: List[Bool], var mash_pads: List[Bool], deadzone_left: Float32, deadzone_right: Float32):
        """New bindings (package 3.15, gameplay/bindings.mojo `Bindings.apply`).
        Everything held or latched is let go first (a release this frame), so
        no key stays stuck down under its old meaning; a key still held
        counts again from its next press."""
        if len(key_map) != KEY_SLOTS or len(pad_map) != PAD_CONTROLS or len(toggle_keys) != KEY_SLOTS or len(toggle_pads) != PAD_CONTROLS or len(mash_keys) != KEY_SLOTS or len(mash_pads) != PAD_CONTROLS:
            return
        for index in range(KEY_SLOTS):
            if self.keys[index]:
                self.released[index] = True
            self.keys[index] = False
            self.physical_keys[index] = False
            self.key_latched[index] = False
            self.key_mash_ticks[index] = 0
        self.repeat_key = -1
        for pad in range(MAX_PADS):
            for control in range(PAD_CONTROLS):
                if remappable_control(control):
                    self.pads[pad].down[control] = False
                self.pads[pad].physical[control] = False
                self.pads[pad].latched[control] = False
                self.pads[pad].mash_ticks[control] = 0
        self.key_map = key_map^
        self.pad_map = pad_map^
        self.toggle_keys = toggle_keys^
        self.toggle_pads = toggle_pads^
        self.mash_keys = mash_keys^
        self.mash_pads = mash_pads^
        self.deadzone_left = deadzone_left
        self.deadzone_right = deadzone_right

    def prepare_tick(mut self):
        """Once per simulation tick, before its input is recorded (package
        3.15): a mash-to-hold key or control held down presses again every
        MASH_REPEAT_TICKS ticks after its real press."""
        for key in range(KEY_SLOTS):
            if not self.mash_keys[key]:
                continue
            if self.pressed[key]:
                self.key_mash_ticks[key] = 0
            elif self.keys[key]:
                self.key_mash_ticks[key] += 1
                if self.key_mash_ticks[key] >= MASH_REPEAT_TICKS:
                    self.key_mash_ticks[key] = 0
                    self.pressed[key] = True
            else:
                self.key_mash_ticks[key] = 0
        for pad in range(MAX_PADS):
            for control in range(PAD_CONTROLS):
                if not self.mash_pads[control]:
                    continue
                if self.pads[pad].pressed[control]:
                    self.pads[pad].mash_ticks[control] = 0
                elif self.pads[pad].down[control]:
                    self.pads[pad].mash_ticks[control] += 1
                    if self.pads[pad].mash_ticks[control] >= MASH_REPEAT_TICKS:
                        self.pads[pad].mash_ticks[control] = 0
                        self.pads[pad].pressed[control] = True
                else:
                    self.pads[pad].mash_ticks[control] = 0

    def set_key(mut self, physical: Int, down: Bool):
        """A physical key through the key map; a toggled logical key flips its
        latch on each physical press and ignores releases (package 3.15)."""
        if physical < 0 or physical >= 512:
            return
        var code = self._layout_code(physical)
        var key = self.key_map[code]
        if key < 0 or key >= KEY_SLOTS:
            return
        var was = self.physical_keys[code]
        self.physical_keys[code] = down
        if self.toggle_keys[key]:
            if down and not was:
                self.key_latched[key] = not self.key_latched[key]
                self.set_logical_key(key, self.key_latched[key])
            return
        self.set_logical_key(key, down)

    def release_held(mut self):
        """The window lost the keyboard: every logical key held or latched is
        let go (a release this frame), whatever physical key held it."""
        self.repeat_key = -1
        for key in range(KEY_SLOTS):
            self.physical_keys[key] = False
            self.key_latched[key] = False
            self.key_mash_ticks[key] = 0
            if self.keys[key]:
                self.set_logical_key(key, False)

    def set_logical_key(mut self, key: Int, down: Bool):
        if key < 0 or key >= 512:
            return
        if down and self.keys[key]:
            # A press of a key already down is the platform's own auto-repeat (X11, evdev value 2);
            # its text already arrived with the event.
            if not is_modifier_key(key):
                self._fire_repeat(key, 1, False)
            return
        if down and not self.keys[key]:
            self.pressed[key] = True
            if not is_modifier_key(key):
                self.repeat_key = key
                self.repeat_text = String()
                self.repeat_next_at = -1.0
        if not down and self.keys[key]:
            self.released[key] = True
            if key == self.repeat_key:
                self.repeat_key = -1
        self.keys[key] = down

    def set_mouse(mut self, button: Int, down: Bool):
        if button < 0 or button >= 8:
            return
        self.mouse_extra_down[button] = down
        if button < 3:
            if down and not self.mouse[button]:
                self.mouse_pressed_state[button] = True
                self.mouse_press_x[button] = self.last_mouse_x
                self.mouse_press_y[button] = self.last_mouse_y
                self.mouse_dragged[button] = not self.has_mouse_position
            if not down and self.mouse[button]:
                self.mouse_released_state[button] = True
                if not self.mouse_dragged[button] and self.has_mouse_position:
                    self.mouse_click_state[button] = True
            self.mouse[button] = down

    def move_mouse(mut self, x: Float32, y: Float32):
        for i in range(3):
            if self.mouse[i]:
                var dx = x - self.mouse_press_x[i]
                var dy = y - self.mouse_press_y[i]
                if dx*dx + dy*dy > 16:
                    self.mouse_dragged[i] = True
        if self.has_mouse_position:
            self.delta_x += x - self.last_mouse_x
            self.delta_y += y - self.last_mouse_y
        self.last_mouse_x = x
        self.last_mouse_y = y
        self.has_mouse_position = True

    def add_mouse_delta(mut self, x: Float32, y: Float32):
        """Relative motion from a locked pointer."""
        self.delta_x += x
        self.delta_y += y

    def key_down(self, key: Int) -> Bool:
        return key >= 0 and key < 512 and self.keys[key]

    def key_pressed(self, key: Int) -> Bool:
        return key >= 0 and key < 512 and self.pressed[key]

    def key_released(self, key: Int) -> Bool:
        return key >= 0 and key < 512 and self.released[key]

    def mouse_down(self, button: Int) -> Bool:
        if button >= 0 and button < 3:
            return self.mouse[button]
        if button >= 3 and button < 8:
            return self.mouse_extra_down[button]
        return False

    def mouse_clicked(self, button: Int) -> Bool:
        """Released within four logical pixels of the press, without dragging out and back."""
        return button >= 0 and button < 3 and self.mouse_click_state[button]

    def mouse_pressed(self, button: Int) -> Bool:
        return button >= 0 and button < 3 and self.mouse_pressed_state[button]

    def mouse_released(self, button: Int) -> Bool:
        """True when the button went up this frame, including a press and release that both
        arrived between two frames (a quick click or a touchpad tap)."""
        return button >= 0 and button < 3 and self.mouse_released_state[button]

    def mouse_delta_x(self) -> Float32:
        return self.delta_x

    def mouse_delta_y(self) -> Float32:
        return self.delta_y

    def mouse_wheel(self) -> Float32:
        return self.wheel

    def set_pad_rumble(mut self, slot: Int, weak: Float32, strong: Float32, duration_ms: Int = 1000):
        if slot >= 0 and slot < MAX_PADS:
            self.pads[slot].set_rumble(weak, strong, duration_ms)

    def gamepad_available(self, pad: Int = 0) -> Bool:
        return pad >= 0 and pad < MAX_PADS and (self.pads[pad].fd >= 0 or self.pads[pad].connected)

    def gamepad_axis(self, pad: Int, axis: Int) -> Float32:
        if pad < 0 or pad >= MAX_PADS or axis < 0 or axis >= len(self.pads[pad].axes):
            return 0
        return self.pads[pad].axes[axis]

    def gamepad_down(self, pad: Int, button: Int) -> Bool:
        return pad >= 0 and pad < MAX_PADS and button >= 0 and button < PAD_CONTROLS and self.pads[pad].down[button]

    def gamepad_pressed(self, pad: Int, button: Int) -> Bool:
        return pad >= 0 and pad < MAX_PADS and button >= 0 and button < PAD_CONTROLS and self.pads[pad].pressed[button]

    def any_key_pressed(self) -> Bool:
        for key in range(512):
            if self.pressed[key]:
                return True
        return False

    def any_pad_pressed(self) -> Bool:
        for pad in range(MAX_PADS):
            for button in range(PAD_CONTROLS):
                if self.pads[pad].pressed[button]:
                    return True
        return False

    def pad_is_sony(self) -> Bool:
        for pad in range(MAX_PADS):
            if (self.pads[pad].connected or self.pads[pad].fd >= 0) and (
                self.pads[pad].sony_layout or self.pads[pad].vendor_id == VENDOR_ID_SONY
            ):
                return True
        return False

    def pad_vendor_id(self, slot: Int = -1) -> UInt16:
        """Returns the USB/Bluetooth vendor ID for `slot` (or the first connected pad when `slot < 0`)."""
        if slot >= 0 and slot < MAX_PADS:
            if self.pads[slot].connected or self.pads[slot].fd >= 0 or self.pads[slot].vendor_id != UInt16(0):
                return self.pads[slot].vendor_id
            return UInt16(0)
        for pad in range(MAX_PADS):
            if (self.pads[pad].connected or self.pads[pad].fd >= 0) and self.pads[pad].vendor_id != UInt16(0):
                return self.pads[pad].vendor_id
        return UInt16(0)

    def pad_is_switch(self, slot: Int = -1) -> Bool:
        """Returns `True` when `slot` (or any connected pad if `slot < 0`) is a Nintendo Switch controller (`0x057E`)."""
        if slot >= 0 and slot < MAX_PADS:
            return self.pad_vendor_id(slot) == VENDOR_ID_NINTENDO
        for pad in range(MAX_PADS):
            if (self.pads[pad].connected or self.pads[pad].fd >= 0) and self.pads[pad].vendor_id == VENDOR_ID_NINTENDO:
                return True
        return False

    def uses_legacy_jsdev(self) -> Bool:
        return False

    # -- v6 Multi-touch, 6-DOF IMU, Handheld Paddles/Trackpads & Multi-Player HapticBus --

    def touch_begin(
        mut self,
        touch_id: Int,
        x: Float32,
        y: Float32,
        pressure: Float32 = 1.0,
        radius_px: Float32 = 12.0,
    ) -> Bool:
        var sx = x if isfinite(x) else Float32(0.0)
        var sy = y if isfinite(y) else Float32(0.0)
        var sp = max(Float32(0.0), min(Float32(1.0), pressure)) if isfinite(pressure) else Float32(1.0)
        var sr = max(Float32(0.0), radius_px) if isfinite(radius_px) else Float32(0.0)
        var free_slot = -1
        for i in range(len(self.touches)):
            if self.touches[i].active and self.touches[i].id == touch_id:
                self.touches[i] = TouchPoint(touch_id, True, TOUCH_PHASE_BEGAN, sx, sy, sx, sy, 0.0, 0.0, sp, sr)
                return True
            if free_slot < 0 and not self.touches[i].active:
                free_slot = i
        if free_slot < 0:
            return False
        self.touches[free_slot] = TouchPoint(touch_id, True, TOUCH_PHASE_BEGAN, sx, sy, sx, sy, 0.0, 0.0, sp, sr)
        return True

    def touch_move(
        mut self,
        touch_id: Int,
        x: Float32,
        y: Float32,
        pressure: Float32 = 1.0,
        radius_px: Float32 = 12.0,
    ) -> Bool:
        var sx = x if isfinite(x) else Float32(0.0)
        var sy = y if isfinite(y) else Float32(0.0)
        var sp = max(Float32(0.0), min(Float32(1.0), pressure)) if isfinite(pressure) else Float32(1.0)
        var sr = max(Float32(0.0), radius_px) if isfinite(radius_px) else Float32(0.0)
        for i in range(len(self.touches)):
            if self.touches[i].active and self.touches[i].id == touch_id:
                self.touches[i].delta_x += sx - self.touches[i].x
                self.touches[i].delta_y += sy - self.touches[i].y
                self.touches[i].x = sx
                self.touches[i].y = sy
                self.touches[i].pressure = sp
                self.touches[i].radius_px = sr
                self.touches[i].phase = TOUCH_PHASE_MOVED
                return True
        return False

    def touch_end(mut self, touch_id: Int, cancelled: Bool = False) -> Bool:
        for i in range(len(self.touches)):
            if self.touches[i].active and self.touches[i].id == touch_id:
                self.touches[i].active = False
                self.touches[i].phase = TOUCH_PHASE_CANCELLED if cancelled else TOUCH_PHASE_ENDED
                return True
        return False

    def active_touch_count(self) -> Int:
        var count = 0
        for i in range(len(self.touches)):
            if self.touches[i].active:
                count += 1
        return count

    def get_touch(self, touch_id: Int) -> TouchPoint:
        for i in range(len(self.touches)):
            if self.touches[i].id == touch_id and (
                self.touches[i].active
                or self.touches[i].phase == TOUCH_PHASE_ENDED
                or self.touches[i].phase == TOUCH_PHASE_CANCELLED
            ):
                return self.touches[i]
        return TouchPoint()

    def clear_touches(mut self):
        for i in range(len(self.touches)):
            self.touches[i] = TouchPoint()

    def set_imu_sample(
        mut self,
        gx: Float32,
        gy: Float32,
        gz: Float32,
        ax: Float32,
        ay: Float32,
        az: Float32,
        timestamp_ns: Int64 = 0,
    ):
        self.imu.set_sample(gx, gy, gz, ax, ay, az, timestamp_ns)

    def route_player_to_pad(mut self, player_idx: Int, pad_slot: Int) -> Bool:
        if player_idx < 0 or player_idx >= MAX_PADS or pad_slot < 0 or pad_slot >= MAX_PADS:
            return False
        self.player_pad_routing[player_idx] = pad_slot
        return True

    def pad_slot_for_player(self, player_idx: Int) -> Int:
        if player_idx < 0 or player_idx >= MAX_PADS:
            return -1
        return self.player_pad_routing[player_idx]

    def player_gamepad_down(self, player_idx: Int, button: Int) -> Bool:
        var slot = self.pad_slot_for_player(player_idx)
        return self.gamepad_down(slot, button)

    def player_gamepad_pressed(self, player_idx: Int, button: Int) -> Bool:
        var slot = self.pad_slot_for_player(player_idx)
        return self.gamepad_pressed(slot, button)

    def player_gamepad_axis(self, player_idx: Int, axis: Int) -> Float32:
        var slot = self.pad_slot_for_player(player_idx)
        return self.gamepad_axis(slot, axis)

    def player_haptic_pulse(
        mut self,
        player_idx: Int,
        weak: Float32,
        strong: Float32,
        duration_ms: Float32 = 120.0,
        priority: Int = 1,
        channel: Int = HAPTIC_CHANNEL_RUMBLE,
    ) -> Bool:
        var slot = self.pad_slot_for_player(player_idx)
        if slot < 0:
            return False
        return self.haptic_bus.enqueue(slot, weak, strong, duration_ms, priority, channel)

    def tick_haptics(mut self, dt_ms: Float32):
        self.haptic_bus.tick(dt_ms)
        for slot in range(MAX_PADS):
            var w = self.haptic_bus.slot_weak[slot]
            var s = self.haptic_bus.slot_strong[slot]
            if w > Float32(0.0) or s > Float32(0.0):
                self.pads[slot].set_rumble(w, s, max(16, Int(dt_ms * Float32(2.0))))
            elif self.pads[slot].rumble_weak > Float32(0.0) or self.pads[slot].rumble_strong > Float32(0.0):
                self.pads[slot].rumble_weak = 0.0
                self.pads[slot].rumble_strong = 0.0
                self.pads[slot].stop_rumble()
            var tl = self.haptic_bus.slot_trigger_l[slot]
            var tr = self.haptic_bus.slot_trigger_r[slot]
            self.pads[slot].set_adaptive_triggers(tl, tr)

    def close(mut self):
        for slot in range(MAX_PADS):
            if self.pads[slot].fd >= 0:
                close_fd(self.pads[slot].fd)
                self.pads[slot].fd = -1
            if self.pads[slot].owns_ff_fd and self.pads[slot].ff_fd >= 0:
                close_fd(self.pads[slot].ff_fd)
            self.pads[slot].ff_fd = -1
            self.pads[slot].ff_writable = False
            self.pads[slot].owns_ff_fd = False
            self.pads[slot].evdev_hub_owned = False
            self.pads[slot].connected = False
