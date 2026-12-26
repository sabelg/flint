"""Context-Stacked Declarative `InputMap`, Deadzone Curves, Chords, Jump Buffer, Coyote Time & Lockstep Packing (`flint.input.input_map`).

Features:
  - Priority-sorted `InputContext` stack (`push_context`, `pop_context`, `blocks_lower_all`,
    per-binding physical input consumption).
  - Typed actions: `ACTION_BOOL`, `ACTION_AXIS1D`, `ACTION_AXIS2D`.
  - `AxisCurve`: scaled-radial & axial deadzones, outer saturation, response power curve, invert.
  - Modifier chords (`Ctrl+S`, `Shift+Space`, `Alt+Enter`) that preempt and consume unmodified keys.
  - Action-game timing primitives: `consume_buffered` (`120 ms` jump buffer) and
    `set_grounded` / `coyote_valid` / `consume_coyote` (`100 ms` ledge coyote time).
  - Automatic last-used device detection (`Keyboard/Mouse`, `Xbox`, `PlayStation`) &
    `prompt_glyph_for(action)` lookup.
  - `save_json()` / `load_json()` runtime rebinding persistence & `pack_deterministic_tick()`.
"""
from std.collections import List
from std.math import sqrt, abs, isfinite
from flint.core.json import parse_json
from flint.core.json_write import json_quote
from flint.app.engine_app import Resource
from flint.ecs.world import comp_hash64
from flint.platform.input import (
    InputState,
    PAD_A,
    PAD_B,
    PAD_X,
    PAD_Y,
    PAD_LB,
    PAD_RB,
    PAD_BACK,
    PAD_START,
    PAD_GUIDE,
    PAD_LEFT_STICK,
    PAD_RIGHT_STICK,
    PAD_UP,
    PAD_DOWN,
    PAD_LEFT,
    PAD_RIGHT,
    PAD_LT,
    PAD_RT,
    PAD_CONTROLS,
    PAD_AXIS_LEFT_X,
    PAD_AXIS_LEFT_Y,
    PAD_AXIS_LT,
    PAD_AXIS_RIGHT_X,
    PAD_AXIS_RIGHT_Y,
    PAD_AXIS_RT,
    PAD_AXIS_DPAD_X,
    PAD_AXIS_DPAD_Y,
    MAX_PADS,
    VENDOR_ID_NINTENDO,
    VENDOR_ID_SONY,
)

# Action Kinds
comptime ACTION_BOOL: Int = 0
comptime ACTION_AXIS1D: Int = 1
comptime ACTION_AXIS2D: Int = 2

# Action Trigger Modes
comptime TRIGGER_PRESSED: Int = 0
comptime TRIGGER_HOLD: Int = 1
comptime TRIGGER_TAP: Int = 2
comptime TRIGGER_DOUBLE_TAP: Int = 3

# Modifier Chord Bitmask
comptime MOD_NONE: Int = 0
comptime MOD_CTRL: Int = 1 << 0
comptime MOD_SHIFT: Int = 1 << 1
comptime MOD_ALT: Int = 1 << 2
comptime MOD_SUPER: Int = 1 << 3

# Binding Source Kinds
comptime BIND_KEY: Int = 0
comptime BIND_MOUSE_BUTTON: Int = 1
comptime BIND_MOUSE_DELTA_2D: Int = 2
comptime BIND_MOUSE_WHEEL_1D: Int = 3
comptime BIND_PAD_BUTTON: Int = 4
comptime BIND_PAD_AXIS_1D: Int = 5
comptime BIND_PAD_STICK_2D: Int = 6

# Deadzone Modes
comptime DEADZONE_SCALED_RADIAL: Int = 0
comptime DEADZONE_AXIAL: Int = 1

# Active Device Prompt Kinds
comptime INPUT_DEV_KBM: Int = 0
comptime INPUT_DEV_XBOX: Int = 1
comptime INPUT_DEV_SONY: Int = 2
comptime INPUT_DEV_SWITCH: Int = 3

# Modifier keycodes in InputState
comptime _KEY_LSHIFT: Int = 340
comptime _KEY_LCTRL: Int = 341
comptime _KEY_LALT: Int = 342
comptime _KEY_LSUPER: Int = 343
comptime _KEY_RSHIFT: Int = 344
comptime _KEY_RCTRL: Int = 345
comptime _KEY_RALT: Int = 346
comptime _KEY_RSUPER: Int = 347


@always_inline
def _popcount4(m: Int) -> Int:
    return (m & 1) + ((m >> 1) & 1) + ((m >> 2) & 1) + ((m >> 3) & 1)


struct ActionChord(Copyable, Movable):
    """Multi-key / multi-gamepad-button / multi-action simultaneous chord."""
    var output_action: String
    var required_actions: List[String]
    var required_keys: List[Int]
    var required_pad_buttons: List[Int]
    var required_modifiers: Int
    var pad_slot: Int
    var context_name: String
    var consume_input: Bool

    def __init__(
        out self,
        output_action: String,
        required_actions: List[String] = List[String](),
        required_keys: List[Int] = List[Int](),
        required_pad_buttons: List[Int] = List[Int](),
        required_modifiers: Int = MOD_NONE,
        pad_slot: Int = -1,
        context_name: String = "",
        consume_input: Bool = False,
    ):
        self.output_action = output_action
        self.required_actions = required_actions.copy()
        self.required_keys = required_keys.copy()
        self.required_pad_buttons = required_pad_buttons.copy()
        self.required_modifiers = required_modifiers
        self.pad_slot = pad_slot
        self.context_name = context_name
        self.consume_input = consume_input


struct InputCombo(Copyable, Movable):
    """Sequential timed input combo (e.g. `Down -> Right -> Attack`) firing `output_action`."""
    var name: String
    var output_action: String
    var steps: List[String]
    var max_gap_sec: Float32
    var cursor: Int
    var last_step_time: Float64
    var triggered: Bool

    def __init__(
        out self,
        name: String,
        output_action: String,
        steps: List[String],
        max_gap_sec: Float32 = 0.45,
    ):
        self.name = name
        self.output_action = output_action
        self.steps = steps.copy()
        self.max_gap_sec = max(Float32(0.02), max_gap_sec) if isfinite(max_gap_sec) else Float32(0.45)
        self.cursor = 0
        self.last_step_time = -1000.0
        self.triggered = False


@always_inline
def _pow_curve(v01: Float32, exponent: Float32) -> Float32:
    if v01 <= Float32(0.0):
        return 0.0
    if v01 >= Float32(1.0) or abs(exponent - Float32(1.0)) < Float32(1.0e-4):
        return min(Float32(1.0), v01)
    return v01 ** exponent


struct AxisCurve(Copyable, ImplicitlyCopyable, Movable):
    """Analog stick / trigger response curve with scaled-radial or axial deadzone."""
    var mode: Int
    var inner_deadzone: Float32
    var outer_deadzone: Float32
    var exponent: Float32
    var sensitivity: Float32
    var invert_x: Bool
    var invert_y: Bool

    def __init__(
        out self,
        mode: Int = DEADZONE_SCALED_RADIAL,
        inner_deadzone: Float32 = 0.12,
        outer_deadzone: Float32 = 0.98,
        exponent: Float32 = 1.0,
        sensitivity: Float32 = 1.0,
        invert_x: Bool = False,
        invert_y: Bool = False,
    ):
        self.mode = mode
        var idz = inner_deadzone if isfinite(inner_deadzone) else Float32(0.12)
        var odz = outer_deadzone if isfinite(outer_deadzone) else Float32(0.98)
        var exp_v = exponent if isfinite(exponent) else Float32(1.0)
        var sens_v = sensitivity if isfinite(sensitivity) else Float32(1.0)
        self.inner_deadzone = max(Float32(0.0), min(Float32(0.85), idz))
        self.outer_deadzone = max(self.inner_deadzone + Float32(0.05), min(Float32(1.0), odz))
        self.exponent = max(Float32(0.25), min(Float32(4.0), exp_v))
        self.sensitivity = sens_v
        self.invert_x = invert_x
        self.invert_y = invert_y

    def eval_1d(self, raw: Float32) -> Float32:
        if not isfinite(raw):
            return Float32(0.0)
        var mag = abs(raw)
        if mag <= self.inner_deadzone:
            return 0.0
        var sign = Float32(-1.0) if raw < Float32(0.0) else Float32(1.0)
        if self.invert_x:
            sign = -sign
        var norm = min(Float32(1.0), (mag - self.inner_deadzone) / max(Float32(1.0e-5), self.outer_deadzone - self.inner_deadzone))
        return sign * _pow_curve(norm, self.exponent) * self.sensitivity

    def eval_2d(self, raw_x: Float32, raw_y: Float32) -> Tuple[Float32, Float32]:
        if not isfinite(raw_x) or not isfinite(raw_y):
            return (Float32(0.0), Float32(0.0))
        var sx = -raw_x if self.invert_x else raw_x
        var sy = -raw_y if self.invert_y else raw_y
        if self.mode == DEADZONE_AXIAL:
            var ax = self._eval_single_no_inv(sx)
            var ay = self._eval_single_no_inv(sy)
            return (ax * self.sensitivity, ay * self.sensitivity)

        # Scaled radial deadzone: continuous direction preservation with zero step discontinuity
        var r = sqrt(sx * sx + sy * sy)
        if not isfinite(r):
            var m = max(abs(sx), abs(sy))
            if m <= Float32(0.0) or not isfinite(m):
                return (Float32(0.0), Float32(0.0))
            var ux = sx / m
            var uy = sy / m
            var ur = sqrt(ux * ux + uy * uy)
            if ur <= Float32(1.0e-6) or not isfinite(ur):
                return (Float32(0.0), Float32(0.0))
            return ((ux / ur) * self.sensitivity, (uy / ur) * self.sensitivity)
        if r <= self.inner_deadzone or r <= Float32(1.0e-6):
            return (0.0, 0.0)
        var norm = min(Float32(1.0), (r - self.inner_deadzone) / max(Float32(1.0e-5), self.outer_deadzone - self.inner_deadzone))
        var curved = _pow_curve(norm, self.exponent) * self.sensitivity
        var inv_r = Float32(1.0) / r
        return (sx * inv_r * curved, sy * inv_r * curved)

    @always_inline
    def _eval_single_no_inv(self, v: Float32) -> Float32:
        if not isfinite(v):
            return Float32(0.0)
        var mag = abs(v)
        if mag <= self.inner_deadzone:
            return 0.0
        var sgn = Float32(-1.0) if v < Float32(0.0) else Float32(1.0)
        var norm = min(Float32(1.0), (mag - self.inner_deadzone) / max(Float32(1.0e-5), self.outer_deadzone - self.inner_deadzone))
        return sgn * _pow_curve(norm, self.exponent)


struct InputBinding(Copyable, ImplicitlyCopyable, Movable):
    """Maps a physical key/chord/button/axis to a named action within an `InputContext`."""
    var action_name: String
    var action_index: Int
    var source_kind: Int
    var code: Int          # keycode, mouse button, pad button, pad axis, or stick index (0=L, 1=R, 2=DPad)
    var modifiers: Int     # MOD_CTRL | MOD_SHIFT | MOD_ALT (for BIND_KEY)
    var scale_x: Float32
    var scale_y: Float32
    var consume_input: Bool
    var curve: AxisCurve
    var pad_slot: Int      # -1 = inherit InputMap.pad_slot; 0..MAX_PADS-1 = explicit player pad slot

    def __init__(
        out self,
        action_name: String,
        source_kind: Int,
        code: Int,
        modifiers: Int = MOD_NONE,
        scale_x: Float32 = 1.0,
        scale_y: Float32 = 0.0,
        consume_input: Bool = True,
        curve: AxisCurve = AxisCurve(),
        action_index: Int = -1,
        pad_slot: Int = -1,
    ):
        self.action_name = action_name
        self.action_index = action_index
        self.source_kind = source_kind
        self.code = code
        self.modifiers = modifiers
        self.scale_x = scale_x
        self.scale_y = scale_y
        self.consume_input = consume_input
        self.curve = curve
        self.pad_slot = pad_slot


struct InputContext(Copyable, Movable):
    """Named input mapping layer with stack priority and optional lower-context blocking.

    `strict_modifiers`: an unmodified key binding (`MOD_NONE`) only fires while Ctrl and Alt are
    up, so `Ctrl+X` never also triggers a plain `X` action (editor-style hotkeys). Shift stays
    tolerated. Off by default: games commonly hold Ctrl (crouch) or Alt while pressing movement keys.
    """
    var name: String
    var priority: Int
    var blocks_lower_all: Bool
    var strict_modifiers: Bool
    var bindings: List[InputBinding]

    def __init__(
        out self, name: String, priority: Int = 0, blocks_lower_all: Bool = False, strict_modifiers: Bool = False
    ):
        self.name = name
        self.priority = priority
        self.blocks_lower_all = blocks_lower_all
        self.strict_modifiers = strict_modifiers
        self.bindings = List[InputBinding]()

    def bind_key(
        mut self,
        action: String,
        keycode: Int,
        modifiers: Int = MOD_NONE,
        scale_x: Float32 = 1.0,
        scale_y: Float32 = 0.0,
        consume: Bool = True,
    ):
        self.bindings.append(InputBinding(action, BIND_KEY, keycode, modifiers, scale_x, scale_y, consume))

    def bind_mouse_button(mut self, action: String, button: Int, consume: Bool = True):
        self.bindings.append(InputBinding(action, BIND_MOUSE_BUTTON, button, MOD_NONE, 1.0, 0.0, consume))

    def bind_mouse_look(mut self, action: String, sensitivity: Float32 = 1.0, invert_y: Bool = False):
        var c = AxisCurve(DEADZONE_AXIAL, 0.0, 1.0, 1.0, sensitivity, False, invert_y)
        self.bindings.append(InputBinding(action, BIND_MOUSE_DELTA_2D, 0, MOD_NONE, 1.0, 1.0, False, c))

    def bind_pad_button(
        mut self,
        action: String,
        pad_btn: Int,
        scale_x: Float32 = 1.0,
        scale_y: Float32 = 0.0,
        consume: Bool = True,
        pad_slot: Int = -1,
    ):
        self.bindings.append(InputBinding(action, BIND_PAD_BUTTON, pad_btn, MOD_NONE, scale_x, scale_y, consume, AxisCurve(), -1, pad_slot))

    def bind_pad_axis_1d(
        mut self,
        action: String,
        pad_axis: Int,
        curve: AxisCurve = AxisCurve(DEADZONE_AXIAL, 0.05, 0.98),
        pad_slot: Int = -1,
    ):
        self.bindings.append(InputBinding(action, BIND_PAD_AXIS_1D, pad_axis, MOD_NONE, 1.0, 0.0, True, curve, -1, pad_slot))

    def bind_pad_stick_2d(
        mut self,
        action: String,
        stick_idx: Int = 0,
        curve: AxisCurve = AxisCurve(),
        pad_slot: Int = -1,
    ):
        self.bindings.append(InputBinding(action, BIND_PAD_STICK_2D, stick_idx, MOD_NONE, 1.0, 1.0, True, curve, -1, pad_slot))


struct ActionState(Copyable, Movable):
    var name: String
    var kind: Int
    var down: Bool
    var pressed: Bool
    var released: Bool
    var value_x: Float32
    var value_y: Float32
    var last_pressed_time: Float64
    var has_unconsumed_press: Bool
    var hold_duration: Float32
    var hold_threshold: Float32
    var tap_max_duration: Float32
    var double_tap_window: Float32
    var last_tap_time: Float64
    var hold_triggered: Bool
    var hold_fired_this_press: Bool
    var tap_triggered: Bool
    var double_tap_triggered: Bool
    var _pulse_only: Bool

    def __init__(out self, name: String, kind: Int = ACTION_BOOL):
        self.name = name
        self.kind = kind
        self.down = False
        self.pressed = False
        self.released = False
        self.value_x = 0.0
        self.value_y = 0.0
        self.last_pressed_time = -1000.0
        self.has_unconsumed_press = False
        self.hold_duration = 0.0
        self.hold_threshold = 0.40
        self.tap_max_duration = 0.25
        self.double_tap_window = 0.35
        self.last_tap_time = -1000.0
        self.hold_triggered = False
        self.hold_fired_this_press = False
        self.tap_triggered = False
        self.double_tap_triggered = False
        self._pulse_only = False


struct InputPromptGlyph(Copyable, ImplicitlyCopyable, Movable):
    """Device-adaptive UI prompt glyph descriptor carrying `BIND_*` source kind (#108)."""
    var device_kind: Int
    var label: String
    var symbol_id: Int
    var color_rgba8: UInt32
    var source_kind: Int

    def __init__(
        out self,
        device_kind: Int = INPUT_DEV_KBM,
        label: String = "?",
        symbol_id: Int = -1,
        color_rgba8: UInt32 = UInt32(0xFF8892A0),
        source_kind: Int = -1,
    ):
        self.device_kind = device_kind
        self.label = label
        self.symbol_id = symbol_id
        self.color_rgba8 = color_rgba8
        self.source_kind = source_kind


def mouse_button_label(code: Int) -> String:
    """Display label for `BIND_MOUSE_BUTTON` codes (`0=LMB, 1=RMB, 2=MMB, 3=MB4, 4=MB5`)."""
    if code == 0:
        return "LMB"
    if code == 1:
        return "RMB"
    if code == 2:
        return "MMB"
    if code == 3:
        return "MB4"
    if code == 4:
        return "MB5"
    return "M" + String(code + 1)


def _keycode_display_name(key: Int) -> String:
    if key >= 65 and key <= 90:
        return chr(key)
    if key >= 48 and key <= 57:
        return chr(key)
    if key == 32:
        return "Space"
    if key == 256:
        return "Esc"
    if key == 257:
        return "Enter"
    if key == 258:
        return "Tab"
    if key == 259:
        return "Backspace"
    if key == 262:
        return "Right"
    if key == 263:
        return "Left"
    if key == 264:
        return "Down"
    if key == 265:
        return "Up"
    return "Key" + String(key)


def _pad_control_display_for_device(ctrl: Int, device_kind: Int) -> Tuple[String, UInt32]:
    if device_kind == INPUT_DEV_SWITCH:
        if ctrl == PAD_A:
            return ("B", UInt32(0xFF464ED6))
        if ctrl == PAD_B:
            return ("A", UInt32(0xFF54B056))
        if ctrl == PAD_X:
            return ("Y", UInt32(0xFF3AB5E8))
        if ctrl == PAD_Y:
            return ("X", UInt32(0xFFD87F3F))
        if ctrl == PAD_LB:
            return ("L", UInt32(0xFFD0D6E0))
        if ctrl == PAD_RB:
            return ("R", UInt32(0xFFD0D6E0))
        if ctrl == PAD_LT:
            return ("ZL", UInt32(0xFFD0D6E0))
        if ctrl == PAD_RT:
            return ("ZR", UInt32(0xFFD0D6E0))
        if ctrl == PAD_START:
            return ("+", UInt32(0xFFD0D6E0))
        if ctrl == PAD_BACK:
            return ("-", UInt32(0xFFD0D6E0))
        if ctrl == PAD_LEFT_STICK:
            return ("LS", UInt32(0xFFD0D6E0))
        if ctrl == PAD_RIGHT_STICK:
            return ("RS", UInt32(0xFFD0D6E0))
        if ctrl == PAD_UP:
            return ("D-Up", UInt32(0xFFD0D6E0))
        if ctrl == PAD_DOWN:
            return ("D-Down", UInt32(0xFFD0D6E0))
        if ctrl == PAD_LEFT:
            return ("D-Left", UInt32(0xFFD0D6E0))
        if ctrl == PAD_RIGHT:
            return ("D-Right", UInt32(0xFFD0D6E0))
        return ("Pad" + String(ctrl), UInt32(0xFFD0D6E0))
    var sony = device_kind == INPUT_DEV_SONY
    if ctrl == PAD_A:
        return ("Cross" if sony else "A", UInt32(0xFFFFAA84) if sony else UInt32(0xFF54B056))
    if ctrl == PAD_B:
        return ("Circle" if sony else "B", UInt32(0xFF6E6EF0) if sony else UInt32(0xFF464ED6))
    if ctrl == PAD_X:
        return ("Square" if sony else "X", UInt32(0xFFD69BE7) if sony else UInt32(0xFFD87F3F))
    if ctrl == PAD_Y:
        return ("Triangle" if sony else "Y", UInt32(0xFFB5D35E) if sony else UInt32(0xFF3AB5E8))
    if ctrl == PAD_LB:
        return ("L1" if sony else "LB", UInt32(0xFFD0D6E0))
    if ctrl == PAD_RB:
        return ("R1" if sony else "RB", UInt32(0xFFD0D6E0))
    if ctrl == PAD_LT:
        return ("L2" if sony else "LT", UInt32(0xFFD0D6E0))
    if ctrl == PAD_RT:
        return ("R2" if sony else "RT", UInt32(0xFFD0D6E0))
    if ctrl == PAD_START:
        return ("Options" if sony else "Menu", UInt32(0xFFD0D6E0))
    if ctrl == PAD_BACK:
        return ("Create" if sony else "View", UInt32(0xFFD0D6E0))
    if ctrl == PAD_LEFT_STICK:
        return ("L3" if sony else "LS", UInt32(0xFFD0D6E0))
    if ctrl == PAD_RIGHT_STICK:
        return ("R3" if sony else "RS", UInt32(0xFFD0D6E0))
    return ("Pad" + String(ctrl), UInt32(0xFFD0D6E0))


def _pad_control_display(ctrl: Int, sony: Bool) -> Tuple[String, UInt32]:
    return _pad_control_display_for_device(ctrl, INPUT_DEV_SONY if sony else INPUT_DEV_XBOX)


def _pad_axis_display_for_device(axis: Int, device_kind: Int) -> Tuple[String, UInt32]:
    if axis == PAD_AXIS_LT:
        return _pad_control_display_for_device(PAD_LT, device_kind)
    if axis == PAD_AXIS_RT:
        return _pad_control_display_for_device(PAD_RT, device_kind)
    if axis == PAD_AXIS_LEFT_X or axis == PAD_AXIS_LEFT_Y:
        return ("L Stick", UInt32(0xFFD0D6E0))
    if axis == PAD_AXIS_RIGHT_X or axis == PAD_AXIS_RIGHT_Y:
        return ("R Stick", UInt32(0xFFD0D6E0))
    if axis == PAD_AXIS_DPAD_X or axis == PAD_AXIS_DPAD_Y:
        return ("D-Pad", UInt32(0xFFD0D6E0))
    return ("Axis" + String(axis), UInt32(0xFFD0D6E0))


def _pad_stick_display(stick_idx: Int) -> Tuple[String, UInt32]:
    if stick_idx == 0:
        return ("L Stick", UInt32(0xFFD0D6E0))
    if stick_idx == 1:
        return ("R Stick", UInt32(0xFFD0D6E0))
    if stick_idx == 2:
        return ("D-Pad", UInt32(0xFFD0D6E0))
    return ("Stick" + String(stick_idx), UInt32(0xFFD0D6E0))


struct InputMap(Resource, Copyable, Movable):
    """Context-stacked declarative action & axis mapper."""
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.input.InputMap")
    var actions: List[ActionState]
    var contexts: List[InputContext]
    var active_stack: List[String]
    var elapsed_time: Float64
    var grounded: Bool
    var last_grounded_time: Float64
    var coyote_consumed: Bool
    var active_device: Int
    var pad_slot: Int
    var revision: UInt64
    var chords: List[ActionChord]
    var combos: List[InputCombo]

    def __init__(out self):
        self.actions = List[ActionState]()
        self.contexts = List[InputContext]()
        self.active_stack = List[String]()
        self.elapsed_time = 0.0
        self.grounded = False
        self.last_grounded_time = -1000.0
        self.coyote_consumed = False
        self.active_device = INPUT_DEV_KBM
        self.pad_slot = 0
        self.revision = UInt64(1)
        self.chords = List[ActionChord]()
        self.combos = List[InputCombo]()

    # ---- Action & Context Registration ----

    def register_action(mut self, name: String, kind: Int = ACTION_BOOL) -> Int:
        for i in range(len(self.actions)):
            if self.actions[i].name == name:
                if self.actions[i].kind != kind:
                    self.actions[i].kind = kind
                    self.revision += 1
                return i
        var idx = len(self.actions)
        self.actions.append(ActionState(name, kind))
        for ci in range(len(self.contexts)):
            for bi in range(len(self.contexts[ci].bindings)):
                if self.contexts[ci].bindings[bi].action_name == name:
                    self.contexts[ci].bindings[bi].action_index = idx
        self.revision += 1
        return idx

    def _action_index(self, name: String) -> Int:
        for i in range(len(self.actions)):
            if self.actions[i].name == name:
                return i
        return -1

    def _resolve_context_bindings(self, mut ctx: InputContext):
        for bi in range(len(ctx.bindings)):
            ctx.bindings[bi].action_index = self._action_index(ctx.bindings[bi].action_name)

    def add_context(mut self, var ctx: InputContext):
        self._resolve_context_bindings(ctx)
        self.revision += 1
        for i in range(len(self.contexts)):
            if self.contexts[i].name == ctx.name:
                self.contexts[i] = ctx^
                return
        self.contexts.append(ctx^)

    def _context_index(self, name: String) -> Int:
        for i in range(len(self.contexts)):
            if self.contexts[i].name == name:
                return i
        return -1

    def push_context(mut self, name: String):
        for i in range(len(self.active_stack)):
            if self.active_stack[i] == name:
                _ = self.active_stack.pop(i)
                break
        self.active_stack.append(name)
        self.revision += 1

    def pop_context(mut self, name: String = "") -> Bool:
        if len(self.active_stack) == 0:
            return False
        if name.byte_length() == 0:
            _ = self.active_stack.pop()
            self.revision += 1
            return True
        var idx = len(self.active_stack) - 1
        while idx >= 0:
            if self.active_stack[idx] == name:
                _ = self.active_stack.pop(idx)
                self.revision += 1
                return True
            idx -= 1
        return False

    def rebind_key(mut self, context_name: String, action_name: String, new_key: Int, new_modifiers: Int = MOD_NONE) -> Bool:
        var ci = self._context_index(context_name)
        if ci < 0:
            return False
        for bi in range(len(self.contexts[ci].bindings)):
            if self.contexts[ci].bindings[bi].action_name == action_name and self.contexts[ci].bindings[bi].source_kind == BIND_KEY:
                self.contexts[ci].bindings[bi].code = new_key
                self.contexts[ci].bindings[bi].modifiers = new_modifiers
                self.revision += 1
                return True
        self.contexts[ci].bind_key(action_name, new_key, new_modifiers)
        var last_bi = len(self.contexts[ci].bindings) - 1
        self.contexts[ci].bindings[last_bi].action_index = self._action_index(action_name)
        self.revision += 1
        return True

    def rebind_pad_button(mut self, context_name: String, action_name: String, new_pad_btn: Int) -> Bool:
        var ci = self._context_index(context_name)
        if ci < 0:
            return False
        for bi in range(len(self.contexts[ci].bindings)):
            if self.contexts[ci].bindings[bi].action_name == action_name and self.contexts[ci].bindings[bi].source_kind == BIND_PAD_BUTTON:
                self.contexts[ci].bindings[bi].code = new_pad_btn
                self.revision += 1
                return True
        self.contexts[ci].bind_pad_button(action_name, new_pad_btn)
        var last_bi = len(self.contexts[ci].bindings) - 1
        self.contexts[ci].bindings[last_bi].action_index = self._action_index(action_name)
        self.revision += 1
        return True

    def rebind_mouse_button(mut self, context_name: String, action_name: String, new_mouse_btn: Int) -> Bool:
        """Rebinds (or adds) a mouse-button binding for `action_name` in `context_name`."""
        var ci = self._context_index(context_name)
        if ci < 0 or new_mouse_btn < 0 or new_mouse_btn >= 8:
            return False
        for bi in range(len(self.contexts[ci].bindings)):
            if self.contexts[ci].bindings[bi].action_name == action_name and self.contexts[ci].bindings[bi].source_kind == BIND_MOUSE_BUTTON:
                self.contexts[ci].bindings[bi].code = new_mouse_btn
                self.revision += 1
                return True
        self.contexts[ci].bind_mouse_button(action_name, new_mouse_btn)
        var last_bi = len(self.contexts[ci].bindings) - 1
        self.contexts[ci].bindings[last_bi].action_index = self._action_index(action_name)
        self.revision += 1
        return True

    def rebind_pad_axis(
        mut self,
        context_name: String,
        action_name: String,
        new_axis: Int,
        scale: Float32 = 1.0,
        curve: AxisCurve = AxisCurve(),
    ) -> Bool:
        """Rebinds (or adds) a 1D gamepad axis binding for `action_name` in `context_name`."""
        var ci = self._context_index(context_name)
        if ci < 0 or new_axis < 0 or new_axis >= 8:
            return False
        for bi in range(len(self.contexts[ci].bindings)):
            if self.contexts[ci].bindings[bi].action_name == action_name and self.contexts[ci].bindings[bi].source_kind == BIND_PAD_AXIS_1D:
                self.contexts[ci].bindings[bi].code = new_axis
                self.contexts[ci].bindings[bi].scale_x = scale
                self.contexts[ci].bindings[bi].curve = curve
                self.revision += 1
                return True
        self.contexts[ci].bind_pad_axis_1d(action_name, new_axis, curve)
        var last_bi = len(self.contexts[ci].bindings) - 1
        self.contexts[ci].bindings[last_bi].scale_x = scale
        self.contexts[ci].bindings[last_bi].action_index = self._action_index(action_name)
        self.revision += 1
        return True

    def rebind_pad_stick(
        mut self,
        context_name: String,
        action_name: String,
        new_stick_idx: Int,
        curve: AxisCurve = AxisCurve(),
    ) -> Bool:
        """Rebinds (or adds) a 2D gamepad stick binding (`0=L, 1=R, 2=DPad`) in `context_name`."""
        var ci = self._context_index(context_name)
        if ci < 0 or new_stick_idx < 0 or new_stick_idx > 2:
            return False
        for bi in range(len(self.contexts[ci].bindings)):
            if self.contexts[ci].bindings[bi].action_name == action_name and self.contexts[ci].bindings[bi].source_kind == BIND_PAD_STICK_2D:
                self.contexts[ci].bindings[bi].code = new_stick_idx
                self.contexts[ci].bindings[bi].curve = curve
                self.revision += 1
                return True
        self.contexts[ci].bind_pad_stick_2d(action_name, new_stick_idx, curve)
        var last_bi = len(self.contexts[ci].bindings) - 1
        self.contexts[ci].bindings[last_bi].action_index = self._action_index(action_name)
        self.revision += 1
        return True

    def register_chord(mut self, var chord: ActionChord):
        """Registers a simultaneous multi-key/gamepad/action `ActionChord` (auto-registers output action)."""
        _ = self.register_action(chord.output_action, ACTION_BOOL)
        self.chords.append(chord^)
        self.revision += 1

    def register_combo(
        mut self,
        name: String,
        output_action: String,
        steps: List[String],
        max_gap_sec: Float32 = 0.45,
    ):
        """Registers a sequential timed `InputCombo` (auto-registers `output_action`)."""
        _ = self.register_action(output_action, ACTION_BOOL)
        self.combos.append(InputCombo(name, output_action, steps, max_gap_sec))
        self.revision += 1

    def combo_triggered(self, name: String) -> Bool:
        """True on the frame sequential combo `name` completes."""
        for i in range(len(self.combos)):
            if self.combos[i].name == name:
                return self.combos[i].triggered
        return False

    def combo_progress(self, name: String) -> Int:
        """Returns the number of matched steps currently buffered for combo `name`."""
        for i in range(len(self.combos)):
            if self.combos[i].name == name:
                return self.combos[i].cursor
        return 0

    def set_pad_slot(mut self, slot: Int):
        """Sets the default gamepad slot (`0..MAX_PADS-1`) used by bindings with `pad_slot < 0`."""
        var next_slot = max(0, min(MAX_PADS - 1, slot))
        if next_slot != self.pad_slot:
            self.pad_slot = next_slot
            self.revision += 1

    def configure_action_triggers(
        mut self,
        action_name: String,
        hold_threshold: Float32 = 0.40,
        tap_max_duration: Float32 = 0.25,
        double_tap_window: Float32 = 0.35,
    ) -> Bool:
        """Configures hold, tap, and double-tap timing windows (in seconds) for `action_name`."""
        var i = self._action_index(action_name)
        if i < 0:
            return False
        self.actions[i].hold_threshold = max(Float32(0.01), hold_threshold) if isfinite(hold_threshold) else Float32(0.40)
        self.actions[i].tap_max_duration = max(Float32(0.01), tap_max_duration) if isfinite(tap_max_duration) else Float32(0.25)
        self.actions[i].double_tap_window = max(Float32(0.02), double_tap_window) if isfinite(double_tap_window) else Float32(0.35)
        return True

    def update_for_player(mut self, input: InputState, dt: Float32, player_idx: Int):
        """Evaluates this `InputMap` bound to the pad slot assigned to `player_idx` via `InputState.route_player_to_pad`."""
        var mapped_slot = input.pad_slot_for_player(player_idx)
        if mapped_slot >= 0:
            self.pad_slot = mapped_slot
        self.update(input, dt)

    # ---- Evaluation ----

    def update(mut self, input: InputState, dt: Float32):
        var safe_dt = Float32(0.0) if (not isfinite(dt) or dt < Float32(0.0)) else min(dt, Float32(10.0))
        self.elapsed_time += Float64(safe_dt)
        if self.grounded:
            self.last_grounded_time = self.elapsed_time

        # Detect active device for prompt glyphs
        var prev_device = self.active_device
        var pad_act = input.any_pad_pressed()
        if not pad_act and self.pad_slot >= 0 and self.pad_slot < len(input.pads):
            for ax in range(6):
                var v = input.gamepad_axis(self.pad_slot, ax)
                if (ax == PAD_AXIS_LT or ax == PAD_AXIS_RT) and v > Float32(0.2):
                    pad_act = True
                elif ax != PAD_AXIS_LT and ax != PAD_AXIS_RT and abs(v) > Float32(0.25):
                    pad_act = True
        if pad_act:
            var vid = input.pad_vendor_id(self.pad_slot)
            if vid == UInt16(0):
                vid = input.pad_vendor_id(-1)
            if vid == VENDOR_ID_NINTENDO or input.pad_is_switch(self.pad_slot):
                self.active_device = INPUT_DEV_SWITCH
            elif vid == VENDOR_ID_SONY or input.pad_is_sony():
                self.active_device = INPUT_DEV_SONY
            else:
                self.active_device = INPUT_DEV_XBOX
        elif input.any_key_pressed() or input.mouse_pressed(0) or input.mouse_pressed(1) or abs(input.mouse_delta_x()) + abs(input.mouse_delta_y()) > Float32(1.0):
            self.active_device = INPUT_DEV_KBM
        if self.active_device != prev_device:
            self.revision += 1

        # Snapshot previous Bool states & clear frame accumulators
        var prev_down = List[Bool](length=len(self.actions), fill=False)
        var mash_repressed = List[Bool](length=len(self.actions), fill=False)
        var unbounded_axis = List[Bool](length=len(self.actions), fill=False)
        for i in range(len(self.actions)):
            prev_down[i] = False if self.actions[i]._pulse_only else self.actions[i].down
            self.actions[i]._pulse_only = False
            self.actions[i].down = False
            self.actions[i].pressed = False
            self.actions[i].released = False
            self.actions[i].value_x = 0.0
            self.actions[i].value_y = 0.0

        # Active modifier state
        var cur_mods = MOD_NONE
        if input.key_down(_KEY_LCTRL) or input.key_down(_KEY_RCTRL):
            cur_mods |= MOD_CTRL
        if input.key_down(_KEY_LSHIFT) or input.key_down(_KEY_RSHIFT):
            cur_mods |= MOD_SHIFT
        if input.key_down(_KEY_LALT) or input.key_down(_KEY_RALT):
            cur_mods |= MOD_ALT
        if input.key_down(_KEY_LSUPER) or input.key_down(_KEY_RSUPER):
            cur_mods |= MOD_SUPER

        # Consumed physical inputs across priority-sorted contexts (per pad slot for multi-player!)
        var consumed_keys = Array[Bool, 512](fill=False)
        var consumed_mouse = Array[Bool, 8](fill=False)
        var consumed_pad_btns = Array[Bool, MAX_PADS * PAD_CONTROLS](fill=False)
        var consumed_pad_axes = Array[Bool, MAX_PADS * 8](fill=False)
        var consumed_sticks = Array[Bool, MAX_PADS * 3](fill=False)

        # Sort active contexts descending by (priority, stack_pos)
        var ordered_ctx = List[Int]()
        for s_pos in range(len(self.active_stack)):
            var ci = self._context_index(self.active_stack[s_pos])
            if ci >= 0:
                ordered_ctx.append(ci)

        for i in range(1, len(ordered_ctx)):
            var key_ci = ordered_ctx[i]
            var key_pri = self.contexts[key_ci].priority
            var j = i - 1
            # Higher priority first; for equal priority, later in active_stack (LIFO top) first!
            while j >= 0 and self.contexts[ordered_ctx[j]].priority <= key_pri:
                ordered_ctx[j + 1] = ordered_ctx[j]
                j -= 1
            ordered_ctx[j + 1] = key_ci

        var unblocked_contexts = List[String]()
        var any_blocks_lower = False
        for oci in range(len(ordered_ctx)):
            var ci = ordered_ctx[oci]
            ref ctx = self.contexts[ci]
            unblocked_contexts.append(ctx.name)

            # Evaluate modifier chords in descending popcount specificity (4 -> 3 -> 2 -> 1 -> 0)
            # so e.g. Ctrl+Shift+Super+Z is never stolen by Ctrl+Z regardless of registration order.
            for pass_idx in range(5):
                var target_pop = 4 - pass_idx
                for bi in range(len(ctx.bindings)):
                    ref b = ctx.bindings[bi]
                    var mod_pop = 0
                    if b.source_kind == BIND_KEY and b.modifiers != MOD_NONE:
                        mod_pop = _popcount4(b.modifiers)
                    if mod_pop != target_pop:
                        continue

                    var ai = b.action_index
                    if ai < 0 or ai >= len(self.actions):
                        ai = self._action_index(b.action_name)
                        if ai < 0:
                            continue

                    if b.source_kind == BIND_KEY:
                        var k = b.code
                        if k < 0 or k >= 512 or consumed_keys[k]:
                            continue
                        # Exact modifier match required when chord specifies modifiers;
                        # unmodified bindings still work unless the key itself was consumed by a chord!
                        if b.modifiers != MOD_NONE and (cur_mods & b.modifiers) != b.modifiers:
                            continue
                        # Strict contexts: a plain-key binding never fires under Ctrl/Alt/Super
                        # (modifier keys bound as actions themselves are exempt).
                        if (
                            ctx.strict_modifiers
                            and b.modifiers == MOD_NONE
                            and (cur_mods & (MOD_CTRL | MOD_ALT | MOD_SUPER)) != 0
                            and (k < _KEY_LSHIFT or k > _KEY_RSUPER)
                        ):
                            continue
                        if input.key_down(k):
                            self.actions[ai].down = True
                            if k < len(input.mash_keys) and input.mash_keys[k] and input.key_pressed(k):
                                mash_repressed[ai] = True
                            self.actions[ai].value_x += b.scale_x
                            self.actions[ai].value_y += b.scale_y
                            if b.consume_input:
                                consumed_keys[k] = True

                    elif b.source_kind == BIND_MOUSE_BUTTON:
                        var mb = b.code
                        if mb >= 0 and mb < 8 and not consumed_mouse[mb] and input.mouse_down(mb):
                            self.actions[ai].down = True
                            self.actions[ai].value_x += b.scale_x
                            if b.consume_input:
                                consumed_mouse[mb] = True

                    elif b.source_kind == BIND_MOUSE_DELTA_2D:
                        var raw_dx = input.mouse_delta_x()
                        var raw_dy = input.mouse_delta_y()
                        if not isfinite(raw_dx):
                            raw_dx = Float32(0.0)
                        if not isfinite(raw_dy):
                            raw_dy = Float32(0.0)
                        var dx = -raw_dx if b.curve.invert_x else raw_dx
                        var dy = -raw_dy if b.curve.invert_y else raw_dy
                        var mx = dx * b.curve.sensitivity * b.scale_x
                        var my = dy * b.curve.sensitivity * b.scale_y
                        if isfinite(mx):
                            self.actions[ai].value_x += mx
                        if isfinite(my):
                            self.actions[ai].value_y += my
                        if (isfinite(mx) and abs(mx) > Float32(0.0)) or (isfinite(my) and abs(my) > Float32(0.0)):
                            unbounded_axis[ai] = True

                    elif b.source_kind == BIND_MOUSE_WHEEL_1D:
                        self.actions[ai].value_x += b.curve.eval_1d(input.mouse_wheel())

                    elif b.source_kind == BIND_PAD_BUTTON:
                        var pb = b.code
                        var slot = b.pad_slot if (b.pad_slot >= 0 and b.pad_slot < MAX_PADS) else self.pad_slot
                        if slot >= 0 and slot < MAX_PADS and pb >= 0 and pb < PAD_CONTROLS:
                            var cidx = slot * PAD_CONTROLS + pb
                            if not consumed_pad_btns[cidx] and input.gamepad_down(slot, pb):
                                self.actions[ai].down = True
                                if pb < len(input.mash_pads) and input.mash_pads[pb] and input.gamepad_pressed(slot, pb):
                                    mash_repressed[ai] = True
                                self.actions[ai].value_x += b.scale_x
                                self.actions[ai].value_y += b.scale_y
                                if b.consume_input:
                                    consumed_pad_btns[cidx] = True

                    elif b.source_kind == BIND_PAD_AXIS_1D:
                        var ax = b.code
                        var slot = b.pad_slot if (b.pad_slot >= 0 and b.pad_slot < MAX_PADS) else self.pad_slot
                        if slot >= 0 and slot < MAX_PADS and ax >= 0 and ax < 8:
                            var cidx = slot * 8 + ax
                            if not consumed_pad_axes[cidx]:
                                var raw = input.gamepad_axis(slot, ax)
                                var ev = b.curve.eval_1d(raw) * b.scale_x
                                if abs(ev) > Float32(1.0e-5):
                                    self.actions[ai].value_x += ev
                                    if ev > Float32(0.25):
                                        self.actions[ai].down = True
                                    if b.consume_input:
                                        consumed_pad_axes[cidx] = True

                    elif b.source_kind == BIND_PAD_STICK_2D:
                        var st_idx = b.code
                        var slot = b.pad_slot if (b.pad_slot >= 0 and b.pad_slot < MAX_PADS) else self.pad_slot
                        if slot >= 0 and slot < MAX_PADS and st_idx >= 0 and st_idx < 3:
                            var cidx = slot * 3 + st_idx
                            if not consumed_sticks[cidx]:
                                var rx: Float32
                                var ry: Float32
                                if st_idx == 0:
                                    rx = input.gamepad_axis(slot, PAD_AXIS_LEFT_X)
                                    ry = input.gamepad_axis(slot, PAD_AXIS_LEFT_Y)
                                elif st_idx == 1:
                                    rx = input.gamepad_axis(slot, PAD_AXIS_RIGHT_X)
                                    ry = input.gamepad_axis(slot, PAD_AXIS_RIGHT_Y)
                                else:
                                    rx = input.gamepad_axis(slot, PAD_AXIS_DPAD_X)
                                    ry = input.gamepad_axis(slot, PAD_AXIS_DPAD_Y)
                                var curved = b.curve.eval_2d(rx, ry)
                                if abs(curved[0]) + abs(curved[1]) > Float32(1.0e-5):
                                    self.actions[ai].value_x += curved[0]
                                    self.actions[ai].value_y += curved[1]
                                    if b.consume_input:
                                        consumed_sticks[cidx] = True

            if ctx.blocks_lower_all:
                any_blocks_lower = True
                break

        # Evaluate multi-key / multi-gamepad / multi-action simultaneous chords
        # respecting active context priority, `blocks_lower_all`, and consumed physical inputs!
        for chi in range(len(self.chords)):
            ref ch = self.chords[chi]
            var out_ai = self._action_index(ch.output_action)
            if out_ai < 0:
                continue
            var has_reqs = (
                len(ch.required_actions) > 0
                or len(ch.required_keys) > 0
                or len(ch.required_pad_buttons) > 0
            )
            if not has_reqs:
                continue
            if ch.context_name.byte_length() > 0:
                var ctx_allowed = False
                for uci in range(len(unblocked_contexts)):
                    if unblocked_contexts[uci] == ch.context_name:
                        ctx_allowed = True
                        break
                if not ctx_allowed:
                    continue
            elif any_blocks_lower and len(ch.required_actions) == 0:
                # Global raw physical chords must not bypass a modal `blocks_lower_all` context.
                continue
            var ok = (cur_mods & ch.required_modifiers) == ch.required_modifiers
            if ok:
                for ki in range(len(ch.required_keys)):
                    var rk = ch.required_keys[ki]
                    if rk < 0 or rk >= 512 or consumed_keys[rk] or not input.key_down(rk):
                        ok = False
                        break
            if ok:
                var slot = ch.pad_slot if (ch.pad_slot >= 0 and ch.pad_slot < MAX_PADS) else self.pad_slot
                for pi in range(len(ch.required_pad_buttons)):
                    var rpb = ch.required_pad_buttons[pi]
                    if slot < 0 or slot >= MAX_PADS or rpb < 0 or rpb >= PAD_CONTROLS:
                        ok = False
                        break
                    var cidx = slot * PAD_CONTROLS + rpb
                    if consumed_pad_btns[cidx] or not input.gamepad_down(slot, rpb):
                        ok = False
                        break
            if ok:
                for ai_req in range(len(ch.required_actions)):
                    var req_idx = self._action_index(ch.required_actions[ai_req])
                    if req_idx < 0 or not self.actions[req_idx].down:
                        ok = False
                        break
            if ok:
                self.actions[out_ai].down = True
                if ch.consume_input:
                    for ki in range(len(ch.required_keys)):
                        var rk = ch.required_keys[ki]
                        if rk >= 0 and rk < 512:
                            consumed_keys[rk] = True
                    var slot = ch.pad_slot if (ch.pad_slot >= 0 and ch.pad_slot < MAX_PADS) else self.pad_slot
                    if slot >= 0 and slot < MAX_PADS:
                        for pi in range(len(ch.required_pad_buttons)):
                            var rpb = ch.required_pad_buttons[pi]
                            if rpb >= 0 and rpb < PAD_CONTROLS:
                                consumed_pad_btns[slot * PAD_CONTROLS + rpb] = True

        # Finalize edges, hold/tap/double-tap triggers, clamping, and jump-buffer timestamps
        for i in range(len(self.actions)):
            self.actions[i].hold_triggered = False
            self.actions[i].tap_triggered = False
            self.actions[i].double_tap_triggered = False
            var k = self.actions[i].kind
            if k == ACTION_BOOL:
                var now_d = self.actions[i].down
                var was_d = prev_down[i]
                if (now_d and not was_d) or mash_repressed[i]:
                    self.actions[i].pressed = True
                    self.actions[i].last_pressed_time = self.elapsed_time
                    self.actions[i].has_unconsumed_press = True
                    self.actions[i].hold_duration = Float32(0.0)
                    self.actions[i].hold_fired_this_press = False
                elif now_d and was_d:
                    self.actions[i].hold_duration += safe_dt
                    if (
                        not self.actions[i].hold_fired_this_press
                        and self.actions[i].hold_duration + Float32(1.0e-5) >= self.actions[i].hold_threshold
                    ):
                        self.actions[i].hold_triggered = True
                        self.actions[i].hold_fired_this_press = True
                elif (not now_d) and was_d:
                    self.actions[i].released = True
                    if self.actions[i].hold_duration <= self.actions[i].tap_max_duration + Float32(1.0e-5):
                        self.actions[i].tap_triggered = True
                        if (self.elapsed_time - self.actions[i].last_tap_time) <= Float64(self.actions[i].double_tap_window) + 1.0e-5:
                            self.actions[i].double_tap_triggered = True
                            self.actions[i].last_tap_time = -1000.0
                        else:
                            self.actions[i].last_tap_time = self.elapsed_time
                    self.actions[i].hold_duration = Float32(0.0)
                    self.actions[i].hold_fired_this_press = False
                self.actions[i].value_x = Float32(1.0) if now_d else Float32(0.0)
            elif k == ACTION_AXIS1D:
                if not isfinite(self.actions[i].value_x):
                    self.actions[i].value_x = Float32(0.0)
                if not unbounded_axis[i]:
                    self.actions[i].value_x = max(Float32(-1.0), min(Float32(1.0), self.actions[i].value_x))
            elif k == ACTION_AXIS2D:
                if not isfinite(self.actions[i].value_x):
                    self.actions[i].value_x = Float32(0.0)
                if not isfinite(self.actions[i].value_y):
                    self.actions[i].value_y = Float32(0.0)
                if not unbounded_axis[i]:
                    var vx = self.actions[i].value_x
                    var vy = self.actions[i].value_y
                    var mag = sqrt(vx * vx + vy * vy)
                    if not isfinite(mag):
                        var m = max(abs(vx), abs(vy))
                        if m > Float32(0.0) and isfinite(m):
                            var ux = vx / m
                            var uy = vy / m
                            var ur = sqrt(ux * ux + uy * uy)
                            if ur > Float32(1.0e-6) and isfinite(ur):
                                self.actions[i].value_x = ux / ur
                                self.actions[i].value_y = uy / ur
                            else:
                                self.actions[i].value_x = Float32(0.0)
                                self.actions[i].value_y = Float32(0.0)
                    elif mag > Float32(1.0):
                        var inv = Float32(1.0) / mag
                        self.actions[i].value_x = vx * inv
                        self.actions[i].value_y = vy * inv

        # Evaluate sequential timed input combos (after action `pressed` edges are finalized)
        for cbi in range(len(self.combos)):
            self.combos[cbi].triggered = False
            var n_steps = len(self.combos[cbi].steps)
            if n_steps == 0:
                continue
            if self.combos[cbi].cursor > 0:
                if (self.elapsed_time - self.combos[cbi].last_step_time) > Float64(self.combos[cbi].max_gap_sec) + 1.0e-6:
                    self.combos[cbi].cursor = 0
            var expected_name = self.combos[cbi].steps[self.combos[cbi].cursor]
            var expected_idx = self._action_index(expected_name)
            var out_ai = self._action_index(self.combos[cbi].output_action)
            if expected_idx >= 0 and self.actions[expected_idx].pressed:
                self.combos[cbi].cursor += 1
                self.combos[cbi].last_step_time = self.elapsed_time
                if self.combos[cbi].cursor >= n_steps:
                    self.combos[cbi].triggered = True
                    self.combos[cbi].cursor = 0
                    if out_ai >= 0:
                        self.actions[out_ai].down = True
                        self.actions[out_ai].pressed = True
                        self.actions[out_ai]._pulse_only = True
                        self.actions[out_ai].last_pressed_time = self.elapsed_time
                        self.actions[out_ai].has_unconsumed_press = True
                        self.actions[out_ai].value_x = Float32(1.0)
            elif self.combos[cbi].cursor > 0:
                var any_other_pressed = False
                for ai in range(len(self.actions)):
                    if ai != out_ai and self.actions[ai].kind == ACTION_BOOL and self.actions[ai].pressed:
                        any_other_pressed = True
                        break
                if any_other_pressed:
                    var first_idx = self._action_index(self.combos[cbi].steps[0])
                    if first_idx >= 0 and self.actions[first_idx].pressed:
                        self.combos[cbi].cursor = 1
                        self.combos[cbi].last_step_time = self.elapsed_time
                    else:
                        self.combos[cbi].cursor = 0

    # ---- Queries, Jump Buffer (`120 ms`) & Coyote Time (`100 ms`) ----

    def is_down(self, action_name: String) -> Bool:
        var i = self._action_index(action_name)
        return i >= 0 and self.actions[i].down

    def just_pressed(self, action_name: String) -> Bool:
        var i = self._action_index(action_name)
        return i >= 0 and self.actions[i].pressed

    def just_released(self, action_name: String) -> Bool:
        var i = self._action_index(action_name)
        return i >= 0 and self.actions[i].released

    def just_held(self, action_name: String) -> Bool:
        """True on the frame an action crosses its configured `hold_threshold`."""
        var i = self._action_index(action_name)
        return i >= 0 and self.actions[i].hold_triggered

    def is_held_for(self, action_name: String, threshold_sec: Float32) -> Bool:
        var i = self._action_index(action_name)
        return i >= 0 and self.actions[i].down and self.actions[i].hold_duration + Float32(1.0e-5) >= threshold_sec

    def just_tapped(self, action_name: String) -> Bool:
        """True on release when the button was held for `<= tap_max_duration`."""
        var i = self._action_index(action_name)
        return i >= 0 and self.actions[i].tap_triggered

    def just_double_tapped(self, action_name: String) -> Bool:
        """True on the second tap release within `double_tap_window`."""
        var i = self._action_index(action_name)
        return i >= 0 and self.actions[i].double_tap_triggered

    def action_hold_duration(self, action_name: String) -> Float32:
        var i = self._action_index(action_name)
        return self.actions[i].hold_duration if i >= 0 else Float32(0.0)

    def axis_1d(self, action_name: String) -> Float32:
        var i = self._action_index(action_name)
        return self.actions[i].value_x if i >= 0 else Float32(0.0)

    def axis_2d(self, action_name: String) -> Tuple[Float32, Float32]:
        var i = self._action_index(action_name)
        if i < 0:
            return (0.0, 0.0)
        return (self.actions[i].value_x, self.actions[i].value_y)

    def consume_buffered(mut self, action_name: String, window_sec: Float32 = 0.120) -> Bool:
        """Consumes a press buffered within the past `window_sec` (`120 ms` default jump buffer)."""
        var i = self._action_index(action_name)
        if i < 0 or not self.actions[i].has_unconsumed_press:
            return False
        var age = self.elapsed_time - self.actions[i].last_pressed_time
        if age <= Float64(window_sec) + 1.0e-6:
            self.actions[i].has_unconsumed_press = False
            return True
        return False

    def set_grounded(mut self, is_grounded: Bool):
        self.grounded = is_grounded
        if is_grounded:
            self.last_grounded_time = self.elapsed_time
            self.coyote_consumed = False

    def coyote_valid(self, window_sec: Float32 = 0.100) -> Bool:
        """Returns `True` while grounded OR within `window_sec` (`100 ms` default) after leaving ground."""
        if self.grounded:
            return True
        if self.coyote_consumed:
            return False
        return (self.elapsed_time - self.last_grounded_time) <= Float64(window_sec) + 1.0e-6

    def consume_coyote(mut self):
        self.coyote_consumed = True
        self.grounded = False

    # ---- Dynamic Prompt Glyph Lookup ----

    def _glyph_for_binding(self, b: InputBinding, want_pad: Bool) -> Tuple[Bool, InputPromptGlyph]:
        if want_pad:
            if b.source_kind == BIND_PAD_BUTTON:
                var pd = _pad_control_display_for_device(b.code, self.active_device)
                return (True, InputPromptGlyph(self.active_device, pd[0], b.code, pd[1], BIND_PAD_BUTTON))
            if b.source_kind == BIND_PAD_AXIS_1D:
                var ad = _pad_axis_display_for_device(b.code, self.active_device)
                return (True, InputPromptGlyph(self.active_device, ad[0], b.code, ad[1], BIND_PAD_AXIS_1D))
            if b.source_kind == BIND_PAD_STICK_2D:
                var sd = _pad_stick_display(b.code)
                return (True, InputPromptGlyph(self.active_device, sd[0], b.code, sd[1], BIND_PAD_STICK_2D))
            return (False, InputPromptGlyph(self.active_device, "?", -1, UInt32(0xFF8892A0), -1))
        if b.source_kind == BIND_KEY:
            var prefix = String()
            if (b.modifiers & MOD_CTRL) != 0:
                prefix += "Ctrl+"
            if (b.modifiers & MOD_SHIFT) != 0:
                prefix += "Shift+"
            if (b.modifiers & MOD_ALT) != 0:
                prefix += "Alt+"
            if (b.modifiers & MOD_SUPER) != 0:
                prefix += "Super+"
            return (
                True,
                InputPromptGlyph(INPUT_DEV_KBM, prefix + _keycode_display_name(b.code), b.code, UInt32(0xFFE6EAF0), BIND_KEY),
            )
        if b.source_kind == BIND_MOUSE_BUTTON:
            return (
                True,
                InputPromptGlyph(
                    INPUT_DEV_KBM, mouse_button_label(b.code), b.code, UInt32(0xFFE6EAF0), BIND_MOUSE_BUTTON
                ),
            )
        if b.source_kind == BIND_MOUSE_DELTA_2D:
            return (True, InputPromptGlyph(INPUT_DEV_KBM, "Mouse", b.code, UInt32(0xFFE6EAF0), BIND_MOUSE_DELTA_2D))
        if b.source_kind == BIND_MOUSE_WHEEL_1D:
            return (True, InputPromptGlyph(INPUT_DEV_KBM, "Scroll", b.code, UInt32(0xFFE6EAF0), BIND_MOUSE_WHEEL_1D))
        return (False, InputPromptGlyph(self.active_device, "?", -1, UInt32(0xFF8892A0), -1))

    def prompt_glyph_for(self, action_name: String) -> InputPromptGlyph:
        var want_pad = self.active_device != INPUT_DEV_KBM

        var s_idx = len(self.active_stack) - 1
        while s_idx >= 0:
            var ci = self._context_index(self.active_stack[s_idx])
            if ci >= 0:
                for bi in range(len(self.contexts[ci].bindings)):
                    ref b = self.contexts[ci].bindings[bi]
                    if b.action_name != action_name:
                        continue
                    var res = self._glyph_for_binding(b, want_pad)
                    if res[0]:
                        return res[1]
            s_idx -= 1

        # Fallback: search any binding matching action_name (strictly gated by active device class)
        for ci in range(len(self.contexts)):
            for bi in range(len(self.contexts[ci].bindings)):
                ref b = self.contexts[ci].bindings[bi]
                if b.action_name == action_name:
                    var res = self._glyph_for_binding(b, want_pad)
                    if res[0]:
                        return res[1]
        return InputPromptGlyph(self.active_device, "?", -1, UInt32(0xFF8892A0))

    # ---- Deterministic Lockstep / Replay Tick Serialization ----

    def pack_deterministic_tick(self) -> List[UInt8]:
        """Packs all registered actions into a canonical deterministic byte frame:
        `[u16 action_count]` + per action:
          - `ACTION_BOOL`: `1 byte` (`bit0=down, bit1=pressed, bit2=released`)
          - `ACTION_AXIS1D`: `2 bytes` (`Int16` quantized `[-32767, +32767]`)
          - `ACTION_AXIS2D`: `4 bytes` (`2 x Int16` quantized `[-32767, +32767]`).
        """
        var out = List[UInt8]()
        var n = len(self.actions)
        out.append(UInt8(n & 0xFF))
        out.append(UInt8((n >> 8) & 0xFF))
        for i in range(n):
            ref a = self.actions[i]
            if a.kind == ACTION_BOOL:
                var bits = (1 if a.down else 0) | ((1 if a.pressed else 0) << 1) | ((1 if a.released else 0) << 2)
                out.append(UInt8(bits))
            elif a.kind == ACTION_AXIS1D:
                var q = Int16(max(-32767, min(32767, Int(a.value_x * Float32(32767.0)))))
                var u = UInt16(q)
                out.append(UInt8(u & 0xFF))
                out.append(UInt8((u >> 8) & 0xFF))
            else:
                var qx = Int16(max(-32767, min(32767, Int(a.value_x * Float32(32767.0)))))
                var qy = Int16(max(-32767, min(32767, Int(a.value_y * Float32(32767.0)))))
                var ux = UInt16(qx)
                var uy = UInt16(qy)
                out.append(UInt8(ux & 0xFF))
                out.append(UInt8((ux >> 8) & 0xFF))
                out.append(UInt8(uy & 0xFF))
                out.append(UInt8((uy >> 8) & 0xFF))
        return out^

    def unpack_deterministic_tick(mut self, pkt: List[UInt8]) -> Bool:
        if len(pkt) < 2:
            return False
        var n = Int(pkt[0]) | (Int(pkt[1]) << 8)
        if n != len(self.actions):
            return False
        var off = 2
        for i in range(n):
            var k = self.actions[i].kind
            if k == ACTION_BOOL:
                if off + 1 > len(pkt):
                    return False
                var b = Int(pkt[off])
                off += 1
                self.actions[i].down = (b & 1) != 0
                self.actions[i].pressed = (b & 2) != 0
                self.actions[i].released = (b & 4) != 0
                self.actions[i].value_x = Float32(1.0) if self.actions[i].down else Float32(0.0)
            elif k == ACTION_AXIS1D:
                if off + 2 > len(pkt):
                    return False
                var u = UInt16(pkt[off]) | (UInt16(pkt[off + 1]) << 8)
                off += 2
                self.actions[i].value_x = Float32(Int16(u)) / Float32(32767.0)
            else:
                if off + 4 > len(pkt):
                    return False
                var ux = UInt16(pkt[off]) | (UInt16(pkt[off + 1]) << 8)
                var uy = UInt16(pkt[off + 2]) | (UInt16(pkt[off + 3]) << 8)
                off += 4
                self.actions[i].value_x = Float32(Int16(ux)) / Float32(32767.0)
                self.actions[i].value_y = Float32(Int16(uy)) / Float32(32767.0)
        return off == len(pkt)

    # ---- JSON Persistence (Rebinding & Full Schema) ----

    @staticmethod
    def _fmt_f(v: Float32) -> String:
        if not isfinite(v):
            return "0.000"
        var neg = v < Float32(0.0)
        var av64 = abs(Float64(v))
        if av64 > 1.0e15:
            return ("-" if neg else "") + String(av64)
        var whole = Int(av64)
        var frac = Int((av64 - Float64(whole)) * 1000.0 + 0.5)
        if frac >= 1000:
            whole += 1
            frac = 0
        var fstr = String(frac)
        while fstr.byte_length() < 3:
            var updated_fstr = "0" + fstr
            fstr = updated_fstr^
        return ("-" if neg else "") + String(whole) + "." + fstr

    def save_json(self) -> String:
        var out = String('{"version": 1, "actions": [')
        for i in range(len(self.actions)):
            if i > 0:
                out += ", "
            out += '{"name": ' + json_quote(self.actions[i].name) + ', "kind": ' + String(self.actions[i].kind) + "}"
        out += '], "stack": ['
        for i in range(len(self.active_stack)):
            if i > 0:
                out += ", "
            out += json_quote(self.active_stack[i])
        out += '], "contexts": ['
        for ci in range(len(self.contexts)):
            if ci > 0:
                out += ", "
            ref c = self.contexts[ci]
            out += '{"name": ' + json_quote(c.name)
            out += ', "priority": ' + String(c.priority)
            out += ', "blocks_lower_all": ' + ("true" if c.blocks_lower_all else "false")
            out += ', "strict_modifiers": ' + ("true" if c.strict_modifiers else "false")
            out += ', "bindings": ['
            for bi in range(len(c.bindings)):
                if bi > 0:
                    out += ", "
                ref b = c.bindings[bi]
                out += '{"action": ' + json_quote(b.action_name)
                out += ', "source_kind": ' + String(b.source_kind)
                out += ', "code": ' + String(b.code)
                out += ', "modifiers": ' + String(b.modifiers)
                out += ', "scale_x": ' + Self._fmt_f(b.scale_x)
                out += ', "scale_y": ' + Self._fmt_f(b.scale_y)
                out += ', "consume": ' + ("true" if b.consume_input else "false")
                out += ', "dz_mode": ' + String(b.curve.mode)
                out += ', "dz_in": ' + Self._fmt_f(b.curve.inner_deadzone)
                out += ', "dz_out": ' + Self._fmt_f(b.curve.outer_deadzone)
                out += ', "exp": ' + Self._fmt_f(b.curve.exponent)
                out += ', "sens": ' + Self._fmt_f(b.curve.sensitivity)
                out += ', "invert_x": ' + ("true" if b.curve.invert_x else "false")
                out += ', "invert_y": ' + ("true" if b.curve.invert_y else "false")
                out += ', "pad_slot": ' + String(b.pad_slot)
                out += "}"
            out += "]}"
        out += "]}"
        return out^

    def load_json(mut self, json_str: String) -> Bool:
        var bytes = List[UInt8]()
        for b in json_str.as_bytes():
            bytes.append(b)
        var doc = parse_json(bytes)
        if not doc.valid or doc.root < 0:
            return False

        var acts_arr = doc.object_get(doc.root, "actions")
        var ctxs_arr = doc.object_get(doc.root, "contexts")
        var stk_arr = doc.object_get(doc.root, "stack")
        if acts_arr < 0 or ctxs_arr < 0:
            return False

        self.actions.clear()
        self.contexts.clear()
        self.active_stack.clear()

        for i in range(doc.array_size(acts_arr)):
            var ao = doc.at(acts_arr, i)
            var nm = doc.text(doc.object_get(ao, "name"), "")
            var kd = doc.integer(doc.object_get(ao, "kind"), ACTION_BOOL)
            if nm.byte_length() > 0:
                _ = self.register_action(nm, kd)

        for ci in range(doc.array_size(ctxs_arr)):
            var co = doc.at(ctxs_arr, ci)
            var c_name = doc.text(doc.object_get(co, "name"), "")
            var c_pri = doc.integer(doc.object_get(co, "priority"), 0)
            var c_blk = doc.boolean(doc.object_get(co, "blocks_lower_all"), False)
            var c_strict = doc.boolean(doc.object_get(co, "strict_modifiers"), False)
            var ctx = InputContext(c_name, c_pri, c_blk, c_strict)
            var b_arr = doc.object_get(co, "bindings")
            if b_arr >= 0:
                for bi in range(doc.array_size(b_arr)):
                    var bo = doc.at(b_arr, bi)
                    var act = doc.text(doc.object_get(bo, "action"), "")
                    var sk = doc.integer(doc.object_get(bo, "source_kind"), BIND_KEY)
                    var cd = doc.integer(doc.object_get(bo, "code"), 0)
                    var md = doc.integer(doc.object_get(bo, "modifiers"), MOD_NONE)
                    var sx = Float32(doc.number(doc.object_get(bo, "scale_x"), 1.0))
                    var sy = Float32(doc.number(doc.object_get(bo, "scale_y"), 0.0))
                    if not isfinite(sx):
                        sx = Float32(1.0)
                    if not isfinite(sy):
                        sy = Float32(0.0)
                    var cs = doc.boolean(doc.object_get(bo, "consume"), True)
                    var dz_in = Float32(doc.number(doc.object_get(bo, "dz_in"), 0.12))
                    var dz_out = Float32(doc.number(doc.object_get(bo, "dz_out"), 0.98))
                    var exp_v = Float32(doc.number(doc.object_get(bo, "exp"), 1.0))
                    var sens_v = Float32(doc.number(doc.object_get(bo, "sens"), 1.0))
                    var inv_x = doc.boolean(doc.object_get(bo, "invert_x"), False)
                    var inv_y = doc.boolean(doc.object_get(bo, "invert_y"), False)
                    var curve = AxisCurve(
                        doc.integer(doc.object_get(bo, "dz_mode"), DEADZONE_SCALED_RADIAL),
                        dz_in if isfinite(dz_in) else Float32(0.12),
                        dz_out if isfinite(dz_out) else Float32(0.98),
                        exp_v if isfinite(exp_v) else Float32(1.0),
                        sens_v if isfinite(sens_v) else Float32(1.0),
                        inv_x,
                        inv_y,
                    )
                    var pslot = doc.integer(doc.object_get(bo, "pad_slot"), -1)
                    ctx.bindings.append(InputBinding(act, sk, cd, md, sx, sy, cs, curve, -1, pslot))
            self.add_context(ctx^)

        if stk_arr >= 0:
            for si in range(doc.array_size(stk_arr)):
                var sn = doc.text(doc.at(stk_arr, si), "")
                if sn.byte_length() > 0:
                    self.push_context(sn)
        self.revision += 1
        return True
