"""Button glyphs for keyboard keycap and gamepad prompts (`flint.ui.button_glyphs`).

Maps engine-standard input actions or live `InputMap` bindings to keyboard keycap labels
and controller button shapes (Xbox A/B/X/Y or PlayStation symbols, shoulder/trigger pills,
d-pad cross, and stick rings) rendered via `UiDrawList.add_controller_symbol` and
`UiContext.kbd_pill`.
"""
from flint.input.input_map import (
    BIND_KEY,
    BIND_MOUSE_BUTTON,
    BIND_MOUSE_DELTA_2D,
    BIND_MOUSE_WHEEL_1D,
    BIND_PAD_AXIS_1D,
    BIND_PAD_BUTTON,
    BIND_PAD_STICK_2D,
    INPUT_DEV_KBM,
    INPUT_DEV_SONY,
    INPUT_DEV_SWITCH,
    InputMap,
)
from flint.platform.input import (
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
)

# Controller USB vendor IDs (Xbox / Sony DualSense / Nintendo Switch Pro & Joy-Con)
comptime VENDOR_ID_SONY: UInt16 = 0x054C
comptime VENDOR_ID_NINTENDO: UInt16 = 0x057E

# Controller glyph layout families
comptime PAD_LAYOUT_XBOX: Int = 0
comptime PAD_LAYOUT_SONY: Int = 1
comptime PAD_LAYOUT_SWITCH: Int = 2


def pad_layout_from_vendor_id(vendor_id: UInt16) -> Int:
    """Maps a USB/Bluetooth HID vendor ID to its canonical `PAD_LAYOUT_*` family
    (Nintendo `0x057E` -> `PAD_LAYOUT_SWITCH`, Sony `0x054C` -> `PAD_LAYOUT_SONY`)."""
    if vendor_id == VENDOR_ID_NINTENDO:
        return PAD_LAYOUT_SWITCH
    if vendor_id == VENDOR_ID_SONY:
        return PAD_LAYOUT_SONY
    return PAD_LAYOUT_XBOX


def resolve_pad_layout(
    input_map: InputMap,
    pad_layout: Int = -1,
    vendor_id: UInt16 = 0,
    pad_sony: Bool = False,
    pad_switch: Bool = False,
    device_kind: Int = -1,
) -> Int:
    """Canonical controller glyph layout resolution across Xbox, PlayStation, and Nintendo Switch.
    Avoids forcing `PAD_LAYOUT_XBOX` when `pad_sony == False` and a Switch device is active."""
    if pad_layout >= 0:
        return pad_layout
    if vendor_id != UInt16(0):
        return pad_layout_from_vendor_id(vendor_id)
    if pad_switch or device_kind == INPUT_DEV_SWITCH or input_map.active_device == INPUT_DEV_SWITCH:
        return PAD_LAYOUT_SWITCH
    if pad_sony or device_kind == INPUT_DEV_SONY or input_map.active_device == INPUT_DEV_SONY:
        return PAD_LAYOUT_SONY
    return PAD_LAYOUT_XBOX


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

# Generic engine-standard prompt action IDs (games can also resolve arbitrary actions via `InputMap`).
comptime ACTION_NONE: Int = -1
comptime ACTION_JUMP: Int = 0
comptime ACTION_PRIMARY: Int = 1
comptime ACTION_SECONDARY: Int = 2
comptime ACTION_DODGE: Int = 3
comptime ACTION_SPRINT: Int = 4
comptime ACTION_INTERACT: Int = 5
comptime ACTION_ABILITY_1: Int = 6
comptime ACTION_ABILITY_2: Int = 7
comptime ACTION_MENU: Int = 8
comptime ACTION_PAUSE: Int = 9
comptime ACTION_CONFIRM: Int = 10
comptime ACTION_BACK: Int = 11
comptime ACTION_SLOT_1: Int = 12
comptime ACTION_SLOT_2: Int = 13
comptime ACTION_SLOT_3: Int = 14
comptime ACTION_SLOT_4: Int = 15
comptime ACTION_MOVE: Int = 16
comptime ACTION_LOOK: Int = 17
comptime ACTION_CAMERA_RESET: Int = 18
comptime ACTION_COUNT: Int = 19

# Controller buttons as drawn.
comptime BUTTON_NONE: Int = -1
comptime BUTTON_A: Int = 0
comptime BUTTON_B: Int = 1
comptime BUTTON_X: Int = 2
comptime BUTTON_Y: Int = 3
comptime BUTTON_LB: Int = 4
comptime BUTTON_RB: Int = 5
comptime BUTTON_LT: Int = 6
comptime BUTTON_RT: Int = 7
comptime BUTTON_DPAD_UP: Int = 8
comptime BUTTON_DPAD_RIGHT: Int = 9
comptime BUTTON_DPAD_DOWN: Int = 10
comptime BUTTON_DPAD_LEFT: Int = 11
comptime BUTTON_LEFT_STICK: Int = 12
comptime BUTTON_LEFT_STICK_PRESS: Int = 13
comptime BUTTON_START: Int = 14
comptime BUTTON_BACK: Int = 15
comptime BUTTON_RIGHT_STICK: Int = 16
comptime BUTTON_RIGHT_STICK_PRESS: Int = 17

# Shapes.
comptime SHAPE_KEYCAP: Int = 0
comptime SHAPE_FACE: Int = 1
comptime SHAPE_PILL: Int = 2
comptime SHAPE_DPAD: Int = 3
comptime SHAPE_STICK: Int = 4

# Canonical `PRIM_CONTROLLER_SYMBOL` renderer IDs (strictly decoupled from `BUTTON_*` 0..17).
# `ui_cpu_raster` / `ui_overlay` decode:
#   0..3 = Xbox A/B/X/Y, 4..7 = Sony Cross/Circle/Triangle/Square, 8=Play, 9=Pause, 10+=Gizmo.
comptime CTRL_SYM_NONE: Int = -1
comptime CTRL_SYM_XBOX_A: Int = 0
comptime CTRL_SYM_XBOX_B: Int = 1
comptime CTRL_SYM_XBOX_X: Int = 2
comptime CTRL_SYM_XBOX_Y: Int = 3
comptime CTRL_SYM_SONY_CROSS: Int = 4
comptime CTRL_SYM_SONY_CIRCLE: Int = 5
comptime CTRL_SYM_SONY_TRIANGLE: Int = 6
comptime CTRL_SYM_SONY_SQUARE: Int = 7


def controller_symbol_id(button_id: Int, pad_layout: Int) -> Int:
    """Maps a semantic `BUTTON_*` ID (0..17) + `PAD_LAYOUT_*` to a renderer `PRIM_CONTROLLER_SYMBOL` ID
    (0..7), or `CTRL_SYM_NONE` (-1) when the prompt must be rendered as a styled pill/label badge.
    Prevents Sony/Switch face buttons, shoulders/triggers, D-Pad, and sticks from colliding with
    renderer symbol slots 0..10 (Xbox ABXY / PS shapes / Play / Pause / Gizmo)."""
    if button_id < BUTTON_A or button_id > BUTTON_Y:
        return CTRL_SYM_NONE
    if pad_layout == PAD_LAYOUT_XBOX:
        return button_id  # 0=A, 1=B, 2=X, 3=Y
    if pad_layout == PAD_LAYOUT_SONY:
        if button_id == BUTTON_A:
            return CTRL_SYM_SONY_CROSS
        if button_id == BUTTON_B:
            return CTRL_SYM_SONY_CIRCLE
        if button_id == BUTTON_X:
            return CTRL_SYM_SONY_SQUARE
        if button_id == BUTTON_Y:
            return CTRL_SYM_SONY_TRIANGLE
    # PAD_LAYOUT_SWITCH and unknown layouts render as styled round/pill badges with `pad_label_for_layout`.
    return CTRL_SYM_NONE


@fieldwise_init
struct ResolvedButtonGlyph(Copyable, Movable):
    """Typed prompt glyph preserving controller shape, symbol button ID, label & RGB accent."""
    var shape: Int
    var button_id: Int
    var label: String
    var color_rgb: UInt32

    def __init__(out self):
        self.shape = SHAPE_KEYCAP
        self.button_id = -1
        self.label = String("")
        self.color_rgb = UInt32(0xE2E8F0)

    def renderer_symbol_id(self, pad_layout: Int) -> Int:
        """Returns the renderer `PRIM_CONTROLLER_SYMBOL` ID (0..7) or `CTRL_SYM_NONE` (-1)."""
        if self.shape != SHAPE_FACE:
            return CTRL_SYM_NONE
        return controller_symbol_id(self.button_id, pad_layout)


def action_names() -> List[String]:
    return [
        String("jump"),
        String("primary"),
        String("secondary"),
        String("dodge"),
        String("sprint"),
        String("interact"),
        String("ability1"),
        String("ability2"),
        String("menu"),
        String("pause"),
        String("confirm"),
        String("back"),
        String("slot1"),
        String("slot2"),
        String("slot3"),
        String("slot4"),
        String("move"),
        String("look"),
        String("camera_reset"),
    ]


def action_id(name: String) -> Int:
    """The action named in `[btn=NAME]`, or ACTION_NONE."""
    var names = action_names()
    for index in range(len(names)):
        if names[index] == name:
            return index
    if name == "use":
        return ACTION_INTERACT
    return ACTION_NONE


def key_label(action: Int) -> String:
    """The default keyboard key bound to a standard engine action, as printed on the keycap."""
    if action == ACTION_JUMP:
        return "Space"
    if action == ACTION_PRIMARY:
        return "LMB"
    if action == ACTION_SECONDARY:
        return "RMB"
    if action == ACTION_DODGE:
        return "Ctrl"
    if action == ACTION_SPRINT:
        return "Shift"
    if action == ACTION_INTERACT:
        return "E"
    if action == ACTION_ABILITY_1:
        return "Q"
    if action == ACTION_ABILITY_2:
        return "R"
    if action == ACTION_MENU:
        return "Tab"
    if action == ACTION_PAUSE or action == ACTION_BACK:
        return "Esc"
    if action == ACTION_CONFIRM:
        return "Enter"
    if action >= ACTION_SLOT_1 and action <= ACTION_SLOT_4:
        return String(action - ACTION_SLOT_1 + 1)
    if action == ACTION_MOVE:
        return "WASD"
    if action == ACTION_LOOK:
        return "Mouse"
    if action == ACTION_CAMERA_RESET:
        return "MMB"
    return "?"


def pad_button(action: Int) -> Int:
    """The default controller button bound to a standard engine action."""
    if action == ACTION_JUMP or action == ACTION_CONFIRM:
        return BUTTON_A
    if action == ACTION_BACK or action == ACTION_DODGE:
        return BUTTON_B
    if action == ACTION_PRIMARY:
        return BUTTON_X
    if action == ACTION_INTERACT:
        return BUTTON_Y
    if action == ACTION_ABILITY_1:
        return BUTTON_LB
    if action == ACTION_SECONDARY:
        return BUTTON_RB
    if action == ACTION_SPRINT:
        return BUTTON_LT
    if action == ACTION_ABILITY_2:
        return BUTTON_RT
    if action == ACTION_MENU:
        return BUTTON_BACK
    if action == ACTION_PAUSE:
        return BUTTON_START
    if action == ACTION_SLOT_1:
        return BUTTON_DPAD_UP
    if action == ACTION_SLOT_2:
        return BUTTON_DPAD_RIGHT
    if action == ACTION_SLOT_3:
        return BUTTON_DPAD_DOWN
    if action == ACTION_SLOT_4:
        return BUTTON_DPAD_LEFT
    if action == ACTION_LOOK:
        return BUTTON_RIGHT_STICK
    if action == ACTION_CAMERA_RESET:
        return BUTTON_RIGHT_STICK_PRESS
    return BUTTON_LEFT_STICK


def button_from_pad_code(pad_code: Int) -> Int:
    """Maps a `flint.platform.input.PAD_*` button constant to a `BUTTON_*` glyph constant,
    or `BUTTON_NONE` (-1) for unbound / non-button codes (never fabricating `"L"`)."""
    if pad_code < 0:
        return BUTTON_NONE
    if pad_code == PAD_A:
        return BUTTON_A
    if pad_code == PAD_B:
        return BUTTON_B
    if pad_code == PAD_X:
        return BUTTON_X
    if pad_code == PAD_Y:
        return BUTTON_Y
    if pad_code == PAD_LB:
        return BUTTON_LB
    if pad_code == PAD_RB:
        return BUTTON_RB
    if pad_code == PAD_LT:
        return BUTTON_LT
    if pad_code == PAD_RT:
        return BUTTON_RT
    if pad_code == PAD_UP:
        return BUTTON_DPAD_UP
    if pad_code == PAD_RIGHT:
        return BUTTON_DPAD_RIGHT
    if pad_code == PAD_DOWN:
        return BUTTON_DPAD_DOWN
    if pad_code == PAD_LEFT:
        return BUTTON_DPAD_LEFT
    if pad_code == PAD_LEFT_STICK:
        return BUTTON_LEFT_STICK_PRESS
    if pad_code == PAD_RIGHT_STICK:
        return BUTTON_RIGHT_STICK_PRESS
    if pad_code == PAD_START:
        return BUTTON_START
    if pad_code == PAD_BACK:
        return BUTTON_BACK
    return BUTTON_NONE


def button_from_pad_axis(axis_code: Int) -> Int:
    """Maps a `PAD_AXIS_*` 1D analog axis (triggers/sticks/d-pad) to its `BUTTON_*` prompt ID."""
    if axis_code == PAD_AXIS_LT:
        return BUTTON_LT
    if axis_code == PAD_AXIS_RT:
        return BUTTON_RT
    if axis_code == PAD_AXIS_LEFT_X or axis_code == PAD_AXIS_LEFT_Y:
        return BUTTON_LEFT_STICK
    if axis_code == PAD_AXIS_RIGHT_X or axis_code == PAD_AXIS_RIGHT_Y:
        return BUTTON_RIGHT_STICK
    if axis_code == PAD_AXIS_DPAD_X:
        return BUTTON_DPAD_RIGHT
    if axis_code == PAD_AXIS_DPAD_Y:
        return BUTTON_DPAD_UP
    return BUTTON_NONE


def button_from_pad_stick(stick_index: Int) -> Int:
    """Maps a `BIND_PAD_STICK_2D` stick index (`0=Left, 1=Right, 2=D-Pad`) to its `BUTTON_*` prompt ID."""
    if stick_index == 0:
        return BUTTON_LEFT_STICK
    if stick_index == 1:
        return BUTTON_RIGHT_STICK
    if stick_index == 2:
        return BUTTON_DPAD_UP
    return BUTTON_NONE


def _find_pad_binding_button(input_map: InputMap, action_name: String) -> Int:
    """Searches active stack (top-down) then all contexts for a pad button, 1D axis, or 2D stick binding."""
    var s_idx = len(input_map.active_stack) - 1
    while s_idx >= 0:
        var ci = input_map._context_index(input_map.active_stack[s_idx])
        if ci >= 0:
            for bi in range(len(input_map.contexts[ci].bindings)):
                ref b = input_map.contexts[ci].bindings[bi]
                if b.action_name != action_name:
                    continue
                if b.source_kind == BIND_PAD_BUTTON:
                    return button_from_pad_code(b.code)
                if b.source_kind == BIND_PAD_AXIS_1D:
                    return button_from_pad_axis(b.code)
                if b.source_kind == BIND_PAD_STICK_2D:
                    return button_from_pad_stick(b.code)
        s_idx -= 1
    for ci in range(len(input_map.contexts)):
        for bi in range(len(input_map.contexts[ci].bindings)):
            ref b = input_map.contexts[ci].bindings[bi]
            if b.action_name != action_name:
                continue
            if b.source_kind == BIND_PAD_BUTTON:
                return button_from_pad_code(b.code)
            if b.source_kind == BIND_PAD_AXIS_1D:
                return button_from_pad_axis(b.code)
            if b.source_kind == BIND_PAD_STICK_2D:
                return button_from_pad_stick(b.code)
    return BUTTON_NONE


def _find_kbm_mouse_binding_label(input_map: InputMap, action_name: String) -> String:
    """Searches active stack (top-down) then all contexts for a mouse button/wheel/delta binding."""
    var s_idx = len(input_map.active_stack) - 1
    while s_idx >= 0:
        var ci = input_map._context_index(input_map.active_stack[s_idx])
        if ci >= 0:
            for bi in range(len(input_map.contexts[ci].bindings)):
                ref b = input_map.contexts[ci].bindings[bi]
                if b.action_name != action_name:
                    continue
                if b.source_kind == BIND_MOUSE_BUTTON:
                    return mouse_button_label(b.code)
                if b.source_kind == BIND_MOUSE_WHEEL_1D:
                    return "Scroll"
                if b.source_kind == BIND_MOUSE_DELTA_2D:
                    return "Mouse"
        s_idx -= 1
    for ci in range(len(input_map.contexts)):
        for bi in range(len(input_map.contexts[ci].bindings)):
            ref b = input_map.contexts[ci].bindings[bi]
            if b.action_name != action_name:
                continue
            if b.source_kind == BIND_MOUSE_BUTTON:
                return mouse_button_label(b.code)
            if b.source_kind == BIND_MOUSE_WHEEL_1D:
                return "Scroll"
            if b.source_kind == BIND_MOUSE_DELTA_2D:
                return "Mouse"
    return ""


def resolve_button_glyph_from_input_map(
    input_map: InputMap,
    action_name: String,
    pad_layout: Int = -1,
    vendor_id: UInt16 = 0,
) -> ResolvedButtonGlyph:
    """Resolves typed `ResolvedButtonGlyph(shape, button_id, label, color_rgb)` from a live `InputMap`,
    honoring Xbox (`PAD_LAYOUT_XBOX`), PlayStation (`PAD_LAYOUT_SONY`), and Nintendo Switch
    (`PAD_LAYOUT_SWITCH` / `INPUT_DEV_SWITCH` / VID `0x057E`), plus `BIND_MOUSE_BUTTON`,
    `BIND_MOUSE_WHEEL_1D`, `BIND_MOUSE_DELTA_2D`, `BIND_PAD_AXIS_1D`, and `BIND_PAD_STICK_2D`."""
    var pg = input_map.prompt_glyph_for(action_name)
    if pg.device_kind == INPUT_DEV_KBM:
        var lbl: String
        if pg.source_kind == BIND_MOUSE_BUTTON:
            lbl = mouse_button_label(pg.symbol_id)
        elif pg.source_kind == BIND_MOUSE_WHEEL_1D:
            lbl = "Scroll"
        elif pg.source_kind == BIND_MOUSE_DELTA_2D:
            lbl = "Mouse"
        elif pg.source_kind == BIND_KEY or pg.symbol_id >= 0:
            lbl = pg.label
        else:
            lbl = String("") if (pg.symbol_id < 0 and pg.label == "?") else pg.label
        if lbl.byte_length() == 0:
            lbl = _find_kbm_mouse_binding_label(input_map, action_name)
        return ResolvedButtonGlyph(
            SHAPE_KEYCAP, BUTTON_NONE, lbl, pg.color_rgba8 & UInt32(0x00FFFFFF)
        )
    var eff_layout = resolve_pad_layout(
        input_map,
        pad_layout=pad_layout,
        vendor_id=vendor_id,
        device_kind=pg.device_kind,
    )
    var btn = BUTTON_NONE
    if pg.source_kind == BIND_PAD_BUTTON:
        btn = button_from_pad_code(pg.symbol_id)
    elif pg.source_kind == BIND_PAD_AXIS_1D:
        btn = button_from_pad_axis(pg.symbol_id)
    elif pg.source_kind == BIND_PAD_STICK_2D:
        btn = button_from_pad_stick(pg.symbol_id)
    if btn == BUTTON_NONE:
        btn = _find_pad_binding_button(input_map, action_name)
    if btn == BUTTON_NONE and pg.source_kind < 0:
        btn = button_from_pad_code(pg.symbol_id)
    if btn == BUTTON_NONE and pg.symbol_id < 0:
        if pg.label == "RS" or pg.label == "R" or pg.label == "R Stick":
            btn = BUTTON_RIGHT_STICK
        elif pg.label == "LS" or pg.label == "L" or pg.label == "L Stick":
            btn = BUTTON_LEFT_STICK
        elif pg.label == "LT" or pg.label == "L2" or pg.label == "ZL":
            btn = BUTTON_LT
        elif pg.label == "RT" or pg.label == "R2" or pg.label == "ZR":
            btn = BUTTON_RT
    if btn == BUTTON_NONE:
        return ResolvedButtonGlyph(
            SHAPE_KEYCAP, BUTTON_NONE, String(""), pg.color_rgba8 & UInt32(0x00FFFFFF)
        )
    var shape = pad_shape(btn)
    var lbl = pad_label_for_layout(btn, eff_layout)
    if lbl.byte_length() == 0 and eff_layout != PAD_LAYOUT_SONY:
        lbl = String("") if pg.label == "?" else pg.label
    var col = (
        face_color_for_layout(btn, eff_layout)
        if shape == SHAPE_FACE
        else (pg.color_rgba8 & UInt32(0x00FFFFFF))
    )
    return ResolvedButtonGlyph(shape, btn, lbl, col)


def glyph_from_input_map(
    input_map: InputMap, action_name: String, pad_layout: Int = -1
) -> Tuple[Int, String, UInt32]:
    """Resolves `(shape, label, color_rgb)` dynamically from a game's live `InputMap`."""
    var rg = resolve_button_glyph_from_input_map(input_map, action_name, pad_layout)
    return (rg.shape, rg.label, rg.color_rgb)


def pad_shape(button: Int) -> Int:
    if button < 0:
        return SHAPE_KEYCAP
    if button <= BUTTON_Y:
        return SHAPE_FACE
    if button <= BUTTON_RT or button == BUTTON_START or button == BUTTON_BACK:
        return SHAPE_PILL
    if button <= BUTTON_DPAD_LEFT:
        return SHAPE_DPAD
    return SHAPE_STICK


def pad_label_for_layout(button: Int, layout: Int) -> String:
    """Text printed on a controller button for Xbox (`PAD_LAYOUT_XBOX`), PlayStation (`PAD_LAYOUT_SONY`),
    or Nintendo Switch (`PAD_LAYOUT_SWITCH`: swapped A/B & X/Y, L/R, ZL/ZR, +/-, LS/RS)."""
    if button < 0:
        return ""
    var sony = (layout == PAD_LAYOUT_SONY)
    var sw = (layout == PAD_LAYOUT_SWITCH)
    if button <= BUTTON_Y:
        if sony:
            return ""
        if sw:
            # Nintendo Switch physical face diamond: South=B, East=A, West=Y, North=X
            var sw_letters = [String("B"), String("A"), String("Y"), String("X")]
            return sw_letters[button]
        var letters = [String("A"), String("B"), String("X"), String("Y")]
        return letters[button]
    if button == BUTTON_LB:
        return "L1" if sony else ("L" if sw else "LB")
    if button == BUTTON_RB:
        return "R1" if sony else ("R" if sw else "RB")
    if button == BUTTON_LT:
        return "L2" if sony else ("ZL" if sw else "LT")
    if button == BUTTON_RT:
        return "R2" if sony else ("ZR" if sw else "RT")
    if button == BUTTON_START:
        return "Options" if sony else ("+" if sw else "Menu")
    if button == BUTTON_BACK:
        return "Create" if sony else ("-" if sw else "View")
    if button == BUTTON_LEFT_STICK_PRESS:
        return "L3" if sony else "LS"
    if button == BUTTON_LEFT_STICK:
        return "L"
    if button == BUTTON_RIGHT_STICK_PRESS:
        return "R3" if sony else "RS"
    if button == BUTTON_RIGHT_STICK:
        return "RS" if not sony else "R"
    return ""


def pad_label(button: Int, sony: Bool, switch_layout: Bool = False) -> String:
    """Text printed on a controller button; empty where the shape says it
    (the PlayStation face buttons and the d-pad)."""
    var layout = PAD_LAYOUT_SWITCH if switch_layout else (PAD_LAYOUT_SONY if sony else PAD_LAYOUT_XBOX)
    return pad_label_for_layout(button, layout)


def pad_badge_label(button: Int, layout: Int) -> String:
    """Legible badge label for pill/stick/d-pad/Switch prompts when not rendered via `PRIM_CONTROLLER_SYMBOL`."""
    if button < 0:
        return ""
    var lbl = pad_label_for_layout(button, layout)
    if lbl.byte_length() > 0:
        return lbl
    if button == BUTTON_DPAD_UP:
        return "D-Up"
    if button == BUTTON_DPAD_RIGHT:
        return "D-Right"
    if button == BUTTON_DPAD_DOWN:
        return "D-Down"
    if button == BUTTON_DPAD_LEFT:
        return "D-Left"
    return "?"


def face_color_for_layout(button: Int, layout: Int) -> UInt32:
    """Fill of a round face button (Xbox / Nintendo Switch), or the symbol colour (PlayStation)."""
    if layout == PAD_LAYOUT_SONY:
        if button == BUTTON_A:
            return 0x84AAFF   # cross
        if button == BUTTON_B:
            return 0xF06E6E   # circle
        if button == BUTTON_X:
            return 0xE79BD6   # square
        return 0x5ED3B5       # triangle
    if layout == PAD_LAYOUT_SWITCH:
        # Neutral charcoal Joy-Con / Pro Controller face caps with subtle Nintendo accents
        if button == BUTTON_B:  # physical East 'A' confirm
            return 0xE63946
        if button == BUTTON_A:  # physical South 'B' back
            return 0x3A4352
        return 0x2F3744
    if button == BUTTON_A:
        return 0x56B054
    if button == BUTTON_B:
        return 0xD64E46
    if button == BUTTON_X:
        return 0x3F7FD8
    return 0xE8B53A


def face_color(button: Int, sony: Bool, switch_layout: Bool = False) -> UInt32:
    """Fill of a round face button (Xbox / Nintendo Switch), or the symbol colour (PlayStation)."""
    var layout = PAD_LAYOUT_SWITCH if switch_layout else (PAD_LAYOUT_SONY if sony else PAD_LAYOUT_XBOX)
    return face_color_for_layout(button, layout)


def glyph_label_for_layout(
    action: Int,
    pad: Bool,
    layout: Int = PAD_LAYOUT_XBOX,
    keys: List[String] = List[String](),
) -> String:
    if not pad:
        if action >= 0 and action < len(keys) and keys[action].byte_length() > 0:
            return keys[action]
        return key_label(action)
    return pad_label_for_layout(pad_button(action), layout)


def glyph_shape(action: Int, pad: Bool) -> Int:
    if not pad:
        return SHAPE_KEYCAP
    return pad_shape(pad_button(action))


def glyph_label(action: Int, pad: Bool, sony: Bool, keys: List[String] = List[String]()) -> String:
    """`keys`: optional per-action keycap label overrides (empty string uses default)."""
    if not pad:
        if action >= 0 and action < len(keys) and keys[action].byte_length() > 0:
            return keys[action]
        return key_label(action)
    return pad_label(pad_button(action), sony)


def glyph_width(shape: Int, label_width: Float32, height: Float32) -> Float32:
    """Width of a glyph `height` tall whose label measures `label_width` at
    the glyph's label size: keycaps and pills grow with their label (at least
    square), face buttons, sticks and the d-pad are as wide as they are tall."""
    if shape == SHAPE_KEYCAP or shape == SHAPE_PILL:
        return max(height, label_width + height * 0.6)
    return height
