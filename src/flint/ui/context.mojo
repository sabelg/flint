"""Retain-Cached Immediate-Mode GPU UI Context, Themes & Studio Widgets (`flint.ui.context`).

Emits 100% GPU `UiDrawList` vector primitives (`0` CPU pixel loops!):
  - `UiTheme`: `dark_studio()` & `game_hud()` presets.
  - `begin_box` / `end_box` backed by retain-cached two-pass `FlexTree` layout.
  - `begin_dock_panel` / `end_dock_panel` with interactive tab bars & draggable splitters.
  - `begin_scroll_view` / `end_scroll_view` with O(1) offscreen row/subtree culling
    (100,000-item `tree_node` outliners execute in `< 0.1 ms`!).
  - `label`, `rich_label`, `button`, `checkbox`, `slider_float`, `drag_float3`,
    UTF-8 multi-byte-safe `text_input`, `tree_node` / `tree_node_indexed`,
    `curve_editor` (`add_quad_bezier` + `add_line`), `DragDrop`, and focus-trapping
    `begin_modal` / `end_modal` with `Tab` & Gamepad D-Pad navigation.
"""
from std.collections import List, Dict
from std.math import abs, floor, isfinite, isinf, isnan, sqrt
from flint.core.math import Vec3
from flint.platform.input import (
    InputState,
    PAD_A,
    PAD_B,
    PAD_UP,
    PAD_DOWN,
    PAD_LEFT,
    PAD_RIGHT,
    PAD_AXIS_LEFT_X,
    PAD_AXIS_LEFT_Y,
    POINTER_OUTSIDE,
)
from flint.audio.speech import (
    A11Y_ROLE_BUTTON,
    A11Y_ROLE_CHECKBOX,
    A11Y_ROLE_SLIDER,
    A11Y_ROLE_TEXT_INPUT,
    A11Y_ROLE_TOGGLE,
    A11yTree,
    FocusableUi,
)
from flint.platform.traits import SafeAreaInsets, VirtualKeyboardConfig
from flint.render.font import SdfFont
from flint.text.utf8 import decode_utf8, encode_utf8
from flint.text.bidi import BIDI_AUTO, BIDI_LTR, resolve_bidi, reorder_line
from flint.text.catalog import MessageCatalog
from flint.text.shaper import ShapedGlyph
from flint.text.rich_text import parse_rich, layout_rich, layout_rich_shaped, SPAN_BUTTON
from flint.ui.liquid_glass import (
    GLASS_ACTION_IDLE,
    GlassActionButton,
    GlassButton,
    GlassMaterialParams,
    GlassRangeSlider,
    GlassStage,
    GlassSwitch,
    GlassTabs,
    draw_glass_surface,
)
from flint.ui.motion_kit import DirectionAwareTabs, DynamicIsland, ShiftCard
from flint.ui.animator import (
    SpringConfig,
    UI_ANIM_INSTANT,
    UI_ANIM_NORMAL,
    UI_ANIM_REDUCED,
    UiAnimator,
    lerp_rgba8,
)
from flint.input.input_map import INPUT_DEV_SONY, InputMap
from flint.ui.button_glyphs import (
    CTRL_SYM_NONE,
    INPUT_DEV_SWITCH,
    PAD_LAYOUT_SONY,
    PAD_LAYOUT_SWITCH,
    PAD_LAYOUT_XBOX,
    ResolvedButtonGlyph,
    SHAPE_FACE,
    SHAPE_KEYCAP,
    controller_symbol_id,
    face_color,
    face_color_for_layout,
    glyph_from_input_map,
    key_label,
    pad_badge_label,
    pad_button,
    resolve_button_glyph_from_input_map,
)
from flint.ui.draw_list import (
    UiDrawList,
    GpuUiPrim,
    PRIM_GLYPH,
    UI_FLAG_BORDER,
    UI_FLAG_DROP_SHADOW,
    UI_FLAG_HORIZ_GRADIENT,
    UI_FLAG_OUTER_GLOW,
    UI_FLAG_PER_CORNER_RADII,
    UI_FLAG_TOP_BEVEL,
    UI_FLAG_VERT_GRADIENT,
)
from flint.ui.icons import draw_studio_chevron, draw_studio_icon
from flint.ui.theme import (
    CARD_HEADER_H,
    ICON_CHECK,
    mix_rgba8,
    INSPECTOR_LABEL_RATIO,
    INSPECTOR_ROW_H,
    RADIUS_MD,
    RADIUS_SM,
    RADIUS_XS,
    StudioTheme,
    rgba8_scale_alpha,
    rgba8_with_alpha,
)
from flint.ui.flexbox_dock import (
    RectF,
    FlexStyle,
    FlexTree,
    FLEX_ROW,
    FLEX_COL,
    DockSpace,
    DOCK_SPLIT_H,
    DOCK_SPLIT_V,
    DOCK_TABS,
    DOCK_CENTRAL_VIEWPORT,
)

# Flint Keyboard Keycodes (matching platform/x11.mojo & ui/widgets.mojo)
comptime UI_KEY_SPACE: Int = 32
comptime UI_KEY_A: Int = 65
comptime UI_KEY_C: Int = 67
comptime UI_KEY_V: Int = 86
comptime UI_KEY_X: Int = 88
comptime UI_KEY_Y: Int = 89
comptime UI_KEY_Z: Int = 90
comptime UI_KEY_ESCAPE: Int = 256
comptime UI_KEY_ENTER: Int = 257
comptime UI_KEY_TAB: Int = 258
comptime UI_KEY_BACKSPACE: Int = 259
comptime UI_KEY_DELETE: Int = 261
comptime UI_KEY_RIGHT: Int = 262
comptime UI_KEY_LEFT: Int = 263
comptime UI_KEY_DOWN: Int = 264
comptime UI_KEY_UP: Int = 265
comptime UI_KEY_HOME: Int = 268
comptime UI_KEY_END: Int = 269
comptime UI_KEY_LEFT_SHIFT: Int = 340
comptime UI_KEY_LEFT_CTRL: Int = 341
comptime UI_KEY_RIGHT_SHIFT: Int = 344
comptime UI_KEY_RIGHT_CTRL: Int = 345

# Typography face slots & text alignment constants
comptime UI_FONT_REGULAR: Int = 0
comptime UI_FONT_BOLD: Int = 1
comptime UI_FONT_MONO: Int = 2

comptime UI_ALIGN_LEFT: Int = 0
comptime UI_ALIGN_CENTER: Int = 1
comptime UI_ALIGN_RIGHT: Int = 2

# Unified Studio v2 button visual variants
comptime BTN_PRIMARY: Int = 0
comptime BTN_SECONDARY: Int = 1
comptime BTN_GHOST: Int = 2
comptime BTN_DANGER: Int = 3
comptime BTN_ACCENT_OUTLINE: Int = 4

# Generic cursor shapes matching `wp_cursor_shape_device_v1` / cross-OS platform values
comptime UI_CURSOR_DEFAULT: Int = 1
comptime UI_CURSOR_POINTER: Int = 4
comptime UI_CURSOR_CROSSHAIR: Int = 8
comptime UI_CURSOR_TEXT: Int = 9
comptime UI_CURSOR_MOVE: Int = 13
comptime UI_CURSOR_NOT_ALLOWED: Int = 15
comptime UI_CURSOR_GRAB: Int = 16
comptime UI_CURSOR_GRABBING: Int = 17
comptime UI_CURSOR_EW_RESIZE: Int = 27
comptime UI_CURSOR_NS_RESIZE: Int = 28

# Generic IME content hint/purpose & change cause matching `zwp_text_input_v3`
comptime UI_IME_CAUSE_INPUT_METHOD: Int = 0
comptime UI_IME_CAUSE_OTHER: Int = 1
comptime UI_IME_HINT_NONE: Int = 0
comptime UI_IME_PURPOSE_NORMAL: Int = 0
comptime UI_IME_PURPOSE_NUMBER: Int = 5
comptime UI_IME_PURPOSE_PASSWORD: Int = 10
comptime UI_IME_PURPOSE_TERMINAL: Int = 13


@always_inline
def pack_rgba8(r: Int, g: Int, b: Int, a: Int = 255) -> UInt32:
    """Packs `[0..255]` channels into `0xAARRGGBB` matching `aaa_ui_overlay_shader`."""
    var cr = UInt32(max(0, min(255, r)))
    var cg = UInt32(max(0, min(255, g)))
    var cb = UInt32(max(0, min(255, b)))
    var ca = UInt32(max(0, min(255, a)))
    return cb | (cg << 8) | (cr << 16) | (ca << 24)


def format_float2(v: Float32) -> String:
    """Formats a `Float32` with 2 fixed decimal places (`0.05` -> `"0.05"`, `-0.5` -> `"-0.50"`)."""
    if isnan(v):
        return "nan"
    if isinf(v):
        return "-inf" if v < Float32(0.0) else "inf"
    var neg = v < Float32(0.0)
    var mag = -v if neg else v
    if abs(Float64(mag)) >= 1.0e15:
        return ("-" if neg else "") + String(mag)
    var scaled = Int(mag * Float32(100.0) + Float32(0.5))
    if scaled == 0:
        neg = False
    var whole = scaled // 100
    var frac = scaled % 100
    var sign = "-" if neg else ""
    var fstr = ("0" + String(frac)) if frac < 10 else String(frac)
    return sign + String(whole) + "." + fstr


@always_inline
def utf8_drop_last_char(text: String) -> String:
    """Returns `text` without its last UTF-8 code point (Backspace), never splitting a multibyte sequence."""
    var n = text.byte_length()
    if n == 0:
        return String("")
    var bytes = text.as_bytes()
    var cut = n - 1
    # Step back over continuation bytes (10xxxxxx), at most 3 of them.
    while cut > 0 and n - cut < 4 and (Int(bytes[cut]) & 0xC0) == 0x80:
        cut -= 1
    return String(text[byte=0:cut])


def hash_ui_id(parent_seed: UInt64, text: String) -> UInt64:
    """FNV-1a 64-bit hierarchical widget ID hash (non-zero)."""
    var h = parent_seed if parent_seed != 0 else UInt64(0xCBF29CE484222325)
    for b in text.as_bytes():
        h ^= UInt64(b)
        h *= UInt64(0x100000001B3)
    return h if h != 0 else UInt64(1)


@fieldwise_init
struct UiTheme(Copyable, ImplicitlyCopyable, Movable):
    """Visual styling tokens for `UiContext`."""
    var bg_window: UInt32
    var bg_panel: UInt32
    var bg_header: UInt32
    var bg_widget: UInt32
    var bg_widget_hover: UInt32
    var bg_widget_active: UInt32
    var accent: UInt32
    var accent_dim: UInt32
    var border: UInt32
    var focus_ring: UInt32
    var text_primary: UInt32
    var text_muted: UInt32
    var modal_backdrop: UInt32
    var font_size: Float32
    var row_height: Float32
    var corner_radius: Float32
    var scrollbar_width: Float32

    @staticmethod
    def dark_studio() -> Self:
        return Self(
            pack_rgba8(20, 22, 27, 255),     # bg_window
            pack_rgba8(26, 29, 36, 255),     # bg_panel
            pack_rgba8(34, 38, 47, 255),     # bg_header
            pack_rgba8(40, 45, 56, 255),     # bg_widget
            pack_rgba8(54, 61, 76, 255),     # bg_widget_hover
            pack_rgba8(68, 78, 98, 255),     # bg_widget_active
            pack_rgba8(62, 142, 247, 255),   # accent
            pack_rgba8(42, 96, 172, 255),    # accent_dim
            pack_rgba8(58, 64, 78, 255),     # border
            pack_rgba8(98, 178, 255, 255),   # focus_ring
            pack_rgba8(232, 236, 242, 255),  # text_primary
            pack_rgba8(146, 155, 170, 255),  # text_muted
            pack_rgba8(8, 10, 14, 190),      # modal_backdrop
            15.0,                            # font_size
            24.0,                            # row_height
            4.0,                             # corner_radius
            10.0,                            # scrollbar_width
        )

    @staticmethod
    def game_hud() -> Self:
        return Self(
            pack_rgba8(12, 20, 28, 215),     # bg_window
            pack_rgba8(16, 28, 38, 225),     # bg_panel
            pack_rgba8(24, 42, 54, 240),     # bg_header
            pack_rgba8(28, 48, 62, 235),     # bg_widget
            pack_rgba8(40, 68, 86, 245),     # bg_widget_hover
            pack_rgba8(54, 92, 114, 255),    # bg_widget_active
            pack_rgba8(78, 226, 200, 255),   # accent
            pack_rgba8(46, 148, 132, 255),   # accent_dim
            pack_rgba8(68, 112, 128, 255),   # border
            pack_rgba8(255, 211, 112, 255),  # focus_ring
            pack_rgba8(240, 248, 246, 255),  # text_primary
            pack_rgba8(162, 194, 190, 255),  # text_muted
            pack_rgba8(4, 10, 16, 205),      # modal_backdrop
            18.0,                            # font_size
            30.0,                            # row_height
            6.0,                             # corner_radius
            10.0,                            # scrollbar_width
        )


@fieldwise_init
struct RetainedWidgetState(Copyable, ImplicitlyCopyable, Movable):
    """Per-widget retained state across frames (including liquid-glass spring & control state)."""
    var cursor_cp: Int       # Unicode codepoint cursor index (NEVER mid-UTF8 byte!)
    var select_anchor_cp: Int
    var scroll_y: Float32
    var scroll_max_y: Float32
    var tree_open: Bool
    var tree_initialized: Bool
    var drag_start_val: Float32
    var scroll_x: Float32
    var last_click_time: Float32
    var last_click_cp: Int
    var drag_selecting: Bool
    # Retained liquid-glass widget spring & value state (stored in `state_map` with epoch GC)
    var glass_init: Bool
    var glass_val: Float32
    var glass_vel: Float32
    var glass_aux: Float32
    var glass_aux_vel: Float32
    var glass_int: Int
    var glass_holding: Bool

    def __init__(out self):
        self.cursor_cp = 0
        self.select_anchor_cp = -1
        self.scroll_y = 0.0
        self.scroll_max_y = 0.0
        self.tree_open = False
        self.tree_initialized = False
        self.drag_start_val = 0.0
        self.scroll_x = 0.0
        self.last_click_time = -10.0
        self.last_click_cp = -1
        self.drag_selecting = False
        self.glass_init = False
        self.glass_val = 0.0
        self.glass_vel = 0.0
        self.glass_aux = 0.0
        self.glass_aux_vel = 0.0
        self.glass_int = 0
        self.glass_holding = False


@fieldwise_init
struct DragDropPayload(Copyable, ImplicitlyCopyable, Movable):
    var active: Bool
    var kind: String
    var int_value: Int
    var str_value: String
    var source_id: UInt64
    var delivered: Bool

    def __init__(out self):
        self.active = False
        self.kind = ""
        self.int_value = 0
        self.str_value = ""
        self.source_id = 0
        self.delivered = False


@fieldwise_init
struct _BoxScope(Copyable, ImplicitlyCopyable, Movable):
    var id_hash: UInt64
    var flex_idx: Int
    var rect: RectF
    var cursor_x: Float32
    var cursor_y: Float32
    var direction: Int
    var gap: Float32
    var pad_r: Float32
    var pad_b: Float32
    var max_x: Float32
    var max_y: Float32


comptime UI_DRAG_START_PX: Float32 = 4.0  # pointer travel from the press before a drag begins


struct _TextCacheEntry(Copyable, Movable):
    """One measured/shaped `(text, px)` pair, reused while it keeps being drawn."""
    var text: String
    var px: Float32
    var width: Float32
    var has_width: Bool
    var has_glyphs: Bool
    var glyphs: List[ShapedGlyph]
    var epoch: UInt64

    def __init__(out self, text: String, px: Float32, epoch: UInt64):
        self.text = text
        self.px = px
        self.width = 0.0
        self.has_width = False
        self.has_glyphs = False
        self.glyphs = List[ShapedGlyph]()
        self.epoch = epoch


@fieldwise_init
struct _TextVisualSpan(Copyable, ImplicitlyCopyable, Movable):
    """One visual grapheme/cluster span produced by `TextShaper` / BiDi layout for `text_input`."""
    var start_cp: Int
    var end_cp: Int
    var x0: Float32
    var x1: Float32
    var rtl: Bool


struct _ScrollScope(Copyable, ImplicitlyCopyable, Movable):
    var id_hash: UInt64
    var flex_idx: Int
    var view_rect: RectF
    var start_cursor_y: Float32
    var scroll_y: Float32
    var explicit_content_h: Float32
    var inner_pad: Float32
    var root_w: Float32

    def __init__(
        out self,
        id_hash: UInt64,
        flex_idx: Int,
        view_rect: RectF,
        start_cursor_y: Float32,
        scroll_y: Float32,
        explicit_content_h: Float32,
        inner_pad: Float32 = 4.0,
        root_w: Float32 = 0.0,
    ):
        self.id_hash = id_hash
        self.flex_idx = flex_idx
        self.view_rect = view_rect
        self.start_cursor_y = start_cursor_y
        self.scroll_y = scroll_y
        self.explicit_content_h = explicit_content_h
        self.inner_pad = inner_pad
        self.root_w = root_w


def rgb_to_hsv(r: Float32, g: Float32, b: Float32) -> Tuple[Float32, Float32, Float32]:
    """Converts normalized sRGB `(r, g, b)` in `[0, 1]` to HSV `(h_deg in [0, 360), s, v)`."""
    var cr = max(Float32(0.0), min(Float32(1.0), r)) if isfinite(r) else Float32(0.0)
    var cg = max(Float32(0.0), min(Float32(1.0), g)) if isfinite(g) else Float32(0.0)
    var cb = max(Float32(0.0), min(Float32(1.0), b)) if isfinite(b) else Float32(0.0)
    var mx = max(cr, max(cg, cb))
    var mn = min(cr, min(cg, cb))
    var d = mx - mn
    var h = Float32(0.0)
    if d > Float32(1.0e-6):
        if mx == cr:
            h = Float32(60.0) * (((cg - cb) / d) % Float32(6.0))
        elif mx == cg:
            h = Float32(60.0) * (((cb - cr) / d) + Float32(2.0))
        else:
            h = Float32(60.0) * (((cr - cg) / d) + Float32(4.0))
    if h < Float32(0.0):
        h += Float32(360.0)
    var s = (d / mx) if mx > Float32(1.0e-6) else Float32(0.0)
    return (h, s, mx)


def hsv_to_rgb(h_deg: Float32, s: Float32, v: Float32) -> Tuple[Float32, Float32, Float32]:
    """Converts HSV `(h_deg, s, v)` to normalized sRGB `(r, g, b)` in `[0, 1]`."""
    var cs = max(Float32(0.0), min(Float32(1.0), s)) if isfinite(s) else Float32(0.0)
    var cv = max(Float32(0.0), min(Float32(1.0), v)) if isfinite(v) else Float32(0.0)
    var h = h_deg if isfinite(h_deg) else Float32(0.0)
    while h < Float32(0.0):
        h += Float32(360.0)
    while h >= Float32(360.0):
        h -= Float32(360.0)
    var c = cv * cs
    var sector = h / Float32(60.0)
    var x = c * (Float32(1.0) - abs((sector % Float32(2.0)) - Float32(1.0)))
    var m = cv - c
    var r1: Float32
    var g1: Float32
    var b1: Float32
    if sector < Float32(1.0):
        r1 = c; g1 = x; b1 = 0.0
    elif sector < Float32(2.0):
        r1 = x; g1 = c; b1 = 0.0
    elif sector < Float32(3.0):
        r1 = 0.0; g1 = c; b1 = x
    elif sector < Float32(4.0):
        r1 = 0.0; g1 = x; b1 = c
    elif sector < Float32(5.0):
        r1 = x; g1 = 0.0; b1 = c
    else:
        r1 = c; g1 = 0.0; b1 = x
    return (r1 + m, g1 + m, b1 + m)


def _hex_byte(v: Float32) -> String:
    var iv = max(0, min(255, Int((v if isfinite(v) else Float32(0.0)) * Float32(255.0) + Float32(0.5))))
    var digits = StaticString("0123456789ABCDEF").as_bytes()
    var out = List[UInt8](capacity=2)
    out.append(digits[(iv >> 4) & 0xF])
    out.append(digits[iv & 0xF])
    return String(unsafe_from_utf8=out)


def rgba_to_hex(r: Float32, g: Float32, b: Float32, a: Float32 = 1.0) -> String:
    """Formats normalized RGBA floats into `#RRGGBBAA` uppercase hex string."""
    return "#" + _hex_byte(r) + _hex_byte(g) + _hex_byte(b) + _hex_byte(a)


def _hex_nibble(c: UInt8) -> Int:
    if c >= 48 and c <= 57:
        return Int(c - 48)
    if c >= 65 and c <= 70:
        return Int(c - 55)
    if c >= 97 and c <= 102:
        return Int(c - 87)
    return -1


def hex_to_rgba(hex_str: String) -> Tuple[Bool, Float32, Float32, Float32, Float32]:
    """Parses `#RGB`, `#RGBA`, `#RRGGBB`, or `#RRGGBBAA` into `(ok, r, g, b, a)` in `[0, 1]`."""
    var b = hex_str.as_bytes()
    var start = 1 if (len(b) > 0 and b[0] == 35) else 0
    var n = len(b) - start
    if n == 3 or n == 4:
        var rn = _hex_nibble(b[start])
        var gn = _hex_nibble(b[start + 1])
        var bn = _hex_nibble(b[start + 2])
        var an = _hex_nibble(b[start + 3]) if n == 4 else 15
        if rn < 0 or gn < 0 or bn < 0 or an < 0:
            return (False, Float32(0.0), Float32(0.0), Float32(0.0), Float32(1.0))
        return (
            True,
            Float32(rn * 17) / Float32(255.0),
            Float32(gn * 17) / Float32(255.0),
            Float32(bn * 17) / Float32(255.0),
            Float32(an * 17) / Float32(255.0),
        )
    if n == 6 or n == 8:
        var r0 = _hex_nibble(b[start])
        var r1 = _hex_nibble(b[start + 1])
        var g0 = _hex_nibble(b[start + 2])
        var g1 = _hex_nibble(b[start + 3])
        var b0 = _hex_nibble(b[start + 4])
        var b1 = _hex_nibble(b[start + 5])
        var a0 = _hex_nibble(b[start + 6]) if n == 8 else 15
        var a1 = _hex_nibble(b[start + 7]) if n == 8 else 15
        if r0 < 0 or r1 < 0 or g0 < 0 or g1 < 0 or b0 < 0 or b1 < 0 or a0 < 0 or a1 < 0:
            return (False, Float32(0.0), Float32(0.0), Float32(0.0), Float32(1.0))
        return (
            True,
            Float32((r0 << 4) | r1) / Float32(255.0),
            Float32((g0 << 4) | g1) / Float32(255.0),
            Float32((b0 << 4) | b1) / Float32(255.0),
            Float32((a0 << 4) | a1) / Float32(255.0),
        )
    return (False, Float32(0.0), Float32(0.0), Float32(0.0), Float32(1.0))


@fieldwise_init
struct CurveKeyframe(Copyable, ImplicitlyCopyable, Movable):
    """Multi-keyframe curve control point with normalized `(t, value)` and Hermite tangents."""
    var t: Float32
    var value: Float32
    var in_tangent: Float32
    var out_tangent: Float32

    def __init__(out self, t: Float32 = 0.0, value: Float32 = 0.0, tangent: Float32 = 0.0):
        self.t = max(Float32(0.0), min(Float32(1.0), t)) if isfinite(t) else Float32(0.0)
        self.value = max(Float32(0.0), min(Float32(1.0), value)) if isfinite(value) else Float32(0.0)
        var tg = tangent if isfinite(tangent) else Float32(0.0)
        self.in_tangent = tg
        self.out_tangent = tg


def eval_curve_keyframes(keys: List[CurveKeyframe], t: Float32) -> Float32:
    """Evaluates a piecewise cubic Hermite curve across sorted `CurveKeyframe`s."""
    var n = len(keys)
    if n == 0:
        return Float32(0.0)
    if n == 1:
        return keys[0].value
    var ct = max(Float32(0.0), min(Float32(1.0), t)) if isfinite(t) else Float32(0.0)
    if ct <= keys[0].t:
        return keys[0].value
    if ct >= keys[n - 1].t:
        return keys[n - 1].value
    for i in range(n - 1):
        var k0 = keys[i]
        var k1 = keys[i + 1]
        if ct <= k1.t:
            var dt = max(Float32(1.0e-5), k1.t - k0.t)
            var u = max(Float32(0.0), min(Float32(1.0), (ct - k0.t) / dt))
            var u2 = u * u
            var u3 = u2 * u
            var h00 = Float32(2.0) * u3 - Float32(3.0) * u2 + Float32(1.0)
            var h10 = u3 - Float32(2.0) * u2 + u
            var h01 = Float32(-2.0) * u3 + Float32(3.0) * u2
            var h11 = u3 - u2
            var y = h00 * k0.value + h10 * dt * k0.out_tangent + h01 * k1.value + h11 * dt * k1.in_tangent
            return max(Float32(0.0), min(Float32(1.0), y))
    return keys[n - 1].value


struct GradientStop(Copyable, ImplicitlyCopyable, Movable):
    """RGBA color stop on a `[0, 1]` gradient ramp."""
    var t: Float32
    var r: Float32
    var g: Float32
    var b: Float32
    var a: Float32

    def __init__(out self, t: Float32 = 0.0, r: Float32 = 1.0, g: Float32 = 1.0, b: Float32 = 1.0, a: Float32 = 1.0):
        self.t = max(Float32(0.0), min(Float32(1.0), t)) if isfinite(t) else Float32(0.0)
        self.r = max(Float32(0.0), min(Float32(1.0), r)) if isfinite(r) else Float32(0.0)
        self.g = max(Float32(0.0), min(Float32(1.0), g)) if isfinite(g) else Float32(0.0)
        self.b = max(Float32(0.0), min(Float32(1.0), b)) if isfinite(b) else Float32(0.0)
        self.a = max(Float32(0.0), min(Float32(1.0), a)) if isfinite(a) else Float32(1.0)


def eval_gradient_stops(stops: List[GradientStop], t: Float32) -> Tuple[Float32, Float32, Float32, Float32]:
    """Linearly interpolates RGBA across sorted `GradientStop` entries at normalized `t`."""
    var n = len(stops)
    if n == 0:
        return (Float32(0.0), Float32(0.0), Float32(0.0), Float32(1.0))
    if n == 1:
        return (stops[0].r, stops[0].g, stops[0].b, stops[0].a)
    var ct = max(Float32(0.0), min(Float32(1.0), t)) if isfinite(t) else Float32(0.0)
    if ct <= stops[0].t:
        return (stops[0].r, stops[0].g, stops[0].b, stops[0].a)
    if ct >= stops[n - 1].t:
        return (stops[n - 1].r, stops[n - 1].g, stops[n - 1].b, stops[n - 1].a)
    for i in range(n - 1):
        var s0 = stops[i]
        var s1 = stops[i + 1]
        if ct <= s1.t:
            var span = max(Float32(1.0e-5), s1.t - s0.t)
            var u = max(Float32(0.0), min(Float32(1.0), (ct - s0.t) / span))
            return (
                s0.r + (s1.r - s0.r) * u,
                s0.g + (s1.g - s0.g) * u,
                s0.b + (s1.b - s0.b) * u,
                s0.a + (s1.a - s0.a) * u,
            )
    return (stops[n - 1].r, stops[n - 1].g, stops[n - 1].b, stops[n - 1].a)


def soft_wrap_text_lines(text: String, max_chars_per_line: Int) -> List[String]:
    """Soft word-wraps `text` into visual lines of at most `max_chars_per_line` codepoints."""
    var limit = max(1, max_chars_per_line)
    var codes = decode_utf8(text)
    var out = List[String]()
    var line_start = 0
    var n = len(codes)
    while line_start <= n:
        var hard_end = line_start
        while hard_end < n and codes[hard_end] != 10:
            hard_end += 1
        if hard_end == line_start:
            out.append(String(""))
        else:
            var pos = line_start
            while pos < hard_end:
                var rem = hard_end - pos
                if rem <= limit:
                    out.append(encode_utf8(codes, pos, hard_end))
                    pos = hard_end
                else:
                    var cut = pos + limit
                    var space_pos = -1
                    var k = cut
                    while k > pos:
                        if codes[k] == 32 or codes[k] == 9:
                            space_pos = k
                            break
                        k -= 1
                    if space_pos > pos:
                        out.append(encode_utf8(codes, pos, space_pos))
                        pos = space_pos + 1
                    else:
                        out.append(encode_utf8(codes, pos, cut))
                        pos = cut
        if hard_end >= n:
            break
        line_start = hard_end + 1
    return out^


struct UiContext(Movable, FocusableUi):
    """Retain-cached immediate-mode GPU UI & Studio Docking Context."""
    var draw_list: UiDrawList
    var font: SdfFont
    var font_bold: SdfFont
    var font_mono: SdfFont
    var display_font: SdfFont
    var font_slot: Int
    var font_bold_slot: Int
    var font_mono_slot: Int
    var theme: UiTheme
    # Retain-cached two-pass Flexbox layout
    var flex: FlexTree
    var cached_rects: Dict[UInt64, RectF]
    var cached_scroll_rects: Dict[UInt64, RectF]
    var cached_scroll_root_w: Dict[UInt64, Float32]
    var cached_rect_epochs: Dict[UInt64, UInt64]
    var next_frame_ids: List[UInt64]
    var next_frame_flex_idxs: List[Int]
    var next_frame_scroll_ids: List[UInt64]
    var dock_flex_root_idxs: List[Int]
    var dock_flex_root_rects: List[RectF]
    var scroll_flex_root_ids: List[UInt64]
    var scroll_flex_root_origins: List[RectF]  # (view_x, view_y - scroll_y, root_w, solve_h)
    var box_stack: List[_BoxScope]
    var id_stack: List[UInt64]
    var scroll_stack: List[_ScrollScope]
    # Retained per-widget state
    var state_map: Dict[UInt64, RetainedWidgetState]
    var state_epochs: Dict[UInt64, UInt64]
    var open_tree_rows: Dict[Int, Bool]  # Fast int-keyed open set for 100k virtualized outliners
    var open_tree_row_epochs: Dict[Int, UInt64]  # last frame each `open_tree_rows` entry was read (GC)
    var frame_epoch: UInt64
    var gc_stale_frames: UInt64
    # Pointer, keyboard & gamepad frame snapshot
    var screen_w: Float32
    var screen_h: Float32
    var content_scale: Float32
    var safe_area: SafeAreaInsets
    var safe_area_insets: SafeAreaInsets
    var virtual_keyboard: VirtualKeyboardConfig
    var virtual_keyboard_visible: Bool
    var virtual_keyboard_height: Float32
    var dt: Float32
    var mouse_x: Float32
    var mouse_y: Float32
    var mouse_down_l: Bool
    var mouse_pressed_l: Bool
    var mouse_released_l: Bool
    var mouse_delta_x: Float32
    var mouse_delta_y: Float32
    var mouse_wheel: Float32
    var text_utf8: String
    var key_shift: Bool
    var key_ctrl: Bool
    var key_tab_pressed: Bool
    var key_enter_pressed: Bool
    var key_space_pressed: Bool
    var key_esc_pressed: Bool
    var key_bs_pressed: Bool
    var key_del_pressed: Bool
    var key_left_pressed: Bool
    var key_right_pressed: Bool
    var key_up_pressed: Bool
    var key_down_pressed: Bool
    var key_home_pressed: Bool
    var key_end_pressed: Bool
    var key_a_pressed: Bool
    var key_c_pressed: Bool
    var key_v_pressed: Bool
    var key_x_pressed: Bool
    var key_y_pressed: Bool
    var key_z_pressed: Bool
    var pad_nav_next: Bool
    var pad_nav_prev: Bool
    var pad_nav_dx: Float32
    var pad_nav_dy: Float32
    var _pad_nav_hold_x: Int
    var _pad_nav_hold_y: Int
    var _pad_nav_repeat_timer: Float32
    var pad_confirm: Bool
    var pad_cancel: Bool
    var pad_sony: Bool
    var pad_switch: Bool
    var pad_layout: Int
    var action_prompts: Dict[String, String]
    var action_glyphs: Dict[String, ResolvedButtonGlyph]
    var _action_glyph_cache_valid: Bool
    var _cached_input_map_revision: UInt64
    var _cached_input_map_device: Int
    var _cached_pad_layout: Int
    var _cached_input_map_actions: Int
    var _cached_input_map_contexts: Int
    var _cached_input_map_stack: Int
    var action_glyph_cache_hits: Int
    var action_glyph_cache_misses: Int
    var from_pad: Bool
    # Clipboard, IME & Timing (M4b F26)
    var ui_time_sec: Float32
    var clipboard_text: String
    var clipboard_out: String
    var clipboard_out_dirty: Bool
    var ime_active: Bool
    var ime_preedit: String
    var ime_cursor_cp: Int
    var ime_sel_len: Int
    var ime_commit: String
    var ime_widget_id: UInt64
    var ime_widget_name: String
    var _prev_input_ime_active: Bool
    var _ime_suppressed: Bool
    var _ime_widget_seen: Bool
    var _cancelled_ime_preedit: String
    var _cancelled_ime_cursor_cp: Int
    var _cancelled_ime_sel_len: Int
    # Interaction & Modal Focus Trap
    var hovered_id: UInt64
    var active_id: UInt64
    var focused_id: UInt64
    var focused_label: String
    var _focus_labels: Dict[UInt64, String]
    var last_item_id: UInt64
    var last_item_rect: RectF
    var bg_focusables: List[UInt64]
    var modal_focusables: List[UInt64]
    var _focus_rects: Dict[UInt64, RectF]
    var modal_depth: Int
    var had_modal_prev_frame: Bool
    # Set by the host while an overlay drawn later in the frame (e.g. a command palette) owns the
    # pointer: widgets outside a modal then ignore hover and clicks, exactly as under a modal scrim.
    var pointer_blocked: Bool
    var active_modal_id: UInt64
    var _modal_id_stack: List[UInt64]
    var _modal_start_prim_stack: List[Int]
    var _modal_slot_stack: List[Int]
    var _modal_layer_slots: List[List[GpuUiPrim]]
    var _modal_saved_clips: List[List[Tuple[UInt16, UInt16, UInt16, UInt16]]]
    var _modal_overlay_prims: List[GpuUiPrim]
    var _ta_undo_stacks: Dict[UInt64, List[String]]
    var _ta_redo_stacks: Dict[UInt64, List[String]]
    var drag_drop: DragDropPayload
    var culled_items_this_frame: Int
    # Input capture & deferred popups (M0 F09)
    var _focused_text_id: UInt64
    var _focused_text_seen: Bool
    # IME `delete_surrounding_text` for this frame (UTF-8 bytes before / after the caret).
    var ime_delete_before: Int
    var ime_delete_after: Int
    # Caret of the focused text field this frame (UI pixels), for the IME candidate window.
    var text_caret_rect: RectF
    var _text_widget_ids: List[UInt64]
    var hovered_rect: RectF
    var _dock_splitter_active: Bool
    var _open_popup_id: UInt64
    var _popup_seen: Bool
    var _popup_kind: Int
    var _popup_rect: RectF
    var _popup_consumed_click: Bool
    var _popup_consumed_rect: RectF
    var _popup_combo_items: List[String]
    var _popup_combo_sel: Int
    var _popup_combo_hover: Int
    var _popup_color: Vec3
    var _in_frame: Bool
    var _keyboard_capture: Bool
    # Studio v2 Design System, Micro-Animation, Localization & CSS :focus-visible
    var studio_theme: StudioTheme
    var animator: UiAnimator
    var catalog: MessageCatalog
    var focus_visible: Bool
    var dock_style_v2: Bool
    # Deferred Universal Hover Tooltip Queue & Disabled Scope Stack
    var _tt_hover_id: UInt64
    var _tt_hover_time: Float32
    var _tt_seen_this_frame: Bool
    var _tt_text: String
    var _tt_shortcut: String
    var _tt_anchor: RectF
    var _disabled_depth: Int
    # Text measure/shape cache: `(text, px)` -> width + shaped glyphs, kept while used
    var _tc_index: Dict[UInt64, Int]
    var _tc_entries: List[_TextCacheEntry]
    var _tc_font_key: UInt64
    var text_cache_hits: Int
    var text_cache_misses: Int
    var _ui_theme_synced: Bool
    # Press bookkeeping: drag sources and popup dismissal
    var _press_x: Float32
    var _press_y: Float32
    var _drag_pending: DragDropPayload
    var _popup_owner_rect: RectF
    var _popup_swallowed_press: Bool
    var _popup_combo_owner: UInt64
    var _wheel_consumed: Bool
    var _wheel_target: UInt64
    var _wheel_target_next: UInt64
    var _wheel_tentative: UInt64
    var _wheel_tentative_sy: Float32
    var glass_stage: GlassStage
    var glass_any_unsettled: Bool
    # Generic platform cursor-shape, IME surrounding-text/content-type, and XKB `preserve[...]` state
    var cursor_shape: Int
    var _cursor_shape_explicit: Bool
    var ime_surrounding_text: String
    var ime_surrounding_cursor_byte: Int
    var ime_surrounding_anchor_byte: Int
    var ime_surrounding_cause: Int
    var ime_content_hint: Int
    var ime_content_purpose: Int
    var ime_surrounding_updated: Bool
    var xkb_active_mods: UInt32
    var xkb_consumed_mods: UInt32
    var xkb_preserved_mods: UInt32
    # Auto-populated per-frame accessibility tree (cleared in `begin_frame()`, emitted by widgets)
    var a11y_tree: A11yTree

    def __init__(out self, preset_hud: Bool = False):
        self.draw_list = UiDrawList()
        self.font = SdfFont()
        self.font_bold = SdfFont()
        self.font_mono = SdfFont()
        self.display_font = SdfFont()
        self.font_slot = 0
        self.font_bold_slot = -1
        self.font_mono_slot = -1
        self.theme = UiTheme.game_hud() if preset_hud else UiTheme.dark_studio()
        self.flex = FlexTree()
        self.cached_rects = Dict[UInt64, RectF]()
        self.cached_scroll_rects = Dict[UInt64, RectF]()
        self.cached_scroll_root_w = Dict[UInt64, Float32]()
        self.cached_rect_epochs = Dict[UInt64, UInt64]()
        self.next_frame_ids = List[UInt64]()
        self.next_frame_flex_idxs = List[Int]()
        self.next_frame_scroll_ids = List[UInt64]()
        self.dock_flex_root_idxs = List[Int]()
        self.dock_flex_root_rects = List[RectF]()
        self.scroll_flex_root_ids = List[UInt64]()
        self.scroll_flex_root_origins = List[RectF]()
        self.box_stack = List[_BoxScope]()
        self.id_stack = List[UInt64]()
        self.scroll_stack = List[_ScrollScope]()
        self.state_map = Dict[UInt64, RetainedWidgetState]()
        self.state_epochs = Dict[UInt64, UInt64]()
        self.open_tree_rows = Dict[Int, Bool]()
        self.open_tree_row_epochs = Dict[Int, UInt64]()
        self.frame_epoch = 0
        self.gc_stale_frames = 120
        self.screen_w = 1280.0
        self.screen_h = 720.0
        self.content_scale = Float32(1.0)
        self.safe_area = SafeAreaInsets()
        self.safe_area_insets = SafeAreaInsets()
        self.virtual_keyboard = VirtualKeyboardConfig()
        self.virtual_keyboard_visible = False
        self.virtual_keyboard_height = Float32(0.0)
        self.dt = 1.0 / 60.0
        self.mouse_x = -10000.0
        self.mouse_y = -10000.0
        self.mouse_down_l = False
        self.mouse_pressed_l = False
        self.mouse_released_l = False
        self.mouse_delta_x = 0.0
        self.mouse_delta_y = 0.0
        self.mouse_wheel = 0.0
        self.text_utf8 = ""
        self.key_shift = False
        self.key_ctrl = False
        self.key_tab_pressed = False
        self.key_enter_pressed = False
        self.key_space_pressed = False
        self.key_esc_pressed = False
        self.key_bs_pressed = False
        self.key_del_pressed = False
        self.key_left_pressed = False
        self.key_right_pressed = False
        self.key_up_pressed = False
        self.key_down_pressed = False
        self.key_home_pressed = False
        self.key_end_pressed = False
        self.key_a_pressed = False
        self.key_c_pressed = False
        self.key_v_pressed = False
        self.key_x_pressed = False
        self.key_y_pressed = False
        self.key_z_pressed = False
        self.pad_nav_next = False
        self.pad_nav_prev = False
        self.pad_nav_dx = Float32(0.0)
        self.pad_nav_dy = Float32(0.0)
        self._pad_nav_hold_x = 0
        self._pad_nav_hold_y = 0
        self._pad_nav_repeat_timer = Float32(0.0)
        self.pad_confirm = False
        self.pad_cancel = False
        self.pad_sony = False
        self.pad_switch = False
        self.pad_layout = -1
        self.action_prompts = Dict[String, String]()
        self.action_glyphs = Dict[String, ResolvedButtonGlyph]()
        self._action_glyph_cache_valid = False
        self._cached_input_map_revision = UInt64(0)
        self._cached_input_map_device = -1
        self._cached_pad_layout = -2
        self._cached_input_map_actions = -1
        self._cached_input_map_contexts = -1
        self._cached_input_map_stack = -1
        self.action_glyph_cache_hits = 0
        self.action_glyph_cache_misses = 0
        self.from_pad = False
        self.ui_time_sec = 0.0
        self.clipboard_text = ""
        self.clipboard_out = ""
        self.clipboard_out_dirty = False
        self.ime_active = False
        self.ime_preedit = ""
        self.ime_cursor_cp = 0
        self.ime_sel_len = 0
        self.ime_commit = ""
        self.ime_widget_id = 0
        self.ime_widget_name = ""
        self._prev_input_ime_active = False
        self._ime_suppressed = False
        self._ime_widget_seen = False
        self._cancelled_ime_preedit = ""
        self._cancelled_ime_cursor_cp = 0
        self._cancelled_ime_sel_len = 0
        self.hovered_id = 0
        self.active_id = 0
        self.focused_id = 0
        self.focused_label = ""
        self._focus_labels = Dict[UInt64, String]()
        self.last_item_id = 0
        self.last_item_rect = RectF()
        self.bg_focusables = List[UInt64]()
        self.modal_focusables = List[UInt64]()
        self._focus_rects = Dict[UInt64, RectF]()
        self.modal_depth = 0
        self.had_modal_prev_frame = False
        self.pointer_blocked = False
        self.active_modal_id = 0
        self._modal_id_stack = List[UInt64]()
        self._modal_start_prim_stack = List[Int]()
        self._modal_slot_stack = List[Int]()
        self._modal_layer_slots = List[List[GpuUiPrim]]()
        self._modal_saved_clips = List[List[Tuple[UInt16, UInt16, UInt16, UInt16]]]()
        self._modal_overlay_prims = List[GpuUiPrim]()
        self._ta_undo_stacks = Dict[UInt64, List[String]]()
        self._ta_redo_stacks = Dict[UInt64, List[String]]()
        self.drag_drop = DragDropPayload()
        self.culled_items_this_frame = 0
        self._focused_text_id = 0
        self._focused_text_seen = False
        self.ime_delete_before = 0
        self.ime_delete_after = 0
        self.text_caret_rect = RectF()
        self._text_widget_ids = List[UInt64]()
        self.hovered_rect = RectF()
        self._dock_splitter_active = False
        self._open_popup_id = 0
        self._popup_seen = False
        self._popup_kind = 0
        self._popup_rect = RectF()
        self._popup_consumed_click = False
        self._popup_consumed_rect = RectF()
        self._popup_combo_items = List[String]()
        self._popup_combo_sel = -1
        self._popup_combo_hover = -1
        self._popup_color = Vec3()
        self._in_frame = False
        self._keyboard_capture = False
        self.studio_theme = StudioTheme()
        self.animator = UiAnimator(UI_ANIM_NORMAL)
        self.catalog = MessageCatalog("en")
        self.focus_visible = False
        self.dock_style_v2 = False
        self._tt_hover_id = 0
        self._tt_hover_time = Float32(0.0)
        self._tt_seen_this_frame = False
        self._tt_text = ""
        self._tt_shortcut = ""
        self._tt_anchor = RectF()
        self._disabled_depth = 0
        self._tc_index = Dict[UInt64, Int]()
        self._tc_entries = List[_TextCacheEntry]()
        self._tc_font_key = 0
        self.text_cache_hits = 0
        self.text_cache_misses = 0
        self._ui_theme_synced = False
        self._press_x = -10000.0
        self._press_y = -10000.0
        self._drag_pending = DragDropPayload()
        self._popup_owner_rect = RectF()
        self._popup_swallowed_press = False
        self._popup_combo_owner = 0
        self._wheel_consumed = False
        self._wheel_target = 0
        self._wheel_target_next = 0
        self._wheel_tentative = 0
        self._wheel_tentative_sy = 0.0
        self.glass_stage = GlassStage(UI_ANIM_NORMAL)
        self.glass_any_unsettled = False
        self.cursor_shape = UI_CURSOR_DEFAULT
        self._cursor_shape_explicit = False
        self.ime_surrounding_text = String("")
        self.ime_surrounding_cursor_byte = 0
        self.ime_surrounding_anchor_byte = 0
        self.ime_surrounding_cause = UI_IME_CAUSE_OTHER
        self.ime_content_hint = UI_IME_HINT_NONE
        self.ime_content_purpose = UI_IME_PURPOSE_NORMAL
        self.ime_surrounding_updated = False
        self.xkb_active_mods = UInt32(0)
        self.xkb_consumed_mods = UInt32(0)
        self.xkb_preserved_mods = UInt32(0)
        self.a11y_tree = A11yTree()

    def set_bold_font(mut self, var face: SdfFont, slot: Int):
        """Registers an optional Bold/SemiBold MSDF/SDF face for section headers, active tabs & primary CTAs."""
        self.font_bold = face^
        self.font_bold_slot = slot

    def set_mono_font(mut self, var face: SdfFont, slot: Int):
        """Registers an optional Monospace/Tabular MSDF/SDF face for numeric readouts, IDs & shortcuts."""
        self.font_mono = face^
        self.font_mono_slot = slot

    def push_disabled(mut self, disabled: Bool = True):
        """Pushes a disabled scope onto the stack (dims visuals and blocks interaction)."""
        if disabled:
            self._disabled_depth += 1

    def pop_disabled(mut self, disabled: Bool = True):
        """Pops a disabled scope from the stack."""
        if disabled and self._disabled_depth > 0:
            self._disabled_depth -= 1

    @always_inline
    def is_disabled(self) -> Bool:
        return self._disabled_depth > 0

    def queue_tooltip_rect(mut self, wid: UInt64, anchor: RectF, text: String, shortcut: String = ""):
        """Queues a deferred frosted-glass hover tooltip anchored to `anchor` after a 420ms live dwell."""
        if text.byte_length() == 0 or self._blocked_by_modal() or self._is_pointer_blocked_by_popup(wid):
            return
        if self.mouse_down_l or self.drag_drop.active:
            return
        if anchor.contains(self.mouse_x, self.mouse_y):
            self._tt_seen_this_frame = True
            if self._tt_hover_id != wid:
                self._tt_hover_id = wid
                self._tt_hover_time = Float32(0.0)
            self._tt_text = text
            self._tt_shortcut = shortcut
            self._tt_anchor = anchor

    def set_item_tooltip(mut self, text: String, shortcut: String = ""):
        """Attaches a deferred hover tooltip (with optional shortcut keycap) to the preceding widget."""
        if self.last_item_id != 0:
            var lr = self.last_item_rect
            self.queue_tooltip_rect(self.last_item_id, lr, text, shortcut)

    def set_studio_theme(mut self, st: StudioTheme):
        """Switches the active Studio v2 design-system theme (syncs reduced-motion preference and
        derives the legacy `UiTheme` colors, so M0 widgets follow the theme). Re-applying the
        current theme is a cheap comparison, not a copy."""
        if st.reduced_motion and self.animator.mode == UI_ANIM_NORMAL:
            self.animator.set_mode(UI_ANIM_REDUCED)
        elif (not st.reduced_motion) and self.animator.mode == UI_ANIM_REDUCED:
            self.animator.set_mode(UI_ANIM_NORMAL)
        if self._ui_theme_synced and self.studio_theme.same_tokens(st):
            return
        self.studio_theme = st.copy()
        self.sync_ui_theme_from_studio()

    def sync_ui_theme_from_studio(mut self):
        """Derives the legacy `UiTheme` colors from `studio_theme` (metrics are left alone)."""
        ref st = self.studio_theme
        self.theme.bg_window = st.l0_canvas
        self.theme.bg_panel = st.l1_shell
        self.theme.bg_header = st.l2_card
        self.theme.bg_widget = st.l3_raised
        self.theme.bg_widget_hover = st.l3_hover
        self.theme.bg_widget_active = mix_rgba8(st.accent_primary, st.l3_hover, 28)
        self.theme.accent = st.accent_primary
        self.theme.accent_dim = mix_rgba8(st.accent_primary, st.l2_card, 50) if st.is_dark else mix_rgba8(st.accent_primary, st.l3_raised, 26)
        self.theme.border = st.border_strong
        self.theme.focus_ring = st.focus_ring
        self.theme.text_primary = st.text_primary
        self.theme.text_muted = st.text_muted
        self.theme.modal_backdrop = st.l4_scrim
        self._ui_theme_synced = True

    def set_anim_mode(mut self, mode: Int):
        """Sets micro-animation mode (`UI_ANIM_NORMAL`, `UI_ANIM_REDUCED`, or `UI_ANIM_INSTANT`)."""
        self.animator.set_mode(mode)

    @always_inline
    def is_animating(self) -> Bool:
        """Returns `True` while any micro-animation spring, toast, or trail requires redraw."""
        return self.animator.is_animating()

    @always_inline
    def show_focus_ring(self, wid: UInt64) -> Bool:
        """CSS `:focus-visible` query: `True` only when `wid` is focused via keyboard/gamepad navigation."""
        return (not self._blocked_by_modal()) and self.focused_id == wid and self.focus_visible

    @always_inline
    def get_focused_id(self) -> UInt64:
        """`FocusableUi` interface for downward `flint.platform.speech.narrate_ui_focus`."""
        return self.focused_id

    @always_inline
    def get_focused_label(self) -> String:
        """`FocusableUi` interface for downward `flint.platform.speech.narrate_ui_focus`."""
        return self.focused_label

    def get_a11y_tree(self) -> A11yTree:
        """`FocusableUi` interface exposing the auto-populated per-frame `A11yTree`."""
        return self.a11y_tree.copy()

    def _emit_a11y_node(
        mut self,
        wid: UInt64,
        role: Int,
        label: String,
        r: RectF,
        value: String = "",
        checked: Bool = False,
        disabled: Bool = False,
    ):
        """Upserts an interactive widget entry into `self.a11y_tree` with role, label, rect, value & focus."""
        if wid == 0:
            return
        var parent_id = self.active_modal_id
        if parent_id == 0 and len(self.box_stack) > 0:
            parent_id = self.box_stack[len(self.box_stack) - 1].id_hash
        var is_focused = (not disabled) and (not self._blocked_by_modal()) and self.focused_id == wid
        self.a11y_tree.upsert(
            wid,
            role,
            label,
            r.x,
            r.y,
            r.w,
            r.h,
            value=value,
            parent_id=parent_id,
            focused=is_focused,
            checked=checked,
            disabled=disabled,
        )

    def set_content_scale(mut self, scale: Float32):
        """Sets DPI `content_scale` multiplier (clamped to `[0.5, 4.0]`) for metrics & clip rects."""
        var s = scale if isfinite(scale) else Float32(1.0)
        self.content_scale = max(Float32(0.5), min(Float32(4.0), s))

    @always_inline
    def dp(self, logical_px: Float32) -> Float32:
        """Scales a logical metric in density-independent pixels by `self.content_scale`."""
        var v = logical_px if isfinite(logical_px) else Float32(0.0)
        return v * self.content_scale

    @always_inline
    def scaled_rect(self, r: RectF) -> RectF:
        """Scales a logical `RectF` by `self.content_scale`."""
        var s = self.content_scale
        return RectF(r.x * s, r.y * s, r.w * s, r.h * s)

    def push_clip_scaled(mut self, r: RectF):
        """Pushes a clip rectangle in uniform logical UI coordinates matching layout & hit-testing."""
        self.draw_list.push_clip_f(r.x, r.y, r.right(), r.bottom())

    # ---- Frame Lifecycle ----

    def begin_frame(
        mut self,
        input: InputState,
        screen_w: Float32 = 1280.0,
        screen_h: Float32 = 720.0,
        dt: Float32 = 1.0 / 60.0,
        input_map: InputMap = InputMap(),
        content_scale: Float32 = 0.0,
    ):
        if isfinite(content_scale) and content_scale > Float32(0.0):
            self.set_content_scale(content_scale)
        var next_sw = max(Float32(1.0), screen_w if isfinite(screen_w) else Float32(1280.0))
        var next_sh = max(Float32(1.0), screen_h if isfinite(screen_h) else Float32(720.0))
        if next_sw != self.screen_w or next_sh != self.screen_h:
            # Re-solve the previous frame's root FlexTree at the new viewport size before clearing
            # so root Flexbox items stay resolved with zero 1-frame resize pop, while detached
            # dock/modal rects (whose bounds depend on DockSpace/centering) re-initialize cleanly.
            var resolved_root = Dict[UInt64, RectF]()
            if len(self.flex.nodes) > 0 and len(self.next_frame_ids) > 0:
                self.flex.nodes[0].style.fixed_w = next_sw
                self.flex.nodes[0].style.fixed_h = next_sh
                self.flex.nodes[0].leaf_w = next_sw
                self.flex.nodes[0].leaf_h = next_sh
                self.flex.solve(RectF(0.0, 0.0, next_sw, next_sh), 0)
                for i in range(len(self.next_frame_ids)):
                    if i < len(self.next_frame_scroll_ids) and self.next_frame_scroll_ids[i] != 0:
                        continue
                    var fi = self.next_frame_flex_idxs[i]
                    if fi >= 0 and fi < len(self.flex.nodes):
                        # Only keep nodes anchored under root 0 (not detached dock/modal trees).
                        var cur = fi
                        var under_root = False
                        var hops = 0
                        while cur >= 0 and cur < len(self.flex.nodes) and hops < 128:
                            if cur == 0:
                                under_root = True
                                break
                            cur = self.flex.nodes[cur].parent
                            hops += 1
                        if under_root:
                            resolved_root[self.next_frame_ids[i]] = self.flex.nodes[fi].rect
            self.cached_rects.clear()
            self.cached_scroll_rects.clear()
            self.cached_scroll_root_w.clear()
            self.cached_rect_epochs.clear()
            for item in resolved_root.items():
                self.cached_rects[item.key] = item.value
                self.cached_rect_epochs[item.key] = self.frame_epoch

        self._in_frame = True
        self.cursor_shape = UI_CURSOR_DEFAULT
        self._cursor_shape_explicit = False
        self.ime_surrounding_updated = False
        self.frame_epoch += 1
        self.font.begin_frame()
        self.font_bold.begin_frame()
        self.font_mono.begin_frame()
        self.draw_list.clear()
        self.flex.clear()
        self.next_frame_ids.clear()
        self.next_frame_flex_idxs.clear()
        self.next_frame_scroll_ids.clear()
        self.dock_flex_root_idxs.clear()
        self.dock_flex_root_rects.clear()
        self.scroll_flex_root_ids.clear()
        self.scroll_flex_root_origins.clear()
        self.box_stack.clear()
        self.id_stack.clear()
        self.scroll_stack.clear()
        self.bg_focusables.clear()
        self.modal_focusables.clear()
        self._focus_rects.clear()
        self.a11y_tree.clear()
        self.modal_depth = 0
        self._modal_id_stack.clear()
        self._modal_start_prim_stack.clear()
        self._modal_slot_stack.clear()
        self._modal_layer_slots.clear()
        self._modal_saved_clips.clear()
        self._modal_overlay_prims.clear()
        self.glass_any_unsettled = False
        self.hovered_id = 0
        self.last_item_id = 0
        self.culled_items_this_frame = 0
        self._ime_widget_seen = False
        self._focused_text_seen = False
        self._text_widget_ids.clear()
        self.hovered_rect = RectF()
        self._dock_splitter_active = False
        self._popup_seen = False
        self._popup_consumed_click = False
        self._popup_consumed_rect = RectF()
        self._tt_seen_this_frame = False
        self._disabled_depth = 0
        self._popup_swallowed_press = False
        self._wheel_consumed = False
        self._wheel_target = self._wheel_target_next
        self._wheel_target_next = 0
        self._wheel_tentative = 0
        self._sweep_text_cache()

        self.screen_w = next_sw
        self.screen_h = next_sh
        if not isfinite(dt):
            self.dt = Float32(1.0 / 60.0)
        else:
            self.dt = max(Float32(1.0e-4), min(Float32(1.0), dt))
        if not isfinite(self.ui_time_sec):
            self.ui_time_sec = Float32(0.0)
        self.ui_time_sec += self.dt
        self.animator.begin_frame(self.dt)
        self.clipboard_out_dirty = False
        self.clipboard_out = ""

        var inv_scale = (
            Float32(1.0) / self.content_scale
            if (isfinite(self.content_scale) and self.content_scale > Float32(0.0))
            else Float32(1.0)
        )
        if input.has_mouse_position:
            if isfinite(input.last_mouse_x):
                self.mouse_x = input.last_mouse_x * inv_scale
            if isfinite(input.last_mouse_y):
                self.mouse_y = input.last_mouse_y * inv_scale
        elif input.last_mouse_x <= POINTER_OUTSIDE:
            # The pointer left the window (`InputState.pointer_left`): nothing stays hovered.
            self.mouse_x = POINTER_OUTSIDE
            self.mouse_y = POINTER_OUTSIDE
        var prev_down = self.mouse_down_l
        self.mouse_down_l = input.mouse_down(0)
        self.mouse_pressed_l = input.mouse_pressed(0) or (self.mouse_down_l and not prev_down)
        # A click whose press and release both land between two frames leaves the button up on
        # both, so the edge alone would lose it; the input's own release flag keeps it.
        self.mouse_released_l = ((not self.mouse_down_l) and prev_down) or input.mouse_released(0)
        self.mouse_delta_x = input.mouse_delta_x() if isfinite(input.mouse_delta_x()) else Float32(0.0)
        self.mouse_delta_y = input.mouse_delta_y() if isfinite(input.mouse_delta_y()) else Float32(0.0)
        self.mouse_wheel = input.mouse_wheel() if isfinite(input.mouse_wheel()) else Float32(0.0)
        self.text_utf8 = input.text_input_utf8

        # A press outside an open popup (and outside the widget that owns it) only dismisses the
        # popup: it is swallowed, so it never also clicks whatever lies underneath.
        if (
            self.mouse_pressed_l
            and self._open_popup_id != 0
            and not self._popup_rect.contains(self.mouse_x, self.mouse_y)
            and not self._popup_owner_rect.contains(self.mouse_x, self.mouse_y)
        ):
            self._open_popup_id = 0
            self._popup_kind = 0
            self.mouse_pressed_l = False
            self._popup_swallowed_press = True

        # Drags start only from the item the press began on, after `UI_DRAG_START_PX` of travel.
        if self.mouse_pressed_l:
            self._press_x = self.mouse_x
            self._press_y = self.mouse_y
            self._drag_pending = DragDropPayload()
        elif not self.mouse_down_l:
            self._drag_pending = DragDropPayload()
        elif self._drag_pending.source_id != 0 and not self.drag_drop.active:
            var ddx = self.mouse_x - self._press_x
            var ddy = self.mouse_y - self._press_y
            if isfinite(ddx) and isfinite(ddy) and ddx * ddx + ddy * ddy >= UI_DRAG_START_PX * UI_DRAG_START_PX:
                self.drag_drop = self._drag_pending
                self.drag_drop.active = True
                self.drag_drop.delivered = False
                self._drag_pending = DragDropPayload()

        self.key_shift = input.key_down(UI_KEY_LEFT_SHIFT) or input.key_down(UI_KEY_RIGHT_SHIFT)
        self.key_ctrl = input.key_down(UI_KEY_LEFT_CTRL) or input.key_down(UI_KEY_RIGHT_CTRL)
        self.key_tab_pressed = input.key_pressed(UI_KEY_TAB)
        self.key_enter_pressed = input.key_pressed(UI_KEY_ENTER)
        self.key_space_pressed = input.key_pressed(UI_KEY_SPACE)
        self.key_esc_pressed = input.key_pressed(UI_KEY_ESCAPE)
        # Editing and navigation keys auto-repeat while held (typematic repeat, `key_pressed_or_repeat`).
        self.key_bs_pressed = input.key_pressed_or_repeat(UI_KEY_BACKSPACE)
        self.key_del_pressed = input.key_pressed_or_repeat(UI_KEY_DELETE)
        self.key_left_pressed = input.key_pressed_or_repeat(UI_KEY_LEFT)
        self.key_right_pressed = input.key_pressed_or_repeat(UI_KEY_RIGHT)
        self.key_up_pressed = input.key_pressed_or_repeat(UI_KEY_UP)
        self.key_down_pressed = input.key_pressed_or_repeat(UI_KEY_DOWN)
        self.key_home_pressed = input.key_pressed(UI_KEY_HOME)
        self.key_end_pressed = input.key_pressed(UI_KEY_END)
        self.key_a_pressed = input.key_pressed(UI_KEY_A)
        self.key_c_pressed = input.key_pressed(UI_KEY_C)
        self.key_v_pressed = input.key_pressed(UI_KEY_V)
        self.key_x_pressed = input.key_pressed(UI_KEY_X)
        self.key_y_pressed = input.key_pressed(UI_KEY_Y)
        self.key_z_pressed = input.key_pressed(UI_KEY_Z)

        self.ime_delete_before = input.ime_delete_before
        self.ime_delete_after = input.ime_delete_after
        if input.ime_commit.byte_length() > 0:
            self.ime_commit = input.ime_commit
            self.ime_active = False
            self.ime_preedit = ""
            self.ime_cursor_cp = 0
            self.ime_sel_len = 0
            self._ime_suppressed = False
        if input.ime_active:
            if self._ime_suppressed:
                if (
                    input.ime_preedit != self._cancelled_ime_preedit
                    or input.ime_cursor_cp != self._cancelled_ime_cursor_cp
                    or input.ime_sel_len != self._cancelled_ime_sel_len
                ):
                    self._ime_suppressed = False
            if not self._ime_suppressed:
                self.ime_active = True
                self.ime_preedit = input.ime_preedit
                self.ime_cursor_cp = input.ime_cursor_cp
                self.ime_sel_len = input.ime_sel_len
        else:
            self._ime_suppressed = False
            if self._prev_input_ime_active:
                self.ime_active = False
                self.ime_preedit = ""
                self.ime_cursor_cp = 0
                self.ime_sel_len = 0
                self.ime_widget_id = 0
                self.ime_widget_name = ""
        self._prev_input_ime_active = input.ime_active

        var p_up = input.gamepad_pressed(0, PAD_UP)
        var p_down = input.gamepad_pressed(0, PAD_DOWN)
        var p_left = input.gamepad_pressed(0, PAD_LEFT)
        var p_right = input.gamepad_pressed(0, PAD_RIGHT)
        # Left analog stick UI navigation & directional hold-repeat
        var lx = input.gamepad_axis(0, PAD_AXIS_LEFT_X)
        var ly = input.gamepad_axis(0, PAD_AXIS_LEFT_Y)
        var stick_thresh = Float32(0.55)
        var hold_x = 0
        if input.gamepad_down(0, PAD_RIGHT) or (isfinite(lx) and lx >= stick_thresh):
            hold_x = 1
        elif input.gamepad_down(0, PAD_LEFT) or (isfinite(lx) and lx <= -stick_thresh):
            hold_x = -1
        var hold_y = 0
        if input.gamepad_down(0, PAD_DOWN) or (isfinite(ly) and ly >= stick_thresh):
            hold_y = 1
        elif input.gamepad_down(0, PAD_UP) or (isfinite(ly) and ly <= -stick_thresh):
            hold_y = -1
        var rep_fire = False
        if hold_x == 0 and hold_y == 0:
            self._pad_nav_hold_x = 0
            self._pad_nav_hold_y = 0
            self._pad_nav_repeat_timer = Float32(0.0)
        elif hold_x != self._pad_nav_hold_x or hold_y != self._pad_nav_hold_y:
            self._pad_nav_hold_x = hold_x
            self._pad_nav_hold_y = hold_y
            self._pad_nav_repeat_timer = Float32(0.38)
            rep_fire = True
        else:
            self._pad_nav_repeat_timer -= self.dt
            if self._pad_nav_repeat_timer <= Float32(0.0):
                self._pad_nav_repeat_timer = Float32(0.11)
                rep_fire = True
        if rep_fire:
            if hold_x > 0:
                p_right = True
            elif hold_x < 0:
                p_left = True
            if hold_y > 0:
                p_down = True
            elif hold_y < 0:
                p_up = True
        var pd_down = p_down or p_right
        var pd_up = p_up or p_left
        self.pad_nav_dx = (Float32(1.0) if p_right else Float32(0.0)) - (Float32(1.0) if p_left else Float32(0.0))
        self.pad_nav_dy = (Float32(1.0) if p_down else Float32(0.0)) - (Float32(1.0) if p_up else Float32(0.0))
        self.pad_nav_next = pd_down
        self.pad_nav_prev = pd_up
        self.pad_confirm = input.gamepad_pressed(0, PAD_A)
        self.pad_cancel = input.gamepad_pressed(0, PAD_B)
        self.pad_sony = input.pad_is_sony() or (input_map.active_device == INPUT_DEV_SONY)
        self.pad_switch = input.pad_is_switch() or (input_map.active_device == INPUT_DEV_SWITCH)
        self.focused_label = ""
        self._focus_labels.clear()
        var eff_pad_layout = self.effective_pad_layout()
        for action in input_map.actions:
            if action.name == "ui_confirm":
                self.pad_confirm = action.pressed
            elif action.name == "ui_cancel":
                self.pad_cancel = action.pressed
        var glyph_cache_hit = (
            self._action_glyph_cache_valid
            and self._cached_input_map_revision == input_map.revision
            and self._cached_input_map_device == input_map.active_device
            and self._cached_pad_layout == eff_pad_layout
            and self._cached_input_map_actions == len(input_map.actions)
            and self._cached_input_map_contexts == len(input_map.contexts)
            and self._cached_input_map_stack == len(input_map.active_stack)
        )
        if glyph_cache_hit:
            self.action_glyph_cache_hits += 1
        else:
            self.action_glyph_cache_misses += 1
            self.action_prompts.clear()
            self.action_glyphs.clear()
            for action in input_map.actions:
                var rg = resolve_button_glyph_from_input_map(input_map, action.name, eff_pad_layout)
                self.action_prompts[action.name] = rg.label
                self.action_glyphs[action.name] = rg^
            for ci in range(len(input_map.contexts)):
                for bi in range(len(input_map.contexts[ci].bindings)):
                    var aname = input_map.contexts[ci].bindings[bi].action_name
                    if aname.byte_length() > 0 and not Bool(self.action_glyphs.get(aname)):
                        var rg_b = resolve_button_glyph_from_input_map(input_map, aname, eff_pad_layout)
                        self.action_prompts[aname] = rg_b.label
                        self.action_glyphs[aname] = rg_b^
            self._action_glyph_cache_valid = True
            self._cached_input_map_revision = input_map.revision
            self._cached_input_map_device = input_map.active_device
            self._cached_pad_layout = eff_pad_layout
            self._cached_input_map_actions = len(input_map.actions)
            self._cached_input_map_contexts = len(input_map.contexts)
            self._cached_input_map_stack = len(input_map.active_stack)
        if pd_down or pd_up or self.pad_confirm or self.pad_cancel:
            self.from_pad = True
        elif input.any_key_pressed() or self.mouse_pressed_l:
            self.from_pad = False

        # CSS `:focus-visible`: show keyboard/gamepad focus ring only after keyboard/pad navigation
        if (
            self.key_tab_pressed
            or self.key_up_pressed
            or self.key_down_pressed
            or self.key_left_pressed
            or self.key_right_pressed
            or pd_down
            or pd_up
        ):
            self.focus_visible = True
        elif self.mouse_pressed_l:
            self.focus_visible = False

        # Push root safe-area / virtual-keyboard usable container box
        var root_rect = self.effective_usable_rect()
        var root_style = FlexStyle.col(gap=4.0, pad=0.0)
        root_style.fixed_w = root_rect.w
        root_style.fixed_h = root_rect.h
        var f_idx = self.flex.add_node(-1, root_style, root_rect.w, root_rect.h)
        self.box_stack.append(_BoxScope(UInt64(1), f_idx, root_rect, root_rect.x, root_rect.y, FLEX_COL, 4.0, 0.0, 0.0, 0.0, 0.0))
        self.id_stack.append(UInt64(0xCBF29CE484222325))

    def effective_pad_layout(self) -> Int:
        """Single canonical controller glyph layout resolution: explicit `pad_layout` override,
        then Nintendo Switch (`pad_switch`), then Sony PlayStation (`pad_sony`), else Xbox."""
        if self.pad_layout >= 0:
            return self.pad_layout
        if self.pad_switch:
            return PAD_LAYOUT_SWITCH
        if self.pad_sony:
            return PAD_LAYOUT_SONY
        return PAD_LAYOUT_XBOX

    def set_focus_label(mut self, wid: UInt64, label: String):
        """Records the accessible label of a focusable widget and updates `focused_label` when focused (#035/#099)."""
        if wid != 0 and label.byte_length() > 0:
            self._focus_labels[wid] = label
            if self.focused_id == wid:
                self.focused_label = label

    def set_safe_area(mut self, insets: SafeAreaInsets):
        """Updates display cutout / notch / home-indicator safe-area insets for root layout & HUD."""
        var c = insets.clamped()
        self.safe_area = c
        self.safe_area_insets = c

    def set_virtual_keyboard(mut self, cfg: VirtualKeyboardConfig):
        """Updates on-screen virtual keyboard state & bottom inset height."""
        self.virtual_keyboard = cfg
        self.virtual_keyboard_visible = cfg.visible
        self.virtual_keyboard_height = (
            max(Float32(0.0), cfg.inset_height_px)
            if (cfg.visible and isfinite(cfg.inset_height_px))
            else Float32(0.0)
        )

    def set_virtual_keyboard(mut self, visible: Bool, height_px: Float32):
        """Updates on-screen virtual keyboard visibility & bottom inset height in logical pixels."""
        var h = max(Float32(0.0), height_px) if (visible and isfinite(height_px)) else Float32(0.0)
        self.virtual_keyboard.visible = visible
        self.virtual_keyboard.inset_height_px = h
        self.virtual_keyboard_visible = visible
        self.virtual_keyboard_height = h

    def safe_viewport_rect(self) -> RectF:
        """Returns the display safe-area `RectF` inside `(screen_w, screen_h)`."""
        var eff = self.safe_area_insets if (not self.safe_area_insets.is_zero()) else self.safe_area
        var u = eff.usable_rect(self.screen_w, self.screen_h)
        return RectF(u[0], u[1], u[2], u[3])

    def effective_usable_rect(self) -> RectF:
        """Returns the usable `RectF` inside `safe_area` minus any visible `virtual_keyboard` inset."""
        var eff = self.safe_area_insets if (not self.safe_area_insets.is_zero()) else self.safe_area
        var r = self.safe_viewport_rect()
        var kb_vis = self.virtual_keyboard_visible or self.virtual_keyboard.visible
        var raw_kb_h = max(
            self.virtual_keyboard_height if isfinite(self.virtual_keyboard_height) else Float32(0.0),
            self.virtual_keyboard.inset_height_px if isfinite(self.virtual_keyboard.inset_height_px) else Float32(0.0),
        )
        if kb_vis and raw_kb_h > Float32(0.0):
            var kb_h = max(Float32(0.0), raw_kb_h - eff.bottom)
            r.h = max(Float32(0.0), r.h - kb_h)
        return r

    def end_frame(mut self):
        # Solve full FlexTree (+ detached DockSpace panel roots; scroll roots already solved in
        # `end_scroll_view` against scroll viewport width + unbounded height) and cache solved RectFs.
        if len(self.flex.nodes) > 0:
            self.flex.solve(self.effective_usable_rect(), 0)
            for d_i in range(len(self.dock_flex_root_idxs)):
                self.flex.solve(self.dock_flex_root_rects[d_i], self.dock_flex_root_idxs[d_i])
            for i in range(len(self.next_frame_ids)):
                var wid = self.next_frame_ids[i]
                var fi = self.next_frame_flex_idxs[i]
                var sid = self.next_frame_scroll_ids[i] if i < len(self.next_frame_scroll_ids) else UInt64(0)
                if fi >= 0 and fi < len(self.flex.nodes):
                    var solved = self.flex.nodes[fi].rect
                    if sid != 0:
                        self.cached_scroll_rects[wid] = solved
                        # Also store screen-space rect in `cached_rects` for hit/layout inspection.
                        var sx = Float32(0.0)
                        var sy = Float32(0.0)
                        for si in range(len(self.scroll_flex_root_ids)):
                            if self.scroll_flex_root_ids[si] == sid:
                                sx = self.scroll_flex_root_origins[si].x
                                sy = self.scroll_flex_root_origins[si].y
                                break
                        self.cached_rects[wid] = RectF(sx + solved.x, sy + solved.y, solved.w, solved.h)
                    else:
                        self.cached_rects[wid] = solved
                    self.cached_rect_epochs[wid] = self.frame_epoch

        # Sync single-context `GlassStage` idle-sleep scheduler with settled spring state
        self.glass_stage.anim_mode = self.animator.mode
        _ = self.glass_stage.sync_activity(self.glass_any_unsettled, False)

        # Frame-epoch GC for unused `cached_rects`, `cached_scroll_rects`, and `state_map` entries
        var sweep_stride = max(UInt64(1), min(UInt64(30), self.gc_stale_frames))
        if self.frame_epoch > self.gc_stale_frames and (self.frame_epoch % sweep_stride) == 0:
            var cutoff = self.frame_epoch - self.gc_stale_frames
            var stale_rects = List[UInt64]()
            for item in self.cached_rect_epochs.items():
                if item.value < cutoff:
                    stale_rects.append(item.key)
            for k in stale_rects:
                try:
                    _ = self.cached_rects.pop(k)
                except:
                    pass
                try:
                    _ = self.cached_scroll_rects.pop(k)
                except:
                    pass
                try:
                    _ = self.cached_scroll_root_w.pop(k)
                except:
                    pass
                try:
                    _ = self.cached_rect_epochs.pop(k)
                except:
                    pass

            var stale_states = List[UInt64]()
            for item in self.state_epochs.items():
                if item.value < cutoff:
                    stale_states.append(item.key)
            for k in stale_states:
                try:
                    _ = self.state_map.pop(k)
                except:
                    pass
                try:
                    _ = self.state_epochs.pop(k)
                except:
                    pass
                try:
                    _ = self._ta_undo_stacks.pop(k)
                except:
                    pass
                try:
                    _ = self._ta_redo_stacks.pop(k)
                except:
                    pass

            var stale_ta = List[UInt64]()
            for item in self._ta_undo_stacks.items():
                var ep = self.state_epochs.get(item.key)
                if (not ep) or ep.value() < cutoff:
                    stale_ta.append(item.key)
            for item in self._ta_redo_stacks.items():
                var ep = self.state_epochs.get(item.key)
                if (not ep) or ep.value() < cutoff:
                    stale_ta.append(item.key)
            for k in stale_ta:
                try:
                    _ = self._ta_undo_stacks.pop(k)
                except:
                    pass
                try:
                    _ = self._ta_redo_stacks.pop(k)
                except:
                    pass

            var stale_rows = List[Int]()
            for item in self.open_tree_row_epochs.items():
                if item.value < cutoff:
                    stale_rows.append(item.key)
            for k in stale_rows:
                try:
                    _ = self.open_tree_rows.pop(k)
                except:
                    pass
                try:
                    _ = self.open_tree_row_epochs.pop(k)
                except:
                    pass

        # Focus navigation (strictly trapped inside modal_focusables whenever a modal was active this frame!)
        var modal_was_open = len(self.modal_focusables) > 0 or self.active_modal_id != 0
        self.had_modal_prev_frame = modal_was_open

        if modal_was_open and len(self.modal_focusables) > 0:
            # Ensure focus cannot remain on any background widget outside the modal
            var in_modal = False
            for i in range(len(self.modal_focusables)):
                if self.modal_focusables[i] == self.focused_id:
                    in_modal = True
                    break
            if not in_modal:
                self.focused_id = self.modal_focusables[0]

        if self.ime_active and self.ime_widget_id != 0 and (not self._ime_widget_seen or self.focused_id != self.ime_widget_id):
            self.cancel_ime()
        if not self._focused_text_seen:
            self.virtual_keyboard.visible = False
            if self._focused_text_id != 0:
                self.virtual_keyboard_visible = False
                self.virtual_keyboard_height = Float32(0.0)

        var tab_next = self.key_tab_pressed and not self.key_shift
        var tab_prev = self.key_tab_pressed and self.key_shift
        var has_pad_2d = self.pad_nav_dx != Float32(0.0) or self.pad_nav_dy != Float32(0.0)
        if has_pad_2d and not self.ime_active:
            var moved_2d = self.focus_move_2d(self.pad_nav_dx, self.pad_nav_dy)
            if moved_2d == 0:
                ref ring = self.modal_focusables if modal_was_open else self.bg_focusables
                var n = len(ring)
                if n > 0:
                    var cur_idx = -1
                    for i in range(n):
                        if ring[i] == self.focused_id:
                            cur_idx = i
                            break
                    var step_fwd = self.pad_nav_next
                    if cur_idx < 0:
                        self.focused_id = ring[0] if step_fwd else ring[n - 1]
                    elif step_fwd:
                        self.focused_id = ring[(cur_idx + 1) % n]
                    else:
                        self.focused_id = ring[(cur_idx - 1 + n) % n]
        elif (tab_next or tab_prev) and not self.ime_active:
            ref ring = self.modal_focusables if modal_was_open else self.bg_focusables
            var n = len(ring)
            if n > 0:
                var cur_idx = -1
                for i in range(n):
                    if ring[i] == self.focused_id:
                        cur_idx = i
                        break
                if cur_idx < 0:
                    self.focused_id = ring[0] if tab_next else ring[n - 1]
                elif tab_next:
                    self.focused_id = ring[(cur_idx + 1) % n]
                else:
                    self.focused_id = ring[(cur_idx - 1 + n) % n]

        if self.mouse_pressed_l and self._focused_text_id != 0 and self.active_id != self._focused_text_id:
            if self.focused_id == self._focused_text_id:
                self.focused_id = 0
            self._focused_text_id = 0
        var prev_focused_text_id = self._focused_text_id
        var resolved_text_id = UInt64(0)
        if self.focused_id != 0:
            for ti in range(len(self._text_widget_ids)):
                if self._text_widget_ids[ti] == self.focused_id:
                    resolved_text_id = self.focused_id
                    break
        if prev_focused_text_id != 0 and resolved_text_id == 0 and self.focused_id == prev_focused_text_id:
            self.focused_id = 0
        if self.focused_id != 0:
            ref active_ring = self.modal_focusables if modal_was_open else self.bg_focusables
            var in_active = False
            for ai in range(len(active_ring)):
                if active_ring[ai] == self.focused_id:
                    in_active = True
                    break
            if not in_active:
                self.focused_id = 0
        self._focused_text_id = resolved_text_id if self.focused_id != 0 else UInt64(0)
        if self.focused_id == 0:
            self.focused_label = ""
        else:
            var fl_opt = self._focus_labels.get(self.focused_id)
            if fl_opt:
                self.focused_label = fl_opt.value()
        _ = self.a11y_tree.set_focus(self.focused_id)

        # Flush deferred modal overlay command list on top of all background widgets (outer before inner!)
        if len(self._modal_layer_slots) > 0:
            for si in range(len(self._modal_layer_slots)):
                for pi in range(len(self._modal_layer_slots[si])):
                    self._modal_overlay_prims.append(self._modal_layer_slots[si][pi])
            self._modal_layer_slots.clear()
            self._modal_slot_stack.clear()
        if len(self._modal_overlay_prims) > 0:
            for mi in range(len(self._modal_overlay_prims)):
                self.draw_list.prims.append(self._modal_overlay_prims[mi])
            self._modal_overlay_prims.clear()

        if not self._popup_seen:
            self._open_popup_id = 0
            self._popup_kind = 0
        if self._open_popup_id != 0 and self._popup_kind != 0:
            self._draw_deferred_popup()

        # Deferred universal hover tooltip (420ms live dwell; silent in UI_ANIM_INSTANT)
        if self._tt_seen_this_frame and not self.mouse_down_l and self._open_popup_id == 0 and not self.drag_drop.active:
            self._tt_hover_time += self.dt
            if self.animator.mode != UI_ANIM_INSTANT and self._tt_hover_time >= Float32(0.42):
                self._draw_deferred_tooltip()
        else:
            self._tt_hover_id = 0
            self._tt_hover_time = Float32(0.0)
            self._tt_text = ""
            self._tt_shortcut = ""

        # Render DragDrop floating badge if dragging
        if self.drag_drop.active:
            if not self.mouse_down_l:
                self.drag_drop = DragDropPayload()
            elif isfinite(self.mouse_x) and isfinite(self.mouse_y):
                var badge_txt = self.drag_drop.kind + ": " + self.drag_drop.str_value
                var bw = max(Float32(90.0), self._measure_text(badge_txt, self.theme.font_size) + Float32(18.0))
                var bh = self.theme.row_height
                var bx = self.mouse_x + Float32(12.0)
                var by = self.mouse_y + Float32(10.0)
                self.draw_list.add_rect_styled(
                    bx, by, bw, bh,
                    self.theme.bg_header,
                    self.theme.accent,
                    self.theme.corner_radius,
                    1.5,
                    1.0,
                    UI_FLAG_BORDER | UI_FLAG_DROP_SHADOW,
                )
                self._draw_text(badge_txt, bx + Float32(8.0), by + Float32(4.0), self.theme.font_size, self.theme.text_primary)

        if not self.mouse_down_l and self.active_id != 0:
            # Keep text_input focused via focused_id while releasing mouse-drag active_id
            self.active_id = 0

        if self.ime_active and self.ime_widget_id != 0 and self.focused_id != self.ime_widget_id:
            self.cancel_ime()
        self.ime_commit = ""
        self.ime_delete_before = 0
        self.ime_delete_after = 0
        self.active_modal_id = 0
        self._in_frame = False

    # ---- Input Capture Barrier & Deferred Popups ----

    def set_keyboard_capture(mut self, active: Bool):
        """Explicitly enables or disables keyboard capture (e.g., keybind rebind listening)."""
        self._keyboard_capture = active

    @always_inline
    def is_in_frame(self) -> Bool:
        return self._in_frame

    def wants_text_input(self) -> Bool:
        """An editable text field holds keyboard focus (after `end_frame`): the window should enable
        the platform IME (`WaylandWindow.set_text_input`) and place it at `text_caret_rect`."""
        return self._focused_text_id != 0 or self.ime_active

    def wants_keyboard(self) -> Bool:
        """Returns `True` when UI captures keyboard input (focused editable text input,
        active IME, open modal dialog, open popup dropdown, or explicit keyboard capture).
        Ignores auto-focused buttons."""
        return (
            self._focused_text_id != 0
            or self.ime_active
            or self.modal_depth > 0
            or self.had_modal_prev_frame
            or self._open_popup_id != 0
            or self._keyboard_capture
        )

    def wants_mouse(self) -> Bool:
        """Returns `True` when UI captures mouse/pointer input."""
        return (
            self.hovered_id != 0
            or self.active_id != 0
            or self.modal_depth > 0
            or self.had_modal_prev_frame
            or self.drag_drop.active
            or self._open_popup_id != 0
            or self._popup_swallowed_press
            or self._dock_splitter_active
        )

    def wants_mouse_at(self, mx: Float32, my: Float32) -> Bool:
        """Frame-boundary-safe mouse capture query using current pointer `(mx, my)`."""
        if (
            self.active_id != 0
            or self.modal_depth > 0
            or self.had_modal_prev_frame
            or self.drag_drop.active
            or self._open_popup_id != 0
            or self._popup_swallowed_press
            or self._dock_splitter_active
        ):
            return True
        if self.hovered_id != 0:
            return self.hovered_rect.contains(mx, my)
        return False

    def _draw_deferred_tooltip(mut self):
        if self._tt_text.byte_length() == 0:
            return
        var reveal = self.animator.drive_reveal(self._tt_hover_id ^ UInt64(0x700171B5), Float32(1.0), Float32(0.0), SpringConfig.snappy())
        if reveal <= Float32(0.02):
            return
        var fsz = self.studio_theme.font_caption
        var tw = self._measure_text_styled(self._tt_text, fsz, UI_FONT_REGULAR)
        var has_sc = self._tt_shortcut.byte_length() > 0
        var sc_w = (self._measure_text_styled(self._tt_shortcut, fsz - Float32(0.5), UI_FONT_MONO) + Float32(12.0)) if has_sc else Float32(0.0)
        var pad_x = Float32(9.0)
        var bw = pad_x * Float32(2.0) + tw + ((Float32(8.0) + sc_w) if has_sc else Float32(0.0))
        var bh = Float32(24.0)
        var tx = self._tt_anchor.x + (self._tt_anchor.w - bw) * Float32(0.5)
        tx = max(Float32(6.0), min(self.screen_w - bw - Float32(6.0), tx))
        var ty = self._tt_anchor.bottom() + Float32(6.0)
        if ty + bh > self.screen_h - Float32(6.0):
            ty = max(Float32(6.0), self._tt_anchor.y - bh - Float32(6.0))
        ty += (Float32(1.0) - reveal) * Float32(3.0)
        self.draw_list.add_ambient_shadow(tx, ty, bw, bh, RADIUS_SM, Float32(12.0), Int(Float32(130.0) * reveal), Float32(2.0))
        self.draw_list.add_glass_panel(
            tx, ty, bw, bh,
            rgba8_scale_alpha(self.studio_theme.l4_overlay, reveal),
            RADIUS_SM, Float32(3.5), Float32(1.0),
            rgba8_scale_alpha(self.studio_theme.border_strong, reveal),
            True, False,
        )
        var tt_txt = self._tt_text
        var tt_sc = self._tt_shortcut
        var txt_r = RectF(tx + pad_x, ty, tw, bh)
        self.draw_text_in_rect(txt_r, tt_txt, fsz, rgba8_scale_alpha(self.studio_theme.text_primary, reveal), UI_ALIGN_LEFT, UI_FONT_REGULAR)
        if has_sc:
            _ = self.kbd_pill(tt_sc, tx + pad_x + tw + Float32(8.0), ty + Float32(3.0), Float32(18.0), reveal)

    def _draw_deferred_popup(mut self):
        var r = self._popup_rect
        if r.w <= Float32(0.0) or r.h <= Float32(0.0):
            return
        if self.dock_style_v2:
            var rev = self.animator.drive_reveal(self._open_popup_id ^ UInt64(0xB0B0B111), Float32(1.0), Float32(0.0), SpringConfig.snappy())
            var dy = (Float32(1.0) - rev) * Float32(-4.0)
            var pr = RectF(r.x, r.y + dy, r.w, r.h)
            self.draw_list.add_ambient_shadow(pr.x, pr.y, pr.w, pr.h, RADIUS_MD, Float32(14.0), Int(Float32(150.0) * rev), Float32(3.0))
            self.draw_list.add_glass_panel(
                pr.x, pr.y, pr.w, pr.h,
                rgba8_scale_alpha(self.studio_theme.l4_overlay, rev),
                RADIUS_MD, Float32(4.0), Float32(1.0),
                rgba8_scale_alpha(self.studio_theme.border_strong, rev),
                True, False,
            )
            if self._popup_kind == 1:
                var row_h = self.studio_theme.row_height
                for i in range(len(self._popup_combo_items)):
                    var iy = pr.y + Float32(3.0) + Float32(i) * row_h
                    var ir = RectF(pr.x + Float32(3.0), iy, max(Float32(1.0), pr.w - Float32(6.0)), row_h)
                    var is_sel = i == self._popup_combo_sel
                    if is_sel:
                        self.draw_list.add_rect(ir.x, ir.y, ir.w, ir.h, rgba8_scale_alpha(self.studio_theme.accent_soft, rev), RADIUS_XS)
                    elif i == self._popup_combo_hover:
                        self.draw_list.add_rect(ir.x, ir.y, ir.w, ir.h, rgba8_scale_alpha(self.studio_theme.l3_hover, rev), RADIUS_XS)
                    if is_sel:
                        draw_studio_icon(
                            self.draw_list, ICON_CHECK,
                            ir.x + Float32(6.0), ir.center_y() - Float32(5.5), Float32(11.0),
                            rgba8_scale_alpha(self.studio_theme.accent_primary, rev), Float32(1.4),
                        )
                    var item_txt = self._popup_combo_items[i]
                    var lbl_r = RectF(ir.x + Float32(22.0), ir.y, max(Float32(10.0), ir.w - Float32(26.0)), ir.h)
                    self.draw_text_in_rect(
                        lbl_r, item_txt, self.studio_theme.font_body,
                        rgba8_scale_alpha(self.studio_theme.text_primary if is_sel else self.studio_theme.text_secondary, rev),
                        UI_ALIGN_LEFT, UI_FONT_BOLD if is_sel else UI_FONT_REGULAR, Float32(0.0), True,
                    )
            elif self._popup_kind == 2:
                var row_h = self.studio_theme.row_height
                var pad = Float32(8.0)
                var bar_w = max(Float32(12.0), pr.w - pad * Float32(2.0))
                var ch_cols = Array[UInt32, 3](fill=0)
                ch_cols[0] = self.studio_theme.axis_x
                ch_cols[1] = self.studio_theme.axis_y
                ch_cols[2] = self.studio_theme.axis_z
                var ch_vals = Array[Float32, 3](fill=0.0)
                ch_vals[0] = max(Float32(0.0), min(Float32(1.0), self._popup_color.x))
                ch_vals[1] = max(Float32(0.0), min(Float32(1.0), self._popup_color.y))
                ch_vals[2] = max(Float32(0.0), min(Float32(1.0), self._popup_color.z))
                var ch_lbls = [String("R"), String("G"), String("B")]
                for c in range(3):
                    var by = pr.y + pad + Float32(c) * row_h + Float32(2.0)
                    var bh = max(Float32(8.0), row_h - Float32(6.0))
                    self.draw_list.add_recessed_well(pr.x + pad, by, bar_w, bh, self.studio_theme.l0_canvas, self.studio_theme.border_control, RADIUS_XS)
                    var fw = max(Float32(2.0), (bar_w - Float32(2.0)) * ch_vals[c])
                    self.draw_list.add_rect(pr.x + pad + Float32(1.0), by + Float32(1.0), fw, max(Float32(2.0), bh - Float32(2.0)), rgba8_scale_alpha(ch_cols[c], Float32(0.85) * rev), RADIUS_XS - Float32(1.0))
                    var br = RectF(pr.x + pad, by, bar_w, bh)
                    self.draw_text_in_rect(br, ch_lbls[c], self.studio_theme.font_caption, rgba8_scale_alpha(self.studio_theme.text_primary, rev), UI_ALIGN_LEFT, UI_FONT_BOLD, Float32(6.0))
                    self.draw_text_in_rect(br, format_float2(ch_vals[c]), self.studio_theme.font_mono, rgba8_scale_alpha(self.studio_theme.text_primary, rev), UI_ALIGN_RIGHT, UI_FONT_MONO, Float32(6.0))
            return

        self.draw_list.add_rect_styled(
            r.x, r.y, r.w, r.h,
            self.theme.bg_panel,
            self.theme.accent,
            self.theme.corner_radius,
            1.5,
            1.0,
            UI_FLAG_BORDER | UI_FLAG_DROP_SHADOW,
        )
        if self._popup_kind == 1:
            var row_h = self.theme.row_height
            for i in range(len(self._popup_combo_items)):
                var iy = r.y + Float32(2.0) + Float32(i) * row_h
                var ir = RectF(r.x + Float32(2.0), iy, max(Float32(1.0), r.w - Float32(4.0)), row_h)
                if i == self._popup_combo_sel:
                    self.draw_list.add_rect(ir.x, ir.y, ir.w, ir.h, self.theme.accent_dim, 2.0)
                elif i == self._popup_combo_hover:
                    self.draw_list.add_rect(ir.x, ir.y, ir.w, ir.h, self.theme.bg_widget_hover, 2.0)
                var item_txt = self._popup_combo_items[i]
                self._draw_text(
                    item_txt,
                    ir.x + Float32(6.0),
                    ir.y + Float32(3.0),
                    self.theme.font_size * Float32(0.92),
                    self.theme.text_primary,
                )
        elif self._popup_kind == 2:
            var row_h = self.theme.row_height
            var pad = Float32(6.0)
            var bar_w = max(Float32(12.0), r.w - pad * Float32(2.0))
            var ch_cols = Array[UInt32, 3](fill=0)
            ch_cols[0] = pack_rgba8(224, 82, 82, 255)
            ch_cols[1] = pack_rgba8(92, 198, 108, 255)
            ch_cols[2] = pack_rgba8(78, 148, 240, 255)
            var ch_vals = Array[Float32, 3](fill=0.0)
            ch_vals[0] = max(Float32(0.0), min(Float32(1.0), self._popup_color.x))
            ch_vals[1] = max(Float32(0.0), min(Float32(1.0), self._popup_color.y))
            ch_vals[2] = max(Float32(0.0), min(Float32(1.0), self._popup_color.z))
            for c in range(3):
                var by = r.y + pad + Float32(c) * row_h + Float32(2.0)
                var bh = max(Float32(6.0), row_h - Float32(6.0))
                self.draw_list.add_rect(r.x + pad, by, bar_w, bh, self.theme.bg_widget, 3.0, 1.0, self.theme.border)
                var fw = max(Float32(2.0), bar_w * ch_vals[c])
                self.draw_list.add_rect(r.x + pad, by, fw, bh, ch_cols[c], 3.0)

    # ---- Internal Layout & State Helpers ----

    @always_inline
    def _current_seed(self) -> UInt64:
        return self.id_stack[len(self.id_stack) - 1] if len(self.id_stack) > 0 else UInt64(0xCBF29CE484222325)

    @always_inline
    def widget_id(self, name: String) -> UInt64:
        return hash_ui_id(self._current_seed(), name)

    @always_inline
    def _blocked_by_modal(self) -> Bool:
        return (self.had_modal_prev_frame or self.pointer_blocked) and self.modal_depth == 0

    @always_inline
    def _pointer_in_scroll_clip(self) -> Bool:
        for i in range(len(self.scroll_stack)):
            if not self.scroll_stack[i].view_rect.contains(self.mouse_x, self.mouse_y):
                return False
        return True

    @always_inline
    def _clip_hovered_rect(self, r: RectF) -> RectF:
        var out = r
        for i in range(len(self.scroll_stack)):
            var vr = self.scroll_stack[i].view_rect
            var x0 = max(out.x, vr.x)
            var y0 = max(out.y, vr.y)
            var x1 = min(out.right(), vr.right())
            var y1 = min(out.bottom(), vr.bottom())
            out = RectF(x0, y0, max(Float32(0.0), x1 - x0), max(Float32(0.0), y1 - y0))
        return out

    @always_inline
    def _is_pointer_blocked_by_popup(self, wid: UInt64 = 0) -> Bool:
        if not self._pointer_in_scroll_clip():
            return True
        if (
            self._open_popup_id != 0
            and self._open_popup_id != wid
            and self._popup_rect.contains(self.mouse_x, self.mouse_y)
        ):
            return True
        if self._popup_consumed_click and self._popup_consumed_rect.contains(self.mouse_x, self.mouse_y):
            return True
        return False

    def _set_focused(mut self, wid: UInt64):
        if self.ime_active and self.ime_widget_id != 0 and self.ime_widget_id != wid:
            self.cancel_ime()
        self.focused_id = wid
        if wid == 0:
            self.focused_label = ""
        else:
            var fl_opt = self._focus_labels.get(wid)
            if fl_opt:
                self.focused_label = fl_opt.value()
        _ = self.a11y_tree.set_focus(wid)

    def _register_focusable(mut self, wid: UInt64, allow_auto_focus: Bool = True):
        if wid == self.ime_widget_id:
            self._ime_widget_seen = True
        if self.modal_depth > 0:
            self.modal_focusables.append(wid)
        else:
            self.bg_focusables.append(wid)
        if wid != 0 and self.last_item_id == wid and (self.last_item_rect.w > Float32(0.0) or self.last_item_rect.h > Float32(0.0)):
            self._focus_rects[wid] = self.last_item_rect
        if allow_auto_focus and self.focused_id == 0 and not self._blocked_by_modal():
            self.focused_id = wid

    def register_focusable_rect(mut self, wid: UInt64, rect: RectF, allow_auto_focus: Bool = True):
        """Registers a focusable widget ID together with its screen-space rect for 2D gamepad navigation."""
        self._register_focusable(wid, allow_auto_focus=allow_auto_focus)
        self._focus_rects[wid] = rect
        self.cached_rects[wid] = rect
        self.cached_rect_epochs[wid] = self.frame_epoch

    def focus_rect_of(self, wid: UInt64) -> Optional[RectF]:
        """Returns the registered focusable screen-space rect for `wid`, falling back to `cached_rects`."""
        var fr = self._focus_rects.get(wid)
        if fr:
            return fr.value()
        return self.cached_rects.get(wid)

    def focus_move_2d(mut self, dx: Float32, dy: Float32) -> UInt64:
        """Moves keyboard/gamepad focus to the best 2D spatial neighbor along `(dx, dy)`.

        Uses a cone-weighted forward + perpendicular score (`proj + 2.5 * |perp|`) over all
        active focusable rects in the requested half-plane. Returns the newly focused widget ID,
        or `0` if no spatial candidate exists in that direction.
        """
        var mag2 = dx * dx + dy * dy
        if not isfinite(mag2) or mag2 <= Float32(1.0e-6):
            return UInt64(0)
        var inv_mag = Float32(1.0) / sqrt(mag2)
        var ux = dx * inv_mag
        var uy = dy * inv_mag

        var modal_open = len(self.modal_focusables) > 0 or self.active_modal_id != 0
        ref ring = self.modal_focusables if modal_open else self.bg_focusables
        var n = len(ring)
        if n == 0:
            return UInt64(0)

        var in_ring = False
        for i in range(n):
            if ring[i] == self.focused_id:
                in_ring = True
                break
        var cur_opt = self.focus_rect_of(self.focused_id) if in_ring else Optional[RectF](None)
        if not in_ring or not cur_opt:
            self._set_focused(ring[0])
            self.focus_visible = True
            return self.focused_id
        var cur_r = cur_opt.value()
        var cx = cur_r.x + cur_r.w * Float32(0.5)
        var cy = cur_r.y + cur_r.h * Float32(0.5)

        var best_id = UInt64(0)
        var best_score = Float32(1.0e30)
        for i in range(n):
            var cand_id = ring[i]
            if cand_id == self.focused_id:
                continue
            var r_opt = self.focus_rect_of(cand_id)
            if not r_opt:
                continue
            var cr = r_opt.value()
            var tx = cr.x + cr.w * Float32(0.5)
            var ty = cr.y + cr.h * Float32(0.5)
            var vx = tx - cx
            var vy = ty - cy
            var proj = vx * ux + vy * uy
            if proj <= Float32(1.0):
                continue
            var perp = abs(vx * (-uy) + vy * ux)
            var score = proj + perp * Float32(2.5)
            if score < best_score:
                best_score = score
                best_id = cand_id

        if best_id != 0:
            self._set_focused(best_id)
            self.focus_visible = True
        return best_id

    def _get_state(mut self, wid: UInt64) -> RetainedWidgetState:
        self.state_epochs[wid] = self.frame_epoch
        var found = self.state_map.get(wid)
        if found:
            return found.value()
        var fresh = RetainedWidgetState()
        self.state_map[wid] = fresh
        return fresh

    def _measure_text_styled(self, text: String, size_px: Float32, font_style: Int = UI_FONT_REGULAR) -> Float32:
        if font_style == UI_FONT_BOLD and self.font_bold.valid and self.font_bold_slot >= 0:
            if self.font_bold.has_source or len(self.font_bold.fallbacks) > 0:
                return self.font_bold.measure_shaped(text, size_px)
            return self.font_bold.measure(text, size_px)
        if font_style == UI_FONT_MONO and self.font_mono.valid and self.font_mono_slot >= 0:
            if self.font_mono.has_source or len(self.font_mono.fallbacks) > 0:
                return self.font_mono.measure_shaped(text, size_px)
            return self.font_mono.measure(text, size_px)
        # Read-only path (no text-cache update): same deterministic width `_measure_text` caches.
        if self.font.valid:
            if text.byte_length() == 0:
                return 0.0
            if self._uses_shaping():
                return self.font.measure_shaped(text, size_px)
            return self.font.measure(text, size_px)
        return Float32(len(decode_utf8(text))) * size_px * Float32(0.56)

    # ---- Text measure/shape cache ----
    #
    # Widgets measure a string and then draw it, many times per frame, and mostly the same
    # strings every frame. Each `(text, px)` is shaped once and kept while it keeps being used
    # (entries idle for two frames are swept); a change of font clears the cache. Shaping is
    # deterministic in `(font, text, px)`, so cached results equal fresh ones.

    @always_inline
    def _uses_shaping(self) -> Bool:
        return self.font.valid and (self.font.has_source or len(self.font.fallbacks) > 0)

    def _text_font_key(self) -> UInt64:
        var h = self.font._shaper_fingerprint()
        h = (h ^ UInt64(self.font.atlas_width)) * UInt64(0x100000001B3)
        h = (h ^ UInt64(len(self.font.glyphs) if self.font.baked_count == 0 else self.font.baked_count)) * UInt64(0x100000001B3)
        if isfinite(self.font.line_height):
            h = (h ^ UInt64(Int(self.font.line_height * Float32(64.0)))) * UInt64(0x100000001B3)
        if isfinite(self.font.ascent):
            h = (h ^ UInt64(Int(self.font.ascent * Float32(64.0)))) * UInt64(0x100000001B3)
        return h

    def _sync_text_cache(mut self):
        self.font.sync_shaper()
        var fk = self._text_font_key()
        if fk != self._tc_font_key:
            self._tc_index.clear()
            self._tc_entries.clear()
            self._tc_font_key = fk

    def _sweep_text_cache(mut self):
        """Drops entries unused for two frames (compacting at most every 30 frames)."""
        if len(self._tc_entries) == 0:
            return
        if len(self._tc_entries) < 4096 and (self.frame_epoch % 30) != 0:
            return
        var cutoff = self.frame_epoch - min(self.frame_epoch, UInt64(2))
        var kept = List[_TextCacheEntry](capacity=len(self._tc_entries))
        var index = Dict[UInt64, Int]()
        for i in range(len(self._tc_entries)):
            if self._tc_entries[i].epoch >= cutoff:
                index[Self._text_key(self._tc_entries[i].text, self._tc_entries[i].px)] = len(kept)
                kept.append(self._tc_entries[i].copy())
        self._tc_entries = kept^
        self._tc_index = index^

    @staticmethod
    @always_inline
    def _text_key(text: String, px: Float32) -> UInt64:
        var pk = UInt64(Int(px * Float32(4096.0))) if isfinite(px) else UInt64(0x7FF)
        return hash_ui_id(pk * UInt64(0x9E3779B97F4A7C15) + UInt64(0x51ED), text)

    def _text_entry(mut self, text: String, size_px: Float32) -> Int:
        """Index of the cache entry for `(text, size_px)` with its width (and, for a shaping font,
        its shaped glyphs) filled in, or -1 on a hash collision (the caller then computes directly)."""
        self._sync_text_cache()
        var key = Self._text_key(text, size_px)
        var idx: Int
        var found = self._tc_index.get(key)
        if found:
            idx = found.value()
            if idx < 0 or idx >= len(self._tc_entries) or self._tc_entries[idx].px != size_px or self._tc_entries[idx].text != text:
                return -1
            self.text_cache_hits += 1
        else:
            idx = len(self._tc_entries)
            self._tc_entries.append(_TextCacheEntry(text, size_px, self.frame_epoch))
            self._tc_index[key] = idx
            self.text_cache_misses += 1
        self._tc_entries[idx].epoch = self.frame_epoch
        if self._uses_shaping():
            if not self._tc_entries[idx].has_glyphs:
                var shaped = self.font.shape_text(text, size_px, BIDI_AUTO)
                var total: Float32 = 0.0
                for sg in shaped:
                    total += sg.x_advance
                self._tc_entries[idx].glyphs = shaped^
                self._tc_entries[idx].has_glyphs = True
                self._tc_entries[idx].width = total
                self._tc_entries[idx].has_width = True
        elif not self._tc_entries[idx].has_width:
            self._tc_entries[idx].width = self.font.measure(text, size_px)
            self._tc_entries[idx].has_width = True
        return idx

    def _measure_text(mut self, text: String, size_px: Float32) -> Float32:
        if self.font.valid:
            if text.byte_length() == 0:
                return 0.0
            var idx = self._text_entry(text, size_px)
            if idx >= 0:
                return self._tc_entries[idx].width
            if self._uses_shaping():
                return self.font.measure_shaped(text, size_px)
            return self.font.measure(text, size_px)
        return Float32(len(decode_utf8(text))) * size_px * Float32(0.56)

    @always_inline
    def _cap_ratio_for(self, font_style: Int = UI_FONT_REGULAR) -> Float32:
        if font_style == UI_FONT_BOLD and self.font_bold.valid and self.font_bold.bake_px > Float32(0.0) and self.font_bold.cap_height > Float32(0.0):
            return max(Float32(0.62), min(Float32(0.80), self.font_bold.cap_height / self.font_bold.bake_px))
        if font_style == UI_FONT_MONO and self.font_mono.valid and self.font_mono.bake_px > Float32(0.0) and self.font_mono.cap_height > Float32(0.0):
            return max(Float32(0.62), min(Float32(0.80), self.font_mono.cap_height / self.font_mono.bake_px))
        if self.font.valid and self.font.bake_px > Float32(0.0) and self.font.cap_height > Float32(0.0):
            return max(Float32(0.62), min(Float32(0.80), self.font.cap_height / self.font.bake_px))
        return Float32(0.72)

    @always_inline
    def _optical_baseline(self, rect_center_y: Float32, size_px: Float32, font_style: Int = UI_FONT_REGULAR) -> Float32:
        """Computes optically centered text baseline from the active face's true cap-height."""
        return rect_center_y + self._cap_ratio_for(font_style) * size_px * Float32(0.5)

    @staticmethod
    def _emit_shaped_glyphs(
        mut draw_list: UiDrawList,
        font_slot: Int,
        mut font: SdfFont,
        shaped: List[ShapedGlyph],
        x: Float32,
        baseline: Float32,
        size_px: Float32,
        color: UInt32,
    ):
        var scale = size_px / (font.bake_px if font.bake_px > 0.0 else Float32(1.0))
        var sdf_to_screen = font.spread * scale / Float32(127.0)
        var aw = Float32(font.atlas_width if font.atlas_width > 0 else 1)
        var ah = Float32(font.atlas_height if font.atlas_height > 0 else 1)
        var c = draw_list.current_clip()
        var clip0 = UInt32(c[0]) | (UInt32(c[1]) << 16)
        var clip1 = UInt32(c[2]) | (UInt32(c[3]) << 16)
        var flags: UInt32 = (UInt32(1 << 6) if font.channels >= 3 else UInt32(0)) | (UInt32(1 << 7) if font.channels >= 4 else UInt32(0))
        var hdr: UInt32 = (PRIM_GLYPH & 0xF) | (UInt32(font_slot & 0xFFF) << 4) | (flags << 16)
        var pen = x
        for sg in shaped:
            var g_idx = font.ensure_glyph_id(sg.glyph_id, sg.font_index, sg.codepoint)
            if g_idx < 0:
                g_idx = font.glyph_for(sg.codepoint)
            if g_idx >= 0 and g_idx < len(font.glyphs):
                ref g = font.glyphs[g_idx]
                if g.w > 0 and g.h > 0:
                    var gx0 = pen + g.xoff * scale + sg.x_offset
                    var gy0 = baseline + g.yoff * scale - sg.y_offset
                    var gx1 = gx0 + Float32(g.w) * scale
                    var gy1 = gy0 + Float32(g.h) * scale
                    var u0 = Float32(g.x) / aw
                    var v0 = Float32(g.y) / ah
                    var u1 = Float32(g.x + g.w) / aw
                    var v1 = Float32(g.y + g.h) / ah
                    draw_list.prims.append(GpuUiPrim(
                        gx0, gy0, gx1, gy1,
                        u0, v0, u1, v1,
                        clip0, clip1,
                        color, 0,
                        sdf_to_screen, 0.0, 0.0, hdr,
                    ))
            pen += sg.x_advance

    def _draw_text_at_baseline(
        mut self,
        text: String,
        x: Float32,
        baseline: Float32,
        size_px: Float32,
        color: UInt32,
        font_style: Int = UI_FONT_REGULAR,
    ):
        if font_style == UI_FONT_BOLD and self.font_bold.valid and self.font_bold_slot >= 0:
            if self.font_bold.has_source or len(self.font_bold.fallbacks) > 0:
                var shaped = self.font_bold.shape_text(text, size_px, BIDI_AUTO)
                Self._emit_shaped_glyphs(self.draw_list, self.font_bold_slot, self.font_bold, shaped, x, baseline, size_px, color)
            else:
                self.draw_list.add_text_mut(self.font_bold_slot, self.font_bold, text, x, baseline, size_px, color)
            return
        if font_style == UI_FONT_MONO and self.font_mono.valid and self.font_mono_slot >= 0:
            if self.font_mono.has_source or len(self.font_mono.fallbacks) > 0:
                var shaped = self.font_mono.shape_text(text, size_px, BIDI_AUTO)
                Self._emit_shaped_glyphs(self.draw_list, self.font_mono_slot, self.font_mono, shaped, x, baseline, size_px, color)
            else:
                self.draw_list.add_text_mut(self.font_mono_slot, self.font_mono, text, x, baseline, size_px, color)
            return
        if self.font.valid:
            if self.font.has_source or len(self.font.fallbacks) > 0:
                if text.byte_length() == 0:
                    return
                var idx = self._text_entry(text, size_px)
                if idx >= 0:
                    Self._emit_shaped_glyphs(self.draw_list, self.font_slot, self.font, self._tc_entries[idx].glyphs, x, baseline, size_px, color)
                else:
                    var shaped = self.font.shape_text(text, size_px, BIDI_AUTO)
                    Self._emit_shaped_glyphs(self.draw_list, self.font_slot, self.font, shaped, x, baseline, size_px, color)
            else:
                self.draw_list.add_text_mut(self.font_slot, self.font, text, x, baseline, size_px, color)
        else:
            var n_cp = len(decode_utf8(text))
            if n_cp > 0:
                var adv = size_px * Float32(0.55)
                var top_y = baseline - size_px * Float32(0.72)
                self.draw_list.add_rect(x, top_y, Float32(n_cp) * adv, size_px * Float32(0.64), color & UInt32(0x66FFFFFF), 2.0)

    def _draw_text(mut self, text: String, x: Float32, y: Float32, size_px: Float32, color: UInt32):
        var baseline = y + size_px * Float32(0.82)
        self._draw_text_at_baseline(text, x, baseline, size_px, color, UI_FONT_REGULAR)

    def _draw_text_bold(mut self, text: String, x: Float32, y: Float32, size_px: Float32, color: UInt32):
        var baseline = y + size_px * Float32(0.82)
        self._draw_text_at_baseline(text, x, baseline, size_px, color, UI_FONT_BOLD)

    def _draw_text_mono(mut self, text: String, x: Float32, y: Float32, size_px: Float32, color: UInt32):
        var baseline = y + size_px * Float32(0.82)
        self._draw_text_at_baseline(text, x, baseline, size_px, color, UI_FONT_MONO)

    def draw_text_in_rect(
        mut self,
        r: RectF,
        text: String,
        size_px: Float32,
        color: UInt32,
        align_x: Int = UI_ALIGN_LEFT,
        font_style: Int = UI_FONT_REGULAR,
        pad_x: Float32 = 0.0,
        truncate: Bool = False,
        middle_ellipsis: Bool = False,
    ):
        """Renders optically cap-height-centered text inside `r` with optional alignment and pixel-accurate ellipsis."""
        var avail_w = max(Float32(0.0), r.w - pad_x * Float32(2.0))
        var disp = text
        if truncate and avail_w > Float32(0.0):
            if middle_ellipsis:
                disp = self.truncate_middle_ellipsis(text, avail_w, size_px, font_style)
            else:
                disp = self._truncate_text_ellipsis_styled(text, avail_w, size_px, font_style)
        var tw = self._measure_text_styled(disp, size_px, font_style)
        var tx: Float32
        if align_x == UI_ALIGN_CENTER:
            tx = r.x + pad_x + max(Float32(0.0), (avail_w - tw) * Float32(0.5))
        elif align_x == UI_ALIGN_RIGHT:
            tx = r.right() - pad_x - tw
        else:
            tx = r.x + pad_x
        var baseline = self._optical_baseline(r.center_y(), size_px, font_style)
        self._draw_text_at_baseline(disp, tx, baseline, size_px, color, font_style)

    def _truncate_text_ellipsis_styled(
        self,
        text: String,
        max_w: Float32,
        size_px: Float32,
        font_style: Int = UI_FONT_REGULAR,
    ) -> String:
        if not isfinite(max_w) or max_w <= Float32(0.0):
            return ""
        if self._measure_text_styled(text, size_px, font_style) <= max_w:
            return text
        var dots = String("...")
        var dots_w = self._measure_text_styled(dots, size_px, font_style)
        if dots_w >= max_w:
            return dots
        var codes = decode_utf8(text)
        var n = len(codes)
        var lo = 0
        var hi = n
        while lo < hi:
            var mid = (lo + hi + 1) // 2
            var sub = List[Int](capacity=mid)
            for i in range(mid):
                sub.append(codes[i])
            if self._measure_text_styled(encode_utf8(sub) + dots, size_px, font_style) <= max_w:
                lo = mid
            else:
                hi = mid - 1
        var out = List[Int](capacity=lo)
        for i in range(lo):
            out.append(codes[i])
        return encode_utf8(out) + dots

    def truncate_middle_ellipsis(
        self,
        text: String,
        max_w: Float32,
        size_px: Float32,
        font_style: Int = UI_FONT_REGULAR,
    ) -> String:
        """Preserves both leading prefix and trailing identifier suffix (`Botanical_...Canopy`)."""
        if not isfinite(max_w) or max_w <= Float32(0.0):
            return ""
        if self._measure_text_styled(text, size_px, font_style) <= max_w:
            return text
        var codes = decode_utf8(text)
        var n = len(codes)
        if n <= 8:
            return self._truncate_text_ellipsis_styled(text, max_w, size_px, font_style)
        var dots = String("...")
        var dots_w = self._measure_text_styled(dots, size_px, font_style)
        if dots_w >= max_w:
            return dots
        var tail_n = min(7, max(4, n // 3))
        var tail_str = encode_utf8(codes, n - tail_n, n)
        var tail_w = self._measure_text_styled(dots + tail_str, size_px, font_style)
        if tail_w >= max_w:
            return self._truncate_text_ellipsis_styled(text, max_w, size_px, font_style)
        var lo = 1
        var hi = max(1, n - tail_n - 1)
        while lo < hi:
            var mid = (lo + hi + 1) // 2
            var cand = encode_utf8(codes, 0, mid) + dots + tail_str
            if self._measure_text_styled(cand, size_px, font_style) <= max_w:
                lo = mid
            else:
                hi = mid - 1
        return encode_utf8(codes, 0, lo) + dots + tail_str

    def _alloc_item_rect(mut self, wid: UInt64, pref_w: Float32, pref_h: Float32, grow: Float32 = 0.0) -> RectF:
        var safe_pw = max(Float32(0.0), pref_w) if isfinite(pref_w) else Float32(0.0)
        var safe_ph = max(Float32(0.0), pref_h) if isfinite(pref_h) else Float32(0.0)
        var safe_grow = max(Float32(0.0), grow) if isfinite(grow) else Float32(0.0)
        var top_i = len(self.box_stack) - 1
        var parent_flex = self.box_stack[top_i].flex_idx
        var st = FlexStyle()
        st.fixed_w = safe_pw
        st.fixed_h = safe_ph
        st.grow = safe_grow
        var f_idx = self.flex.add_node(parent_flex, st, safe_pw, safe_ph)
        var in_scroll = len(self.scroll_stack) > 0
        var scroll_flex = in_scroll and self.scroll_stack[len(self.scroll_stack) - 1].flex_idx >= 0
        var active_scroll_id = self.scroll_stack[len(self.scroll_stack) - 1].id_hash if scroll_flex else UInt64(0)
        if wid != 0 and (not in_scroll or scroll_flex):
            self.next_frame_ids.append(wid)
            self.next_frame_flex_idxs.append(f_idx)
            self.next_frame_scroll_ids.append(active_scroll_id)

        var scope = self.box_stack[top_i]
        var r = RectF()
        var used_flex = False
        if wid != 0 and scroll_flex:
            var sc = self.scroll_stack[len(self.scroll_stack) - 1]
            var prev_rw = self.cached_scroll_root_w.get(active_scroll_id)
            var width_ok = Bool(prev_rw) and abs(prev_rw.value() - sc.root_w) <= Float32(0.5)
            var sc_cached = self.cached_scroll_rects.get(wid)
            if width_ok and sc_cached:
                var cr = sc_cached.value()
                var lx = cr.x if isfinite(cr.x) else Float32(0.0)
                var ly = cr.y if isfinite(cr.y) else Float32(0.0)
                var lw = max(Float32(0.0), cr.w) if isfinite(cr.w) else Float32(0.0)
                var lh = max(Float32(0.0), cr.h) if isfinite(cr.h) else Float32(0.0)
                var rx = sc.view_rect.x + lx
                var ry = sc.view_rect.y - sc.scroll_y + ly
                if scope.direction == FLEX_COL:
                    var indent_x = max(Float32(0.0), scope.cursor_x - (scope.rect.x + scope.pad_r))
                    if indent_x > Float32(0.5):
                        rx += indent_x
                        lw = max(Float32(0.0), lw - indent_x)
                r = RectF(rx, ry, lw, lh)
                used_flex = True
                if scope.direction == FLEX_ROW:
                    self.box_stack[top_i].cursor_x = max(self.box_stack[top_i].cursor_x, r.right() + scope.gap)
                else:
                    self.box_stack[top_i].cursor_y = max(self.box_stack[top_i].cursor_y, r.bottom() + scope.gap)
        elif wid != 0 and not in_scroll:
            var cached = self.cached_rects.get(wid)
            if cached:
                var cr = cached.value()
                var cw = max(Float32(0.0), cr.w) if isfinite(cr.w) else Float32(0.0)
                var ch = max(Float32(0.0), cr.h) if isfinite(cr.h) else Float32(0.0)
                var cx_c = cr.x if isfinite(cr.x) else Float32(0.0)
                var cy_c = cr.y if isfinite(cr.y) else Float32(0.0)
                var size_matches = (
                    (safe_pw <= Float32(0.0) or abs(cw - safe_pw) <= Float32(0.5))
                    and (safe_ph <= Float32(0.0) or abs(ch - safe_ph) <= Float32(0.5))
                )
                var in_parent = (
                    scope.rect.w <= Float32(0.0)
                    or (cx_c >= scope.rect.x - Float32(1.0) and cx_c + cw <= scope.rect.right() + Float32(1.0))
                )
                if size_matches and in_parent:
                    r = RectF(cx_c, cy_c, cw, ch)
                    used_flex = True
        if not used_flex:
            var cx = scope.cursor_x if isfinite(scope.cursor_x) else Float32(0.0)
            var cy = scope.cursor_y if isfinite(scope.cursor_y) else Float32(0.0)
            if scope.direction == FLEX_ROW:
                var h = safe_ph if safe_ph > Float32(0.0) else max(Float32(0.0), scope.rect.bottom() - scope.pad_b - cy)
                var w = safe_pw if safe_pw > Float32(0.0) else max(Float32(40.0), scope.rect.right() - scope.pad_r - cx)
                if not isfinite(h):
                    h = Float32(0.0)
                if not isfinite(w):
                    w = Float32(40.0)
                r = RectF(cx, cy, w, h)
                self.box_stack[top_i].cursor_x = cx + w + scope.gap
            else:
                var w = safe_pw if safe_pw > Float32(0.0) else max(Float32(0.0), scope.rect.right() - scope.pad_r - cx)
                if not isfinite(w):
                    w = Float32(0.0)
                r = RectF(cx, cy, w, safe_ph)
                self.box_stack[top_i].cursor_y = cy + safe_ph + scope.gap
        if wid != 0 and in_scroll and not scroll_flex:
            self.cached_rects[wid] = r
            self.cached_rect_epochs[wid] = self.frame_epoch
        self.last_item_id = wid
        self.last_item_rect = r
        if r.right() > self.box_stack[top_i].max_x:
            self.box_stack[top_i].max_x = r.right()
        if r.bottom() > self.box_stack[top_i].max_y:
            self.box_stack[top_i].max_y = r.bottom()
        return r

    # ---- Containers, Flexbox, DockSpace & Virtualized ScrollView ----

    def begin_box(mut self, id: String, style: FlexStyle):
        var wid = self.widget_id(id)
        var top_i = len(self.box_stack) - 1
        var parent_flex = self.box_stack[top_i].flex_idx
        var safe_st = style
        safe_st.basis = style.basis if isfinite(style.basis) else Float32(-1.0)
        safe_st.grow = max(Float32(0.0), style.grow) if isfinite(style.grow) else Float32(0.0)
        safe_st.shrink = max(Float32(0.0), style.shrink) if isfinite(style.shrink) else Float32(1.0)
        safe_st.min_w = max(Float32(0.0), style.min_w) if isfinite(style.min_w) else Float32(0.0)
        safe_st.min_h = max(Float32(0.0), style.min_h) if isfinite(style.min_h) else Float32(0.0)
        safe_st.max_w = max(safe_st.min_w, style.max_w if isfinite(style.max_w) else Float32(1.0e9))
        safe_st.max_h = max(safe_st.min_h, style.max_h if isfinite(style.max_h) else Float32(1.0e9))
        safe_st.pad_l = max(Float32(0.0), style.pad_l) if isfinite(style.pad_l) else Float32(0.0)
        safe_st.pad_t = max(Float32(0.0), style.pad_t) if isfinite(style.pad_t) else Float32(0.0)
        safe_st.pad_r = max(Float32(0.0), style.pad_r) if isfinite(style.pad_r) else Float32(0.0)
        safe_st.pad_b = max(Float32(0.0), style.pad_b) if isfinite(style.pad_b) else Float32(0.0)
        safe_st.gap = max(Float32(0.0), style.gap) if isfinite(style.gap) else Float32(0.0)
        safe_st.fixed_w = style.fixed_w if isfinite(style.fixed_w) else Float32(0.0)
        safe_st.fixed_h = style.fixed_h if isfinite(style.fixed_h) else Float32(0.0)
        var pref_w = safe_st.fixed_w if safe_st.fixed_w > Float32(0.0) else Float32(0.0)
        var pref_h = safe_st.fixed_h if safe_st.fixed_h > Float32(0.0) else Float32(0.0)
        var f_idx = self.flex.add_node(parent_flex, safe_st, pref_w, pref_h)
        var in_scroll = len(self.scroll_stack) > 0
        var scroll_flex = in_scroll and self.scroll_stack[len(self.scroll_stack) - 1].flex_idx >= 0
        var active_scroll_id = self.scroll_stack[len(self.scroll_stack) - 1].id_hash if scroll_flex else UInt64(0)
        if not in_scroll or scroll_flex:
            self.next_frame_ids.append(wid)
            self.next_frame_flex_idxs.append(f_idx)
            self.next_frame_scroll_ids.append(active_scroll_id)

        var parent_scope = self.box_stack[top_i]
        var box_rect = RectF()
        var used_flex = False
        if scroll_flex:
            var sc = self.scroll_stack[len(self.scroll_stack) - 1]
            var prev_rw = self.cached_scroll_root_w.get(active_scroll_id)
            var width_ok = Bool(prev_rw) and abs(prev_rw.value() - sc.root_w) <= Float32(0.5)
            var sc_cached = self.cached_scroll_rects.get(wid)
            if width_ok and sc_cached:
                var cr = sc_cached.value()
                var lx = cr.x if isfinite(cr.x) else Float32(0.0)
                var ly = cr.y if isfinite(cr.y) else Float32(0.0)
                var lw = max(Float32(0.0), cr.w) if isfinite(cr.w) else Float32(0.0)
                var lh = max(Float32(0.0), cr.h) if isfinite(cr.h) else Float32(0.0)
                box_rect = RectF(sc.view_rect.x + lx, sc.view_rect.y - sc.scroll_y + ly, lw, lh)
                used_flex = True
        elif not in_scroll:
            var cached = self.cached_rects.get(wid)
            if cached:
                var cr = cached.value()
                var cw = max(Float32(0.0), cr.w) if isfinite(cr.w) else Float32(0.0)
                var ch = max(Float32(0.0), cr.h) if isfinite(cr.h) else Float32(0.0)
                var cx_c = cr.x if isfinite(cr.x) else Float32(0.0)
                var cy_c = cr.y if isfinite(cr.y) else Float32(0.0)
                var size_matches = (
                    (safe_st.fixed_w <= Float32(0.0) or abs(cw - safe_st.fixed_w) <= Float32(0.5))
                    and (safe_st.fixed_h <= Float32(0.0) or abs(ch - safe_st.fixed_h) <= Float32(0.5))
                )
                var in_parent = (
                    parent_scope.rect.w <= Float32(0.0)
                    or (cx_c >= parent_scope.rect.x - Float32(1.0) and cx_c + cw <= parent_scope.rect.right() + Float32(1.0))
                )
                if size_matches and in_parent:
                    box_rect = RectF(cx_c, cy_c, cw, ch)
                    used_flex = True
        if not used_flex:
            var cx = parent_scope.cursor_x if isfinite(parent_scope.cursor_x) else Float32(0.0)
            var cy = parent_scope.cursor_y if isfinite(parent_scope.cursor_y) else Float32(0.0)
            var w = safe_st.fixed_w if safe_st.fixed_w > Float32(0.0) else max(Float32(0.0), parent_scope.rect.right() - parent_scope.pad_r - cx)
            var h: Float32
            if in_scroll:
                var cached = self.cached_rects.get(wid)
                if cached and not scroll_flex:
                    var cr = cached.value()
                    if safe_st.fixed_w <= Float32(0.0) and isfinite(cr.w) and cr.w > Float32(0.0):
                        w = cr.w
                    h = safe_st.fixed_h if safe_st.fixed_h > Float32(0.0) else (max(Float32(0.0), cr.h) if isfinite(cr.h) else Float32(0.0))
                else:
                    h = safe_st.fixed_h if safe_st.fixed_h > Float32(0.0) else Float32(0.0)
            else:
                h = safe_st.fixed_h if safe_st.fixed_h > Float32(0.0) else max(Float32(0.0), parent_scope.rect.bottom() - parent_scope.pad_b - cy)
            box_rect = RectF(cx, cy, w if isfinite(w) else Float32(0.0), h if isfinite(h) else Float32(0.0))
        if in_scroll and not scroll_flex:
            self.cached_rects[wid] = box_rect
            self.cached_rect_epochs[wid] = self.frame_epoch

        if safe_st.glass_lens and box_rect.w > Float32(0.0) and box_rect.h > Float32(0.0):
            self.draw_list.add_glass_lens(
                box_rect.x,
                box_rect.y,
                box_rect.w,
                box_rect.h,
                safe_st.glass_tint_rgba,
                UInt32(0x99EBF6FF),
                safe_st.glass_radius_px,
                safe_st.glass_ior,
                safe_st.glass_dispersion,
                safe_st.glass_blur_px,
                safe_st.glass_smin_k,
            )

        self.box_stack.append(
            _BoxScope(
                wid,
                f_idx,
                box_rect,
                box_rect.x + safe_st.pad_l,
                box_rect.y + safe_st.pad_t,
                safe_st.direction,
                safe_st.gap,
                safe_st.pad_r,
                safe_st.pad_b,
                box_rect.x + safe_st.pad_l,
                box_rect.y + safe_st.pad_t,
            )
        )
        self.id_stack.append(wid)

    def end_box(mut self):
        if len(self.box_stack) <= 1:
            return
        var finished = self.box_stack.pop()
        _ = self.id_stack.pop()
        var top_i = len(self.box_stack) - 1
        var in_scroll = len(self.scroll_stack) > 0
        var scroll_flex = in_scroll and self.scroll_stack[len(self.scroll_stack) - 1].flex_idx >= 0
        var fin_right = finished.rect.right()
        var fin_bottom = finished.rect.bottom()
        if in_scroll or finished.rect.w <= Float32(0.0):
            fin_right = max(fin_right, finished.max_x + finished.pad_r)
        if in_scroll or finished.rect.h <= Float32(0.0):
            fin_bottom = max(fin_bottom, finished.max_y + finished.pad_b)
        if in_scroll and not scroll_flex and finished.id_hash != 0:
            self.cached_rects[finished.id_hash] = RectF(
                finished.rect.x,
                finished.rect.y,
                max(Float32(0.0), fin_right - finished.rect.x),
                max(Float32(0.0), fin_bottom - finished.rect.y),
            )
            self.cached_rect_epochs[finished.id_hash] = self.frame_epoch
        if self.box_stack[top_i].direction == FLEX_ROW:
            self.box_stack[top_i].cursor_x = max(self.box_stack[top_i].cursor_x, fin_right + self.box_stack[top_i].gap)
        else:
            self.box_stack[top_i].cursor_y = max(self.box_stack[top_i].cursor_y, fin_bottom + self.box_stack[top_i].gap)
        if fin_right > self.box_stack[top_i].max_x:
            self.box_stack[top_i].max_x = fin_right
        if fin_bottom > self.box_stack[top_i].max_y:
            self.box_stack[top_i].max_y = fin_bottom

    def update_dock_space(mut self, mut dock: DockSpace, root_rect: RectF):
        """Solves `dock`, handles interactive splitter dragging & tab clicks, and emits DockSpace chrome."""
        dock.solve_layout(root_rect)
        var dock_ptr_blocked = self._blocked_by_modal() or self._is_pointer_blocked_by_popup()
        if not dock_ptr_blocked:
            _ = dock.interact_splitters(self.mouse_x, self.mouse_y, self.mouse_down_l, self.mouse_pressed_l, root_rect)
        if dock.hovered_splitter_node >= 0 or dock.dragging_node >= 0:
            self._dock_splitter_active = True

        var use_v2 = dock.dock_style_v2 or self.dock_style_v2
        if use_v2:
            self._draw_dock_space_v2(dock, dock_ptr_blocked)
            return

        for i in range(len(dock.nodes)):
            ref dn = dock.nodes[i]
            var r = dn.rect
            if dn.kind == DOCK_TABS:
                if not dock_ptr_blocked and r.contains(self.mouse_x, self.mouse_y) and self.hovered_id == 0:
                    self.hovered_id = hash_ui_id(UInt64(0xD0C47AB5), String(i))
                    self.hovered_rect = r
                self.draw_list.add_rect(r.x, r.y, r.w, r.h, self.theme.bg_panel, 0.0, 1.0, self.theme.border)
                var safe_hh = max(Float32(0.0), dock.header_height) if isfinite(dock.header_height) else Float32(24.0)
                var hh = min(safe_hh, max(Float32(0.0), r.h))
                self.draw_list.add_rect(r.x, r.y, r.w, hh, self.theme.bg_header)
                var tx = r.x + Float32(4.0)
                for t in range(len(dn.tabs)):
                    var tname = dn.tabs[t]
                    var tw = max(Float32(64.0), self._measure_text(tname, self.theme.font_size * Float32(0.92)) + Float32(18.0))
                    var tab_r = RectF(tx, r.y + Float32(2.0), tw, hh - Float32(2.0))
                    var is_act = dn.active_tab == t
                    if not dock_ptr_blocked and self.mouse_pressed_l and tab_r.contains(self.mouse_x, self.mouse_y):
                        dock.nodes[i].active_tab = t
                        is_act = True
                    if is_act:
                        self.draw_list.add_rect(tab_r.x, tab_r.y, tab_r.w, tab_r.h, self.theme.bg_panel)
                        self.draw_list.add_rect(tab_r.x, tab_r.bottom() - Float32(2.0), tab_r.w, Float32(2.0), self.theme.accent)
                    self._draw_text(
                        tname,
                        tab_r.x + Float32(8.0),
                        tab_r.y + Float32(3.0),
                        self.theme.font_size * Float32(0.92),
                        self.theme.text_primary if is_act else self.theme.text_muted,
                    )
                    tx += tw + Float32(2.0)
            elif dn.kind == DOCK_CENTRAL_VIEWPORT:
                # Pass-through 3D viewport frame border only (keeps 3D render clear!)
                self.draw_list.add_rect(r.x, r.y, r.w, r.h, 0, 0.0, 1.0, self.theme.border)

        # Draw splitters on top
        for i in range(len(dock.nodes)):
            var k = dock.nodes[i].kind
            var r = dock.nodes[i].rect
            var hot = dock.dragging_node == i or dock.hovered_splitter_node == i
            var col = self.theme.accent if hot else self.theme.border
            if k == DOCK_SPLIT_H:
                var sx = dock.split_seam(i)
                self.draw_list.add_line(sx, r.y, sx, r.bottom(), Float32(2.0) if hot else Float32(1.0), col)
            elif k == DOCK_SPLIT_V:
                var sy = dock.split_seam(i)
                self.draw_list.add_line(r.x, sy, r.right(), sy, Float32(2.0) if hot else Float32(1.0), col)

    def _draw_dock_space_v2(mut self, mut dock: DockSpace, dock_ptr_blocked: Bool):
        """Obsidian v2 DockSpace chrome: clipped seamless tab headers, collapse chevrons, and tactile 2px splitters."""
        for i in range(len(dock.nodes)):
            var d_kind = dock.nodes[i].kind
            var r = dock.nodes[i].rect
            if d_kind == DOCK_TABS:
                var node_wid = hash_ui_id(UInt64(0xD0C47AB5), String(i))
                var collapsed = dock.is_node_collapsed(i)
                var safe_hh = max(Float32(0.0), dock.header_height) if isfinite(dock.header_height) else Float32(28.0)
                var hh = min(safe_hh, max(Float32(0.0), r.h))
                var hit_r = RectF(r.x, r.y, r.w, hh) if collapsed else r
                if not dock_ptr_blocked and hit_r.contains(self.mouse_x, self.mouse_y) and self.hovered_id == 0:
                    self.hovered_id = node_wid
                    self.hovered_rect = hit_r

                # Panel shell + subtle hairline
                if not collapsed:
                    self.draw_list.add_rect(r.x, r.y, r.w, r.h, self.studio_theme.l1_shell, 0.0, 1.0, self.studio_theme.border_subtle)
                self.draw_list.add_rect_styled(
                    r.x, r.y, r.w, hh,
                    self.studio_theme.l0_canvas,
                    self.studio_theme.border_subtle,
                    0.0, 0.0, 1.0, UI_FLAG_TOP_BEVEL,
                )
                self.draw_list.add_line(r.x, r.y + hh, r.right(), r.y + hh, 1.0, self.studio_theme.border_subtle)

                # Right-aligned collapse chevron button (zero dict allocation while at default open rest)
                var chev_w = min(max(Float32(24.0), hh), r.w)
                var chev_r = RectF(max(r.x, r.right() - chev_w), r.y, chev_w, hh)
                var chev_hov = (not dock_ptr_blocked) and chev_r.contains(self.mouse_x, self.mouse_y)
                var chev_wid = hash_ui_id(node_wid, "collapse")
                var chev_open_t = Float32(0.0) if collapsed else Float32(1.0)
                if chev_hov and self.mouse_pressed_l:
                    _ = self.animator.drive_expand(chev_wid, not collapsed)
                    collapsed = dock.toggle_node_collapsed(i)
                    chev_open_t = self.animator.drive_expand(chev_wid, not collapsed)
                elif collapsed or (chev_wid in self.animator.widgets):
                    chev_open_t = self.animator.drive_expand(chev_wid, not collapsed)
                if chev_hov:
                    self.draw_list.add_rect(chev_r.x + Float32(3.0), chev_r.y + Float32(3.0), max(Float32(4.0), chev_r.w - Float32(6.0)), max(Float32(4.0), chev_r.h - Float32(6.0)), self.studio_theme.l2_card, RADIUS_XS)
                var chev_col = self.studio_theme.text_primary if chev_hov else self.studio_theme.text_muted
                draw_studio_chevron(
                    self.draw_list,
                    chev_r.center_x() - Float32(6.0),
                    chev_r.center_y() - Float32(6.0),
                    Float32(12.0),
                    chev_col,
                    chev_open_t,
                    1.5,
                )

                # Clipped tab strip — strictly stops before collapse chevron (zero 2x HiDPI overlap!)
                var tx = r.x + Float32(4.0)
                var max_tx = max(tx, chev_r.x - Float32(4.0))
                var act_x = tx
                var act_w = Float32(0.0)
                var tab_font_sz = self.studio_theme.font_section
                var n_tabs = len(dock.nodes[i].tabs) if max_tx > tx + Float32(24.0) else 0  # a collapsed side strip shows only its chevron
                self.draw_list.push_clip_f(r.x, r.y, max_tx, r.y + hh + Float32(1.0))
                for t in range(n_tabs):
                    var rem_w = max_tx - tx
                    if rem_w < Float32(16.0):
                        break
                    var tname = dock.nodes[i].tabs[t]
                    var title = tname
                    if tname == "Outliner":
                        title = "Stats"
                    elif tname == "Hierarchy" and r.w < Float32(180):
                        title = "Scene"
                    elif tname == "AssetBrowser":
                        title = "Assets"
                    elif tname == "CodeDrawer":
                        title = "Code"
                    elif tname == "InputMap":
                        title = "Input Map"
                    var is_act = dock.nodes[i].active_tab == t
                    var f_style = UI_FONT_BOLD if is_act else UI_FONT_REGULAR
                    var nat_w = max(Float32(46.0), self._measure_text_styled(title, tab_font_sz, f_style) + Float32(20.0))
                    var tw = min(nat_w, rem_w)
                    var tab_r = RectF(tx, r.y + Float32(3.0), tw, max(Float32(4.0), hh - Float32(3.0)))
                    var tab_hov = (not dock_ptr_blocked) and tab_r.contains(self.mouse_x, self.mouse_y)
                    if tab_hov and self.mouse_pressed_l:
                        dock.nodes[i].active_tab = t
                        is_act = True
                        f_style = UI_FONT_BOLD
                        if collapsed:
                            _ = dock.toggle_node_collapsed(i)
                            collapsed = False
                    var tab_wid = hash_ui_id(node_wid, tname)
                    var anim_h = self.animator.drive_widget(tab_wid, tab_hov, tab_hov and self.mouse_down_l, False)
                    if is_act:
                        act_x = tab_r.x
                        act_w = tab_r.w
                        # Anchor active tab seamlessly into l1_shell body (covers the header divider cleanly)
                        self.draw_list.add_rounded_rect_ex(
                            tab_r.x, tab_r.y, tab_r.w, tab_r.h + Float32(1.0),
                            self.studio_theme.l1_shell,
                            RADIUS_SM, RADIUS_SM, 0.0, 0.0,
                            1.0, self.studio_theme.border_subtle, 1.0, UI_FLAG_TOP_BEVEL,
                        )
                        self.draw_list.add_rect(
                            tab_r.x + Float32(1.0), r.y + hh - Float32(1.0),
                            max(Float32(2.0), tab_r.w - Float32(2.0)), Float32(2.0),
                            self.studio_theme.l1_shell,
                        )
                    elif anim_h[0] > Float32(0.01):
                        self.draw_list.add_rounded_rect_ex(
                            tab_r.x, tab_r.y + Float32(1.0), tab_r.w, max(Float32(4.0), tab_r.h - Float32(2.0)),
                            rgba8_scale_alpha(self.studio_theme.l2_card, anim_h[0] * Float32(0.75)),
                            RADIUS_XS, RADIUS_XS, 0.0, 0.0,
                        )
                    var txt_col = (
                        self.studio_theme.text_primary
                        if is_act
                        else lerp_rgba8(self.studio_theme.text_secondary, self.studio_theme.text_primary, anim_h[0])
                    )
                    self.draw_text_in_rect(tab_r, title, tab_font_sz, txt_col, UI_ALIGN_CENTER, f_style, Float32(6.0), True)
                    tx += tw + Float32(3.0)

                if act_w > Float32(4.0):
                    var pill = self.animator.drive_tab_pill(node_wid, act_x, act_w)
                    var bar_w = max(Float32(6.0), pill[1] - Float32(16.0))
                    self.draw_list.add_accent_bar(
                        pill[0] + (pill[1] - bar_w) * Float32(0.5),
                        r.y + hh - Float32(2.0),
                        bar_w,
                        Float32(2.0),
                        self.studio_theme.accent_primary,
                        True,
                    )
                self.draw_list.pop_clip()
            elif d_kind == DOCK_CENTRAL_VIEWPORT:
                self.draw_list.add_rect(r.x, r.y, r.w, r.h, 0, 0.0, 1.0, self.studio_theme.border_subtle)

        # Tactile 2px recessed l0_canvas splitters at exact solved seams with idle micro-grip + hover glow
        for i in range(len(dock.nodes)):
            var k = dock.nodes[i].kind
            var r = dock.nodes[i].rect
            if k != DOCK_SPLIT_H and k != DOCK_SPLIT_V:
                continue
            var seam_collapsed = dock.is_split_collapsed(i)
            var hot = (not seam_collapsed) and (dock.dragging_node == i or dock.hovered_splitter_node == i)
            var swid = hash_ui_id(UInt64(0x5B1177E2), String(i))
            var sa = self.animator.drive_widget(swid, hot, dock.dragging_node == i, False)
            var t_hot = max(sa[0], sa[1])
            var col = lerp_rgba8(self.studio_theme.border_subtle, self.studio_theme.accent_primary, t_hot)
            if k == DOCK_SPLIT_H:
                var sx = dock.split_seam(i)
                self.draw_list.add_rect(sx - Float32(1.0), r.y, Float32(2.0), r.h, self.studio_theme.l0_canvas)
                self.draw_list.add_line(sx, r.y, sx, r.bottom(), Float32(1.0) + Float32(1.0) * t_hot, col)
                if not seam_collapsed:
                    if t_hot > Float32(0.05):
                        var gh = min(Float32(36.0), r.h * Float32(0.3))
                        self.draw_list.add_glow_rect(
                            sx - Float32(1.5),
                            r.center_y() - gh * Float32(0.5),
                            Float32(3.0),
                            gh,
                            self.studio_theme.accent_primary,
                            rgba8_scale_alpha(self.studio_theme.accent_primary, t_hot * Float32(0.65)),
                            1.5,
                            5.0,
                        )
                    elif r.h >= Float32(60.0):
                        self.draw_list.add_rect(sx - Float32(1.0), r.center_y() - Float32(12.0), Float32(2.0), Float32(24.0), self.studio_theme.border_control, Float32(1.0))
            else:
                var sy = dock.split_seam(i)
                self.draw_list.add_rect(r.x, sy - Float32(1.0), r.w, Float32(2.0), self.studio_theme.l0_canvas)
                self.draw_list.add_line(r.x, sy, r.right(), sy, Float32(1.0) + Float32(1.0) * t_hot, col)
                if not seam_collapsed:
                    if t_hot > Float32(0.05):
                        var gw = min(Float32(36.0), r.w * Float32(0.3))
                        self.draw_list.add_glow_rect(
                            r.center_x() - gw * Float32(0.5),
                            sy - Float32(1.5),
                            gw,
                            Float32(3.0),
                            self.studio_theme.accent_primary,
                            rgba8_scale_alpha(self.studio_theme.accent_primary, t_hot * Float32(0.65)),
                            1.5,
                            5.0,
                        )
                    elif r.w >= Float32(60.0):
                        self.draw_list.add_rect(r.center_x() - Float32(12.0), sy - Float32(1.0), Float32(24.0), Float32(2.0), self.studio_theme.border_control, Float32(1.0))

    def begin_dock_panel(mut self, dock: DockSpace, panel_name: String) -> Bool:
        var found = dock.find_panel(panel_name)
        if found[0] < 0 or not found[2]:
            return False
        var raw_content = found[3]
        var content = RectF(
            raw_content.x if isfinite(raw_content.x) else Float32(0.0),
            raw_content.y if isfinite(raw_content.y) else Float32(0.0),
            max(Float32(0.0), raw_content.w) if isfinite(raw_content.w) else Float32(0.0),
            max(Float32(0.0), raw_content.h) if isfinite(raw_content.h) else Float32(0.0),
        )
        var wid = self.widget_id("dock:" + panel_name)
        var st = FlexStyle.col(gap=4.0, pad=6.0)
        st.fixed_w = content.w
        st.fixed_h = content.h
        var f_idx = self.flex.add_node(-1, st, content.w, content.h)
        self.dock_flex_root_idxs.append(f_idx)
        self.dock_flex_root_rects.append(content)
        self.box_stack.append(
            _BoxScope(
                wid,
                f_idx,
                content,
                content.x + Float32(6.0),
                content.y + Float32(6.0),
                FLEX_COL,
                4.0,
                6.0,
                6.0,
                content.x + Float32(6.0),
                content.y + Float32(6.0),
            )
        )
        self.id_stack.append(wid)
        self.draw_list.push_clip_f(content.x, content.y, content.right(), content.bottom())
        return True

    def end_dock_panel(mut self):
        if len(self.box_stack) > 1:
            _ = self.box_stack.pop()
            _ = self.id_stack.pop()
            self.draw_list.pop_clip()

    def begin_scroll_view(
        mut self,
        id: String,
        w: Float32,
        h: Float32,
        total_content_h: Float32 = -1.0,
        frameless: Bool = False,
    ):
        var wid = self.widget_id(id)
        var safe_w = max(Float32(0.0), w) if isfinite(w) else Float32(0.0)
        var safe_h = max(Float32(0.0), h) if isfinite(h) else Float32(0.0)
        var safe_content_h = total_content_h if isfinite(total_content_h) else Float32(-1.0)
        var raw_rect = self._alloc_item_rect(wid, safe_w, safe_h)
        var rx = raw_rect.x if isfinite(raw_rect.x) else Float32(0.0)
        var ry = raw_rect.y if isfinite(raw_rect.y) else Float32(0.0)
        var rw = max(Float32(0.0), raw_rect.w) if isfinite(raw_rect.w) else Float32(0.0)
        var rh = max(Float32(0.0), raw_rect.h) if isfinite(raw_rect.h) else Float32(0.0)
        var rect = RectF(rx, ry, rw, rh)
        self.last_item_rect = rect
        var st = self._get_state(wid)

        if not self._blocked_by_modal() and not self._is_pointer_blocked_by_popup(wid) and rect.contains(self.mouse_x, self.mouse_y):
            if self.hovered_id == 0:
                self.hovered_id = wid
                self.hovered_rect = self._clip_hovered_rect(rect)
            # The wheel goes to the innermost hovered scroll view, applied here (before layout) so
            # this frame's rects already reflect it. A nested view begins after its parent, so the
            # last hovered view begun is the innermost: last frame's pick (`_wheel_target`) takes
            # the wheel outright while it is still under the pointer; otherwise each hovered view
            # takes it tentatively and hands it on (restoring its offset) to a deeper one.
            self._wheel_target_next = wid
            if self.mouse_wheel != Float32(0.0) and isfinite(self.mouse_wheel) and not self._wheel_consumed:
                var definitive = wid == self._wheel_target
                var wait_for_target = False
                if not definitive and self._wheel_target != 0:
                    var tr = self.cached_rects.get(self._wheel_target)
                    wait_for_target = Bool(tr) and tr.value().contains(self.mouse_x, self.mouse_y)
                if definitive or not wait_for_target:
                    if self._wheel_tentative != 0 and self._wheel_tentative != wid:
                        var prev = self.state_map.get(self._wheel_tentative)
                        if prev:
                            var pst = prev.value().copy()
                            pst.scroll_y = self._wheel_tentative_sy
                            self.state_map[self._wheel_tentative] = pst^
                    var sy0 = st.scroll_y if isfinite(st.scroll_y) else Float32(0.0)
                    st.scroll_y = max(Float32(0.0), min(st.scroll_max_y, sy0 - self.mouse_wheel * Float32(36.0)))
                    self.state_map[wid] = st.copy()
                    if definitive:
                        self._wheel_consumed = True
                        self._wheel_tentative = 0
                    else:
                        self._wheel_tentative = wid
                        self._wheel_tentative_sy = sy0

        if not frameless:
            self.draw_list.add_rect(rect.x, rect.y, rect.w, rect.h, self.theme.bg_window, self.theme.corner_radius, 1.0, self.theme.border)
        self.draw_list.push_clip_f(rect.x, rect.y, rect.right(), rect.bottom())

        var sb_reserve = (self.studio_theme.scrollbar_width + Float32(4.0)) if self.dock_style_v2 else self.theme.scrollbar_width
        var inner_pad = Float32(2.0) if frameless else Float32(4.0)
        var root_w = max(Float32(0.0), rect.w - sb_reserve)
        var box_st = FlexStyle.col(gap=2.0, pad=inner_pad)
        box_st.fixed_w = root_w
        var f_idx = self.flex.add_node(-1, box_st, root_w, Float32(0.0))

        var start_y = rect.y + inner_pad - st.scroll_y
        self.box_stack.append(
            _BoxScope(
                wid,
                f_idx,
                RectF(rect.x, rect.y, root_w, rect.h),
                rect.x + inner_pad,
                start_y,
                FLEX_COL,
                2.0,
                inner_pad,
                inner_pad,
                rect.x + inner_pad,
                start_y,
            )
        )
        self.id_stack.append(wid)
        self.scroll_stack.append(_ScrollScope(wid, f_idx, rect, start_y, st.scroll_y, safe_content_h, inner_pad, root_w))

    def end_scroll_view(mut self):
        if len(self.scroll_stack) == 0 or len(self.box_stack) <= 1:
            return
        var sc = self.scroll_stack.pop()
        var inner_scope = self.box_stack.pop()
        _ = self.id_stack.pop()

        var span_y = inner_scope.cursor_y - sc.start_cursor_y
        var auto_h = max(Float32(0.0), span_y) if isfinite(span_y) else Float32(0.0)
        var sb_reserve = (self.studio_theme.scrollbar_width + Float32(4.0)) if self.dock_style_v2 else self.theme.scrollbar_width
        var flex_content_h = Float32(0.0)
        if sc.flex_idx >= 0 and sc.flex_idx < len(self.flex.nodes):
            var root_w = sc.root_w if sc.root_w > Float32(0.0) else max(Float32(8.0), sc.view_rect.w - sb_reserve)
            # Pass 1: measure against scroll viewport width + unbounded height (no vertical squashing)
            self.flex.solve(RectF(Float32(0.0), Float32(0.0), root_w, Float32(1.0e6)), sc.flex_idx)
            var intrinsic_h = self.flex.nodes[sc.flex_idx].measured_h
            if not isfinite(intrinsic_h) or intrinsic_h < Float32(0.0):
                intrinsic_h = Float32(0.0)
            flex_content_h = max(Float32(0.0), intrinsic_h - sc.inner_pad * Float32(2.0))
            var solve_h = max(sc.view_rect.h, intrinsic_h)
            # Pass 2: final content-local Flexbox solve so children get exact rects at (0, 0)
            self.flex.solve(RectF(Float32(0.0), Float32(0.0), root_w, solve_h), sc.flex_idx)
            self.cached_scroll_root_w[sc.id_hash] = root_w
            self.scroll_flex_root_ids.append(sc.id_hash)
            self.scroll_flex_root_origins.append(
                RectF(sc.view_rect.x, sc.view_rect.y - sc.scroll_y, root_w, solve_h)
            )
        auto_h = max(auto_h, flex_content_h)
        # An explicit height is a hint, never a cap: rows laid out past it (gaps, wrapped
        # lines) must stay reachable, so the larger of the two wins.
        var measured_h = (
            max(sc.explicit_content_h, auto_h)
            if (isfinite(sc.explicit_content_h) and sc.explicit_content_h >= Float32(0.0))
            else auto_h
        )
        var view_h = sc.view_rect.h if isfinite(sc.view_rect.h) else Float32(0.0)
        var inner_view_h = max(Float32(0.0), view_h - sc.inner_pad * Float32(2.0))
        var max_scroll = max(Float32(0.0), measured_h - inner_view_h)
        if measured_h <= Float32(0.0) or view_h <= Float32(8.0) or not isfinite(max_scroll):
            max_scroll = Float32(0.0)
        var st = self._get_state(sc.id_hash)
        st.scroll_max_y = max_scroll
        var cur_sy = st.scroll_y if isfinite(st.scroll_y) else Float32(0.0)
        if (
            not self._wheel_consumed
            and self._wheel_tentative == 0
            and self.mouse_wheel != Float32(0.0)
            and isfinite(self.mouse_wheel)
            and not self._blocked_by_modal()
            and not self._is_pointer_blocked_by_popup(sc.id_hash)
            and sc.view_rect.contains(self.mouse_x, self.mouse_y)
        ):
            self._wheel_consumed = True
            cur_sy = cur_sy - self.mouse_wheel * Float32(36.0)
        st.scroll_y = max(Float32(0.0), min(max_scroll, cur_sy))

        # Scrollbar track & draggable thumb (sleek 4px -> 6px hover thumb with 10px hit zone in v2)
        if max_scroll > Float32(0.5):
            var hit_w = Float32(10.0) if self.dock_style_v2 else self.theme.scrollbar_width
            var track_x = sc.view_rect.right() - hit_w - Float32(1.0)
            var track_y = sc.view_rect.y + Float32(3.0)
            var track_h = max(Float32(12.0), sc.view_rect.h - Float32(6.0))
            var thumb_h = max(Float32(20.0), track_h * (sc.view_rect.h / max(Float32(1.0), measured_h)))
            var travel = max(Float32(1.0), track_h - thumb_h)
            var thumb_y = track_y + (st.scroll_y / max_scroll) * travel
            var track_rect = RectF(track_x, track_y, hit_w, track_h)
            var sb_hov = (not self._blocked_by_modal()) and (not self._is_pointer_blocked_by_popup(sc.id_hash)) and track_rect.contains(self.mouse_x, self.mouse_y)

            if sb_hov and self.mouse_pressed_l:
                self.active_id = sc.id_hash
            var sb_drag = self.active_id == sc.id_hash and self.mouse_down_l
            if sb_drag and isfinite(self.mouse_y):
                var rel_t = max(Float32(0.0), min(Float32(1.0), (self.mouse_y - track_y - thumb_h * Float32(0.5)) / travel))
                if isfinite(rel_t):
                    st.scroll_y = rel_t * max_scroll
                    thumb_y = track_y + rel_t * travel

            if self.dock_style_v2:
                var sp_sb = self.animator.drive_widget(sc.id_hash ^ UInt64(0x5C2011B4), sb_hov, sb_drag, False)
                var hot_t = max(sp_sb[0], sp_sb[1])
                var vis_w = self.studio_theme.scrollbar_width + Float32(2.0) * hot_t
                var vis_x = sc.view_rect.right() - vis_w - Float32(2.0)
                if hot_t > Float32(0.02):
                    self.draw_list.add_rect(vis_x, track_y, vis_w, track_h, rgba8_scale_alpha(self.studio_theme.l0_canvas, Float32(0.55) * hot_t), vis_w * Float32(0.5))
                var thumb_col = (
                    self.studio_theme.accent_primary
                    if sb_drag
                    else lerp_rgba8(self.studio_theme.border_strong, self.studio_theme.text_muted, hot_t)
                )
                self.draw_list.add_rect(vis_x, thumb_y, vis_w, thumb_h, thumb_col, vis_w * Float32(0.5))
            else:
                var sb_w = self.theme.scrollbar_width
                self.draw_list.add_rect(track_x, track_y, sb_w, track_h, pack_rgba8(14, 16, 20, 180), sb_w * Float32(0.5))
                self.draw_list.add_rect(
                    track_x + Float32(1.0),
                    thumb_y,
                    sb_w - Float32(2.0),
                    thumb_h,
                    self.theme.accent if sb_drag else self.theme.border,
                    (sb_w - Float32(2.0)) * Float32(0.5),
                )

        self.state_map[sc.id_hash] = st
        self.draw_list.pop_clip()

    @always_inline
    def scroll_visible_range(self, total_items: Int, item_stride_y: Float32) -> Tuple[Int, Int]:
        """O(1) visible index range `[start_idx, end_idx)` for virtualized massive lists/trees."""
        if (
            total_items <= 0
            or len(self.scroll_stack) == 0
            or not isfinite(item_stride_y)
            or item_stride_y <= Float32(0.0)
        ):
            return (0, max(0, total_items))
        var sc = self.scroll_stack[len(self.scroll_stack) - 1]
        if not isfinite(sc.scroll_y) or not isfinite(sc.view_rect.h):
            return (0, total_items)
        var stride = Float64(item_stride_y)
        var sy = max(0.0, Float64(sc.scroll_y))
        var vh = max(0.0, Float64(sc.view_rect.h))
        var max_f = Float64(total_items)
        var first_f = sy / stride
        var first = total_items if (not isfinite(first_f) or first_f >= max_f) else max(0, Int(first_f))
        var vis_f = vh / stride
        var vis_cnt: Int
        if not isfinite(vis_f) or vis_f >= max_f:
            vis_cnt = total_items
        else:
            vis_cnt = max(0, Int(vis_f)) + 3
        var last = first + min(total_items - first, vis_cnt)
        return (first, last)

    # ---- Core Widgets ----

    def label(mut self, text: String, color: UInt32 = 0):
        var col = self.theme.text_primary if color == 0 else color
        var h = self.theme.row_height
        var top_i = len(self.box_stack) - 1
        if len(self.scroll_stack) > 0:
            var sc = self.scroll_stack[len(self.scroll_stack) - 1]
            var cy = self.box_stack[top_i].cursor_y
            if cy + h < sc.view_rect.y or cy > sc.view_rect.bottom():
                _ = self._alloc_item_rect(0, Float32(0.0), h)
                self.culled_items_this_frame += 1
                return
        var w = self._measure_text(text, self.theme.font_size) + Float32(6.0)
        var r = self._alloc_item_rect(0, w, h)
        self._draw_text(text, r.x + Float32(2.0), r.y + Float32(3.0), self.theme.font_size, col)

    def _draw_prompt(
        mut self,
        action: Int,
        label: String,
        x: Float32,
        y: Float32,
        width: Float32,
        px: Float32,
        button_shape: Int = -1,
        button_id: Int = -1,
        button_color: UInt32 = UInt32(0),
    ):
        var eff_layout = self.effective_pad_layout()
        var is_pad_prompt = (button_shape >= 0 and button_shape != SHAPE_KEYCAP) or (button_shape < 0 and self.from_pad)
        if is_pad_prompt:
            var btn = button_id if button_id >= 0 else pad_button(action)
            var sym_id = controller_symbol_id(btn, eff_layout)
            var rgb = button_color if button_color != UInt32(0) else face_color_for_layout(btn, eff_layout)
            if sym_id != CTRL_SYM_NONE:
                self.draw_list.add_controller_symbol(sym_id, x, y, width, px * Float32(1.1), UInt32(0xFF000000) | rgb)
                return
            # Styled pill / round face badge for Switch face buttons, shoulders/triggers, D-Pad, and sticks
            var badge_lbl = label if label.byte_length() > 0 else pad_badge_label(btn, eff_layout)
            var kh = px * Float32(1.1)
            var rad = kh * Float32(0.5) if (button_shape == SHAPE_FACE or eff_layout == PAD_LAYOUT_SWITCH) else min(kh * Float32(0.45), px * Float32(0.32))
            var bg_col = (UInt32(0xFF000000) | rgb) if (button_shape == SHAPE_FACE) else (self.studio_theme.l2_card if self.dock_style_v2 else self.theme.bg_widget)
            var brd_col = self.studio_theme.border_control if self.dock_style_v2 else self.theme.border
            self.draw_list.add_rect(x, y + Float32(1.0), width, kh, pack_rgba8(0, 0, 0, 120), rad)
            self.draw_list.add_rect_styled(
                x, y, width, kh, bg_col, brd_col,
                rad, Float32(1.0), Float32(1.0), UI_FLAG_BORDER | UI_FLAG_TOP_BEVEL,
            )
            var label_px = px * Float32(0.72)
            var r = RectF(x, y, width, kh)
            self.draw_text_in_rect(r, badge_lbl, label_px, self.theme.text_primary, UI_ALIGN_CENTER, UI_FONT_MONO)
            return
        var effective_label = label
        if effective_label.byte_length() == 0:
            effective_label = key_label(action)
        var kh = px * Float32(1.1)
        var rad = min(RADIUS_XS, px * Float32(0.22))
        self.draw_list.add_rect(x, y + Float32(1.0), width, kh, pack_rgba8(0, 0, 0, 120), rad)
        self.draw_list.add_rect_styled(
            x, y, width, kh,
            self.studio_theme.l2_card if self.dock_style_v2 else self.theme.bg_widget,
            self.studio_theme.border_control if self.dock_style_v2 else self.theme.border,
            rad, Float32(1.0), Float32(1.0), UI_FLAG_BORDER | UI_FLAG_TOP_BEVEL,
        )
        var label_px = px * Float32(0.74)
        var r = RectF(x, y, width, kh)
        self.draw_text_in_rect(r, effective_label, label_px, self.theme.text_primary, UI_ALIGN_CENTER, UI_FONT_MONO)

    def rich_label(mut self, markup: String, max_width: Float32 = 0.0):
        var safe_max_w = max_width if (isfinite(max_width) and max_width > Float32(0.0)) else Float32(0.0)
        var eff_layout = self.effective_pad_layout()
        var spans = parse_rich(markup, self.action_prompts, self.action_glyphs)
        # Borrow the fonts (the display face falls back to the UI face) instead of copying an SdfFont.
        var has_display = self.display_font.valid
        if self.font.valid and (self.font.has_source or len(self.font.fallbacks) > 0):
            self.font.sync_shaper()
            if has_display:
                self.display_font.sync_shaper()
            var rls = layout_rich_shaped(spans, self.font, self.display_font, self.theme.font_size, 0, safe_max_w, 0, self.from_pad, self.pad_sony, pad_layout=eff_layout) if has_display else layout_rich_shaped(spans, self.font, self.font, self.theme.font_size, 0, safe_max_w, 0, self.from_pad, self.pad_sony, pad_layout=eff_layout)
            var h = max(self.theme.row_height, rls.height + Float32(4.0))
            var w = max(Float32(40.0), rls.width if safe_max_w <= Float32(0.0) else safe_max_w)
            var r = self._alloc_item_rect(0, w, h)
            for i in range(len(rls.runs)):
                ref run = rls.runs[i]
                var rx = r.x + run.x
                var ry = r.y + run.baseline - run.px * Float32(0.82)
                if run.kind == SPAN_BUTTON:
                    self._draw_prompt(run.action, run.button_label, rx, ry, run.width, run.px, run.button_shape, run.button_id, run.button_color)
                else:
                    var col = self.theme.text_primary
                    if run.color >= 0:
                        var rr = (run.color >> 16) & 0xFF
                        var gg = (run.color >> 8) & 0xFF
                        var bb = run.color & 0xFF
                        col = pack_rgba8(rr, gg, bb, 255)
                    if run.face == 1 and self.display_font.valid:
                        Self._emit_shaped_glyphs(self.draw_list, self.font_slot, self.display_font, run.glyphs, rx, r.y + run.baseline, run.px, col)
                    else:
                        Self._emit_shaped_glyphs(self.draw_list, self.font_slot, self.font, run.glyphs, rx, r.y + run.baseline, run.px, col)
            return
        var rl = layout_rich(spans, self.font, self.display_font, self.theme.font_size, 0, safe_max_w, 0, self.from_pad, self.pad_sony, pad_layout=eff_layout) if has_display else layout_rich(spans, self.font, self.font, self.theme.font_size, 0, safe_max_w, 0, self.from_pad, self.pad_sony, pad_layout=eff_layout)
        var h = max(self.theme.row_height, rl.height + Float32(4.0))
        var w = max(Float32(40.0), rl.width if safe_max_w <= Float32(0.0) else safe_max_w)
        var r = self._alloc_item_rect(0, w, h)
        for i in range(len(rl.runs)):
            ref run = rl.runs[i]
            var rx = r.x + run.x
            var ry = r.y + run.baseline - run.px * Float32(0.82)
            if run.kind == SPAN_BUTTON:
                self._draw_prompt(run.action, run.button_label, rx, ry, run.width, run.px, run.button_shape, run.button_id, run.button_color)
            else:
                var col = self.theme.text_primary
                if run.color >= 0:
                    var rr = (run.color >> 16) & 0xFF
                    var gg = (run.color >> 8) & 0xFF
                    var bb = run.color & 0xFF
                    col = pack_rgba8(rr, gg, bb, 255)
                self._draw_text(run.text, rx, ry, run.px, col)

    def button(mut self, id: String, label_text: String, w: Float32 = 0.0, h: Float32 = 0.0) -> Bool:
        var wid = self.widget_id(id)
        var btn_font = self.studio_theme.font_body if self.dock_style_v2 else self.theme.font_size
        var bw = w if (isfinite(w) and w > Float32(0.0)) else max(Float32(68.0), self._measure_text(label_text, btn_font) + Float32(22.0))
        var bh = h if (isfinite(h) and h > Float32(0.0)) else (self.studio_theme.row_height if self.dock_style_v2 else (self.theme.row_height + Float32(4.0)))
        if not isfinite(bw):
            bw = Float32(76.0)
        if not isfinite(bh):
            bh = Float32(24.0)
        var r = self._alloc_item_rect(wid, bw, bh)
        var dis = self.is_disabled()
        if not dis:
            self._register_focusable(wid)
            self.set_focus_label(wid, label_text if label_text.byte_length() > 0 else id)

        var blocked = self._blocked_by_modal() or dis
        var ptr_blocked = blocked or self._is_pointer_blocked_by_popup(wid)
        var hovered = (not ptr_blocked) and r.contains(self.mouse_x, self.mouse_y)
        if hovered:
            self.hovered_id = wid
            self.hovered_rect = self._clip_hovered_rect(r)
            if self.mouse_pressed_l:
                self.active_id = wid
                self._set_focused(wid)

        var clicked = False
        if not blocked:
            if hovered and self.mouse_released_l and self.active_id == wid:
                clicked = True
            elif self.focused_id == wid and (self.key_enter_pressed or self.key_space_pressed or self.pad_confirm):
                clicked = True

        var pressed = (not blocked) and self.active_id == wid and self.mouse_down_l
        var focused = (not blocked) and self.focused_id == wid and ((not self.dock_style_v2) or self.focus_visible)
        if self.dock_style_v2:
            var sp = self.animator.drive_widget(wid, hovered, pressed, focused)
            var bg = lerp_rgba8(lerp_rgba8(self.studio_theme.l3_raised, self.studio_theme.l3_hover, sp[0]), self.studio_theme.l3_press, sp[1])
            var b_col = self.studio_theme.focus_ring if focused else lerp_rgba8(self.studio_theme.border_control, self.studio_theme.border_strong, sp[0])
            var alpha = Float32(0.45) if dis else Float32(1.0)
            if sp[2] > Float32(0.02):
                self.draw_list.add_glow_rect(
                    r.x, r.y, r.w, r.h,
                    rgba8_scale_alpha(bg, alpha),
                    rgba8_scale_alpha(self.studio_theme.focus_ring, sp[2]),
                    RADIUS_SM, Float32(2.5) + Float32(3.5) * sp[2], Float32(1.2), UI_FLAG_TOP_BEVEL,
                )
            else:
                self.draw_list.add_rect_styled(
                    r.x, r.y, r.w, r.h,
                    rgba8_scale_alpha(bg, alpha), rgba8_scale_alpha(b_col, alpha),
                    RADIUS_SM, Float32(1.0), Float32(1.0),
                    UI_FLAG_BORDER | UI_FLAG_TOP_BEVEL,
                )
            self.draw_text_in_rect(r, label_text, btn_font, rgba8_scale_alpha(self.studio_theme.text_primary, alpha), UI_ALIGN_CENTER, UI_FONT_REGULAR, Float32(8.0), True)
        else:
            var bg = self.theme.bg_widget
            if pressed:
                bg = self.theme.bg_widget_active
            elif hovered:
                bg = self.theme.bg_widget_hover
            var b_col = self.theme.focus_ring if focused else self.theme.border
            var b_w = Float32(2.0) if focused else Float32(1.0)
            self.draw_list.add_rect_styled(
                r.x, r.y, r.w, r.h,
                bg, b_col,
                self.theme.corner_radius,
                b_w, 1.0,
                UI_FLAG_BORDER | UI_FLAG_VERT_GRADIENT,
            )
            self.draw_text_in_rect(r, label_text, self.theme.font_size, self.theme.text_primary, UI_ALIGN_CENTER, UI_FONT_REGULAR, Float32(6.0))
        self._emit_a11y_node(wid, A11Y_ROLE_BUTTON, label_text if label_text.byte_length() > 0 else id, r, disabled=dis)
        return clicked

    def checkbox(mut self, id: String, label_text: String, mut checked: Bool) -> Bool:
        var wid = self.widget_id(id)
        var box_sz = self.theme.row_height - Float32(4.0)
        var total_w = box_sz + Float32(8.0) + self._measure_text(label_text, self.theme.font_size) + Float32(8.0)
        var r = self._alloc_item_rect(wid, total_w, self.theme.row_height)
        self._register_focusable(wid)
        self.set_focus_label(wid, label_text if label_text.byte_length() > 0 else id)

        var blocked = self._blocked_by_modal()
        var ptr_blocked = blocked or self._is_pointer_blocked_by_popup(wid)
        var hovered = (not ptr_blocked) and r.contains(self.mouse_x, self.mouse_y)
        var toggled = False
        if hovered:
            self.hovered_id = wid
            self.hovered_rect = self._clip_hovered_rect(r)
            if self.mouse_pressed_l:
                self._set_focused(wid)
                checked = not checked
                toggled = True
        if (not blocked) and self.focused_id == wid and (self.key_enter_pressed or self.key_space_pressed or self.pad_confirm):
            checked = not checked
            toggled = True

        var focused = (not blocked) and self.focused_id == wid and ((not self.dock_style_v2) or self.focus_visible)
        var bx = r.x + Float32(2.0)
        var by = r.y + Float32(2.0)
        self.draw_list.add_rect(
            bx, by, box_sz, box_sz,
            self.theme.accent if checked else (self.theme.bg_widget_hover if hovered else self.theme.bg_widget),
            3.0,
            Float32(2.0) if focused else Float32(1.0),
            self.theme.focus_ring if focused else self.theme.border,
        )
        if checked:
            self.draw_list.add_line(bx + box_sz * Float32(0.22), by + box_sz * Float32(0.52), bx + box_sz * Float32(0.44), by + box_sz * Float32(0.76), 2.2, pack_rgba8(255, 255, 255, 255))
            self.draw_list.add_line(bx + box_sz * Float32(0.44), by + box_sz * Float32(0.76), bx + box_sz * Float32(0.80), by + box_sz * Float32(0.24), 2.2, pack_rgba8(255, 255, 255, 255))

        self._draw_text(label_text, bx + box_sz + Float32(8.0), r.y + Float32(3.0), self.theme.font_size, self.theme.text_primary)
        self._emit_a11y_node(wid, A11Y_ROLE_CHECKBOX, label_text if label_text.byte_length() > 0 else id, r, checked=checked, disabled=self.is_disabled())
        return toggled

    def slider_float(
        mut self,
        id: String,
        label_text: String,
        mut value: Float32,
        min_val: Float32,
        max_val: Float32,
        w: Float32 = 200.0,
    ) -> Bool:
        var wid = self.widget_id(id)
        var safe_w = w if (isfinite(w) and w > Float32(0.0)) else Float32(200.0)
        var r = self._alloc_item_rect(wid, safe_w, self.theme.row_height)
        self._register_focusable(wid)
        self.set_focus_label(wid, label_text if label_text.byte_length() > 0 else id)

        var blocked = self._blocked_by_modal()
        var ptr_blocked = blocked or self._is_pointer_blocked_by_popup(wid)
        var track_w = r.w * Float32(0.58)
        var track = RectF(r.x, r.y + Float32(3.0), track_w, r.h - Float32(6.0))
        var hovered = (not ptr_blocked) and track.contains(self.mouse_x, self.mouse_y)
        if hovered:
            self.hovered_id = wid
            self.hovered_rect = self._clip_hovered_rect(track)
            if self.mouse_pressed_l:
                self.active_id = wid
                self._set_focused(wid)

        var lo64 = Float64(min_val) if isfinite(min_val) else 0.0
        var hi64 = Float64(max_val) if isfinite(max_val) else (lo64 + 1.0)
        if hi64 < lo64:
            var tmp_b = lo64
            lo64 = hi64
            hi64 = tmp_b
        var span64 = max(1.0e-6, hi64 - lo64)
        var was_finite = isfinite(value)
        var val64 = Float64(value) if was_finite else lo64
        val64 = max(lo64, min(hi64, val64))
        if not was_finite:
            value = Float32(val64)

        var changed = False
        if (not blocked) and self.active_id == wid and self.mouse_down_l:
            if isfinite(self.mouse_x) and isfinite(track.x) and isfinite(track.w):
                var t64 = max(0.0, min(1.0, (Float64(self.mouse_x) - Float64(track.x)) / max(1.0, Float64(track.w))))
                var nv64 = max(lo64, min(hi64, lo64 + t64 * span64))
                var nv = Float32(nv64)
                if not isfinite(nv):
                    nv = Float32(hi64 if t64 >= 0.5 else lo64)
                if (not was_finite) or abs(Float64(nv) - Float64(value)) > 1.0e-6:
                    value = nv
                    changed = True
        elif (not blocked) and self.focused_id == wid:
            if self.key_left_pressed:
                var nv = Float32(max(lo64, val64 - span64 * 0.05))
                if not isfinite(nv):
                    nv = Float32(lo64)
                value = nv
                changed = True
            elif self.key_right_pressed:
                var nv = Float32(min(hi64, val64 + span64 * 0.05))
                if not isfinite(nv):
                    nv = Float32(hi64)
                value = nv
                changed = True

        var cur_v64 = Float64(value) if isfinite(value) else lo64
        var norm = Float32(max(0.0, min(1.0, (cur_v64 - lo64) / span64)))
        var focused = (not blocked) and self.focused_id == wid and ((not self.dock_style_v2) or self.focus_visible)
        self.draw_list.add_rect(
            track.x, track.y, track.w, track.h,
            self.theme.bg_widget,
            self.theme.corner_radius,
            Float32(2.0) if focused else Float32(1.0),
            self.theme.focus_ring if focused else self.theme.border,
        )
        if norm > Float32(0.005):
            self.draw_list.add_rect(track.x + Float32(2.0), track.y + Float32(2.0), max(Float32(2.0), (track.w - Float32(4.0)) * norm), track.h - Float32(4.0), self.theme.accent, self.theme.corner_radius - Float32(1.0))
        self.draw_list.add_circle(track.x + track.w * norm, track.center_y(), Float32(6.0), pack_rgba8(245, 248, 255, 255), 1.5, self.theme.accent)
        self._draw_text(label_text, track.right() + Float32(8.0), r.y + Float32(3.0), self.theme.font_size, self.theme.text_primary)
        self._emit_a11y_node(wid, A11Y_ROLE_SLIDER, label_text if label_text.byte_length() > 0 else id, r, value=format_float2(value), disabled=self.is_disabled())
        return changed

    def drag_float3(
        mut self,
        id: String,
        label_text: String,
        mut v: Vec3,
        speed: Float32 = 0.05,
        min_val: Float32 = -1.0e6,
        max_val: Float32 = 1.0e6,
        w: Float32 = 260.0,
    ) -> Bool:
        var safe_w = w if (isfinite(w) and w > Float32(0.0)) else Float32(260.0)
        var r = self._alloc_item_rect(self.widget_id(id), safe_w, self.theme.row_height)
        var blocked = self._blocked_by_modal()
        var ptr_blocked = blocked or self._is_pointer_blocked_by_popup()
        var comp_w = max(Float32(1.0), (r.w * Float32(0.68) - Float32(8.0)) / Float32(3.0))
        var lo64 = Float64(min_val) if isfinite(min_val) else -1.0e6
        var hi64 = Float64(max_val) if isfinite(max_val) else 1.0e6
        if hi64 < lo64:
            var tmp_b = lo64
            lo64 = hi64
            hi64 = tmp_b
        var sp64 = Float64(speed) if isfinite(speed) else 0.05
        var had_non_finite = (not isfinite(v.x)) or (not isfinite(v.y)) or (not isfinite(v.z))
        var vals = Array[Float32, 3](fill=0.0)
        vals[0] = v.x if isfinite(v.x) else Float32(max(lo64, min(hi64, 0.0)))
        vals[1] = v.y if isfinite(v.y) else Float32(max(lo64, min(hi64, 0.0)))
        vals[2] = v.z if isfinite(v.z) else Float32(max(lo64, min(hi64, 0.0)))
        var axis_cols = Array[UInt32, 3](fill=0)
        axis_cols[0] = pack_rgba8(224, 82, 82, 255)
        axis_cols[1] = pack_rgba8(92, 198, 108, 255)
        axis_cols[2] = pack_rgba8(78, 148, 240, 255)
        var changed = False

        for c in range(3):
            var cid = self.widget_id(id + "#" + String(c))
            self._register_focusable(cid, allow_auto_focus=False)
            var cr = RectF(r.x + Float32(c) * (comp_w + Float32(4.0)), r.y + Float32(2.0), comp_w, r.h - Float32(4.0))
            if not ptr_blocked and cr.contains(self.mouse_x, self.mouse_y):
                self.hovered_id = cid
                self.hovered_rect = self._clip_hovered_rect(cr)
                if self.mouse_pressed_l:
                    self.active_id = cid
                    self._set_focused(cid)
            if not blocked and self.active_id == cid and self.mouse_down_l and (not self.mouse_pressed_l) and isfinite(self.mouse_delta_x) and self.mouse_delta_x != Float32(0.0):
                var nv = Float32(max(lo64, min(hi64, Float64(vals[c]) + Float64(self.mouse_delta_x) * sp64)))
                if isfinite(nv):
                    vals[c] = nv
                    changed = True
            elif not blocked and self.focused_id == cid and (self.key_left_pressed or self.key_right_pressed):
                var step64 = sp64 if self.key_right_pressed else -sp64
                var nv = Float32(max(lo64, min(hi64, Float64(vals[c]) + step64)))
                if isfinite(nv) and nv != vals[c]:
                    vals[c] = nv
                    changed = True
            var comp_focus = self.show_focus_ring(cid)
            self.draw_list.add_rect(cr.x, cr.y, cr.w, cr.h, self.theme.bg_widget, 3.0, Float32(2.0) if comp_focus else Float32(1.0), self.theme.focus_ring if comp_focus else self.theme.border)
            self.draw_list.add_rect(cr.x, cr.y, 3.0, cr.h, axis_cols[c], 1.5)
            var txt = format_float2(vals[c])
            self._draw_text(txt, cr.x + Float32(6.0), cr.y + Float32(2.0), self.theme.font_size * Float32(0.88), self.theme.text_primary)

        if changed or had_non_finite:
            v.x = vals[0]; v.y = vals[1]; v.z = vals[2]
        self._draw_text(label_text, r.x + r.w * Float32(0.68) + Float32(6.0), r.y + Float32(3.0), self.theme.font_size, self.theme.text_primary)
        return changed

    def drag_float(
        mut self,
        id: String,
        label_text: String,
        mut value: Float32,
        speed: Float32 = 0.05,
        min_val: Float32 = -1.0e6,
        max_val: Float32 = 1.0e6,
        w: Float32 = 220.0,
        leading_label: Bool = False,
        unit: String = "",
    ) -> Bool:
        var wid = self.widget_id(id)
        var safe_w = w if (isfinite(w) and w > Float32(0.0)) else Float32(220.0)
        var r = self._alloc_item_rect(wid, safe_w, self.theme.row_height)
        var dis = self.is_disabled()
        if not dis:
            self._register_focusable(wid)
            self.set_focus_label(wid, label_text if label_text.byte_length() > 0 else id)

        var blocked = self._blocked_by_modal() or dis
        var ptr_blocked = blocked or self._is_pointer_blocked_by_popup(wid)
        var field_r = RectF(r.x, r.y + Float32(1.5), max(Float32(20.0), r.w * Float32(0.58)), max(Float32(16.0), r.h - Float32(3.0)))
        if leading_label:
            var column = self._draw_property_label(r, label_text)
            field_r.x = column.x
            field_r.w = column.w
        var hovered = (not ptr_blocked) and field_r.contains(self.mouse_x, self.mouse_y)
        if hovered:
            self.hovered_id = wid
            self.hovered_rect = self._clip_hovered_rect(field_r)
            if self.mouse_pressed_l:
                self.active_id = wid
                self._set_focused(wid)

        var lo64 = Float64(min_val) if isfinite(min_val) else -1.0e6
        var hi64 = Float64(max_val) if isfinite(max_val) else 1.0e6
        if hi64 < lo64:
            var tmp_b = lo64
            lo64 = hi64
            hi64 = tmp_b
        var sp64 = Float64(speed) if (isfinite(speed) and speed > Float32(0.0)) else 0.05
        var was_finite = isfinite(value)
        var val64 = Float64(value) if was_finite else lo64
        var clamped64 = max(lo64, min(hi64, val64))
        if (not was_finite) or abs(clamped64 - val64) > 1.0e-7:
            value = Float32(clamped64)

        var changed = False
        var dragging = (not blocked) and self.active_id == wid and self.mouse_down_l
        if dragging and (not self.mouse_pressed_l) and isfinite(self.mouse_delta_x) and self.mouse_delta_x != Float32(0.0):
            var scale = 0.2 if self.key_shift else 1.0
            var nv64 = max(lo64, min(hi64, clamped64 + Float64(self.mouse_delta_x) * sp64 * scale))
            var nv = Float32(nv64)
            if isfinite(nv) and abs(Float64(nv) - clamped64) > 1.0e-7:
                value = nv
                changed = True
        elif (not blocked) and self.focused_id == wid:
            var step = sp64 * (0.2 if self.key_shift else 1.0)
            if self.key_left_pressed:
                var nv = Float32(max(lo64, clamped64 - step))
                if isfinite(nv):
                    value = nv
                    changed = True
            elif self.key_right_pressed:
                var nv = Float32(min(hi64, clamped64 + step))
                if isfinite(nv):
                    value = nv
                    changed = True

        var focused = (not blocked) and self.focused_id == wid and ((not self.dock_style_v2) or self.focus_visible)
        if self.dock_style_v2:
            var alpha = Float32(0.45) if dis else Float32(1.0)
            var sp = self.animator.drive_widget(wid, hovered, dragging, focused)
            var hot_t = max(sp[0], sp[1])
            var bg = lerp_rgba8(self.studio_theme.l0_canvas, self.studio_theme.l2_card, hot_t * Float32(0.45))
            var brd = lerp_rgba8(self.studio_theme.border_control, self.studio_theme.border_strong, hot_t)
            if dragging:
                brd = self.studio_theme.accent_primary
            self.draw_list.add_recessed_well(
                field_r.x, field_r.y, field_r.w, field_r.h,
                rgba8_scale_alpha(bg, alpha),
                rgba8_scale_alpha(brd, alpha),
                RADIUS_XS, Float32(1.0),
                focused or dragging,
                self.studio_theme.accent_primary if dragging else self.studio_theme.focus_ring,
            )
            var val_txt = format_float2(value)
            var has_unit = unit.byte_length() > 0
            var unit_sz = self.studio_theme.font_mono
            var unit_w = (self._measure_text_styled(unit, unit_sz, UI_FONT_MONO) + Float32(4.0)) if has_unit else Float32(0.0)
            if hot_t > Float32(0.08):
                # Subtle scrub-direction affordance chevrons on left edge when hovered/dragged
                var sc_col = rgba8_scale_alpha(self.studio_theme.accent_primary if dragging else self.studio_theme.text_muted, hot_t * alpha)
                var cy = field_r.center_y()
                var lx = field_r.x + Float32(6.5)
                self.draw_list.add_line(lx + Float32(2.0), cy - Float32(2.5), lx, cy, Float32(1.2), sc_col)
                self.draw_list.add_line(lx, cy, lx + Float32(2.0), cy + Float32(2.5), Float32(1.2), sc_col)
                self.draw_list.add_line(lx + Float32(4.5), cy - Float32(2.5), lx + Float32(6.5), cy, Float32(1.2), sc_col)
                self.draw_list.add_line(lx + Float32(6.5), cy, lx + Float32(4.5), cy + Float32(2.5), Float32(1.2), sc_col)
            var val_r = RectF(field_r.x + Float32(6.0), field_r.y, max(Float32(12.0), field_r.w - Float32(12.0) - unit_w), field_r.h)
            self.draw_text_in_rect(val_r, val_txt, self.studio_theme.font_mono, rgba8_scale_alpha(self.studio_theme.text_primary, alpha), UI_ALIGN_RIGHT, UI_FONT_MONO, Float32(0.0), True)
            if has_unit:
                var ur = RectF(field_r.right() - unit_w - Float32(4.0), field_r.y, unit_w, field_r.h)
                self.draw_text_in_rect(ur, unit, unit_sz, rgba8_scale_alpha(self.studio_theme.text_muted, alpha), UI_ALIGN_RIGHT, UI_FONT_MONO)
        else:
            var bg = self.theme.bg_widget_active if dragging else (self.theme.bg_widget_hover if hovered else self.theme.bg_widget)
            self.draw_list.add_rect(
                field_r.x, field_r.y, field_r.w, field_r.h,
                bg, 3.0,
                Float32(2.0) if focused else Float32(1.0),
                self.theme.focus_ring if focused else self.theme.border,
            )
            self.draw_text_in_rect(field_r, format_float2(value), self.theme.font_size * Float32(0.88), self.theme.text_primary, UI_ALIGN_LEFT, UI_FONT_MONO, Float32(6.0))
        if not leading_label:
            var lbl_r = RectF(field_r.right() + Float32(8.0), r.y, max(Float32(10.0), r.right() - field_r.right() - Float32(8.0)), r.h)
            self.draw_text_in_rect(lbl_r, label_text, self.studio_theme.font_body if self.dock_style_v2 else self.theme.font_size, self.theme.text_primary)
        return changed

    def combo_box(
        mut self,
        id: String,
        label_text: String,
        mut selected_idx: Int,
        items: List[String],
        w: Float32 = 220.0,
        leading_label: Bool = False,
    ) -> Bool:
        var wid = self.widget_id(id)
        var safe_w = w if (isfinite(w) and w > Float32(0.0)) else Float32(220.0)
        var r = self._alloc_item_rect(wid, safe_w, self.theme.row_height)
        var dis = self.is_disabled()
        if not dis:
            self._register_focusable(wid)
            self.set_focus_label(wid, label_text if label_text.byte_length() > 0 else id)

        var blocked = self._blocked_by_modal() or dis
        var ptr_blocked = blocked or self._is_pointer_blocked_by_popup(wid)
        var box_r = RectF(r.x, r.y + Float32(1.5), max(Float32(24.0), r.w * Float32(0.58)), max(Float32(16.0), r.h - Float32(3.0)))
        if leading_label:
            var column = self._draw_property_label(r, label_text)
            box_r.x = column.x
            box_r.w = column.w
        var hovered = (not ptr_blocked) and box_r.contains(self.mouse_x, self.mouse_y)
        var just_opened_popup = False
        var toggled_by_click = False
        if hovered:
            self.hovered_id = wid
            self.hovered_rect = self._clip_hovered_rect(box_r)
            if self.mouse_pressed_l:
                self._set_focused(wid)
                toggled_by_click = True
                if len(items) > 0:
                    if self._open_popup_id == wid:
                        self._open_popup_id = 0
                        self._popup_kind = 0
                    else:
                        self._open_popup_id = wid
                        self._popup_kind = 1
                        just_opened_popup = True

        if (not blocked) and (not toggled_by_click) and self.focused_id == wid and (self.key_enter_pressed or self.key_space_pressed or self.pad_confirm):
            if len(items) > 0:
                if self._open_popup_id == wid:
                    self._open_popup_id = 0
                    self._popup_kind = 0
                else:
                    self._open_popup_id = wid
                    self._popup_kind = 1
                    just_opened_popup = True

        var changed = False
        if not blocked and self._open_popup_id == wid and len(items) > 0:
            self._popup_seen = True
            var row_h = self.studio_theme.row_height if self.dock_style_v2 else self.theme.row_height
            var pad_v = Float32(6.0) if self.dock_style_v2 else Float32(4.0)
            var drop_h = Float32(len(items)) * row_h + pad_v
            var drop_y = box_r.bottom() + Float32(3.0)
            if drop_y + drop_h > self.screen_h and box_r.y - drop_h - Float32(3.0) >= Float32(0.0):
                drop_y = box_r.y - drop_h - Float32(3.0)
            var drop_r = RectF(box_r.x, drop_y, box_r.w, drop_h)

            var hover_row = -1
            if not just_opened_popup:
                if drop_r.contains(self.mouse_x, self.mouse_y):
                    self.hovered_id = wid
                    self.hovered_rect = drop_r
                    self._popup_consumed_click = True
                    self._popup_consumed_rect = drop_r
                    var rel_y = self.mouse_y - (drop_r.y + pad_v * Float32(0.5))
                    var idx = Int(rel_y / max(Float32(1.0), row_h))
                    if idx >= 0 and idx < len(items):
                        hover_row = idx
                        if self.mouse_pressed_l:
                            if selected_idx != idx:
                                selected_idx = idx
                                changed = True
                            self._open_popup_id = 0
                            self._popup_kind = 0
                elif self.mouse_pressed_l and not hovered:
                    self._open_popup_id = 0
                    self._popup_kind = 0

                if self._open_popup_id == wid:
                    if self.key_esc_pressed:
                        self._open_popup_id = 0
                        self._popup_kind = 0
                    elif self.key_down_pressed:
                        selected_idx = (selected_idx + 1) % len(items) if selected_idx >= 0 else 0
                        changed = True
                    elif self.key_up_pressed:
                        selected_idx = (selected_idx - 1 + len(items)) % len(items) if selected_idx >= 0 else 0
                        changed = True
                    elif self.key_enter_pressed and not hovered:
                        self._open_popup_id = 0
                        self._popup_kind = 0

            if self._open_popup_id == wid:
                self._popup_kind = 1
                self._popup_rect = drop_r
                self._popup_owner_rect = box_r
                # Copy the item list only when it changed, not every frame the popup is open.
                var same_items = self._popup_combo_owner == wid and len(self._popup_combo_items) == len(items)
                if same_items:
                    for ii in range(len(items)):
                        if self._popup_combo_items[ii] != items[ii]:
                            same_items = False
                            break
                if not same_items:
                    self._popup_combo_items = items.copy()
                    self._popup_combo_owner = wid
                self._popup_combo_sel = selected_idx
                self._popup_combo_hover = hover_row

        var is_open = self._open_popup_id == wid
        var focused = (not blocked) and self.focused_id == wid and ((not self.dock_style_v2) or self.focus_visible)
        var preview = items[selected_idx] if (selected_idx >= 0 and selected_idx < len(items)) else String("")
        if self.dock_style_v2:
            var alpha = Float32(0.45) if dis else Float32(1.0)
            var sp = self.animator.drive_widget(wid, hovered, is_open, focused)
            var bg = lerp_rgba8(self.studio_theme.l3_raised, self.studio_theme.l3_hover, max(sp[0], Float32(0.6) if is_open else Float32(0.0)))
            var brd = self.studio_theme.accent_primary if is_open else lerp_rgba8(self.studio_theme.border_control, self.studio_theme.border_strong, sp[0])
            if sp[2] > Float32(0.02):
                self.draw_list.add_glow_rect(
                    box_r.x, box_r.y, box_r.w, box_r.h,
                    rgba8_scale_alpha(bg, alpha),
                    rgba8_scale_alpha(self.studio_theme.focus_ring, sp[2]),
                    RADIUS_SM, Float32(2.5) + Float32(3.5) * sp[2], Float32(1.2), UI_FLAG_TOP_BEVEL,
                )
            else:
                self.draw_list.add_rect_styled(
                    box_r.x, box_r.y, box_r.w, box_r.h,
                    rgba8_scale_alpha(bg, alpha), rgba8_scale_alpha(brd, alpha),
                    RADIUS_SM, Float32(1.0), Float32(1.0), UI_FLAG_BORDER | UI_FLAG_TOP_BEVEL,
                )
            var txt_r = RectF(box_r.x + Float32(8.0), box_r.y, max(Float32(12.0), box_r.w - Float32(26.0)), box_r.h)
            self.draw_text_in_rect(txt_r, preview, self.studio_theme.font_body, rgba8_scale_alpha(self.studio_theme.text_primary, alpha), UI_ALIGN_LEFT, UI_FONT_REGULAR, Float32(0.0), True)
            var chev_col = rgba8_scale_alpha(self.studio_theme.accent_primary if is_open else (self.studio_theme.text_primary if hovered else self.studio_theme.text_muted), alpha)
            draw_studio_chevron(
                self.draw_list,
                box_r.right() - Float32(17.0),
                box_r.center_y() - Float32(5.5),
                Float32(11.0),
                chev_col,
                Float32(1.0),
                Float32(1.4),
            )
        else:
            self.draw_list.add_rect(
                box_r.x, box_r.y, box_r.w, box_r.h,
                self.theme.bg_widget_hover if hovered else self.theme.bg_widget,
                3.0,
                Float32(2.0) if focused else Float32(1.0),
                self.theme.focus_ring if focused else self.theme.border,
            )
            self.draw_text_in_rect(RectF(box_r.x + Float32(6.0), box_r.y, max(Float32(8.0), box_r.w - Float32(22.0)), box_r.h), preview, self.theme.font_size * Float32(0.88), self.theme.text_primary, UI_ALIGN_LEFT, UI_FONT_REGULAR, Float32(0.0), True)
            var ax = box_r.right() - Float32(10.0)
            var ay = box_r.center_y()
            self.draw_list.add_line(ax - Float32(4.0), ay - Float32(2.0), ax, ay + Float32(2.5), 1.5, self.theme.text_muted)
            self.draw_list.add_line(ax, ay + Float32(2.5), ax + Float32(4.0), ay - Float32(2.0), 1.5, self.theme.text_muted)
        if not leading_label:
            var lbl_r = RectF(box_r.right() + Float32(8.0), r.y, max(Float32(10.0), r.right() - box_r.right() - Float32(8.0)), r.h)
            self.draw_text_in_rect(lbl_r, label_text, self.studio_theme.font_body if self.dock_style_v2 else self.theme.font_size, self.theme.text_primary)
        return changed

    def color_edit3(
        mut self,
        id: String,
        label_text: String,
        mut color: Vec3,
        min_val: Float32 = 0.0,
        max_val: Float32 = 1.0,
        w: Float32 = 260.0,
        leading_label: Bool = False,
    ) -> Bool:
        var wid = self.widget_id(id)
        var safe_w = w if (isfinite(w) and w > Float32(0.0)) else Float32(260.0)
        var row_h = self.theme.row_height
        var sw_sz = max(Float32(12), row_h - 4)
        var numeric_font = self.studio_theme.font_mono if self.dock_style_v2 else (self.theme.font_size * Float32(0.84))
        var cell_min = self._measure_text_styled(format_float2(max_val), numeric_font, UI_FONT_MONO if self.dock_style_v2 else UI_FONT_REGULAR) + 10
        var channels_w = cell_min * 3 + 8
        var stacked = leading_label and (safe_w < Float32(236.0) or safe_w * (1 - INSPECTOR_LABEL_RATIO) < sw_sz + 4 + channels_w)
        var cols = 1 if stacked and safe_w < channels_w else 3
        var r = self._alloc_item_rect(wid, safe_w, row_h * Float32(1 + 3 // cols) if stacked else row_h)
        var dis = self.is_disabled()
        if not dis:
            self._register_focusable(wid)

        var blocked = self._blocked_by_modal() or dis
        var ptr_blocked = blocked or self._is_pointer_blocked_by_popup(wid)
        var lo64 = Float64(min_val) if isfinite(min_val) else 0.0
        var hi64 = Float64(max_val) if isfinite(max_val) else 1.0
        if hi64 < lo64:
            var tmp_b = lo64
            lo64 = hi64
            hi64 = tmp_b
        var span64 = max(1.0e-6, hi64 - lo64)

        var had_non_finite = (not isfinite(color.x)) or (not isfinite(color.y)) or (not isfinite(color.z))
        var vals = Array[Float32, 3](fill=0.0)
        vals[0] = Float32(max(lo64, min(hi64, Float64(color.x)))) if isfinite(color.x) else Float32(max(lo64, min(hi64, 0.0)))
        vals[1] = Float32(max(lo64, min(hi64, Float64(color.y)))) if isfinite(color.y) else Float32(max(lo64, min(hi64, 0.0)))
        vals[2] = Float32(max(lo64, min(hi64, Float64(color.z)))) if isfinite(color.z) else Float32(max(lo64, min(hi64, 0.0)))

        var sw_r = RectF(r.x, r.y + Float32(2.0), sw_sz, sw_sz)
        var field_end = r.x + r.w * Float32(0.68)
        if stacked:
            sw_r.x = r.right() - sw_sz
            var cap_r = RectF(r.x + Float32(2.0), sw_r.y, max(Float32(0), r.w - sw_sz - Float32(8.0)), sw_r.h)
            self.draw_text_in_rect(cap_r, label_text, self.studio_theme.font_body, self.studio_theme.text_secondary, UI_ALIGN_LEFT, UI_FONT_REGULAR, Float32(0.0), True)
            field_end = r.right()
        elif leading_label:
            var column = self._draw_property_label(r, label_text)
            sw_r.x = column.x
            field_end = column.right()
        var sw_hov = (not ptr_blocked) and sw_r.contains(self.mouse_x, self.mouse_y)
        if sw_hov:
            self.hovered_id = wid
            self.hovered_rect = self._clip_hovered_rect(sw_r)
            if self.mouse_pressed_l:
                self._set_focused(wid)
                if self._open_popup_id == wid:
                    self._open_popup_id = 0
                    self._popup_kind = 0
                else:
                    self._open_popup_id = wid
                    self._popup_kind = 2

        var field_start = sw_r.right() + Float32(4.0)
        if stacked:
            field_start = r.x
        var comp_w = max(Float32(16), (field_end - field_start - Float32(cols - 1) * 4) / Float32(cols))
        var channel_y = r.y + row_h if stacked else r.y
        var axis_cols = Array[UInt32, 3](fill=0)
        axis_cols[0] = self.studio_theme.axis_x if self.dock_style_v2 else pack_rgba8(224, 82, 82, 255)
        axis_cols[1] = self.studio_theme.axis_y if self.dock_style_v2 else pack_rgba8(92, 198, 108, 255)
        axis_cols[2] = self.studio_theme.axis_z if self.dock_style_v2 else pack_rgba8(78, 148, 240, 255)

        var changed = False
        for c in range(3):
            var cid = self.widget_id(id + "#c" + String(c))
            if not dis:
                self._register_focusable(cid, allow_auto_focus=False)
            var cr = RectF(field_start + Float32(c % cols) * (comp_w + 4), channel_y + Float32(c // cols) * row_h + 2, comp_w, row_h - 4)
            var c_hov = (not ptr_blocked) and cr.contains(self.mouse_x, self.mouse_y)
            if c_hov:
                self.hovered_id = cid
                self.hovered_rect = self._clip_hovered_rect(cr)
                if self.mouse_pressed_l:
                    self.active_id = cid
                    self._set_focused(cid)
            var c_drag = (not blocked) and self.active_id == cid and self.mouse_down_l
            if c_drag and (not self.mouse_pressed_l) and isfinite(self.mouse_delta_x) and self.mouse_delta_x != Float32(0.0):
                var fine = 0.0015 if self.key_shift else 0.005
                var nv = Float32(max(lo64, min(hi64, Float64(vals[c]) + Float64(self.mouse_delta_x) * fine)))
                if isfinite(nv) and abs(Float64(nv) - Float64(vals[c])) > 1.0e-7:
                    vals[c] = nv
                    changed = True
            elif not blocked and self.focused_id == cid and (self.key_left_pressed or self.key_right_pressed):
                var step64 = span64 * 0.01 if self.key_right_pressed else -span64 * 0.01
                var nv = Float32(max(lo64, min(hi64, Float64(vals[c]) + step64)))
                if isfinite(nv) and nv != vals[c]:
                    vals[c] = nv
                    changed = True
            var comp_focus = self.show_focus_ring(cid)
            if self.dock_style_v2:
                var brd = axis_cols[c] if c_drag else (self.studio_theme.focus_ring if comp_focus else (self.studio_theme.border_strong if c_hov else self.studio_theme.border_control))
                self.draw_list.add_recessed_well(cr.x, cr.y, cr.w, cr.h, self.studio_theme.l0_canvas, brd, RADIUS_XS, Float32(1.0), c_drag or comp_focus, axis_cols[c] if c_drag else self.studio_theme.focus_ring)
                self.draw_list.add_rounded_rect_ex(
                    cr.x + Float32(1.0), cr.y + Float32(1.0), Float32(2.5), max(Float32(2.0), cr.h - Float32(2.0)),
                    axis_cols[c], RADIUS_XS - Float32(1.0), Float32(0.0), Float32(0.0), RADIUS_XS - Float32(1.0),
                )
                var vr = RectF(cr.x + Float32(4.0), cr.y, max(Float32(8.0), cr.w - Float32(8.0)), cr.h)
                self.draw_text_in_rect(vr, format_float2(vals[c]), numeric_font, self.studio_theme.text_primary, UI_ALIGN_RIGHT, UI_FONT_MONO, Float32(0.0), True)
            else:
                self.draw_list.add_rect(cr.x, cr.y, cr.w, cr.h, self.theme.bg_widget, 3.0, Float32(2.0) if comp_focus else Float32(1.0), self.theme.focus_ring if comp_focus else self.theme.border)
                self.draw_list.add_rect(cr.x, cr.y, 3.0, cr.h, axis_cols[c], 1.5)
                self.draw_text_in_rect(RectF(cr.x + Float32(6.0), cr.y, max(Float32(8.0), cr.w - Float32(8.0)), cr.h), format_float2(vals[c]), numeric_font, self.theme.text_primary)

        if not blocked and self._open_popup_id == wid:
            self._popup_seen = True
            var pad = Float32(8.0) if self.dock_style_v2 else Float32(6.0)
            var pop_h = Float32(3.0) * row_h + pad * Float32(2.0)
            var pop_y = sw_r.bottom() + Float32(3.0)
            if pop_y + pop_h > self.screen_h and sw_r.y - pop_h - Float32(3.0) >= Float32(0.0):
                pop_y = sw_r.y - pop_h - Float32(3.0)
            var pop_x = min(sw_r.x, max(Float32(0), self.screen_w - 188)) if leading_label else sw_r.x
            var pop_r = RectF(pop_x, pop_y, Float32(188.0), pop_h)
            if pop_r.contains(self.mouse_x, self.mouse_y):
                self.hovered_id = wid
                self.hovered_rect = pop_r
                self._popup_consumed_click = True
                self._popup_consumed_rect = pop_r
            elif self.mouse_pressed_l and not sw_hov:
                self._open_popup_id = 0
                self._popup_kind = 0
            if self.key_esc_pressed:
                self._open_popup_id = 0
                self._popup_kind = 0
            if self._open_popup_id == wid:
                var bar_w = max(Float32(12.0), pop_r.w - pad * Float32(2.0))
                for c in range(3):
                    var pid = self.widget_id(id + "#pop" + String(c))
                    var br = RectF(pop_r.x + pad, pop_r.y + pad + Float32(c) * row_h + Float32(2.0), bar_w, max(Float32(6.0), row_h - Float32(6.0)))
                    if br.contains(self.mouse_x, self.mouse_y) and self.mouse_pressed_l:
                        self.active_id = pid
                    if self.active_id == pid and self.mouse_down_l and isfinite(self.mouse_x):
                        var t64 = max(0.0, min(1.0, (Float64(self.mouse_x) - Float64(br.x)) / Float64(bar_w)))
                        var nv = Float32(max(lo64, min(hi64, lo64 + t64 * span64)))
                        if isfinite(nv) and abs(Float64(nv) - Float64(vals[c])) > 1.0e-7:
                            vals[c] = nv
                            changed = True
                self._popup_kind = 2
                self._popup_rect = pop_r
                self._popup_owner_rect = sw_r
                self._popup_color = Vec3(
                    Float32((Float64(vals[0]) - lo64) / span64),
                    Float32((Float64(vals[1]) - lo64) / span64),
                    Float32((Float64(vals[2]) - lo64) / span64),
                )

        if changed or had_non_finite or color.x != vals[0] or color.y != vals[1] or color.z != vals[2]:
            color.x = vals[0]; color.y = vals[1]; color.z = vals[2]

        var r8 = Int(max(Float32(0.0), min(Float32(1.0), color.x)) * Float32(255.0) + Float32(0.5))
        var g8 = Int(max(Float32(0.0), min(Float32(1.0), color.y)) * Float32(255.0) + Float32(0.5))
        var b8 = Int(max(Float32(0.0), min(Float32(1.0), color.z)) * Float32(255.0) + Float32(0.5))
        if self.dock_style_v2:
            self.draw_list.add_rect_styled(
                sw_r.x, sw_r.y, sw_r.w, sw_r.h,
                pack_rgba8(r8, g8, b8, 255),
                self.studio_theme.accent_primary if (self._open_popup_id == wid) else (self.studio_theme.border_strong if sw_hov else self.studio_theme.border_control),
                RADIUS_XS, Float32(1.0), Float32(1.0), UI_FLAG_BORDER | UI_FLAG_TOP_BEVEL,
            )
            # Subtle inner hairline so pure-black Emissive (0,0,0) swatch remains clearly legible
            if r8 + g8 + b8 < 48:
                self.draw_list.add_rect(
                    sw_r.x + Float32(1.5), sw_r.y + Float32(1.5),
                    max(Float32(2.0), sw_r.w - Float32(3.0)), max(Float32(2.0), sw_r.h - Float32(3.0)),
                    0, max(Float32(1.0), RADIUS_XS - Float32(1.5)), Float32(1.0), pack_rgba8(255, 255, 255, 28),
                )
        else:
            self.draw_list.add_rect(sw_r.x, sw_r.y, sw_r.w, sw_r.h, pack_rgba8(r8, g8, b8, 255), 3.0, 1.0, self.theme.border)
        if not leading_label:
            var lbl_r = RectF(field_end + Float32(6.0), r.y, max(Float32(10.0), r.right() - field_end - Float32(6.0)), r.h)
            self.draw_text_in_rect(lbl_r, label_text, self.studio_theme.font_body if self.dock_style_v2 else self.theme.font_size, self.theme.text_primary)
        return changed

    def color_edit4(
        mut self,
        id: String,
        label_text: String,
        mut r_ch: Float32,
        mut g_ch: Float32,
        mut b_ch: Float32,
        mut a_ch: Float32,
        w: Float32 = 300.0,
        show_hex: Bool = True,
    ) -> Bool:
        """RGBA color editor with checkerboard alpha swatch, 4 drag channels, HSV sync & `#RRGGBBAA` badge."""
        var wid = self.widget_id(id)
        var safe_w = w if (isfinite(w) and w > Float32(0.0)) else Float32(300.0)
        var row_h = self.theme.row_height
        var r = self._alloc_item_rect(wid, safe_w, row_h)
        var dis = self.is_disabled()
        if not dis:
            self.register_focusable_rect(wid, r)
            self.set_focus_label(wid, label_text if label_text.byte_length() > 0 else id)

        var blocked = self._blocked_by_modal() or dis
        var ptr_blocked = blocked or self._is_pointer_blocked_by_popup(wid)
        var vals = List[Float32](length=4, fill=0.0)
        vals[0] = max(Float32(0.0), min(Float32(1.0), r_ch)) if isfinite(r_ch) else Float32(0.0)
        vals[1] = max(Float32(0.0), min(Float32(1.0), g_ch)) if isfinite(g_ch) else Float32(0.0)
        vals[2] = max(Float32(0.0), min(Float32(1.0), b_ch)) if isfinite(b_ch) else Float32(0.0)
        vals[3] = max(Float32(0.0), min(Float32(1.0), a_ch)) if isfinite(a_ch) else Float32(1.0)

        var sw_sz = max(Float32(12.0), row_h - Float32(4.0))
        var sw_r = RectF(r.x, r.y + Float32(2.0), sw_sz, sw_sz)
        var hex_w = Float32(68.0) if show_hex else Float32(0.0)
        var field_start = sw_r.right() + Float32(4.0)
        var field_end = max(field_start + Float32(64.0), r.right() - hex_w - (Float32(4.0) if show_hex else Float32(0.0)))
        var comp_w = max(Float32(14.0), (field_end - field_start - Float32(12.0)) * Float32(0.25))
        var numeric_font = self.studio_theme.font_mono if self.dock_style_v2 else (self.theme.font_size * Float32(0.82))
        var axis_cols = List[UInt32](length=4, fill=0)
        axis_cols[0] = pack_rgba8(224, 82, 82, 255)
        axis_cols[1] = pack_rgba8(92, 198, 108, 255)
        axis_cols[2] = pack_rgba8(78, 148, 240, 255)
        axis_cols[3] = pack_rgba8(190, 196, 210, 255)

        var changed = False
        for c in range(4):
            var cid = self.widget_id(id + "#rgba" + String(c))
            var cr = RectF(field_start + Float32(c) * (comp_w + Float32(4.0)), r.y + Float32(2.0), comp_w, row_h - Float32(4.0))
            if not dis:
                self.register_focusable_rect(cid, cr, allow_auto_focus=False)
            var c_hov = (not ptr_blocked) and cr.contains(self.mouse_x, self.mouse_y)
            if c_hov:
                self.hovered_id = cid
                self.hovered_rect = self._clip_hovered_rect(cr)
                if self.mouse_pressed_l:
                    self.active_id = cid
                    self._set_focused(cid)
            var c_drag = (not blocked) and self.active_id == cid and self.mouse_down_l
            if c_drag and (not self.mouse_pressed_l) and isfinite(self.mouse_delta_x) and self.mouse_delta_x != Float32(0.0):
                var fine = Float32(0.0015) if self.key_shift else Float32(0.005)
                var nv = max(Float32(0.0), min(Float32(1.0), vals[c] + self.mouse_delta_x * fine))
                if nv != vals[c]:
                    vals[c] = nv
                    changed = True
            elif (not blocked) and self.focused_id == cid and (self.key_left_pressed or self.key_right_pressed):
                var step = Float32(0.02) if self.key_right_pressed else Float32(-0.02)
                var nv = max(Float32(0.0), min(Float32(1.0), vals[c] + step))
                if nv != vals[c]:
                    vals[c] = nv
                    changed = True
            var comp_focus = self.show_focus_ring(cid)
            self.draw_list.add_rect(
                cr.x, cr.y, cr.w, cr.h,
                self.theme.bg_widget,
                3.0,
                Float32(2.0) if comp_focus else Float32(1.0),
                self.theme.focus_ring if comp_focus else self.theme.border,
            )
            self.draw_list.add_rect(cr.x, cr.y, Float32(2.5), cr.h, axis_cols[c], Float32(1.0))
            self.draw_text_in_rect(
                RectF(cr.x + Float32(4.0), cr.y, max(Float32(8.0), cr.w - Float32(6.0)), cr.h),
                format_float2(vals[c]),
                numeric_font,
                self.theme.text_primary,
                UI_ALIGN_RIGHT,
                UI_FONT_MONO,
            )

        if changed or r_ch != vals[0] or g_ch != vals[1] or b_ch != vals[2] or a_ch != vals[3]:
            r_ch = vals[0]
            g_ch = vals[1]
            b_ch = vals[2]
            a_ch = vals[3]

        # Checkerboard + RGBA color swatch
        var half = sw_sz * Float32(0.5)
        self.draw_list.add_rect(sw_r.x, sw_r.y, half, half, pack_rgba8(180, 180, 180, 255))
        self.draw_list.add_rect(sw_r.x + half, sw_r.y, half, half, pack_rgba8(110, 110, 110, 255))
        self.draw_list.add_rect(sw_r.x, sw_r.y + half, half, half, pack_rgba8(110, 110, 110, 255))
        self.draw_list.add_rect(sw_r.x + half, sw_r.y + half, half, half, pack_rgba8(180, 180, 180, 255))
        var r8 = Int(vals[0] * Float32(255.0) + Float32(0.5))
        var g8 = Int(vals[1] * Float32(255.0) + Float32(0.5))
        var b8 = Int(vals[2] * Float32(255.0) + Float32(0.5))
        var a8 = Int(vals[3] * Float32(255.0) + Float32(0.5))
        self.draw_list.add_rect(sw_r.x, sw_r.y, sw_r.w, sw_r.h, pack_rgba8(r8, g8, b8, a8), Float32(3.0), Float32(1.0), self.theme.border)
        if show_hex:
            var hex_r = RectF(field_end + Float32(4.0), r.y + Float32(2.0), hex_w, row_h - Float32(4.0))
            self.draw_list.add_rect(hex_r.x, hex_r.y, hex_r.w, hex_r.h, self.theme.bg_window, Float32(3.0), Float32(1.0), self.theme.border)
            self.draw_text_in_rect(hex_r, rgba_to_hex(vals[0], vals[1], vals[2], vals[3]), numeric_font, self.theme.text_muted, UI_ALIGN_CENTER, UI_FONT_MONO)
        return changed

    # ---- Clipboard & IME API ----

    def set_clipboard(mut self, text: String):
        self.clipboard_text = text

    def get_clipboard(self) -> String:
        return self.clipboard_text

    def has_clipboard_out(self) -> Bool:
        return self.clipboard_out_dirty

    def take_clipboard_out(mut self) -> String:
        var s = self.clipboard_out
        self.clipboard_out = ""
        self.clipboard_out_dirty = False
        return s

    def wants_clipboard_paste(self, input: InputState) -> Bool:
        var ctrl = input.key_down(UI_KEY_LEFT_CTRL) or input.key_down(UI_KEY_RIGHT_CTRL)
        return ctrl and input.key_pressed(UI_KEY_V) and not self.ime_active

    def set_cursor_shape(mut self, shape: Int):
        """Requests a semantic cursor shape (`UI_CURSOR_*` / `wp_cursor_shape_device_v1`) for this frame."""
        self.cursor_shape = shape
        self._cursor_shape_explicit = True

    def requested_cursor_shape(self) -> Int:
        """Returns the resolved cursor shape for this frame (explicit override > text focus > pointer hover > default)."""
        if self._cursor_shape_explicit:
            return self.cursor_shape
        if self.cursor_shape != UI_CURSOR_DEFAULT:
            return self.cursor_shape
        if self.hovered_id != 0:
            return UI_CURSOR_POINTER
        return UI_CURSOR_DEFAULT

    def set_ime_surrounding_text(
        mut self,
        text: String,
        cursor_byte: Int,
        anchor_byte: Int,
        cause: Int = UI_IME_CAUSE_OTHER,
    ):
        """Records focused text-input UTF-8 surrounding text & byte cursor/anchor for `zwp_text_input_v3`."""
        var blen = text.byte_length()
        self.ime_surrounding_text = text
        self.ime_surrounding_cursor_byte = max(0, min(blen, cursor_byte))
        self.ime_surrounding_anchor_byte = max(0, min(blen, anchor_byte))
        self.ime_surrounding_cause = cause
        self.ime_surrounding_updated = True

    def set_ime_content_type(
        mut self,
        hint: Int = UI_IME_HINT_NONE,
        purpose: Int = UI_IME_PURPOSE_NORMAL,
    ):
        """Records semantic `zwp_text_input_v3.set_content_type(hint, purpose)` hints for the active field."""
        self.ime_content_hint = hint
        self.ime_content_purpose = purpose

    def ime_surrounding_state(self) -> Tuple[String, Int, Int, Int]:
        """Returns `(text, cursor_byte, anchor_byte, cause)` for forwarding to platform `WindowStateResource`."""
        return (
            self.ime_surrounding_text,
            self.ime_surrounding_cursor_byte,
            self.ime_surrounding_anchor_byte,
            self.ime_surrounding_cause,
        )

    def ime_content_type_state(self) -> Tuple[Int, Int]:
        """Returns `(content_hint, content_purpose)` for forwarding to platform `WindowStateResource`."""
        return (self.ime_content_hint, self.ime_content_purpose)

    def set_xkb_modifier_state(
        mut self,
        active_mods: UInt32,
        consumed_mods: UInt32 = UInt32(0),
        preserved_mods: UInt32 = UInt32(0),
    ):
        """Forwards XKB modifier masks including `xkb_types` `preserve[...]` unconsumed shortcut modifiers."""
        self.xkb_active_mods = active_mods
        self.xkb_consumed_mods = consumed_mods
        self.xkb_preserved_mods = preserved_mods

    def effective_xkb_shortcut_mods(self) -> UInt32:
        """Computes effective shortcut modifiers respecting XKB `preserve[...]`:
        `(active & ~consumed) | (active & preserved)`."""
        return (self.xkb_active_mods & (~self.xkb_consumed_mods)) | (
            self.xkb_active_mods & self.xkb_preserved_mods
        )

    def xkb_shortcut_has_mod(self, mod_mask: UInt32) -> Bool:
        """True when all bits in `mod_mask` remain active after XKB consumed/`preserve[...]` resolution."""
        return (self.effective_xkb_shortcut_mods() & mod_mask) == mod_mask

    def set_ime_preedit(mut self, preedit: String, cursor_cp: Int = -1, sel_len: Int = 0):
        self._ime_suppressed = False
        self.ime_preedit = preedit
        self.ime_active = preedit.byte_length() > 0
        if cursor_cp < 0:
            self.ime_cursor_cp = len(decode_utf8(preedit))
        else:
            self.ime_cursor_cp = cursor_cp
        self.ime_sel_len = max(0, sel_len)
        if not self.ime_active:
            self.ime_widget_id = 0
            self.ime_widget_name = ""

    def commit_ime(mut self, text: String):
        self._ime_suppressed = False
        self.ime_commit += text
        self.ime_active = False
        self.ime_preedit = ""
        self.ime_cursor_cp = 0
        self.ime_sel_len = 0

    def cancel_ime(mut self):
        if self._prev_input_ime_active and self.ime_preedit.byte_length() > 0:
            self._ime_suppressed = True
            self._cancelled_ime_preedit = self.ime_preedit
            self._cancelled_ime_cursor_cp = self.ime_cursor_cp
            self._cancelled_ime_sel_len = self.ime_sel_len
        self.ime_active = False
        self.ime_preedit = ""
        self.ime_cursor_cp = 0
        self.ime_sel_len = 0
        self.ime_commit = ""
        self.ime_widget_id = 0
        self.ime_widget_name = ""

    def active_ime_preedit(self, id: String) -> String:
        if not self.ime_active:
            return ""
        var wid = self.widget_id(id)
        if self.ime_widget_id == wid or self.ime_widget_name == id or self.focused_id == wid:
            return self.ime_preedit
        return ""

    # ---- UTF-8 Multi-Byte-Safe TextInput ----

    def text_cursor_codepoint(mut self, id: String) -> Int:
        var st = self._get_state(self.widget_id(id))
        return st.cursor_cp

    def text_scroll_x(mut self, id: String) -> Float32:
        var st = self._get_state(self.widget_id(id))
        return st.scroll_x

    def text_selection_range_cp(mut self, id: String) -> Tuple[Int, Int]:
        var st = self._get_state(self.widget_id(id))
        if st.select_anchor_cp < 0 or st.select_anchor_cp == st.cursor_cp:
            return (st.cursor_cp, st.cursor_cp)
        return (min(st.cursor_cp, st.select_anchor_cp), max(st.cursor_cp, st.select_anchor_cp))

    def text_selection_byte_range(mut self, id: String, text: String) -> Tuple[Int, Int]:
        var codes = decode_utf8(text)
        var rng = self.text_selection_range_cp(id)
        var lo = max(0, min(len(codes), rng[0]))
        var hi = max(0, min(len(codes), rng[1]))
        var b0 = encode_utf8(codes, 0, lo).byte_length()
        var b1 = encode_utf8(codes, 0, hi).byte_length()
        return (b0, b1)

    def text_cursor_byte_offset(mut self, id: String, text: String) -> Int:
        """Returns the exact UTF-8 byte boundary corresponding to `cursor_cp`."""
        var codes = decode_utf8(text)
        var st = self._get_state(self.widget_id(id))
        var cp = max(0, min(len(codes), st.cursor_cp))
        var prefix = encode_utf8(codes, 0, cp)
        return prefix.byte_length()

    @staticmethod
    def _is_grapheme_extend(cp: Int) -> Bool:
        """Unicode UAX #29 Extend / SpacingMark / Variation Selector / Emoji Modifier classes."""
        if (
            (cp >= 0x0300 and cp <= 0x036F)
            or (cp >= 0x1AB0 and cp <= 0x1AFF)
            or (cp >= 0x1DC0 and cp <= 0x1DFF)
            or (cp >= 0x20D0 and cp <= 0x20FF)
            or (cp >= 0xFE20 and cp <= 0xFE2F)
            or (cp >= 0xFE00 and cp <= 0xFE0F)
            or (cp >= 0xE0100 and cp <= 0xE01EF)
            or (cp >= 0x1F3FB and cp <= 0x1F3FF)
            or (cp >= 0xE0020 and cp <= 0xE007F)
            or cp == 0x200C
        ):
            return True
        if (
            (cp >= 0x0591 and cp <= 0x05BD)
            or cp == 0x05BF
            or cp == 0x05C1
            or cp == 0x05C2
            or cp == 0x05C4
            or cp == 0x05C5
            or cp == 0x05C7
            or (cp >= 0x0610 and cp <= 0x061A)
            or (cp >= 0x064B and cp <= 0x065F)
            or cp == 0x0670
            or (cp >= 0x06D6 and cp <= 0x06DC)
            or (cp >= 0x06DF and cp <= 0x06E4)
            or cp == 0x06E7
            or cp == 0x06E8
            or (cp >= 0x06EA and cp <= 0x06ED)
            or (cp >= 0x0900 and cp <= 0x0903)
            or (cp >= 0x093A and cp <= 0x094F)
            or (cp >= 0x0951 and cp <= 0x0957)
            or cp == 0x0962
            or cp == 0x0963
            or cp == 0x0E31
            or (cp >= 0x0E34 and cp <= 0x0E3A)
            or (cp >= 0x0E47 and cp <= 0x0E4E)
        ):
            return True
        return False

    @staticmethod
    def _is_regional_indicator(cp: Int) -> Bool:
        return cp >= 0x1F1E6 and cp <= 0x1F1FF

    @staticmethod
    def _grapheme_boundaries(codes: List[Int]) -> List[Int]:
        """Returns sorted codepoint indices `[0, b1, ..., len(codes)]` at extended grapheme boundaries.

        Never splits combining marks, variation selectors, Fitzpatrick modifiers, paired Regional
        Indicators, CRLF, or ZWJ (`U+200D`) sequences."""
        var n = len(codes)
        var bounds = List[Int](capacity=n + 1)
        bounds.append(0)
        if n == 0:
            return bounds^
        var ri_run = 1 if Self._is_regional_indicator(codes[0]) else 0
        for i in range(1, n):
            var prev = codes[i - 1]
            var cur = codes[i]
            var join = False
            if prev == 13 and cur == 10:
                join = True
            elif cur == 0x200D or prev == 0x200D:
                join = True
            elif Self._is_grapheme_extend(cur):
                join = True
            elif Self._is_regional_indicator(cur) and (ri_run % 2 == 1):
                join = True
            if not join:
                bounds.append(i)
            if Self._is_regional_indicator(cur):
                ri_run += 1
            else:
                ri_run = 0
        bounds.append(n)
        return bounds^

    @staticmethod
    def _prev_grapheme_boundary(codes: List[Int], cp: Int) -> Int:
        var n = len(codes)
        var c = max(0, min(n, cp))
        if c <= 0:
            return 0
        var bounds = Self._grapheme_boundaries(codes)
        var prev = 0
        for i in range(len(bounds)):
            if bounds[i] < c:
                prev = bounds[i]
            else:
                break
        return prev

    @staticmethod
    def _next_grapheme_boundary(codes: List[Int], cp: Int) -> Int:
        var n = len(codes)
        var c = max(0, min(n, cp))
        if c >= n:
            return n
        var bounds = Self._grapheme_boundaries(codes)
        for i in range(len(bounds)):
            if bounds[i] > c:
                return bounds[i]
        return n

    @staticmethod
    def _snap_to_grapheme_boundary(codes: List[Int], cp: Int) -> Int:
        var n = len(codes)
        var c = max(0, min(n, cp))
        if c == 0 or c == n:
            return c
        var bounds = Self._grapheme_boundaries(codes)
        var snapped = 0
        for i in range(len(bounds)):
            if bounds[i] <= c:
                snapped = bounds[i]
            else:
                break
        return snapped

    @staticmethod
    def _grapheme_cluster_range(bounds: List[Int], cp: Int, n: Int) -> Tuple[Int, Int]:
        var c = max(0, min(max(0, n - 1), cp))
        for i in range(len(bounds) - 1):
            if c >= bounds[i] and c < bounds[i + 1]:
                return (bounds[i], bounds[i + 1])
        return (c, min(n, c + 1))

    def _layout_text_visual_spans(
        mut self, text: String, codes: List[Int], size_px: Float32
    ) -> Tuple[List[_TextVisualSpan], Float32, Bool]:
        """Builds visual left-to-right grapheme/cluster spans using `TextShaper` (or BiDi fallback).

        Returns `(spans_in_visual_order, total_width_px, base_is_rtl)`."""
        var n = len(codes)
        var spans = List[_TextVisualSpan]()
        if n == 0:
            return (spans^, Float32(0.0), False)
        var bounds = Self._grapheme_boundaries(codes)
        var bidi = resolve_bidi(codes, BIDI_AUTO)
        var base_is_rtl = (bidi.base_level % 2) == 1

        if self.font.valid and self._uses_shaping():
            var glyphs: List[ShapedGlyph]
            var idx = self._text_entry(text, size_px)
            if idx >= 0 and self._tc_entries[idx].has_glyphs:
                glyphs = self._tc_entries[idx].glyphs.copy()
            else:
                glyphs = self.font.shape_text(text, size_px, BIDI_AUTO)

            if len(glyphs) > 0:
                # Map each glyph's logical cluster into its enclosing grapheme cluster,
                # merging consecutive glyphs in the same grapheme cluster and sub-dividing
                # multi-grapheme ligatures (e.g. `fi`) linearly by grapheme count.
                var g_count = len(glyphs)
                var pen_x = Float32(0.0)
                var gi = 0
                while gi < g_count:
                    var cl0 = max(0, min(n - 1, glyphs[gi].cluster))
                    var gr0 = Self._grapheme_cluster_range(bounds, cl0, n)
                    var span_lo = gr0[0]
                    var span_hi = gr0[1]
                    var is_rtl = glyphs[gi].rtl
                    var adv = glyphs[gi].x_advance if isfinite(glyphs[gi].x_advance) else Float32(0.0)
                    gi += 1
                    while gi < g_count:
                        var cl_next = max(0, min(n - 1, glyphs[gi].cluster))
                        var gr_next = Self._grapheme_cluster_range(bounds, cl_next, n)
                        if gr_next[0] == span_lo and gr_next[1] == span_hi and glyphs[gi].rtl == is_rtl:
                            var a_n = glyphs[gi].x_advance if isfinite(glyphs[gi].x_advance) else Float32(0.0)
                            adv += a_n
                            gi += 1
                        else:
                            break
                    # Check if a GSUB ligature consumed following grapheme clusters within the same run.
                    if not is_rtl:
                        var next_start = span_hi
                        if gi < g_count and not glyphs[gi].rtl:
                            var ncl = max(0, min(n - 1, glyphs[gi].cluster))
                            var ngr = Self._grapheme_cluster_range(bounds, ncl, n)
                            if ngr[0] > span_hi:
                                # Only expand across contiguous LTR clusters if none of them appear later
                                var appears_later = False
                                for kk in range(gi, g_count):
                                    var kcl = glyphs[kk].cluster
                                    if kcl >= span_hi and kcl < ngr[0]:
                                        appears_later = True
                                        break
                                if not appears_later:
                                    next_start = ngr[0]
                        elif gi == g_count and span_hi < n:
                            next_start = n
                        if next_start > span_hi and next_start <= n:
                            var sub_bounds = List[Int]()
                            for bi in range(len(bounds) - 1):
                                if bounds[bi] >= span_lo and bounds[bi + 1] <= next_start:
                                    sub_bounds.append(bi)
                            if len(sub_bounds) > 1:
                                var sub_w = max(Float32(0.0), adv) / Float32(len(sub_bounds))
                                for sbi in range(len(sub_bounds)):
                                    var bidx = sub_bounds[sbi]
                                    spans.append(
                                        _TextVisualSpan(
                                            bounds[bidx],
                                            bounds[bidx + 1],
                                            pen_x + Float32(sbi) * sub_w,
                                            pen_x + Float32(sbi + 1) * sub_w,
                                            False,
                                        )
                                    )
                                pen_x += max(Float32(0.0), adv)
                                continue
                    var x0 = pen_x
                    pen_x += max(Float32(0.0), adv)
                    spans.append(_TextVisualSpan(span_lo, span_hi, x0, pen_x, is_rtl))
                return (spans^, pen_x, base_is_rtl)

        # Fallback (baked non-shaper font or headless without TTF): UAX #9 BiDi run order + grapheme clusters.
        var runs = reorder_line(bidi, 0, n)
        var pen_x = Float32(0.0)
        var fallback_adv = size_px * Float32(0.56)
        for ri in range(len(runs)):
            var run = runs[ri]
            var is_rtl = (run.level % 2) == 1
            var run_clusters = List[Tuple[Int, Int]]()
            for bi in range(len(bounds) - 1):
                var g0 = bounds[bi]
                var g1 = bounds[bi + 1]
                if g0 >= run.start and g0 < run.end:
                    run_clusters.append((g0, min(n, max(g1, g0 + 1))))
            var nc = len(run_clusters)
            for ci in range(nc):
                var idx_c = (nc - 1 - ci) if is_rtl else ci
                var g0 = run_clusters[idx_c][0]
                var g1 = run_clusters[idx_c][1]
                var cw: Float32
                if self.font.valid:
                    cw = self.font.measure(encode_utf8(codes, g0, g1), size_px)
                else:
                    cw = fallback_adv
                if not isfinite(cw) or cw < Float32(0.0):
                    cw = Float32(0.0)
                var x0 = pen_x
                pen_x += cw
                spans.append(_TextVisualSpan(g0, g1, x0, pen_x, is_rtl))
        return (spans^, pen_x, base_is_rtl)

    @staticmethod
    def _caret_x_for_cp(
        spans: List[_TextVisualSpan],
        total_w: Float32,
        base_is_rtl: Bool,
        cp: Int,
        n_codes: Int,
    ) -> Float32:
        """Visual X offset for logical codepoint caret `cp` across LTR/RTL BiDi runs."""
        if len(spans) == 0 or n_codes == 0:
            return Float32(0.0)
        var c = max(0, min(n_codes, cp))
        if c == 0:
            for i in range(len(spans)):
                if spans[i].start_cp == 0:
                    return spans[i].x1 if spans[i].rtl else spans[i].x0
            return total_w if base_is_rtl else Float32(0.0)
        if c >= n_codes:
            for i in range(len(spans)):
                if spans[i].end_cp == n_codes:
                    return spans[i].x0 if spans[i].rtl else spans[i].x1
            return Float32(0.0) if base_is_rtl else total_w
        # Prefer leading edge of the span containing `c`.
        for i in range(len(spans)):
            var sp = spans[i]
            if c >= sp.start_cp and c < sp.end_cp:
                if c == sp.start_cp:
                    return sp.x1 if sp.rtl else sp.x0
                var frac = Float32(c - sp.start_cp) / Float32(max(1, sp.end_cp - sp.start_cp))
                if sp.rtl:
                    return sp.x1 - (sp.x1 - sp.x0) * frac
                return sp.x0 + (sp.x1 - sp.x0) * frac
        # Fallback: trailing edge of the span ending at `c`.
        for i in range(len(spans)):
            var sp = spans[i]
            if sp.end_cp == c:
                return sp.x0 if sp.rtl else sp.x1
        return Float32(0.0) if base_is_rtl else total_w

    @staticmethod
    def _hit_test_visual_x(
        spans: List[_TextVisualSpan],
        total_w: Float32,
        base_is_rtl: Bool,
        rel_x: Float32,
        n_codes: Int,
    ) -> Int:
        """Maps a visual X coordinate inside `text_input` to the nearest logical grapheme boundary."""
        if len(spans) == 0 or n_codes == 0 or not isfinite(rel_x):
            return 0
        if rel_x <= spans[0].x0:
            return spans[0].end_cp if spans[0].rtl else spans[0].start_cp
        var last = len(spans) - 1
        if rel_x >= spans[last].x1:
            return spans[last].start_cp if spans[last].rtl else spans[last].end_cp
        for i in range(len(spans)):
            var sp = spans[i]
            if rel_x <= sp.x1 or i == last:
                var mid = (sp.x0 + sp.x1) * Float32(0.5)
                if sp.rtl:
                    return sp.end_cp if rel_x < mid else sp.start_cp
                return sp.start_cp if rel_x < mid else sp.end_cp
        return n_codes if not base_is_rtl else 0

    def _hit_test_codepoint_x(mut self, codes: List[Int], rel_x: Float32, size_px: Float32) -> Int:
        """Caret grapheme boundary nearest visual `rel_x` using `TextShaper` + BiDi visual cluster spans."""
        var n = len(codes)
        if n == 0 or not isfinite(rel_x):
            return 0
        var txt = encode_utf8(codes)
        var laid = self._layout_text_visual_spans(txt, codes, size_px)
        return Self._hit_test_visual_x(laid[0], laid[1], laid[2], rel_x, n)

    @staticmethod
    def _is_word_cp(cp: Int) -> Bool:
        if (cp >= 48 and cp <= 57) or (cp >= 65 and cp <= 90) or (cp >= 97 and cp <= 122) or cp == 95:
            return True
        return cp >= 128 and cp != 0x3000 and cp != 0xA0

    @staticmethod
    def _word_bounds_at(codes: List[Int], cp: Int) -> Tuple[Int, Int]:
        var n = len(codes)
        if n == 0:
            return (0, 0)
        var idx = max(0, min(n - 1, cp))
        var is_w = UiContext._is_word_cp(codes[idx])
        var lo = idx
        while lo > 0 and UiContext._is_word_cp(codes[lo - 1]) == is_w:
            lo -= 1
        var hi = idx + 1
        while hi < n and UiContext._is_word_cp(codes[hi]) == is_w:
            hi += 1
        return (lo, hi)

    @staticmethod
    def _delete_codepoint_range(codes: List[Int], lo: Int, hi: Int) -> List[Int]:
        var out = List[Int](capacity=max(0, len(codes) - (hi - lo)))
        for i in range(lo):
            out.append(codes[i])
        for i in range(hi, len(codes)):
            out.append(codes[i])
        return out^

    @staticmethod
    def _insert_codepoints_replacing(codes: List[Int], lo: Int, hi: Int, ins: List[Int]) -> List[Int]:
        var out = List[Int](capacity=max(0, len(codes) - (hi - lo) + len(ins)))
        for i in range(lo):
            out.append(codes[i])
        for c in ins:
            out.append(c)
        for i in range(hi, len(codes)):
            out.append(codes[i])
        return out^

    @staticmethod
    def _ime_delete_range(codes: List[Int], cursor_cp: Int, before_bytes: Int, after_bytes: Int) -> Tuple[Int, Int]:
        """Codepoint range `[lo, hi)` around `cursor_cp` covering `before_bytes` / `after_bytes` of UTF-8
        (IME `delete_surrounding_text`); a partial codepoint counts as whole."""
        var cur = max(0, min(len(codes), cursor_cp))
        var lo = cur
        var left = max(0, before_bytes)
        while left > 0 and lo > 0:
            lo -= 1
            left -= Self._utf8_len(codes[lo])
        var hi = cur
        var right = max(0, after_bytes)
        while right > 0 and hi < len(codes):
            right -= Self._utf8_len(codes[hi])
            hi += 1
        return (lo, hi)

    @staticmethod
    def _utf8_len(c: Int) -> Int:
        if c < 0x80:
            return 1
        if c < 0x800:
            return 2
        if c < 0x10000:
            return 3
        return 4

    @staticmethod
    def _filter_single_line_codes(text: String) -> List[Int]:
        var ins_codes = decode_utf8(text)
        var filtered = List[Int]()
        for c in ins_codes:
            if c >= 32 and c != 127:
                filtered.append(c)
        return filtered^

    def text_input(
        mut self,
        id: String,
        mut text: String,
        w: Float32 = 220.0,
        placeholder: String = "",
    ) -> Bool:
        """UTF-8 multi-byte-safe single-line text editor operating strictly on Unicode
        scalar codepoints (`decode_utf8` / `encode_utf8`) with clipboard (`Ctrl+C/V/X/A`),
        mouse-click/drag/double-click selection, horizontal scroll, and IME composition."""
        var wid = self.widget_id(id)
        var safe_w = w if (isfinite(w) and w > Float32(0.0)) else Float32(220.0)
        var r = self._alloc_item_rect(wid, safe_w, self.theme.row_height + Float32(4.0))
        self._register_focusable(wid, allow_auto_focus=False)
        self.set_focus_label(wid, id if id.byte_length() > 0 else placeholder)
        self._text_widget_ids.append(wid)

        var blocked = self._blocked_by_modal()
        var ptr_blocked = blocked or self._is_pointer_blocked_by_popup(wid)
        var hovered = (not ptr_blocked) and r.contains(self.mouse_x, self.mouse_y)
        if hovered:
            self.hovered_id = wid
            self.hovered_rect = self._clip_hovered_rect(r)
            if not self._cursor_shape_explicit:
                self.cursor_shape = UI_CURSOR_TEXT
            if self.mouse_pressed_l:
                self._set_focused(wid)
                self.active_id = wid

        var codes = decode_utf8(text)
        var st = self._get_state(wid)
        st.cursor_cp = Self._snap_to_grapheme_boundary(codes, st.cursor_cp)
        if st.select_anchor_cp >= 0:
            st.select_anchor_cp = Self._snap_to_grapheme_boundary(codes, st.select_anchor_cp)

        var pad_x = r.x + Float32(8.0)
        var inner_w = max(Float32(1.0), r.w - Float32(16.0))
        var font_size = self.studio_theme.font_body if self.dock_style_v2 else self.theme.font_size
        var text_baseline = self._optical_baseline(r.center_y(), font_size, UI_FONT_REGULAR)

        var edited = False
        var focused = (not blocked) and self.focused_id == wid
        if focused:
            self._focused_text_id = wid
            self._focused_text_seen = True
            self.virtual_keyboard.visible = True
            self.virtual_keyboard_visible = True
            self.set_focus_label(wid, id)

        if not focused and self.ime_active and self.ime_widget_id == wid:
            self.cancel_ime()
        if focused and self.ime_active and self.ime_widget_id != wid:
            if self.ime_widget_id != 0:
                self.cancel_ime()
            else:
                self.ime_widget_id = wid
                self.ime_widget_name = id
                self._ime_widget_seen = True

        # Mouse click, double-click word select, and drag selection (BiDi + grapheme aware)
        if not blocked:
            if hovered and self.mouse_pressed_l:
                if self.ime_active and self.ime_widget_id == wid:
                    self.cancel_ime()
                var pre_laid = self._layout_text_visual_spans(text, codes, font_size)
                var hit_cp = Self._hit_test_visual_x(
                    pre_laid[0], pre_laid[1], pre_laid[2], self.mouse_x - (pad_x - st.scroll_x), len(codes)
                )
                if (self.ui_time_sec - st.last_click_time) <= Float32(0.40) and abs(hit_cp - st.last_click_cp) <= 1 and len(codes) > 0:
                    var probe_cp = Self._prev_grapheme_boundary(codes, hit_cp) if hit_cp >= len(codes) else hit_cp
                    var wb = Self._word_bounds_at(codes, probe_cp)
                    st.select_anchor_cp = Self._snap_to_grapheme_boundary(codes, wb[0])
                    st.cursor_cp = Self._snap_to_grapheme_boundary(codes, wb[1])
                    st.drag_selecting = False
                    st.last_click_time = Float32(-10.0)
                else:
                    if self.key_shift:
                        if st.select_anchor_cp < 0:
                            st.select_anchor_cp = st.cursor_cp
                        st.cursor_cp = hit_cp
                    else:
                        st.cursor_cp = hit_cp
                        st.select_anchor_cp = hit_cp
                    st.drag_selecting = True
                    st.last_click_time = self.ui_time_sec
                    st.last_click_cp = hit_cp
            elif self.active_id == wid and self.mouse_down_l and not self.mouse_pressed_l and st.drag_selecting:
                var pre_laid = self._layout_text_visual_spans(text, codes, font_size)
                var hit_cp = Self._hit_test_visual_x(
                    pre_laid[0], pre_laid[1], pre_laid[2], self.mouse_x - (pad_x - st.scroll_x), len(codes)
                )
                st.cursor_cp = hit_cp
            if not self.mouse_down_l:
                st.drag_selecting = False
                if st.select_anchor_cp == st.cursor_cp:
                    st.select_anchor_cp = -1

        if focused and (self.ime_delete_before > 0 or self.ime_delete_after > 0):
            var del_r = Self._ime_delete_range(codes, st.cursor_cp, self.ime_delete_before, self.ime_delete_after)
            if del_r[1] > del_r[0]:
                codes = Self._insert_codepoints_replacing(codes, del_r[0], del_r[1], List[Int]())
                st.cursor_cp = del_r[0]
                st.select_anchor_cp = -1
                edited = True
            self.ime_delete_before = 0
            self.ime_delete_after = 0

        if focused:
            if self.ime_commit.byte_length() > 0:
                if self.ime_widget_id == 0 or self.ime_widget_id == wid:
                    var ins = Self._filter_single_line_codes(self.ime_commit)
                    var lo = st.cursor_cp
                    var hi = st.cursor_cp
                    if st.select_anchor_cp >= 0 and st.select_anchor_cp != st.cursor_cp:
                        lo = min(st.cursor_cp, st.select_anchor_cp)
                        hi = max(st.cursor_cp, st.select_anchor_cp)
                    if len(ins) > 0 or lo != hi:
                        codes = Self._insert_codepoints_replacing(codes, lo, hi, ins)
                        st.cursor_cp = lo + len(ins)
                        st.select_anchor_cp = -1
                        edited = True
                    self.ime_commit = ""
                    if not self.ime_active or self.ime_preedit.byte_length() == 0:
                        self.ime_active = False
                        self.ime_preedit = ""
                        self.ime_cursor_cp = 0
                        self.ime_sel_len = 0
                        self.ime_widget_id = 0
                        self.ime_widget_name = ""
                    elif self.ime_widget_id == 0:
                        self.ime_widget_id = wid
                        self.ime_widget_name = id
                        self._ime_widget_seen = True

            if self.ime_active:
                if self.key_esc_pressed:
                    self.cancel_ime()
                elif self.key_enter_pressed:
                    var ins = Self._filter_single_line_codes(self.ime_preedit)
                    if len(ins) > 0:
                        var lo = st.cursor_cp
                        var hi = st.cursor_cp
                        if st.select_anchor_cp >= 0 and st.select_anchor_cp != st.cursor_cp:
                            lo = min(st.cursor_cp, st.select_anchor_cp)
                            hi = max(st.cursor_cp, st.select_anchor_cp)
                        codes = Self._insert_codepoints_replacing(codes, lo, hi, ins)
                        st.cursor_cp = lo + len(ins)
                        st.select_anchor_cp = -1
                        edited = True
                    self.cancel_ime()
            else:
                var has_sel = st.select_anchor_cp >= 0 and st.select_anchor_cp != st.cursor_cp
                var sel_lo = min(st.cursor_cp, st.select_anchor_cp) if has_sel else st.cursor_cp
                var sel_hi = max(st.cursor_cp, st.select_anchor_cp) if has_sel else st.cursor_cp

                # Ctrl+A: select all codepoints
                if self.key_ctrl and self.key_a_pressed:
                    st.select_anchor_cp = 0
                    st.cursor_cp = len(codes)

                # Ctrl+C: copy selection
                if self.key_ctrl and self.key_c_pressed and has_sel:
                    var slice = encode_utf8(codes, sel_lo, sel_hi)
                    self.clipboard_text = slice
                    self.clipboard_out = slice
                    self.clipboard_out_dirty = True

                # Ctrl+X: cut selection
                if self.key_ctrl and self.key_x_pressed and has_sel:
                    var slice = encode_utf8(codes, sel_lo, sel_hi)
                    self.clipboard_text = slice
                    self.clipboard_out = slice
                    self.clipboard_out_dirty = True
                    codes = Self._delete_codepoint_range(codes, sel_lo, sel_hi)
                    st.cursor_cp = sel_lo
                    st.select_anchor_cp = -1
                    edited = True

                # Ctrl+V: paste clipboard replacing selection
                if self.key_ctrl and self.key_v_pressed and self.clipboard_text.byte_length() > 0:
                    var ins = Self._filter_single_line_codes(self.clipboard_text)
                    if len(ins) > 0:
                        var lo = st.cursor_cp
                        var hi = st.cursor_cp
                        if st.select_anchor_cp >= 0 and st.select_anchor_cp != st.cursor_cp:
                            lo = min(st.cursor_cp, st.select_anchor_cp)
                            hi = max(st.cursor_cp, st.select_anchor_cp)
                        codes = Self._insert_codepoints_replacing(codes, lo, hi, ins)
                        st.cursor_cp = lo + len(ins)
                        st.select_anchor_cp = -1
                        edited = True

                # Navigation along extended grapheme-cluster boundaries
                if self.key_left_pressed:
                    if self.key_shift:
                        if st.select_anchor_cp < 0:
                            st.select_anchor_cp = st.cursor_cp
                        st.cursor_cp = Self._prev_grapheme_boundary(codes, st.cursor_cp)
                    elif st.select_anchor_cp >= 0 and st.select_anchor_cp != st.cursor_cp:
                        st.cursor_cp = min(st.cursor_cp, st.select_anchor_cp)
                        st.select_anchor_cp = -1
                    else:
                        st.select_anchor_cp = -1
                        st.cursor_cp = Self._prev_grapheme_boundary(codes, st.cursor_cp)

                if self.key_right_pressed:
                    if self.key_shift:
                        if st.select_anchor_cp < 0:
                            st.select_anchor_cp = st.cursor_cp
                        st.cursor_cp = Self._next_grapheme_boundary(codes, st.cursor_cp)
                    elif st.select_anchor_cp >= 0 and st.select_anchor_cp != st.cursor_cp:
                        st.cursor_cp = max(st.cursor_cp, st.select_anchor_cp)
                        st.select_anchor_cp = -1
                    else:
                        st.select_anchor_cp = -1
                        st.cursor_cp = Self._next_grapheme_boundary(codes, st.cursor_cp)

                if self.key_home_pressed:
                    if self.key_shift and st.select_anchor_cp < 0:
                        st.select_anchor_cp = st.cursor_cp
                    elif not self.key_shift:
                        st.select_anchor_cp = -1
                    st.cursor_cp = 0

                if self.key_end_pressed:
                    if self.key_shift and st.select_anchor_cp < 0:
                        st.select_anchor_cp = st.cursor_cp
                    elif not self.key_shift:
                        st.select_anchor_cp = -1
                    st.cursor_cp = len(codes)

                # Backspace (deletes selection or full grapheme cluster before cursor)
                if self.key_bs_pressed:
                    if st.select_anchor_cp >= 0 and st.select_anchor_cp != st.cursor_cp:
                        var lo = min(st.cursor_cp, st.select_anchor_cp)
                        var hi = max(st.cursor_cp, st.select_anchor_cp)
                        codes = Self._delete_codepoint_range(codes, lo, hi)
                        st.cursor_cp = lo
                        st.select_anchor_cp = -1
                        edited = True
                    elif st.cursor_cp > 0:
                        var prev_b = Self._prev_grapheme_boundary(codes, st.cursor_cp)
                        codes = Self._delete_codepoint_range(codes, prev_b, st.cursor_cp)
                        st.cursor_cp = prev_b
                        edited = True

                # Forward Delete (deletes selection or full grapheme cluster at cursor)
                if self.key_del_pressed:
                    if st.select_anchor_cp >= 0 and st.select_anchor_cp != st.cursor_cp:
                        var lo = min(st.cursor_cp, st.select_anchor_cp)
                        var hi = max(st.cursor_cp, st.select_anchor_cp)
                        codes = Self._delete_codepoint_range(codes, lo, hi)
                        st.cursor_cp = lo
                        st.select_anchor_cp = -1
                        edited = True
                    elif st.cursor_cp < len(codes):
                        var next_b = Self._next_grapheme_boundary(codes, st.cursor_cp)
                        codes = Self._delete_codepoint_range(codes, st.cursor_cp, next_b)
                        edited = True

                # Insert UTF-8 text from `input.text_input_utf8`
                if self.text_utf8.byte_length() > 0 and not self.key_ctrl:
                    var filtered = Self._filter_single_line_codes(self.text_utf8)
                    if len(filtered) > 0:
                        var lo = st.cursor_cp
                        var hi = st.cursor_cp
                        if st.select_anchor_cp >= 0 and st.select_anchor_cp != st.cursor_cp:
                            lo = min(st.cursor_cp, st.select_anchor_cp)
                            hi = max(st.cursor_cp, st.select_anchor_cp)
                        codes = Self._insert_codepoints_replacing(codes, lo, hi, filtered)
                        st.cursor_cp = lo + len(filtered)
                        st.select_anchor_cp = -1
                        edited = True

                if self.key_esc_pressed and self.modal_depth == 0:
                    self._focused_text_id = 0
                    self.focused_id = 0
                    focused = False

        if edited:
            text = encode_utf8(codes)

        # Visual BiDi/Shaper cluster layout & horizontal scroll tracking to keep caret visible
        var show_ime = focused and self.ime_active and self.ime_preedit.byte_length() > 0
        var ime_codes = decode_utf8(self.ime_preedit) if show_ime else List[Int]()
        var ime_cur_cp = max(0, min(len(ime_codes), self.ime_cursor_cp)) if show_ime else 0
        var laid = self._layout_text_visual_spans(text, codes, font_size)
        var vis_spans = laid[0].copy()
        var text_total_w = laid[1]
        var base_is_rtl = laid[2]
        var prefix_str = encode_utf8(codes, 0, st.cursor_cp)
        var caret_base_px = Self._caret_x_for_cp(vis_spans, text_total_w, base_is_rtl, st.cursor_cp, len(codes))
        var prefix_w = self._measure_text(prefix_str, font_size) if show_ime else caret_base_px
        var ime_pre_cur_w = self._measure_text(encode_utf8(ime_codes, 0, ime_cur_cp), font_size) if show_ime else Float32(0.0)
        var caret_px = (prefix_w + ime_pre_cur_w) if show_ime else caret_base_px
        if caret_px < st.scroll_x:
            st.scroll_x = caret_px
        elif caret_px > st.scroll_x + inner_w:
            st.scroll_x = caret_px - inner_w
        var total_render_w = text_total_w + (self._measure_text(String(self.ime_preedit), font_size) if show_ime else Float32(0.0))
        var max_scroll_x = max(Float32(0.0), total_render_w - inner_w)
        st.scroll_x = max(Float32(0.0), min(max_scroll_x, st.scroll_x))
        if focused:
            self.text_caret_rect = RectF(
                pad_x + caret_px - st.scroll_x, r.y + Float32(2.0), Float32(2.0), max(Float32(1.0), r.h - Float32(4.0))
            )
            var surr_cur_b = encode_utf8(codes, 0, st.cursor_cp).byte_length()
            var surr_anc_b = (
                encode_utf8(codes, 0, st.select_anchor_cp).byte_length()
                if st.select_anchor_cp >= 0
                else surr_cur_b
            )
            self.set_ime_surrounding_text(text, surr_cur_b, surr_anc_b, UI_IME_CAUSE_OTHER)

        self.state_map[wid] = st

        # Render input box, selection highlight, text/placeholder, IME preedit/underline, and caret
        if self.dock_style_v2:
            var sp_ti = self.animator.drive_widget(wid, hovered, focused, focused)
            var brd_col = self.studio_theme.focus_ring if focused else lerp_rgba8(self.studio_theme.border_control, self.studio_theme.border_strong, sp_ti[0])
            self.draw_list.add_recessed_well(
                r.x, r.y, r.w, r.h,
                self.studio_theme.l0_canvas,
                brd_col,
                RADIUS_XS, Float32(1.0),
                focused, self.studio_theme.focus_ring,
            )
        else:
            self.draw_list.add_rect(
                r.x, r.y, r.w, r.h,
                self.theme.bg_window,
                self.theme.corner_radius,
                Float32(2.0) if focused else Float32(1.0),
                self.theme.focus_ring if focused else self.theme.border,
            )
        self.draw_list.push_clip_f(r.x + Float32(2.0), r.y + Float32(1.0), r.right() - Float32(2.0), r.bottom() - Float32(1.0))

        var draw_x = pad_x - st.scroll_x
        if len(codes) == 0 and placeholder.byte_length() > 0 and not focused and not show_ime:
            var ph_disp = self._truncate_text_ellipsis_styled(placeholder, inner_w, font_size, UI_FONT_REGULAR)
            self._draw_text_at_baseline(ph_disp, pad_x, text_baseline, font_size, self.studio_theme.text_muted if self.dock_style_v2 else self.theme.text_muted, UI_FONT_REGULAR)
        elif show_ime:
            var preedit_txt = self.ime_preedit
            var preedit_w = self._measure_text(preedit_txt, font_size)
            var suffix_str = encode_utf8(codes, st.cursor_cp, len(codes))
            if st.cursor_cp > 0:
                self._draw_text_at_baseline(prefix_str, draw_x, text_baseline, font_size, self.theme.text_primary, UI_FONT_REGULAR)
            var ime_x = draw_x + prefix_w
            if self.ime_sel_len > 0:
                var cl_end = min(len(ime_codes), ime_cur_cp + self.ime_sel_len)
                var cl_w = max(Float32(2.0), self._measure_text(encode_utf8(ime_codes, ime_cur_cp, cl_end), font_size))
                self.draw_list.add_rect(ime_x + ime_pre_cur_w, r.y + Float32(3.0), cl_w, r.h - Float32(6.0), self.theme.accent_dim, 2.0)
                self.draw_list.add_line(ime_x + ime_pre_cur_w, r.bottom() - Float32(4.0), ime_x + ime_pre_cur_w + cl_w, r.bottom() - Float32(4.0), 2.5, self.theme.focus_ring)
            self._draw_text_at_baseline(preedit_txt, ime_x, text_baseline, font_size, self.theme.text_primary, UI_FONT_REGULAR)
            self.draw_list.add_line(ime_x, r.bottom() - Float32(4.0), ime_x + preedit_w, r.bottom() - Float32(4.0), 1.5, self.theme.accent)
            if st.cursor_cp < len(codes):
                self._draw_text_at_baseline(suffix_str, ime_x + preedit_w, text_baseline, font_size, self.theme.text_primary, UI_FONT_REGULAR)
            var caret_x = ime_x + ime_pre_cur_w
            self.draw_list.add_line(caret_x, r.y + Float32(4.0), caret_x, r.bottom() - Float32(4.0), 1.6, self.theme.focus_ring)
        else:
            if focused and st.select_anchor_cp >= 0 and st.select_anchor_cp != st.cursor_cp:
                var lo = min(st.cursor_cp, st.select_anchor_cp)
                var hi = max(st.cursor_cp, st.select_anchor_cp)
                # Coalesce selected visual spans so mixed BiDi (LTR+RTL) selections highlight every run accurately.
                var run_active = False
                var run_x0 = Float32(0.0)
                var run_x1 = Float32(0.0)
                for si in range(len(vis_spans)):
                    var sp = vis_spans[si]
                    var ov_lo = max(lo, sp.start_cp)
                    var ov_hi = min(hi, sp.end_cp)
                    if ov_hi > ov_lo:
                        var sx0 = sp.x0
                        var sx1 = sp.x1
                        var span_len = max(1, sp.end_cp - sp.start_cp)
                        if ov_lo > sp.start_cp or ov_hi < sp.end_cp:
                            var f0 = Float32(ov_lo - sp.start_cp) / Float32(span_len)
                            var f1 = Float32(ov_hi - sp.start_cp) / Float32(span_len)
                            if sp.rtl:
                                sx1 = sp.x1 - (sp.x1 - sp.x0) * f0
                                sx0 = sp.x1 - (sp.x1 - sp.x0) * f1
                            else:
                                sx0 = sp.x0 + (sp.x1 - sp.x0) * f0
                                sx1 = sp.x0 + (sp.x1 - sp.x0) * f1
                        if run_active and abs(sx0 - run_x1) <= Float32(0.75):
                            run_x1 = max(run_x1, sx1)
                        else:
                            if run_active:
                                self.draw_list.add_rect(
                                    draw_x + run_x0, r.y + Float32(3.0),
                                    max(Float32(2.0), run_x1 - run_x0), r.h - Float32(6.0),
                                    self.theme.accent_dim, 2.0,
                                )
                            run_active = True
                            run_x0 = sx0
                            run_x1 = sx1
                    elif run_active:
                        self.draw_list.add_rect(
                            draw_x + run_x0, r.y + Float32(3.0),
                            max(Float32(2.0), run_x1 - run_x0), r.h - Float32(6.0),
                            self.theme.accent_dim, 2.0,
                        )
                        run_active = False
                if run_active:
                    self.draw_list.add_rect(
                        draw_x + run_x0, r.y + Float32(3.0),
                        max(Float32(2.0), run_x1 - run_x0), r.h - Float32(6.0),
                        self.theme.accent_dim, 2.0,
                    )

            if (not focused) and self.dock_style_v2 and total_render_w > inner_w:
                var ell = self._truncate_text_ellipsis_styled(text, inner_w, font_size, UI_FONT_REGULAR)
                self._draw_text_at_baseline(ell, pad_x, text_baseline, font_size, self.theme.text_primary, UI_FONT_REGULAR)
            else:
                self._draw_text_at_baseline(text, draw_x, text_baseline, font_size, self.theme.text_primary, UI_FONT_REGULAR)
            if focused:
                var show_caret = (self.animator.mode == UI_ANIM_INSTANT) or (Int(self.ui_time_sec * Float32(2.0)) % 2 == 0)
                if show_caret:
                    var caret_x = draw_x + caret_base_px
                    self.draw_list.add_line(caret_x, r.y + Float32(4.0), caret_x, r.bottom() - Float32(4.0), 1.5, self.theme.focus_ring)

        self.draw_list.pop_clip()
        self._emit_a11y_node(wid, A11Y_ROLE_TEXT_INPUT, id if id.byte_length() > 0 else placeholder, r, value=text, disabled=self.is_disabled())
        return edited

    @staticmethod
    def _filter_multi_line_codes(text: String) -> List[Int]:
        """Filters UTF-8 input for multiline `text_area`, normalizing `\\r\\n`/`\\r` to `\\n`."""
        var ins_codes = decode_utf8(text)
        var filtered = List[Int]()
        var i = 0
        var n = len(ins_codes)
        while i < n:
            var c = ins_codes[i]
            if c == 13:  # '\r' -> '\n' (coalescing \r\n)
                filtered.append(10)
                if i + 1 < n and ins_codes[i + 1] == 10:
                    i += 1
            elif c == 10:  # '\n'
                filtered.append(10)
            elif c == 9:  # '\t' -> 2 spaces
                filtered.append(32)
                filtered.append(32)
            elif c >= 32 and c != 127:
                filtered.append(c)
            i += 1
        return filtered^

    @staticmethod
    def _line_starts_of(codes: List[Int]) -> List[Int]:
        """Returns the starting codepoint index of each `\\n`-delimited line."""
        var starts = List[Int]()
        starts.append(0)
        for i in range(len(codes)):
            if codes[i] == 10:
                starts.append(i + 1)
        return starts^

    @staticmethod
    def _line_end_of(codes: List[Int], line_starts: List[Int], line_idx: Int) -> Int:
        """Returns the exclusive end codepoint index (excluding trailing `\\n`) of `line_idx`."""
        if line_idx < 0 or line_idx >= len(line_starts):
            return len(codes)
        if line_idx + 1 < len(line_starts):
            return max(line_starts[line_idx], line_starts[line_idx + 1] - 1)
        return len(codes)

    @staticmethod
    def _cursor_line_col(codes: List[Int], line_starts: List[Int], cp: Int) -> Tuple[Int, Int]:
        """Maps codepoint index `cp` to `(line_idx, col_cp)`."""
        var clamped = max(0, min(len(codes), cp))
        var line_idx = 0
        for li in range(len(line_starts)):
            if line_starts[li] <= clamped:
                line_idx = li
            else:
                break
        return (line_idx, clamped - line_starts[line_idx])

    @staticmethod
    def _cp_at_line_col(
        codes: List[Int],
        line_starts: List[Int],
        line_idx: Int,
        col_cp: Int,
    ) -> Int:
        """Maps `(line_idx, col_cp)` back to a clamped grapheme-aligned codepoint index."""
        if len(line_starts) == 0:
            return 0
        var li = max(0, min(len(line_starts) - 1, line_idx))
        var s = line_starts[li]
        var e = Self._line_end_of(codes, line_starts, li)
        var target = min(e, s + max(0, col_cp))
        return Self._snap_to_grapheme_boundary(codes, target)

    def _hit_test_line_x(mut self, codes: List[Int], line_start: Int, line_end: Int, local_x: Float32, font_size: Float32) -> Int:
        """Hit-tests a horizontal pixel offset inside `[line_start, line_end]`."""
        if local_x <= Float32(0.0) or line_end <= line_start:
            return line_start
        var best_cp = line_start
        var best_dist = local_x
        var cp = line_start
        while cp < line_end:
            var nxt = min(line_end, Self._next_grapheme_boundary(codes, cp))
            if nxt <= cp:
                nxt = cp + 1
            var w_px = self._measure_text(encode_utf8(codes, line_start, nxt), font_size)
            var d = abs(local_x - w_px)
            if d <= best_dist:
                best_dist = d
                best_cp = nxt
            cp = nxt
        return best_cp

    def text_area(
        mut self,
        id: String,
        mut text: String,
        w: Float32 = 260.0,
        h: Float32 = 72.0,
        placeholder: String = "",
        word_wrap: Bool = False,
    ) -> Bool:
        """UTF-8 multi-line text editor widget (`#063`): supports `\\n` newlines, multi-line
        rendering, soft word-wrap (`word_wrap=True`), `Ctrl+Z`/`Ctrl+Y` undo/redo, IME preedit
        & commit, `Enter` newline insertion (`Ctrl+Enter` leaves submit to caller), `Up`/`Down`
        line navigation, `Home`/`End` per-line jumps, clipboard `Ctrl+C/V/X/A`, mouse click
        positioning, vertical/horizontal scroll, and blinking cursor rendering."""
        var wid = self.widget_id(id)
        var safe_w = w if (isfinite(w) and w > Float32(0.0)) else Float32(260.0)
        var safe_h = h if (isfinite(h) and h > Float32(20.0)) else Float32(72.0)
        var r = self._alloc_item_rect(wid, safe_w, safe_h)
        self.register_focusable_rect(wid, r, allow_auto_focus=False)
        self.set_focus_label(wid, id if id.byte_length() > 0 else placeholder)
        self._text_widget_ids.append(wid)

        var blocked = self._blocked_by_modal()
        var ptr_blocked = blocked or self._is_pointer_blocked_by_popup(wid)
        var hovered = (not ptr_blocked) and r.contains(self.mouse_x, self.mouse_y)
        if hovered:
            self.hovered_id = wid
            self.hovered_rect = self._clip_hovered_rect(r)
            if not self._cursor_shape_explicit:
                self.cursor_shape = UI_CURSOR_TEXT
            if self.mouse_pressed_l:
                self._set_focused(wid)
                self.active_id = wid

        var codes = decode_utf8(text)
        var st = self._get_state(wid)
        st.cursor_cp = Self._snap_to_grapheme_boundary(codes, max(0, min(len(codes), st.cursor_cp)))
        if st.select_anchor_cp >= 0:
            st.select_anchor_cp = Self._snap_to_grapheme_boundary(codes, max(0, min(len(codes), st.select_anchor_cp)))

        var pad_x = r.x + Float32(8.0)
        var pad_y = r.y + Float32(5.0)
        var inner_w = max(Float32(1.0), r.w - Float32(16.0))
        var inner_h = max(Float32(12.0), r.h - Float32(10.0))
        var font_size = self.studio_theme.font_body if self.dock_style_v2 else self.theme.font_size
        var line_h = max(Float32(14.0), font_size * Float32(1.35))

        var edited = False
        var did_undo_or_redo = False
        var pre_edit_text = text
        var focused = (not blocked) and self.focused_id == wid
        if focused:
            self._focused_text_id = wid
            self._focused_text_seen = True
            self.virtual_keyboard.visible = True
            self.virtual_keyboard_visible = True
            self.set_focus_label(wid, id)
            if self.ime_active:
                self.ime_widget_id = wid
                self.ime_widget_name = id
                self._ime_widget_seen = True

        # Mouse wheel vertical scroll when hovered
        if hovered and abs(self.mouse_wheel) > Float32(0.001) and not self._wheel_consumed:
            st.scroll_y = max(Float32(0.0), st.scroll_y - self.mouse_wheel * line_h * Float32(2.0))
            self._wheel_consumed = True

        # Mouse click & drag positioning across lines
        if not blocked:
            if hovered and self.mouse_pressed_l:
                var pre_starts = Self._line_starts_of(codes)
                var raw_li = Int((self.mouse_y - pad_y + st.scroll_y) / line_h)
                var li = max(0, min(len(pre_starts) - 1, raw_li))
                var ls = pre_starts[li]
                var le = Self._line_end_of(codes, pre_starts, li)
                var hit_cp = self._hit_test_line_x(codes, ls, le, self.mouse_x - (pad_x - st.scroll_x), font_size)
                if self.key_shift:
                    if st.select_anchor_cp < 0:
                        st.select_anchor_cp = st.cursor_cp
                    st.cursor_cp = hit_cp
                else:
                    st.cursor_cp = hit_cp
                    st.select_anchor_cp = hit_cp
                st.drag_selecting = True
                st.last_click_time = self.ui_time_sec
                st.last_click_cp = hit_cp
            elif self.active_id == wid and self.mouse_down_l and not self.mouse_pressed_l and st.drag_selecting:
                var pre_starts = Self._line_starts_of(codes)
                var raw_li = Int((self.mouse_y - pad_y + st.scroll_y) / line_h)
                var li = max(0, min(len(pre_starts) - 1, raw_li))
                var ls = pre_starts[li]
                var le = Self._line_end_of(codes, pre_starts, li)
                st.cursor_cp = self._hit_test_line_x(codes, ls, le, self.mouse_x - (pad_x - st.scroll_x), font_size)
            if not self.mouse_down_l:
                st.drag_selecting = False
                if st.select_anchor_cp == st.cursor_cp:
                    st.select_anchor_cp = -1

        if focused:
            var has_sel = st.select_anchor_cp >= 0 and st.select_anchor_cp != st.cursor_cp
            var sel_lo = min(st.cursor_cp, st.select_anchor_cp) if has_sel else st.cursor_cp
            var sel_hi = max(st.cursor_cp, st.select_anchor_cp) if has_sel else st.cursor_cp

            if self.key_ctrl and self.key_a_pressed:
                st.select_anchor_cp = 0
                st.cursor_cp = len(codes)

            # Ctrl+Z undo / Ctrl+Y or Ctrl+Shift+Z redo
            if self.key_ctrl and self.key_z_pressed and not self.key_shift:
                var u_opt = self._ta_undo_stacks.get(wid)
                if u_opt and len(u_opt.value()) > 0:
                    var u_stack = u_opt.value().copy()
                    var prev_txt = u_stack.pop()
                    self._ta_undo_stacks[wid] = u_stack^
                    var r_opt = self._ta_redo_stacks.get(wid)
                    var r_stack = r_opt.value().copy() if r_opt else List[String]()
                    if len(r_stack) >= 64:
                        _ = r_stack.pop(0)
                    r_stack.append(text)
                    self._ta_redo_stacks[wid] = r_stack^
                    codes = decode_utf8(prev_txt)
                    st.cursor_cp = len(codes)
                    st.select_anchor_cp = -1
                    edited = True
                    did_undo_or_redo = True
            elif self.key_ctrl and (self.key_y_pressed or (self.key_z_pressed and self.key_shift)):
                var r_opt = self._ta_redo_stacks.get(wid)
                if r_opt and len(r_opt.value()) > 0:
                    var r_stack = r_opt.value().copy()
                    var next_txt = r_stack.pop()
                    self._ta_redo_stacks[wid] = r_stack^
                    var u_opt = self._ta_undo_stacks.get(wid)
                    var u_stack = u_opt.value().copy() if u_opt else List[String]()
                    if len(u_stack) >= 64:
                        _ = u_stack.pop(0)
                    u_stack.append(text)
                    self._ta_undo_stacks[wid] = u_stack^
                    codes = decode_utf8(next_txt)
                    st.cursor_cp = len(codes)
                    st.select_anchor_cp = -1
                    edited = True
                    did_undo_or_redo = True

            # IME commit string insertion
            if self.ime_commit.byte_length() > 0:
                var ime_codes = Self._filter_multi_line_codes(self.ime_commit)
                self.ime_commit = ""
                if len(ime_codes) > 0:
                    var lo = st.cursor_cp
                    var hi = st.cursor_cp
                    if st.select_anchor_cp >= 0 and st.select_anchor_cp != st.cursor_cp:
                        lo = min(st.cursor_cp, st.select_anchor_cp)
                        hi = max(st.cursor_cp, st.select_anchor_cp)
                    codes = Self._insert_codepoints_replacing(codes, lo, hi, ime_codes)
                    st.cursor_cp = lo + len(ime_codes)
                    st.select_anchor_cp = -1
                    edited = True

            if self.key_ctrl and self.key_c_pressed and has_sel:
                var slice = encode_utf8(codes, sel_lo, sel_hi)
                self.clipboard_text = slice
                self.clipboard_out = slice
                self.clipboard_out_dirty = True

            if self.key_ctrl and self.key_x_pressed and has_sel:
                var slice = encode_utf8(codes, sel_lo, sel_hi)
                self.clipboard_text = slice
                self.clipboard_out = slice
                self.clipboard_out_dirty = True
                codes = Self._delete_codepoint_range(codes, sel_lo, sel_hi)
                st.cursor_cp = sel_lo
                st.select_anchor_cp = -1
                edited = True

            if self.key_ctrl and self.key_v_pressed and self.clipboard_text.byte_length() > 0:
                var ins = Self._filter_multi_line_codes(self.clipboard_text)
                if len(ins) > 0:
                    var lo = st.cursor_cp
                    var hi = st.cursor_cp
                    if st.select_anchor_cp >= 0 and st.select_anchor_cp != st.cursor_cp:
                        lo = min(st.cursor_cp, st.select_anchor_cp)
                        hi = max(st.cursor_cp, st.select_anchor_cp)
                    codes = Self._insert_codepoints_replacing(codes, lo, hi, ins)
                    st.cursor_cp = lo + len(ins)
                    st.select_anchor_cp = -1
                    edited = True

            if self.key_left_pressed:
                if self.key_shift:
                    if st.select_anchor_cp < 0:
                        st.select_anchor_cp = st.cursor_cp
                    st.cursor_cp = Self._prev_grapheme_boundary(codes, st.cursor_cp)
                elif st.select_anchor_cp >= 0 and st.select_anchor_cp != st.cursor_cp:
                    st.cursor_cp = min(st.cursor_cp, st.select_anchor_cp)
                    st.select_anchor_cp = -1
                else:
                    st.select_anchor_cp = -1
                    st.cursor_cp = Self._prev_grapheme_boundary(codes, st.cursor_cp)

            if self.key_right_pressed:
                if self.key_shift:
                    if st.select_anchor_cp < 0:
                        st.select_anchor_cp = st.cursor_cp
                    st.cursor_cp = Self._next_grapheme_boundary(codes, st.cursor_cp)
                elif st.select_anchor_cp >= 0 and st.select_anchor_cp != st.cursor_cp:
                    st.cursor_cp = max(st.cursor_cp, st.select_anchor_cp)
                    st.select_anchor_cp = -1
                else:
                    st.select_anchor_cp = -1
                    st.cursor_cp = Self._next_grapheme_boundary(codes, st.cursor_cp)

            if self.key_up_pressed:
                var ls_nav = Self._line_starts_of(codes)
                var lc = Self._cursor_line_col(codes, ls_nav, st.cursor_cp)
                if self.key_shift and st.select_anchor_cp < 0:
                    st.select_anchor_cp = st.cursor_cp
                elif not self.key_shift:
                    st.select_anchor_cp = -1
                if lc[0] > 0:
                    st.cursor_cp = Self._cp_at_line_col(codes, ls_nav, lc[0] - 1, lc[1])
                else:
                    st.cursor_cp = 0

            if self.key_down_pressed:
                var ls_nav = Self._line_starts_of(codes)
                var lc = Self._cursor_line_col(codes, ls_nav, st.cursor_cp)
                if self.key_shift and st.select_anchor_cp < 0:
                    st.select_anchor_cp = st.cursor_cp
                elif not self.key_shift:
                    st.select_anchor_cp = -1
                if lc[0] + 1 < len(ls_nav):
                    st.cursor_cp = Self._cp_at_line_col(codes, ls_nav, lc[0] + 1, lc[1])
                else:
                    st.cursor_cp = len(codes)

            if self.key_home_pressed:
                var ls_nav = Self._line_starts_of(codes)
                var lc = Self._cursor_line_col(codes, ls_nav, st.cursor_cp)
                if self.key_shift and st.select_anchor_cp < 0:
                    st.select_anchor_cp = st.cursor_cp
                elif not self.key_shift:
                    st.select_anchor_cp = -1
                st.cursor_cp = ls_nav[lc[0]]

            if self.key_end_pressed:
                var ls_nav = Self._line_starts_of(codes)
                var lc = Self._cursor_line_col(codes, ls_nav, st.cursor_cp)
                if self.key_shift and st.select_anchor_cp < 0:
                    st.select_anchor_cp = st.cursor_cp
                elif not self.key_shift:
                    st.select_anchor_cp = -1
                st.cursor_cp = Self._line_end_of(codes, ls_nav, lc[0])

            # Enter inserts '\n' newline (Ctrl+Enter leaves submit to the caller)
            if self.key_enter_pressed and not self.key_ctrl:
                var nl_ins = List[Int]()
                nl_ins.append(10)
                var lo = st.cursor_cp
                var hi = st.cursor_cp
                if st.select_anchor_cp >= 0 and st.select_anchor_cp != st.cursor_cp:
                    lo = min(st.cursor_cp, st.select_anchor_cp)
                    hi = max(st.cursor_cp, st.select_anchor_cp)
                codes = Self._insert_codepoints_replacing(codes, lo, hi, nl_ins)
                st.cursor_cp = lo + 1
                st.select_anchor_cp = -1
                edited = True

            if self.key_bs_pressed:
                if st.select_anchor_cp >= 0 and st.select_anchor_cp != st.cursor_cp:
                    var lo = min(st.cursor_cp, st.select_anchor_cp)
                    var hi = max(st.cursor_cp, st.select_anchor_cp)
                    codes = Self._delete_codepoint_range(codes, lo, hi)
                    st.cursor_cp = lo
                    st.select_anchor_cp = -1
                    edited = True
                elif st.cursor_cp > 0:
                    var prev_b = Self._prev_grapheme_boundary(codes, st.cursor_cp)
                    codes = Self._delete_codepoint_range(codes, prev_b, st.cursor_cp)
                    st.cursor_cp = prev_b
                    edited = True

            if self.key_del_pressed:
                if st.select_anchor_cp >= 0 and st.select_anchor_cp != st.cursor_cp:
                    var lo = min(st.cursor_cp, st.select_anchor_cp)
                    var hi = max(st.cursor_cp, st.select_anchor_cp)
                    codes = Self._delete_codepoint_range(codes, lo, hi)
                    st.cursor_cp = lo
                    st.select_anchor_cp = -1
                    edited = True
                elif st.cursor_cp < len(codes):
                    var next_b = Self._next_grapheme_boundary(codes, st.cursor_cp)
                    codes = Self._delete_codepoint_range(codes, st.cursor_cp, next_b)
                    edited = True

            if self.text_utf8.byte_length() > 0 and not self.key_ctrl:
                var filtered = Self._filter_multi_line_codes(self.text_utf8)
                if len(filtered) > 0:
                    var lo = st.cursor_cp
                    var hi = st.cursor_cp
                    if st.select_anchor_cp >= 0 and st.select_anchor_cp != st.cursor_cp:
                        lo = min(st.cursor_cp, st.select_anchor_cp)
                        hi = max(st.cursor_cp, st.select_anchor_cp)
                    codes = Self._insert_codepoints_replacing(codes, lo, hi, filtered)
                    st.cursor_cp = lo + len(filtered)
                    st.select_anchor_cp = -1
                    edited = True

            if self.key_esc_pressed and self.modal_depth == 0:
                self._focused_text_id = 0
                self.focused_id = 0
                focused = False

        if edited:
            text = encode_utf8(codes)
            if not did_undo_or_redo and text != pre_edit_text:
                var u_opt = self._ta_undo_stacks.get(wid)
                var u_stack = u_opt.value().copy() if u_opt else List[String]()
                if len(u_stack) >= 64:
                    _ = u_stack.pop(0)
                u_stack.append(pre_edit_text)
                self._ta_undo_stacks[wid] = u_stack^
                self._ta_redo_stacks[wid] = List[String]()

        # Compute line layout, caret coordinates & scroll bounds
        var line_starts = Self._line_starts_of(codes)
        var n_lines = len(line_starts)
        var cur_lc = Self._cursor_line_col(codes, line_starts, st.cursor_cp)
        var cur_line = cur_lc[0]
        var cur_line_start = line_starts[cur_line]
        var caret_prefix = encode_utf8(codes, cur_line_start, st.cursor_cp)
        var caret_px = self._measure_text(caret_prefix, font_size)
        var caret_y_rel = Float32(cur_line) * line_h

        if focused:
            if caret_px < st.scroll_x:
                st.scroll_x = caret_px
            elif caret_px > st.scroll_x + inner_w - Float32(4.0):
                st.scroll_x = caret_px - (inner_w - Float32(4.0))
            if caret_y_rel < st.scroll_y:
                st.scroll_y = caret_y_rel
            elif caret_y_rel + line_h > st.scroll_y + inner_h:
                st.scroll_y = caret_y_rel + line_h - inner_h

        var total_h = Float32(n_lines) * line_h
        st.scroll_max_y = max(Float32(0.0), total_h - inner_h)
        st.scroll_y = max(Float32(0.0), min(st.scroll_max_y, st.scroll_y))
        var max_line_w = Float32(0.0)
        for li in range(n_lines):
            var ls = line_starts[li]
            var le = Self._line_end_of(codes, line_starts, li)
            var lw = self._measure_text(encode_utf8(codes, ls, le), font_size)
            if lw > max_line_w:
                max_line_w = lw
        st.scroll_x = max(Float32(0.0), min(max(Float32(0.0), max_line_w - inner_w + Float32(8.0)), st.scroll_x))

        if focused:
            self.text_caret_rect = RectF(
                pad_x + caret_px - st.scroll_x,
                pad_y + caret_y_rel - st.scroll_y,
                Float32(2.0),
                line_h,
            )

        self.state_map[wid] = st

        # Draw recessed text area box
        if self.dock_style_v2:
            var sp_ta = self.animator.drive_widget(wid, hovered, focused, focused)
            var brd_col = self.studio_theme.focus_ring if focused else lerp_rgba8(self.studio_theme.border_control, self.studio_theme.border_strong, sp_ta[0])
            self.draw_list.add_recessed_well(
                r.x, r.y, r.w, r.h,
                self.studio_theme.l0_canvas,
                brd_col,
                RADIUS_XS, Float32(1.0),
                focused, self.studio_theme.focus_ring,
            )
        else:
            self.draw_list.add_rect(
                r.x, r.y, r.w, r.h,
                self.theme.bg_window,
                self.theme.corner_radius,
                Float32(2.0) if focused else Float32(1.0),
                self.theme.focus_ring if focused else self.theme.border,
            )

        self.draw_list.push_clip_f(r.x + Float32(2.0), r.y + Float32(2.0), r.right() - Float32(2.0), r.bottom() - Float32(2.0))
        var draw_x = pad_x - st.scroll_x
        if len(codes) == 0 and placeholder.byte_length() > 0 and not focused:
            var bl0 = self._optical_baseline(pad_y + line_h * Float32(0.5), font_size, UI_FONT_REGULAR)
            var ph_disp = self._truncate_text_ellipsis_styled(placeholder, inner_w, font_size, UI_FONT_REGULAR)
            self._draw_text_at_baseline(ph_disp, pad_x, bl0, font_size, self.studio_theme.text_muted if self.dock_style_v2 else self.theme.text_muted, UI_FONT_REGULAR)
        else:
            var has_sel = focused and st.select_anchor_cp >= 0 and st.select_anchor_cp != st.cursor_cp
            var sel_lo = min(st.cursor_cp, st.select_anchor_cp) if has_sel else 0
            var sel_hi = max(st.cursor_cp, st.select_anchor_cp) if has_sel else 0
            if word_wrap:
                var avg_ch = max(Float32(6.0), font_size * Float32(0.55))
                var max_cols = max(4, Int(inner_w / avg_ch))
                var wrapped = soft_wrap_text_lines(text, max_cols)
                for wli in range(len(wrapped)):
                    var ly = pad_y + Float32(wli) * line_h - st.scroll_y
                    if ly + line_h < r.y or ly > r.bottom():
                        continue
                    if wrapped[wli].byte_length() > 0:
                        var bl = self._optical_baseline(ly + line_h * Float32(0.5), font_size, UI_FONT_REGULAR)
                        self._draw_text_at_baseline(wrapped[wli], pad_x, bl, font_size, self.theme.text_primary, UI_FONT_REGULAR)
            else:
                for li in range(n_lines):
                    var ly = pad_y + Float32(li) * line_h - st.scroll_y
                    if ly + line_h < r.y or ly > r.bottom():
                        continue
                    var ls = line_starts[li]
                    var le = Self._line_end_of(codes, line_starts, li)
                    if has_sel and sel_hi > ls and sel_lo <= le:
                        var ov_lo = max(ls, sel_lo)
                        var ov_hi = min(le, sel_hi)
                        var sx0 = self._measure_text(encode_utf8(codes, ls, ov_lo), font_size)
                        var sx1 = self._measure_text(encode_utf8(codes, ls, ov_hi), font_size)
                        var sw = max(Float32(4.0), sx1 - sx0)
                        self.draw_list.add_rect(draw_x + sx0, ly + Float32(1.0), sw, line_h - Float32(2.0), self.theme.accent_dim, Float32(2.0))
                    if le > ls:
                        var line_str = encode_utf8(codes, ls, le)
                        var bl = self._optical_baseline(ly + line_h * Float32(0.5), font_size, UI_FONT_REGULAR)
                        self._draw_text_at_baseline(line_str, draw_x, bl, font_size, self.theme.text_primary, UI_FONT_REGULAR)
            if focused and self.ime_active and self.ime_preedit.byte_length() > 0:
                var pre_txt = self.ime_preedit
                var pre_w = max(Float32(8.0), self._measure_text(pre_txt, font_size))
                var px_ime = draw_x + caret_px
                var py_ime = pad_y + caret_y_rel - st.scroll_y
                var bl_ime = self._optical_baseline(py_ime + line_h * Float32(0.5), font_size, UI_FONT_REGULAR)
                self.draw_list.add_rect(px_ime, py_ime, pre_w, line_h, self.theme.bg_widget, Float32(2.0))
                self._draw_text_at_baseline(pre_txt, px_ime, bl_ime, font_size, self.theme.accent, UI_FONT_REGULAR)
                self.draw_list.add_line(px_ime, py_ime + line_h - Float32(1.5), px_ime + pre_w, py_ime + line_h - Float32(1.5), Float32(1.5), self.theme.accent)
            if focused:
                var show_caret = (self.animator.mode == UI_ANIM_INSTANT) or (Int(self.ui_time_sec * Float32(2.0)) % 2 == 0)
                if show_caret:
                    var cx = draw_x + caret_px
                    var cy0 = pad_y + caret_y_rel - st.scroll_y + Float32(1.0)
                    self.draw_list.add_line(cx, cy0, cx, cy0 + line_h - Float32(2.0), Float32(1.6), self.theme.focus_ring)

        self.draw_list.pop_clip()
        self._emit_a11y_node(wid, A11Y_ROLE_TEXT_INPUT, id if id.byte_length() > 0 else placeholder, r, value=text, disabled=self.is_disabled())
        return edited

    # ---- Tree Outliner (with < 0.1 ms 100k-item Offscreen Subtree Culling) ----

    @always_inline
    def tree_node_indexed(
        mut self,
        row_index: Int,
        label_text: StaticString = "Entity",
        depth: Int = 0,
        default_open: Bool = False,
    ) -> Bool:
        """Ultra-fast indexed tree row: culls offscreen rows in O(1) (`~0.3 ns`/row) before any
        string construction, hashing, or `UiDrawList` emission so 100k-item outliners run in `< 0.1 ms`."""
        var top_i = len(self.box_stack) - 1
        var row_h = self.theme.row_height
        var cy = self.box_stack[top_i].cursor_y
        if len(self.scroll_stack) > 0:
            var sc = self.scroll_stack[len(self.scroll_stack) - 1]
            if cy + row_h < sc.view_rect.y or cy > sc.view_rect.bottom():
                self.box_stack[top_i].cursor_y = cy + row_h + self.box_stack[top_i].gap
                self.culled_items_this_frame += 1
                var cached_open = self.open_tree_rows.get(row_index)
                if cached_open:
                    self.open_tree_row_epochs[row_index] = self.frame_epoch
                    return cached_open.value()
                return default_open

        var is_open = default_open
        var found = self.open_tree_rows.get(row_index)
        if found:
            is_open = found.value()
            self.open_tree_row_epochs[row_index] = self.frame_epoch

        var cx = self.box_stack[top_i].cursor_x + Float32(depth) * Float32(16.0)
        var rw = max(Float32(40.0), self.box_stack[top_i].rect.right() - cx)
        var r = RectF(cx, cy, rw, row_h)
        self.box_stack[top_i].cursor_y = cy + row_h + self.box_stack[top_i].gap

        if not self._blocked_by_modal() and not self._is_pointer_blocked_by_popup() and r.contains(self.mouse_x, self.mouse_y):
            self.hovered_id = UInt64(0x9E3779B97F4A7C15) ^ UInt64(row_index)
            self.hovered_rect = self._clip_hovered_rect(r)
            self.draw_list.add_rect(r.x, r.y, r.w, r.h, self.theme.bg_widget_hover, 3.0)
            if self.mouse_pressed_l:
                is_open = not is_open
                self.open_tree_rows[row_index] = is_open
                self.open_tree_row_epochs[row_index] = self.frame_epoch

        var ax = r.x + Float32(8.0)
        var ay = r.center_y()
        if is_open:
            self.draw_list.add_line(ax - Float32(4.0), ay - Float32(2.0), ax, ay + Float32(3.0), 1.6, self.theme.text_muted)
            self.draw_list.add_line(ax, ay + Float32(3.0), ax + Float32(4.0), ay - Float32(2.0), 1.6, self.theme.text_muted)
        else:
            self.draw_list.add_line(ax - Float32(2.0), ay - Float32(4.0), ax + Float32(3.0), ay, 1.6, self.theme.text_muted)
            self.draw_list.add_line(ax + Float32(3.0), ay, ax - Float32(2.0), ay + Float32(4.0), 1.6, self.theme.text_muted)

        self._draw_text(String(label_text) + " #" + String(row_index), r.x + Float32(18.0), r.y + Float32(3.0), self.theme.font_size, self.theme.text_primary)
        return is_open

    def clear_tree_rows(mut self):
        """Forgets every `tree_node_indexed` open/closed state (call when the indexed list changes)."""
        self.open_tree_rows.clear()
        self.open_tree_row_epochs.clear()

    def tree_node(mut self, id: String, label_text: String, default_open: Bool = False) -> Bool:
        """Collapsible hierarchical tree node; culls offscreen rows automatically inside `begin_scroll_view`."""
        var top_i = len(self.box_stack) - 1
        var row_h = self.theme.row_height
        var cy = self.box_stack[top_i].cursor_y
        var wid = self.widget_id(id)
        var st = self._get_state(wid)
        if not st.tree_initialized:
            st.tree_open = default_open
            st.tree_initialized = True
            self.state_map[wid] = st

        if len(self.scroll_stack) > 0:
            var sc = self.scroll_stack[len(self.scroll_stack) - 1]
            if cy + row_h < sc.view_rect.y or cy > sc.view_rect.bottom():
                _ = self._alloc_item_rect(wid, Float32(0.0), row_h)
                self.culled_items_this_frame += 1
                if st.tree_open:
                    self.box_stack[top_i].cursor_x += Float32(16.0)
                    self.id_stack.append(wid)
                return st.tree_open

        var r = self._alloc_item_rect(wid, 0.0, row_h)
        self._register_focusable(wid, allow_auto_focus=False)
        var blocked = self._blocked_by_modal()
        if not blocked and not self._is_pointer_blocked_by_popup(wid) and r.contains(self.mouse_x, self.mouse_y):
            self.hovered_id = wid
            self.hovered_rect = self._clip_hovered_rect(r)
            self.draw_list.add_rect(r.x, r.y, r.w, r.h, self.studio_theme.l2_card if self.dock_style_v2 else self.theme.bg_widget_hover, RADIUS_XS if self.dock_style_v2 else Float32(3.0))
            if self.mouse_pressed_l:
                self._set_focused(wid)
                st.tree_open = not st.tree_open
                self.state_map[wid] = st
        elif (not blocked) and self.focused_id == wid and (self.key_enter_pressed or self.key_space_pressed or self.pad_confirm):
            st.tree_open = not st.tree_open
            self.state_map[wid] = st
        if self.show_focus_ring(wid):
            self.draw_list.add_rect(r.x, r.y, r.w, r.h, 0, RADIUS_XS, Float32(1.5), self.studio_theme.focus_ring)

        if self.dock_style_v2:
            var exp_t = self.animator.drive_expand(wid, st.tree_open)
            draw_studio_chevron(self.draw_list, r.x + Float32(3.0), r.center_y() - Float32(5.5), Float32(11.0), self.studio_theme.text_secondary if st.tree_open else self.studio_theme.text_muted, exp_t, Float32(1.4))
            if st.tree_open:
                self.box_stack[top_i].cursor_x += Float32(16.0)
                self.id_stack.append(wid)
            var lbl_r = RectF(r.x + Float32(18.0), r.y, max(Float32(12.0), r.w - Float32(20.0)), r.h)
            self.draw_text_in_rect(lbl_r, label_text, self.studio_theme.font_body, self.studio_theme.text_primary if st.tree_open else self.studio_theme.text_secondary, UI_ALIGN_LEFT, UI_FONT_REGULAR, Float32(0.0), True)
        else:
            var ax = r.x + Float32(8.0)
            var ay = r.center_y()
            if st.tree_open:
                self.draw_list.add_line(ax - Float32(4.0), ay - Float32(2.0), ax, ay + Float32(3.0), 1.6, self.theme.text_muted)
                self.draw_list.add_line(ax, ay + Float32(3.0), ax + Float32(4.0), ay - Float32(2.0), 1.6, self.theme.text_muted)
                self.box_stack[top_i].cursor_x += Float32(16.0)
                self.id_stack.append(wid)
            else:
                self.draw_list.add_line(ax - Float32(2.0), ay - Float32(4.0), ax + Float32(3.0), ay, 1.6, self.theme.text_muted)
                self.draw_list.add_line(ax + Float32(3.0), ay, ax - Float32(2.0), ay + Float32(4.0), 1.6, self.theme.text_muted)
            self._draw_text(label_text, r.x + Float32(20.0), r.y + Float32(3.0), self.theme.font_size, self.theme.text_primary)
        return st.tree_open

    def tree_pop(mut self):
        if len(self.id_stack) > 1:
            _ = self.id_stack.pop()
            var top_i = len(self.box_stack) - 1
            self.box_stack[top_i].cursor_x -= Float32(16.0)

    # ---- Quadratic Bezier Curve Editor ----

    def curve_editor(
        mut self,
        id: String,
        mut ctrl_x: Float32,
        mut ctrl_y: Float32,
        w: Float32 = 180.0,
        h: Float32 = 110.0,
    ) -> Bool:
        """Interactive normalized `[0, 1]^2` quadratic Bézier response curve editor
        emitting `add_line` grid/tangents and `add_quad_bezier` curve primitives."""
        var wid = self.widget_id(id)
        var r = self._alloc_item_rect(wid, w, h)
        self._register_focusable(wid, allow_auto_focus=False)
        var pad = Float32(8.0)
        var plot = r.inset(pad, pad, pad, pad)

        var cfoc = self.show_focus_ring(wid)
        self.draw_list.add_rect(r.x, r.y, r.w, r.h, self.theme.bg_window, self.theme.corner_radius, Float32(1.5) if cfoc else Float32(1.0), self.studio_theme.focus_ring if cfoc else self.theme.border)
        # Quarter grid lines
        for g in range(1, 4):
            var t = Float32(g) * Float32(0.25)
            var gx = plot.x + plot.w * t
            var gy = plot.y + plot.h * t
            self.draw_list.add_line(gx, plot.y, gx, plot.bottom(), 1.0, pack_rgba8(45, 50, 62, 180))
            self.draw_list.add_line(plot.x, gy, plot.right(), gy, 1.0, pack_rgba8(45, 50, 62, 180))

        var p0x = plot.x
        var p0y = plot.bottom()
        var p1x = plot.right()
        var p1y = plot.y
        var had_non_finite = (not isfinite(ctrl_x)) or (not isfinite(ctrl_y))
        var tx = ctrl_x if isfinite(ctrl_x) else Float32(0.5)
        var ty = ctrl_y if isfinite(ctrl_y) else Float32(0.5)
        tx = max(Float32(0.0), min(Float32(1.0), tx))
        ty = max(Float32(0.0), min(Float32(1.0), ty))
        var cx = plot.x + tx * plot.w
        var cy = plot.bottom() - ty * plot.h
        if not isfinite(cx):
            cx = plot.x
        if not isfinite(cy):
            cy = plot.bottom()

        var changed = False
        var blocked = self._blocked_by_modal()
        var ptr_blocked = blocked or self._is_pointer_blocked_by_popup(wid)
        if not ptr_blocked:
            if r.contains(self.mouse_x, self.mouse_y):
                self.hovered_id = wid
                self.hovered_rect = self._clip_hovered_rect(r)
            var dx = self.mouse_x - cx
            var dy = self.mouse_y - cy
            if isfinite(dx) and isfinite(dy):
                if self.mouse_pressed_l and (dx * dx + dy * dy <= Float32(100.0) or plot.contains(self.mouse_x, self.mouse_y)):
                    self.active_id = wid
        if (not blocked) and self.active_id == wid and self.mouse_down_l and plot.w > Float32(1.0) and plot.h > Float32(1.0):
            var nx = (self.mouse_x - plot.x) / plot.w
            var ny = (plot.bottom() - self.mouse_y) / plot.h
            if isfinite(nx) and isfinite(ny):
                tx = max(Float32(0.0), min(Float32(1.0), nx))
                ty = max(Float32(0.0), min(Float32(1.0), ny))
                cx = plot.x + tx * plot.w
                cy = plot.bottom() - ty * plot.h
                changed = True
        if changed or had_non_finite:
            ctrl_x = tx
            ctrl_y = ty

        self.draw_list.add_line(p0x, p0y, cx, cy, 1.0, self.theme.text_muted)
        self.draw_list.add_line(cx, cy, p1x, p1y, 1.0, self.theme.text_muted)
        self.draw_list.add_quad_bezier(p0x, p0y, cx, cy, p1x, p1y, 2.5, self.theme.accent)
        self.draw_list.add_circle(cx, cy, 5.0, self.theme.focus_ring, 1.5, pack_rgba8(255, 255, 255, 255))
        return changed

    def curve_editor_multi(
        mut self,
        id: String,
        mut keys: List[CurveKeyframe],
        w: Float32 = 220.0,
        h: Float32 = 120.0,
    ) -> Bool:
        """Multi-keyframe piecewise cubic Hermite curve editor with draggable keyframes."""
        var wid = self.widget_id(id)
        var r = self._alloc_item_rect(wid, w, h)
        self.register_focusable_rect(wid, r, allow_auto_focus=False)
        var pad = Float32(8.0)
        var plot = r.inset(pad, pad, pad, pad)
        var cfoc = self.show_focus_ring(wid)
        self.draw_list.add_rect(r.x, r.y, r.w, r.h, self.theme.bg_window, self.theme.corner_radius, Float32(1.5) if cfoc else Float32(1.0), self.studio_theme.focus_ring if cfoc else self.theme.border)
        for g in range(1, 4):
            var tg = Float32(g) * Float32(0.25)
            self.draw_list.add_line(plot.x + plot.w * tg, plot.y, plot.x + plot.w * tg, plot.bottom(), 1.0, pack_rgba8(45, 50, 62, 180))
            self.draw_list.add_line(plot.x, plot.y + plot.h * tg, plot.right(), plot.y + plot.h * tg, 1.0, pack_rgba8(45, 50, 62, 180))

        var changed = False
        var blocked = self._blocked_by_modal()
        var ptr_blocked = blocked or self._is_pointer_blocked_by_popup(wid)
        for ki in range(len(keys)):
            var kid = self.widget_id(id + "#k" + String(ki))
            var kx = plot.x + keys[ki].t * plot.w
            var ky = plot.bottom() - keys[ki].value * plot.h
            if not ptr_blocked and self.mouse_pressed_l:
                var dx = self.mouse_x - kx
                var dy = self.mouse_y - ky
                if dx * dx + dy * dy <= Float32(64.0):
                    self.active_id = kid
                    self._set_focused(wid)
            if (not blocked) and self.active_id == kid and self.mouse_down_l and plot.w > Float32(1.0) and plot.h > Float32(1.0):
                var lo_t = keys[ki - 1].t + Float32(0.01) if ki > 0 else Float32(0.0)
                var hi_t = keys[ki + 1].t - Float32(0.01) if ki + 1 < len(keys) else Float32(1.0)
                var nt = max(lo_t, min(hi_t, (self.mouse_x - plot.x) / plot.w))
                var nv = max(Float32(0.0), min(Float32(1.0), (plot.bottom() - self.mouse_y) / plot.h))
                if nt != keys[ki].t or nv != keys[ki].value:
                    keys[ki].t = nt
                    keys[ki].value = nv
                    changed = True

        # Sample smooth curve segments
        var steps = 32
        var prev_x = plot.x
        var prev_y = plot.bottom() - eval_curve_keyframes(keys, Float32(0.0)) * plot.h
        for s in range(1, steps + 1):
            var ts = Float32(s) / Float32(steps)
            var sx = plot.x + ts * plot.w
            var sy = plot.bottom() - eval_curve_keyframes(keys, ts) * plot.h
            self.draw_list.add_line(prev_x, prev_y, sx, sy, Float32(2.2), self.theme.accent)
            prev_x = sx
            prev_y = sy

        for ki in range(len(keys)):
            var kx = plot.x + keys[ki].t * plot.w
            var ky = plot.bottom() - keys[ki].value * plot.h
            self.draw_list.add_circle(kx, ky, Float32(4.5), self.theme.focus_ring, Float32(1.5), pack_rgba8(255, 255, 255, 255))
        return changed

    def gradient_editor(
        mut self,
        id: String,
        mut stops: List[GradientStop],
        mut selected_stop: Int,
        w: Float32 = 240.0,
        h: Float32 = 34.0,
    ) -> Bool:
        """Interactive multi-stop RGBA gradient ramp editor with selectable & draggable stops."""
        var wid = self.widget_id(id)
        var safe_w = w if (isfinite(w) and w > Float32(20.0)) else Float32(240.0)
        var safe_h = h if (isfinite(h) and h > Float32(20.0)) else Float32(34.0)
        var r = self._alloc_item_rect(wid, safe_w, safe_h)
        self.register_focusable_rect(wid, r, allow_auto_focus=False)
        var bar_h = max(Float32(12.0), r.h - Float32(12.0))
        var bar = RectF(r.x + Float32(4.0), r.y + Float32(2.0), max(Float32(12.0), r.w - Float32(8.0)), bar_h)

        # Render gradient slices across the bar
        var slices = 24
        var slice_w = bar.w / Float32(slices)
        for i in range(slices):
            var tm = (Float32(i) + Float32(0.5)) / Float32(slices)
            var rgba = eval_gradient_stops(stops, tm)
            var col = pack_rgba8(
                Int(rgba[0] * Float32(255.0) + Float32(0.5)),
                Int(rgba[1] * Float32(255.0) + Float32(0.5)),
                Int(rgba[2] * Float32(255.0) + Float32(0.5)),
                Int(rgba[3] * Float32(255.0) + Float32(0.5)),
            )
            self.draw_list.add_rect(bar.x + Float32(i) * slice_w, bar.y, slice_w + Float32(0.5), bar.h, col)
        self.draw_list.add_rect(bar.x, bar.y, bar.w, bar.h, 0, Float32(2.0), Float32(1.0), self.theme.border)

        var changed = False
        var blocked = self._blocked_by_modal()
        var ptr_blocked = blocked or self._is_pointer_blocked_by_popup(wid)
        var marker_y = bar.bottom() + Float32(5.0)
        for si in range(len(stops)):
            var sid = self.widget_id(id + "#stop" + String(si))
            var mx = bar.x + stops[si].t * bar.w
            var hit_r = RectF(mx - Float32(6.0), bar.bottom() - Float32(2.0), Float32(12.0), Float32(14.0))
            if not ptr_blocked and hit_r.contains(self.mouse_x, self.mouse_y) and self.mouse_pressed_l:
                selected_stop = si
                self.active_id = sid
                self._set_focused(wid)
            if (not blocked) and self.active_id == sid and self.mouse_down_l and bar.w > Float32(1.0):
                var lo_t = stops[si - 1].t if si > 0 else Float32(0.0)
                var hi_t = stops[si + 1].t if si + 1 < len(stops) else Float32(1.0)
                var nt = max(lo_t, min(hi_t, (self.mouse_x - bar.x) / bar.w))
                if nt != stops[si].t:
                    stops[si].t = nt
                    changed = True
            var scol = pack_rgba8(
                Int(stops[si].r * Float32(255.0) + Float32(0.5)),
                Int(stops[si].g * Float32(255.0) + Float32(0.5)),
                Int(stops[si].b * Float32(255.0) + Float32(0.5)),
                255,
            )
            var is_sel = si == selected_stop
            self.draw_list.add_circle(
                bar.x + stops[si].t * bar.w,
                marker_y,
                Float32(4.5) if is_sel else Float32(3.5),
                scol,
                Float32(1.8) if is_sel else Float32(1.0),
                self.theme.focus_ring if is_sel else pack_rgba8(220, 224, 232, 255),
            )
        return changed

    # ---- Drag & Drop ----

    def begin_drag_source(mut self, payload_kind: String, int_val: Int = 0, str_val: String = "") -> Bool:
        """Starts a drag operation from the immediately preceding widget when dragged."""
        if self.last_item_id == 0:
            return False
        if self.drag_drop.active:
            return self.drag_drop.source_id == self.last_item_id
        if self._blocked_by_modal() or self._is_pointer_blocked_by_popup():
            return False
        # Arm on the press, over this item only. `begin_frame` starts the drag once the pointer has
        # travelled `UI_DRAG_START_PX` with the button held, so a plain click (or a press that
        # began elsewhere and slid over the item) never drags.
        if self.mouse_pressed_l and self.last_item_rect.contains(self.mouse_x, self.mouse_y):
            self._drag_pending = DragDropPayload(False, payload_kind, int_val, str_val, self.last_item_id, False)
            return False
        if self.mouse_down_l and self._drag_pending.source_id == self.last_item_id:
            var ddx = self.mouse_x - self._press_x
            var ddy = self.mouse_y - self._press_y
            if isfinite(ddx) and isfinite(ddy) and ddx * ddx + ddy * ddy >= UI_DRAG_START_PX * UI_DRAG_START_PX:
                self.drag_drop = DragDropPayload(True, payload_kind, int_val, str_val, self.last_item_id, False)
                self._drag_pending = DragDropPayload()
                return True
        return False

    def accept_drag_target_rect(mut self, payload_kind: String, r: RectF) -> Tuple[Bool, Int, String]:
        """Highlights `r` when hovered with matching `payload_kind` and delivers on mouse release."""
        if not self.drag_drop.active or self.drag_drop.kind != payload_kind:
            return (False, 0, "")
        if self._blocked_by_modal() or self._is_pointer_blocked_by_popup():
            return (False, 0, "")
        if r.contains(self.mouse_x, self.mouse_y):
            self.draw_list.add_rect(r.x, r.y, r.w, r.h, 0, self.theme.corner_radius, 2.0, self.theme.focus_ring)
            if self.mouse_released_l or not self.mouse_down_l:
                var iv = self.drag_drop.int_value
                var sv = self.drag_drop.str_value
                self.drag_drop = DragDropPayload()
                return (True, iv, sv)
        return (False, 0, "")

    def accept_drag_target(mut self, payload_kind: String) -> Tuple[Bool, Int, String]:
        """Highlights the preceding widget when hovered with matching `payload_kind` and delivers on mouse release."""
        var r = self.last_item_rect
        return self.accept_drag_target_rect(payload_kind, r)

    # ---- Focus-Trapping Modal Dialog ----

    def begin_modal(mut self, id: String, title: String, w: Float32, h: Float32, mut is_open: Bool) -> Bool:
        if not is_open:
            return False
        var wid = self.widget_id("modal:" + id)
        var prev_modal = self.active_modal_id
        self.modal_depth += 1
        self._modal_id_stack.append(prev_modal)
        self.active_modal_id = wid
        self.had_modal_prev_frame = True  # Immediately trap background focus & input

        if (self.key_esc_pressed and not self.ime_active) or self.pad_cancel:
            is_open = False
            self.modal_depth -= 1
            var restored = self._modal_id_stack.pop() if len(self._modal_id_stack) > 0 else UInt64(0)
            self.active_modal_id = restored
            if self.modal_depth == 0:
                self.had_modal_prev_frame = False
            return False

        # Isolate modal overlay from any enclosing panel/scroll clip rect, and allocate an
        # ordered overlay slot so nested modals always flush outer-before-inner!
        self._modal_saved_clips.append(self.draw_list.clip_stack.copy())
        self.draw_list.clip_stack.clear()
        var slot_idx = len(self._modal_layer_slots)
        self._modal_slot_stack.append(slot_idx)
        self._modal_layer_slots.append(List[GpuUiPrim]())
        self._modal_start_prim_stack.append(len(self.draw_list.prims))

        # Full-screen dim backdrop
        var safe_sw = max(Float32(0.0), self.screen_w) if isfinite(self.screen_w) else Float32(1280.0)
        var safe_sh = max(Float32(0.0), self.screen_h) if isfinite(self.screen_h) else Float32(720.0)
        var safe_w = max(Float32(0.0), w) if isfinite(w) else Float32(0.0)
        var safe_h = max(Float32(0.0), h) if isfinite(h) else Float32(0.0)
        self.draw_list.add_rect(0.0, 0.0, safe_sw, safe_sh, self.theme.modal_backdrop)

        var mx = max(Float32(0.0), (safe_sw - safe_w) * Float32(0.5))
        var my = max(Float32(0.0), (safe_sh - safe_h) * Float32(0.5))
        var mrect = RectF(mx, my, safe_w, safe_h)

        self.draw_list.add_rect_styled(
            mrect.x, mrect.y, mrect.w, mrect.h,
            self.theme.bg_panel,
            self.theme.focus_ring,
            self.theme.corner_radius + Float32(2.0),
            1.5,
            2.0,
            UI_FLAG_BORDER | UI_FLAG_DROP_SHADOW,
        )
        var hh = Float32(28.0)
        self.draw_list.add_rect(mrect.x, mrect.y, mrect.w, hh, self.theme.bg_header, self.theme.corner_radius + Float32(2.0))
        self._draw_text(title, mrect.x + Float32(12.0), mrect.y + Float32(5.0), self.theme.font_size, self.theme.text_primary)

        var body = RectF(mrect.x + Float32(12.0), mrect.y + hh + Float32(10.0), max(Float32(20.0), mrect.w - Float32(24.0)), max(Float32(20.0), mrect.h - hh - Float32(20.0)))
        var st = FlexStyle.col(gap=6.0, pad=0.0)
        st.fixed_w = body.w
        st.fixed_h = body.h
        var f_idx = self.flex.add_node(-1, st, body.w, body.h)
        self.dock_flex_root_idxs.append(f_idx)
        self.dock_flex_root_rects.append(body)
        self.box_stack.append(_BoxScope(wid, f_idx, body, body.x, body.y, FLEX_COL, 6.0, 0.0, 0.0, body.x, body.y))
        self.id_stack.append(wid)
        return True

    def end_modal(mut self):
        if self.modal_depth > 0:
            self.modal_depth -= 1
            if len(self.box_stack) > 1:
                _ = self.box_stack.pop()
                _ = self.id_stack.pop()
            if len(self._modal_id_stack) > 0:
                var restored = self._modal_id_stack.pop()
                if self.modal_depth > 0:
                    self.active_modal_id = restored
            if len(self._modal_start_prim_stack) > 0:
                var start_idx = self._modal_start_prim_stack.pop()
                var slot_idx = self._modal_slot_stack.pop() if len(self._modal_slot_stack) > 0 else -1
                var total_prims = len(self.draw_list.prims)
                if start_idx >= 0 and start_idx < total_prims:
                    if slot_idx >= 0 and slot_idx < len(self._modal_layer_slots):
                        for pi in range(start_idx, total_prims):
                            self._modal_layer_slots[slot_idx].append(self.draw_list.prims[pi])
                    else:
                        for pi in range(start_idx, total_prims):
                            self._modal_overlay_prims.append(self.draw_list.prims[pi])
                    self.draw_list.prims.resize(start_idx, GpuUiPrim())
            if len(self._modal_saved_clips) > 0:
                self.draw_list.clip_stack = self._modal_saved_clips.pop()
            if self.modal_depth == 0 and len(self._modal_layer_slots) > 0:
                for si in range(len(self._modal_layer_slots)):
                    for pi in range(len(self._modal_layer_slots[si])):
                        self._modal_overlay_prims.append(self._modal_layer_slots[si][pi])
                self._modal_layer_slots.clear()

    # =========================================================================
    # Studio v2 Tactile Widgets (`StudioTheme` + `UiAnimator` + `:focus-visible`)
    # =========================================================================

    def _truncate_text_ellipsis(mut self, text: String, max_w: Float32, size_px: Float32) -> String:
        """Truncates UTF-8 text cleanly on codepoint boundaries with `'...'` to fit `max_w`."""
        return self._truncate_text_ellipsis_styled(text, max_w, size_px, UI_FONT_REGULAR)

    def kbd_pill(
        mut self,
        text: String,
        x: Float32,
        y: Float32,
        h: Float32 = 18.0,
        alpha: Float32 = 1.0,
    ) -> Float32:
        """Emits a crisp beveled keyboard keycap pill (`Ctrl+K`, `ESC`, `Alt+A`) and returns its rendered width."""
        var kh = max(Float32(14.0), h if isfinite(h) else Float32(18.0))
        var fsz = max(Float32(9.5), min(self.studio_theme.font_caption, kh - Float32(6.5)))
        var tw = self._measure_text_styled(text, fsz, UI_FONT_MONO)
        var kw = max(kh, tw + Float32(12.0))
        var a = max(Float32(0.0), min(Float32(1.0), alpha)) if isfinite(alpha) else Float32(1.0)
        # Subtle 1px bottom keycap shadow lip
        self.draw_list.add_rect(x, y + Float32(1.0), kw, kh, pack_rgba8(0, 0, 0, Int(Float32(130.0) * a)), RADIUS_XS)
        self.draw_list.add_rect_styled(
            x, y, kw, kh,
            rgba8_scale_alpha(self.studio_theme.l2_card, a),
            rgba8_scale_alpha(self.studio_theme.border_control, a),
            RADIUS_XS, Float32(1.0), Float32(1.0),
            UI_FLAG_BORDER | UI_FLAG_TOP_BEVEL,
        )
        self.draw_text_in_rect(RectF(x, y, kw, kh), text, fsz, rgba8_scale_alpha(self.studio_theme.text_secondary, a), UI_ALIGN_CENTER, UI_FONT_MONO)
        return kw

    def button_v2(
        mut self,
        id: String,
        label_text: String,
        variant: Int = BTN_SECONDARY,
        icon_id: Int = -1,
        w: Float32 = 0.0,
        h: Float32 = 26.0,
        disabled: Bool = False,
    ) -> Bool:
        """Unified Studio v2 button supporting Primary, Secondary, Ghost, Danger, and Accent-Outline variants."""
        var wid = self.widget_id(id)
        var bh = h if (isfinite(h) and h > Float32(0.0)) else Float32(26.0)
        var font_sz = self.studio_theme.font_body if bh >= Float32(24.0) else self.studio_theme.font_caption
        var is_bold = variant == BTN_PRIMARY or variant == BTN_DANGER or variant == BTN_ACCENT_OUTLINE
        var f_style = UI_FONT_BOLD if is_bold else UI_FONT_REGULAR
        var has_ico = icon_id >= 0
        var has_lbl = label_text.byte_length() > 0
        var icon_sz = max(Float32(11.0), min(Float32(16.0), bh - Float32(10.0)))
        var lbl_w = self._measure_text_styled(label_text, font_sz, f_style) if has_lbl else Float32(0.0)
        var content_w = (icon_sz if has_ico else Float32(0.0)) + (Float32(6.0) if (has_ico and has_lbl) else Float32(0.0)) + lbl_w
        var bw = w if (isfinite(w) and w > Float32(0.0)) else max(bh, content_w + Float32(20.0))
        var r = self._alloc_item_rect(wid, bw, bh)
        var dis = disabled or self.is_disabled()
        if not dis:
            self._register_focusable(wid)
            self.set_focus_label(wid, label_text if label_text.byte_length() > 0 else id)

        var blocked = self._blocked_by_modal() or dis
        var ptr_blocked = blocked or self._is_pointer_blocked_by_popup(wid)
        var hovered = (not ptr_blocked) and r.contains(self.mouse_x, self.mouse_y)
        if hovered:
            self.hovered_id = wid
            self.hovered_rect = self._clip_hovered_rect(r)
            if self.mouse_pressed_l:
                self.active_id = wid
                self._set_focused(wid)

        var clicked = False
        if not blocked:
            if hovered and self.mouse_released_l and self.active_id == wid:
                clicked = True
            elif self.focused_id == wid and (self.key_enter_pressed or self.key_space_pressed or self.pad_confirm):
                clicked = True

        var pressed = (not blocked) and self.active_id == wid and self.mouse_down_l
        var f_vis = (not dis) and self.show_focus_ring(wid)
        var sp = self.animator.drive_widget(wid, hovered, pressed, f_vis)
        var h_t = sp[0]
        var p_t = sp[1]
        var f_t = sp[2]
        var alpha = Float32(0.45) if dis else Float32(1.0)

        var bg: UInt32
        var brd: UInt32
        var fg: UInt32
        var flags: UInt32 = UI_FLAG_BORDER | UI_FLAG_TOP_BEVEL
        if variant == BTN_PRIMARY:
            var hov_c = lerp_rgba8(self.studio_theme.accent_primary, pack_rgba8(255, 255, 255, 255), Float32(0.14))
            var prs_c = lerp_rgba8(self.studio_theme.accent_primary, pack_rgba8(0, 0, 0, 255), Float32(0.16))
            bg = lerp_rgba8(lerp_rgba8(self.studio_theme.accent_primary, hov_c, h_t), prs_c, p_t)
            brd = rgba8_with_alpha(self.studio_theme.accent_primary, 220)
            fg = self.studio_theme.text_on_accent
        elif variant == BTN_DANGER:
            var hov_c = lerp_rgba8(self.studio_theme.status_danger, pack_rgba8(255, 255, 255, 255), Float32(0.12))
            var prs_c = lerp_rgba8(self.studio_theme.status_danger, pack_rgba8(0, 0, 0, 255), Float32(0.18))
            bg = lerp_rgba8(lerp_rgba8(self.studio_theme.status_danger, hov_c, h_t), prs_c, p_t)
            brd = rgba8_with_alpha(self.studio_theme.status_danger, 220)
            fg = pack_rgba8(255, 255, 255, 255)
        elif variant == BTN_ACCENT_OUTLINE:
            var base_bg = self.studio_theme.accent_soft
            var hov_bg = rgba8_scale_alpha(self.studio_theme.accent_primary, Float32(0.28))
            bg = lerp_rgba8(lerp_rgba8(base_bg, hov_bg, h_t), self.studio_theme.l3_press, p_t)
            brd = rgba8_with_alpha(self.studio_theme.accent_primary, 190)
            fg = self.studio_theme.text_primary
        elif variant == BTN_GHOST:
            bg = rgba8_scale_alpha(self.studio_theme.l3_hover, Float32(0.65) * max(h_t, p_t))
            brd = rgba8_scale_alpha(self.studio_theme.border_control, max(h_t, p_t))
            fg = lerp_rgba8(self.studio_theme.text_secondary, self.studio_theme.text_primary, max(h_t, p_t))
            flags = UI_FLAG_BORDER if max(h_t, p_t) > Float32(0.05) else UInt32(0)
        else:
            bg = lerp_rgba8(lerp_rgba8(self.studio_theme.l3_raised, self.studio_theme.l3_hover, h_t), self.studio_theme.l3_press, p_t)
            brd = lerp_rgba8(self.studio_theme.border_control, self.studio_theme.border_strong, h_t)
            fg = self.studio_theme.text_primary

        if f_t > Float32(0.02):
            self.draw_list.add_glow_rect(
                r.x, r.y, r.w, r.h,
                rgba8_scale_alpha(bg, alpha),
                rgba8_scale_alpha(self.studio_theme.focus_ring, f_t),
                RADIUS_SM, Float32(2.5) + Float32(3.5) * f_t, Float32(1.2),
                UI_FLAG_TOP_BEVEL if variant != BTN_GHOST else UInt32(0),
            )
        elif (bg >> 24) != 0 or (flags & UI_FLAG_BORDER) != 0:
            self.draw_list.add_rect_styled(
                r.x, r.y, r.w, r.h,
                rgba8_scale_alpha(bg, alpha), rgba8_scale_alpha(brd, alpha),
                RADIUS_SM, Float32(1.0) if (flags & UI_FLAG_BORDER) != 0 else Float32(0.0), Float32(1.0), flags,
            )

        var fg_a = rgba8_scale_alpha(fg, alpha)
        if has_ico and has_lbl:
            var sx = r.x + max(Float32(8.0), (r.w - content_w) * Float32(0.5))
            draw_studio_icon(self.draw_list, icon_id, sx, r.center_y() - icon_sz * Float32(0.5), icon_sz, fg_a, Float32(1.45))
            var txt_x = sx + icon_sz + Float32(6.0)
            var tr = RectF(txt_x, r.y, max(Float32(8.0), r.right() - txt_x - Float32(6.0)), r.h)
            self.draw_text_in_rect(tr, label_text, font_sz, fg_a, UI_ALIGN_LEFT, f_style, Float32(0.0), True)
        elif has_ico:
            draw_studio_icon(self.draw_list, icon_id, r.center_x() - icon_sz * Float32(0.5), r.center_y() - icon_sz * Float32(0.5), icon_sz, fg_a, Float32(1.45))
        elif has_lbl:
            self.draw_text_in_rect(r, label_text, font_sz, fg_a, UI_ALIGN_CENTER, f_style, Float32(8.0), True)
        self._emit_a11y_node(wid, A11Y_ROLE_BUTTON, label_text if label_text.byte_length() > 0 else id, r, disabled=dis)
        return clicked

    def glass_pill(
        mut self,
        id: String,
        rect: RectF,
        corner_radius: Float32 = 8.0,
        blur_radius: Float32 = 3.0,
        drop_shadow: Bool = True,
    ) -> Bool:
        """Emits a floating translucent frosted-glass HUD pill (`L4_overlay` + 5-tap LDS blur + top bevel).
        Returns `True` when hovered (capturing pointer so clicks don't fall through to the 3D viewport)."""
        var wid = self.widget_id(id)
        var r = RectF(
            rect.x if isfinite(rect.x) else Float32(0.0),
            rect.y if isfinite(rect.y) else Float32(0.0),
            max(Float32(0.0), rect.w) if isfinite(rect.w) else Float32(0.0),
            max(Float32(0.0), rect.h) if isfinite(rect.h) else Float32(0.0),
        )
        self.last_item_id = wid
        self.last_item_rect = r
        var ptr_blocked = self._blocked_by_modal() or self._is_pointer_blocked_by_popup(wid)
        var hovered = (not ptr_blocked) and r.contains(self.mouse_x, self.mouse_y)
        if hovered:
            self.hovered_id = wid
            self.hovered_rect = self._clip_hovered_rect(r)
        self.draw_list.add_glass_panel(
            r.x, r.y, r.w, r.h,
            self.studio_theme.l4_overlay,
            max(Float32(0.0), corner_radius) if isfinite(corner_radius) else Float32(8.0),
            max(Float32(1.0), blur_radius) if isfinite(blur_radius) else Float32(3.0),
            1.0,
            self.studio_theme.border_strong,
            True,
            drop_shadow,
        )
        return hovered

    def icon_button(
        mut self,
        id: String,
        icon_id: Int,
        label_text: String = "",
        active: Bool = False,
        w: Float32 = 0.0,
        h: Float32 = 26.0,
        accent_override: UInt32 = 0,
    ) -> Bool:
        """Tactile Studio v2 icon/text button with spring hover lift, press inset & `:focus-visible` bloom."""
        var wid = self.widget_id(id)
        var bh = h if (isfinite(h) and h > Float32(0.0)) else Float32(26.0)
        var icon_sz = max(Float32(12.0), min(Float32(18.0), bh - Float32(10.0)))
        var font_sz = self.studio_theme.font_body
        var has_lbl = label_text.byte_length() > 0
        var auto_w = (
            icon_sz + Float32(14.0) + (self._measure_text(label_text, font_sz) + Float32(6.0) if has_lbl else Float32(0.0))
        )
        var bw = w if (isfinite(w) and w > Float32(0.0)) else max(bh, auto_w)
        var r = self._alloc_item_rect(wid, bw, bh)
        self._register_focusable(wid)
        self.set_focus_label(wid, label_text if label_text.byte_length() > 0 else id)

        var blocked = self._blocked_by_modal()
        var ptr_blocked = blocked or self._is_pointer_blocked_by_popup(wid)
        var hovered = (not ptr_blocked) and r.contains(self.mouse_x, self.mouse_y)
        if hovered:
            self.hovered_id = wid
            self.hovered_rect = self._clip_hovered_rect(r)
            if self.mouse_pressed_l:
                self.active_id = wid
                self._set_focused(wid)

        var clicked = False
        if not blocked:
            if hovered and self.mouse_released_l and self.active_id == wid:
                clicked = True
            elif self.focused_id == wid and (self.key_enter_pressed or self.key_space_pressed or self.pad_confirm):
                clicked = True

        var pressed = (not blocked) and self.active_id == wid and self.mouse_down_l
        var f_vis = self.show_focus_ring(wid)
        var sp = self.animator.drive_widget(wid, hovered, pressed, f_vis)
        var h_t = sp[0]
        var p_t = sp[1]
        var f_t = sp[2]

        var acc = accent_override if accent_override != 0 else self.studio_theme.accent_primary
        var base_bg = rgba8_scale_alpha(acc, 0.22) if active else self.studio_theme.l3_raised
        var hov_bg = rgba8_scale_alpha(acc, 0.34) if active else self.studio_theme.l3_hover
        var bg = lerp_rgba8(lerp_rgba8(base_bg, hov_bg, h_t), self.studio_theme.l3_press, p_t)
        var brd = acc if active else lerp_rgba8(self.studio_theme.border_control, self.studio_theme.border_strong, h_t)

        # Spring visual offset (hit-testing strictly stays on logical rect `r`)
        var lift_y = Float32(-0.75) * h_t + Float32(0.75) * p_t
        var inset = Float32(0.5) * p_t
        var vr = RectF(r.x + inset, r.y + lift_y + inset, max(Float32(2.0), r.w - inset * Float32(2.0)), max(Float32(2.0), r.h - inset * Float32(2.0)))

        if f_t > Float32(0.02):
            self.draw_list.add_glow_rect(
                vr.x, vr.y, vr.w, vr.h,
                bg,
                rgba8_scale_alpha(self.studio_theme.focus_ring, f_t),
                RADIUS_SM,
                Float32(2.5) + Float32(4.0) * f_t,
                1.5,
                UI_FLAG_TOP_BEVEL,
            )
        else:
            self.draw_list.add_rect_styled(
                vr.x, vr.y, vr.w, vr.h,
                bg, brd,
                RADIUS_SM,
                1.0,
                1.0,
                UI_FLAG_BORDER | UI_FLAG_TOP_BEVEL,
            )

        var fg = acc if active else lerp_rgba8(self.studio_theme.text_secondary, self.studio_theme.text_primary, max(h_t, Float32(0.5) if has_lbl else Float32(0.0)))
        if has_lbl:
            var tw = self._measure_text(label_text, font_sz)
            var total = icon_sz + Float32(6.0) + tw
            var sx = vr.x + max(Float32(6.0), (vr.w - total) * Float32(0.5))
            draw_studio_icon(self.draw_list, icon_id, sx, vr.center_y() - icon_sz * Float32(0.5), icon_sz, fg, 1.5)
            var txt_x = sx + icon_sz + Float32(6.0)
            var txt_r = RectF(txt_x, vr.y, max(Float32(8.0), vr.right() - txt_x - Float32(4.0)), vr.h)
            self.draw_text_in_rect(txt_r, label_text, font_sz, self.studio_theme.text_primary if active else fg, UI_ALIGN_LEFT, UI_FONT_BOLD if active else UI_FONT_REGULAR, Float32(0.0), True)
        else:
            draw_studio_icon(self.draw_list, icon_id, vr.center_x() - icon_sz * Float32(0.5), vr.center_y() - icon_sz * Float32(0.5), icon_sz, fg, 1.5)
        return clicked

    def collapsible_card(
        mut self,
        id: String,
        title: String,
        icon_id: Int = -1,
        default_open: Bool = True,
        w: Float32 = 0.0,
        right_reserve: Float32 = 8.0,
    ) -> Tuple[Bool, Float32]:
        """Obsidian `L2_card` collapsible section header with smooth spring chevron & expand factor `(is_open, expand_t)`."""
        var wid = self.widget_id(id)
        var top_i = len(self.box_stack) - 1
        var avail_w = max(Float32(60.0), self.box_stack[top_i].rect.w - self.box_stack[top_i].pad_r)
        var cw = w if (isfinite(w) and w > Float32(0.0)) else avail_w
        var r = self._alloc_item_rect(wid, cw, CARD_HEADER_H)
        self._register_focusable(wid)
        self.set_focus_label(wid, title if title.byte_length() > 0 else id)

        var st = self._get_state(wid)
        if not st.tree_initialized:
            st.tree_open = default_open
            st.tree_initialized = True
            self.state_map[wid] = st

        var blocked = self._blocked_by_modal()
        var ptr_blocked = blocked or self._is_pointer_blocked_by_popup(wid)
        var hovered = (not ptr_blocked) and r.contains(self.mouse_x, self.mouse_y)
        if hovered:
            self.hovered_id = wid
            self.hovered_rect = self._clip_hovered_rect(r)
            if self.mouse_pressed_l:
                self._set_focused(wid)
                st.tree_open = not st.tree_open
                self.state_map[wid] = st
        elif (not blocked) and self.focused_id == wid and (self.key_enter_pressed or self.key_space_pressed or self.pad_confirm):
            st.tree_open = not st.tree_open
            self.state_map[wid] = st

        var sp = self.animator.drive_widget(wid, hovered, hovered and self.mouse_down_l, self.show_focus_ring(wid))
        var expand_t = self.animator.drive_expand(wid, st.tree_open)
        var bg = lerp_rgba8(self.studio_theme.l2_card, self.studio_theme.l3_raised, sp[0])
        var brd = self.studio_theme.focus_ring if sp[2] > Float32(0.05) else self.studio_theme.border_subtle

        self.draw_list.add_rounded_rect_ex(
            r.x, r.y, r.w, r.h,
            bg,
            RADIUS_MD, RADIUS_MD,
            Float32(0.0) if st.tree_open else RADIUS_MD,
            Float32(0.0) if st.tree_open else RADIUS_MD,
            1.0, brd, 1.0, UI_FLAG_TOP_BEVEL,
        )
        draw_studio_chevron(
            self.draw_list,
            r.x + Float32(8.0),
            r.center_y() - Float32(6.0),
            Float32(12.0),
            self.studio_theme.text_primary if st.tree_open else self.studio_theme.text_muted,
            expand_t,
            1.5,
        )
        var tx = r.x + Float32(24.0)
        if icon_id >= 0:
            draw_studio_icon(
                self.draw_list,
                icon_id,
                tx,
                r.center_y() - Float32(7.0),
                Float32(14.0),
                self.studio_theme.accent_primary if st.tree_open else self.studio_theme.text_secondary,
                1.4,
            )
            tx += Float32(20.0)
        var r_res = max(Float32(8.0), right_reserve if isfinite(right_reserve) else Float32(8.0))
        var title_r = RectF(tx, r.y, max(Float32(16.0), r.right() - tx - r_res), r.h)
        self.draw_text_in_rect(title_r, title, self.studio_theme.font_section, self.studio_theme.text_primary, UI_ALIGN_LEFT, UI_FONT_BOLD, Float32(0.0), True)
        return (st.tree_open, expand_t)

    def property_row_label(
        mut self,
        label_text: String,
        w: Float32 = 0.0,
        label_ratio: Float32 = INSPECTOR_LABEL_RATIO,
        id: String = "",
    ) -> Tuple[RectF, RectF]:
        """Allocates a Studio v2 left-label / right-control Inspector row with clean ellipsis truncation.
        Returns `(full_row_rect, right_control_rect)`. Pass the control's `id`: two rows that share
        a label (\"Position\" in two components) would otherwise share one retained row rect."""
        var wid = self.widget_id("prow:" + (id if id.byte_length() > 0 else label_text))
        var top_i = len(self.box_stack) - 1
        var avail_w = max(Float32(100.0), self.box_stack[top_i].rect.w - self.box_stack[top_i].pad_r)
        var rw = w if (isfinite(w) and w > Float32(0.0)) else avail_w
        var r = self._alloc_item_rect(wid, rw, INSPECTOR_ROW_H)
        return (r, self._draw_property_label(r, label_text, label_ratio))

    def _draw_property_label(mut self, r: RectF, label_text: String, label_ratio: Float32 = INSPECTOR_LABEL_RATIO) -> RectF:
        var ratio = max(Float32(0.12), min(Float32(0.65), label_ratio if isfinite(label_ratio) else INSPECTOR_LABEL_RATIO))
        var lbl_w = max(Float32(24.0), r.w * ratio - Float32(4.0))
        var lbl_r = RectF(r.x + Float32(2.0), r.y, lbl_w, r.h)
        self.draw_text_in_rect(lbl_r, label_text, self.studio_theme.font_body, self.studio_theme.text_secondary, UI_ALIGN_LEFT, UI_FONT_REGULAR, Float32(0.0), True)
        var ctrl_x = r.x + r.w * ratio
        var ctrl_r = RectF(ctrl_x, r.y, max(Float32(24.0), r.right() - ctrl_x), r.h)
        return ctrl_r

    def drag_float3_v2(
        mut self,
        id: String,
        label_text: String,
        mut v: Vec3,
        speed: Float32 = 0.05,
        min_val: Float32 = -1.0e6,
        max_val: Float32 = 1.0e6,
        w: Float32 = 0.0,
        snap_step: Float32 = 0.25,
        align_property_column: Bool = False,
    ) -> Bool:
        """Left-label Studio v2 XYZ scrubber with WCAG-AA color-coded X/Y/Z capsules,
        deterministic width-only stacking (zero mid-drag Rotation jump), tabular mono values,
        `Shift = 0.1x` fine scrub, `Ctrl = snap_step` quantization, and spring hover/active bloom."""
        var top_i = len(self.box_stack) - 1
        var avail_w = max(Float32(100.0), self.box_stack[top_i].rect.w - self.box_stack[top_i].pad_r)
        var eff_w = w if (isfinite(w) and w > Float32(0.0)) else avail_w
        var lbl_ratio = INSPECTOR_LABEL_RATIO if align_property_column else min(INSPECTOR_LABEL_RATIO, Float32(44) / max(Float32(100), eff_w))
        var gap = Float32(3.0)
        var tag_w = Float32(12.0)
        var cols = 3
        var ctrl: RectF
        var stacked = False
        if align_property_column:
            # Clamp inline label column to <= 64px so Position/Rotation/Scale align cleanly and free +24px for XYZ capsules!
            lbl_ratio = min(lbl_ratio, Float32(64.0) / max(Float32(100.0), eff_w))
            var ref_val_w = self._measure_text_styled("-00.0", self.studio_theme.font_mono, UI_FONT_MONO)
            var fields_w = Float32(3.0) * (ref_val_w + tag_w + Float32(3.0)) + Float32(2.0) * gap
            stacked = eff_w < Float32(236.0) or (eff_w * (Float32(1.0) - lbl_ratio) < fields_w)
            if stacked and eff_w < fields_w:
                cols = 1
        if stacked:
            tag_w = max(Float32(13.5), self.studio_theme.font_caption * Float32(1.25))
            var title_h = self.studio_theme.font_body + Float32(4.0)
            var row = self._alloc_item_rect(self.widget_id("prow:" + (id if id.byte_length() > 0 else label_text)), eff_w, title_h + INSPECTOR_ROW_H * Float32(3 // cols))
            var cap_r = RectF(row.x + Float32(2.0), row.y, max(Float32(10.0), row.w - Float32(4.0)), title_h)
            self.draw_text_in_rect(cap_r, label_text, self.studio_theme.font_body, self.studio_theme.text_secondary, UI_ALIGN_LEFT, UI_FONT_REGULAR, Float32(0.0), True)
            ctrl = RectF(row.x, row.y + title_h, row.w, INSPECTOR_ROW_H)
        else:
            ctrl = self.property_row_label(label_text, w, label_ratio=lbl_ratio, id=id)[1]
        var dis = self.is_disabled()
        var blocked = self._blocked_by_modal() or dis
        var ptr_blocked = blocked or self._is_pointer_blocked_by_popup()
        var cap_w = max(Float32(28.0), (ctrl.w - gap * Float32(cols - 1)) / Float32(cols))

        var lo64 = Float64(min_val) if isfinite(min_val) else -1.0e6
        var hi64 = Float64(max_val) if isfinite(max_val) else 1.0e6
        if hi64 < lo64:
            var tmp_b = lo64
            lo64 = hi64
            hi64 = tmp_b
        var sp64 = Float64(speed) if (isfinite(speed) and speed > Float32(0.0)) else 0.05
        var snap64 = Float64(snap_step) if (isfinite(snap_step) and snap_step > Float32(1.0e-5)) else 0.25
        var had_non_finite = (not isfinite(v.x)) or (not isfinite(v.y)) or (not isfinite(v.z))
        var vals = Array[Float32, 3](fill=0.0)
        vals[0] = v.x if isfinite(v.x) else Float32(max(lo64, min(hi64, 0.0)))
        vals[1] = v.y if isfinite(v.y) else Float32(max(lo64, min(hi64, 0.0)))
        vals[2] = v.z if isfinite(v.z) else Float32(max(lo64, min(hi64, 0.0)))

        var axis_cols = Array[UInt32, 3](fill=0)
        axis_cols[0] = self.studio_theme.axis_x
        axis_cols[1] = self.studio_theme.axis_y
        axis_cols[2] = self.studio_theme.axis_z
        var axis_lbls = [String("X"), String("Y"), String("Z")]
        var changed = False
        var alpha = Float32(0.45) if dis else Float32(1.0)

        for c in range(3):
            var cid = self.widget_id(id + "#v2_" + String(c))
            if not dis:
                self._register_focusable(cid)
            var cr = RectF(ctrl.x + Float32(c % cols) * (cap_w + gap), ctrl.y + Float32(c // cols) * ctrl.h + Float32(1.0), cap_w, max(Float32(16.0), ctrl.h - Float32(2.0)))
            var hov = (not ptr_blocked) and cr.contains(self.mouse_x, self.mouse_y)
            if hov:
                self.hovered_id = cid
                self.hovered_rect = self._clip_hovered_rect(cr)
                if self.mouse_pressed_l:
                    self.active_id = cid
                    self._set_focused(cid)

            var is_drag = (not blocked) and self.active_id == cid and self.mouse_down_l
            if is_drag and (not self.mouse_pressed_l) and isfinite(self.mouse_delta_x) and self.mouse_delta_x != Float32(0.0):
                var fine = 0.1 if self.key_shift else 1.0
                var raw64 = Float64(vals[c]) + Float64(self.mouse_delta_x) * sp64 * fine
                if self.key_ctrl:
                    raw64 = floor(raw64 / snap64 + 0.5) * snap64
                var nv = Float32(max(lo64, min(hi64, raw64)))
                if isfinite(nv) and abs(Float64(nv) - Float64(vals[c])) > 1.0e-7:
                    vals[c] = nv
                    changed = True
            elif (not blocked) and self.focused_id == cid:
                var step_mul = 0.1 if self.key_shift else (snap64 / max(1.0e-6, sp64) if self.key_ctrl else 1.0)
                if self.key_left_pressed:
                    var nv = Float32(max(lo64, Float64(vals[c]) - sp64 * step_mul))
                    if isfinite(nv):
                        vals[c] = nv
                        changed = True
                elif self.key_right_pressed:
                    var nv = Float32(min(hi64, Float64(vals[c]) + sp64 * step_mul))
                    if isfinite(nv):
                        vals[c] = nv
                        changed = True

            var sp_a = self.animator.drive_widget(cid, hov, is_drag, (not dis) and self.show_focus_ring(cid))
            var bloom = max(sp_a[1], sp_a[2])
            var bg = lerp_rgba8(self.studio_theme.l0_canvas, self.studio_theme.l2_card, max(sp_a[0], sp_a[1]) * Float32(0.55))
            var brd = lerp_rgba8(self.studio_theme.border_control, axis_cols[c], max(sp_a[0] * Float32(0.55), bloom))

            self.draw_list.add_recessed_well(
                cr.x, cr.y, cr.w, cr.h,
                rgba8_scale_alpha(bg, alpha),
                rgba8_scale_alpha(brd, alpha),
                RADIUS_XS, Float32(1.0),
                bloom > Float32(0.02),
                rgba8_scale_alpha(axis_cols[c], Float32(0.75) * max(bloom, Float32(0.5))),
            )

            # Axis color pill cap on left edge of capsule (WCAG AA >= 6.3:1)
            var cap_r = RectF(cr.x + Float32(1.0), cr.y + Float32(1.0), tag_w, max(Float32(4.0), cr.h - Float32(2.0)))
            self.draw_list.add_rounded_rect_ex(
                cap_r.x, cap_r.y, cap_r.w, cap_r.h,
                rgba8_scale_alpha(axis_cols[c], (Float32(0.18) + Float32(0.24) * max(sp_a[0], sp_a[1])) * alpha),
                RADIUS_XS - Float32(1.0), 0.0, 0.0, RADIUS_XS - Float32(1.0),
            )
            self.draw_text_in_rect(
                cap_r, axis_lbls[c], self.studio_theme.font_caption,
                rgba8_scale_alpha(self.studio_theme.axis_label_fg(c), alpha),
                UI_ALIGN_CENTER, UI_FONT_BOLD,
            )
            var val_txt = format_float2(vals[c])
            var val_r = RectF(cr.x + tag_w + Float32(1.5), cr.y, max(Float32(10.0), cr.w - tag_w - Float32(4.5)), cr.h)
            var val_font = self.studio_theme.font_mono
            var meas_w = self._measure_text_styled(val_txt, val_font, UI_FONT_MONO)
            if meas_w > val_r.w and meas_w > Float32(1.0):
                val_font = max(Float32(9.0), val_font * (val_r.w / meas_w) * Float32(0.98))
            self.draw_text_in_rect(
                val_r, val_txt, val_font,
                rgba8_scale_alpha(self.studio_theme.text_primary, alpha),
                UI_ALIGN_RIGHT, UI_FONT_MONO, Float32(0.0), True,
            )

        if changed or had_non_finite:
            v.x = vals[0]; v.y = vals[1]; v.z = vals[2]
        return changed

    def slider_float_v2(
        mut self,
        id: String,
        label_text: String,
        mut value: Float32,
        min_val: Float32,
        max_val: Float32,
        w: Float32 = 0.0,
    ) -> Bool:
        """Left-label Studio v2 slider with sleek 4.5px recessed track, drop-shadowed thumb, Shift fine-drag & flush-right mono readout."""
        var wid = self.widget_id(id)
        var row_pair = self.property_row_label(label_text, w, id=id)
        var ctrl = row_pair[1]
        var dis = self.is_disabled()
        var readout_w = Float32(42.0)
        var track_w = max(Float32(36.0), ctrl.w - readout_w - Float32(6.0))
        var track_h = Float32(4.5)
        var track = RectF(ctrl.x, ctrl.center_y() - track_h * Float32(0.5), track_w, track_h)
        var hit_r = RectF(ctrl.x, ctrl.y, track_w, ctrl.h)
        self.last_item_id = wid
        self.last_item_rect = hit_r
        if not dis:
            self._register_focusable(wid)
            self.set_focus_label(wid, label_text if label_text.byte_length() > 0 else id)

        var blocked = self._blocked_by_modal() or dis
        var ptr_blocked = blocked or self._is_pointer_blocked_by_popup(wid)
        var hovered = (not ptr_blocked) and hit_r.contains(self.mouse_x, self.mouse_y)
        if hovered:
            self.hovered_id = wid
            self.hovered_rect = self._clip_hovered_rect(hit_r)
            if self.mouse_pressed_l:
                self.active_id = wid
                self._set_focused(wid)

        var lo64 = Float64(min_val) if isfinite(min_val) else 0.0
        var hi64 = Float64(max_val) if isfinite(max_val) else (lo64 + 1.0)
        if hi64 < lo64:
            var tmp_b = lo64
            lo64 = hi64
            hi64 = tmp_b
        var span64 = max(1.0e-6, hi64 - lo64)
        var was_finite = isfinite(value)
        var val64 = max(lo64, min(hi64, Float64(value) if was_finite else lo64))
        if not was_finite:
            value = Float32(val64)

        var changed = False
        var dragging = (not blocked) and self.active_id == wid and self.mouse_down_l
        if dragging and isfinite(self.mouse_x):
            var nv: Float32
            if self.key_shift and not self.mouse_pressed_l and isfinite(self.mouse_delta_x):
                var d64 = (Float64(self.mouse_delta_x) / max(1.0, Float64(track.w))) * span64 * 0.15
                nv = Float32(max(lo64, min(hi64, val64 + d64)))
            else:
                var t64 = max(0.0, min(1.0, (Float64(self.mouse_x) - Float64(track.x)) / max(1.0, Float64(track.w))))
                nv = Float32(max(lo64, min(hi64, lo64 + t64 * span64)))
            if isfinite(nv) and abs(Float64(nv) - Float64(value)) > 1.0e-6:
                value = nv
                changed = True
        elif (not blocked) and self.focused_id == wid:
            var step = span64 * (0.01 if self.key_shift else 0.05)
            if self.key_left_pressed:
                value = Float32(max(lo64, val64 - step))
                changed = True
            elif self.key_right_pressed:
                value = Float32(min(hi64, val64 + step))
                changed = True

        var cur_v64 = Float64(value) if isfinite(value) else lo64
        var norm = Float32(max(0.0, min(1.0, (cur_v64 - lo64) / span64)))
        var sp = self.animator.drive_widget(wid, hovered, dragging, (not dis) and self.show_focus_ring(wid))
        var hot_t = max(sp[0], sp[1])
        var alpha = Float32(0.45) if dis else Float32(1.0)

        # Sleek 4.5px recessed track + inset luminous accent fill
        var track_rad = track_h * Float32(0.5)
        self.draw_list.add_rect_styled(
            track.x, track.y, track.w, track.h,
            rgba8_scale_alpha(self.studio_theme.l0_canvas, alpha),
            rgba8_scale_alpha(lerp_rgba8(self.studio_theme.border_control, self.studio_theme.border_strong, hot_t), alpha),
            track_rad, Float32(1.0), Float32(1.0), UI_FLAG_BORDER,
        )
        var fill_w = max(Float32(0.0), (track.w - Float32(1.5)) * norm)
        if fill_w > Float32(1.0):
            var acc_lo = lerp_rgba8(self.studio_theme.accent_primary, self.studio_theme.l0_canvas, Float32(0.22))
            self.draw_list.add_rect_styled(
                track.x + Float32(0.75), track.y + Float32(0.75), fill_w, max(Float32(2.0), track.h - Float32(1.5)),
                rgba8_scale_alpha(acc_lo, alpha),
                rgba8_scale_alpha(self.studio_theme.accent_primary, alpha),
                max(Float32(1.0), track_rad - Float32(0.75)), Float32(0.0), Float32(1.0), UI_FLAG_HORIZ_GRADIENT,
            )

        # Tactile drop-shadowed thumb with crisp dark separation rim (no thick muddy orange ring!)
        var thumb_r = Float32(5.2) + Float32(1.1) * hot_t
        var knob_x = max(track.x + thumb_r, min(track.right() - thumb_r, track.x + track.w * norm))
        var knob_y = track.center_y()
        if max(sp[1], sp[2]) > Float32(0.02):
            self.draw_list.add_glow_rect(
                knob_x - thumb_r, knob_y - thumb_r,
                thumb_r * Float32(2.0), thumb_r * Float32(2.0),
                pack_rgba8(255, 255, 255, Int(Float32(255.0) * alpha)),
                rgba8_scale_alpha(self.studio_theme.focus_ring, max(sp[1], sp[2]) * Float32(0.85)),
                thumb_r,
                Float32(2.5) + Float32(3.0) * max(sp[1], sp[2]),
            )
        else:
            self.draw_list.add_circle(knob_x, knob_y + Float32(1.0), thumb_r + Float32(0.5), pack_rgba8(0, 0, 0, Int(Float32(125.0) * alpha)))
        self.draw_list.add_circle(
            knob_x, knob_y, thumb_r,
            pack_rgba8(245, 248, 252, Int(Float32(255.0) * alpha)),
            Float32(1.0),
            rgba8_scale_alpha(self.studio_theme.accent_primary if hot_t > Float32(0.25) else self.studio_theme.l0_canvas, alpha),
        )

        # Flush-right tabular mono readout (every decimal point aligns vertically down the Inspector!)
        var readout_r = RectF(track.right() + Float32(4.0), ctrl.y, max(Float32(24.0), ctrl.right() - track.right() - Float32(4.0)), ctrl.h)
        self.draw_text_in_rect(
            readout_r, format_float2(value), self.studio_theme.font_mono,
            rgba8_scale_alpha(self.studio_theme.text_primary if hot_t > Float32(0.1) else self.studio_theme.text_secondary, alpha),
            UI_ALIGN_RIGHT, UI_FONT_MONO,
        )
        self._emit_a11y_node(wid, A11Y_ROLE_SLIDER, label_text if label_text.byte_length() > 0 else id, ctrl, value=format_float2(value), disabled=dis)
        return changed

    def toggle_switch(
        mut self,
        id: String,
        label_text: String,
        mut checked: Bool,
        w: Float32 = 0.0,
        fit_label: Bool = False,
    ) -> Bool:
        """Left-label Studio v2 pill toggle switch (`32x17` pill inside >=24px row hit target) with thumb drop shadow & clear ON/OFF contrast."""
        var wid = self.widget_id(id)
        var ratio = INSPECTOR_LABEL_RATIO
        if fit_label and w > 0:
            ratio = max(ratio, (self._measure_text(label_text, self.studio_theme.font_body) + 6) / w)
        var row_pair = self.property_row_label(label_text, w, ratio, id=id)
        var ctrl = row_pair[1]
        var dis = self.is_disabled()
        var sw_w = Float32(32.0)
        var sw_h = Float32(17.0)
        var sw_r = RectF(ctrl.x, ctrl.center_y() - sw_h * Float32(0.5), sw_w, sw_h)
        var hit_r = RectF(ctrl.x, ctrl.y, max(Float32(36.0), sw_w + Float32(4.0)), max(Float32(24.0), ctrl.h))
        self.last_item_id = wid
        self.last_item_rect = hit_r
        if not dis:
            self._register_focusable(wid)
            self.set_focus_label(wid, label_text if label_text.byte_length() > 0 else id)

        var blocked = self._blocked_by_modal() or dis
        var ptr_blocked = blocked or self._is_pointer_blocked_by_popup(wid)
        var hovered = (not ptr_blocked) and hit_r.contains(self.mouse_x, self.mouse_y)
        var toggled = False
        if hovered:
            self.hovered_id = wid
            self.hovered_rect = self._clip_hovered_rect(hit_r)
            if self.mouse_pressed_l:
                self._set_focused(wid)
                checked = not checked
                toggled = True
        elif (not blocked) and self.focused_id == wid and (self.key_enter_pressed or self.key_space_pressed or self.pad_confirm):
            checked = not checked
            toggled = True

        var sp = self.animator.drive_widget(wid, hovered, hovered and self.mouse_down_l, (not dis) and self.show_focus_ring(wid))
        var slide_t = self.animator.drive_aux(wid, Float32(1.0) if checked else Float32(0.0), SpringConfig.snappy())
        var alpha = Float32(0.45) if dis else Float32(1.0)
        var off_col = lerp_rgba8(self.studio_theme.l3_raised, self.studio_theme.l3_hover, sp[0])
        var track_col = lerp_rgba8(off_col, self.studio_theme.accent_primary, slide_t)
        var rim_col = lerp_rgba8(self.studio_theme.border_control, rgba8_with_alpha(self.studio_theme.accent_primary, 210), slide_t)

        if sp[2] > Float32(0.02):
            self.draw_list.add_glow_rect(
                sw_r.x, sw_r.y, sw_r.w, sw_r.h,
                rgba8_scale_alpha(track_col, alpha),
                rgba8_scale_alpha(self.studio_theme.focus_ring, sp[2]),
                sw_h * Float32(0.5),
                Float32(2.5) + Float32(3.0) * sp[2],
                1.0,
            )
        else:
            self.draw_list.add_rect_styled(
                sw_r.x, sw_r.y, sw_r.w, sw_r.h,
                rgba8_scale_alpha(track_col, alpha),
                rgba8_scale_alpha(rim_col, alpha),
                sw_h * Float32(0.5), 1.0, 1.0, UI_FLAG_BORDER,
            )
        var thumb_r = Float32(6.0)
        var cx_lo = sw_r.x + Float32(2.5) + thumb_r
        var cx_hi = sw_r.right() - Float32(2.5) - thumb_r
        var thumb_cx = cx_lo + (cx_hi - cx_lo) * slide_t
        var thumb_cy = sw_r.center_y()
        # Subtle drop shadow lifts thumb cleanly off track; OFF thumb is calmer so ON pops peripherally
        self.draw_list.add_circle(thumb_cx, thumb_cy + Float32(1.0), thumb_r, pack_rgba8(0, 0, 0, Int(Float32(110.0) * alpha)))
        var thumb_col = lerp_rgba8(self.studio_theme.text_secondary, pack_rgba8(255, 255, 255, 255), slide_t)
        self.draw_list.add_circle(thumb_cx, thumb_cy, thumb_r, rgba8_scale_alpha(thumb_col, alpha))
        self._emit_a11y_node(wid, A11Y_ROLE_TOGGLE, label_text if label_text.byte_length() > 0 else id, hit_r, checked=checked, disabled=dis)
        return toggled

    def tab_bar_animated(
        mut self,
        id: String,
        labels: List[String],
        mut active_idx: Int,
        w: Float32 = 0.0,
        h: Float32 = 28.0,
    ) -> Bool:
        """Horizontal segmented tab strip with recessed l0_canvas housing, subtle dividers & spring-gliding active pill."""
        var wid = self.widget_id(id)
        var top_i = len(self.box_stack) - 1
        var avail_w = max(Float32(80.0), self.box_stack[top_i].rect.w - self.box_stack[top_i].pad_r)
        var bw = w if (isfinite(w) and w > Float32(0.0)) else avail_w
        var bh = h if (isfinite(h) and h > Float32(0.0)) else Float32(28.0)
        var r = self._alloc_item_rect(wid, bw, bh)
        var n = len(labels)
        if n == 0:
            return False
        if active_idx < 0 or active_idx >= n:
            active_idx = 0

        self.draw_list.add_recessed_well(r.x, r.y, r.w, r.h, self.studio_theme.l0_canvas, self.studio_theme.border_subtle, RADIUS_SM)

        var blocked = self._blocked_by_modal()
        var ptr_blocked = blocked or self._is_pointer_blocked_by_popup(wid)
        var changed = False
        var tx = r.x + Float32(3.0)
        var act_x = tx
        var act_w = Float32(0.0)
        var font_sz = self.studio_theme.font_section

        for i in range(n):
            var tw = max(Float32(48.0), self._measure_text_styled(labels[i], font_sz, UI_FONT_BOLD) + Float32(18.0))
            if tx + tw > r.right() - Float32(3.0):
                tw = max(Float32(24.0), r.right() - Float32(3.0) - tx)
            var tr = RectF(tx, r.y + Float32(3.0), tw, max(Float32(8.0), r.h - Float32(6.0)))
            var hov = (not ptr_blocked) and tr.contains(self.mouse_x, self.mouse_y)
            if hov:
                self.hovered_id = hash_ui_id(wid, String(i))
                self.hovered_rect = self._clip_hovered_rect(tr)
                if self.mouse_pressed_l and active_idx != i:
                    active_idx = i
                    changed = True
            if active_idx == i:
                act_x = tr.x
                act_w = tr.w
            if i > 0 and active_idx != i and active_idx != i - 1:
                self.draw_list.add_line(tx - Float32(1.5), r.y + Float32(6.0), tx - Float32(1.5), r.bottom() - Float32(6.0), Float32(1.0), self.studio_theme.border_subtle)
            tx += tw + Float32(3.0)

        # Glide active pill behind labels
        if act_w > Float32(1.0):
            var pill = self.animator.drive_tab_pill(wid, act_x, act_w)
            self.draw_list.add_rect_styled(
                pill[0], r.y + Float32(3.0), pill[1], max(Float32(8.0), r.h - Float32(6.0)),
                self.studio_theme.l3_raised,
                self.studio_theme.border_control,
                RADIUS_XS, 1.0, 1.0, UI_FLAG_BORDER | UI_FLAG_TOP_BEVEL,
            )
            self.draw_list.add_accent_bar(
                pill[0] + Float32(6.0),
                r.bottom() - Float32(3.0),
                max(Float32(4.0), pill[1] - Float32(12.0)),
                Float32(2.0),
                self.studio_theme.accent_primary,
                True,
            )

        # Draw optically centered tab labels on top of sliding pill
        tx = r.x + Float32(3.0)
        for i in range(n):
            var tw = max(Float32(48.0), self._measure_text_styled(labels[i], font_sz, UI_FONT_BOLD) + Float32(18.0))
            if tx + tw > r.right() - Float32(3.0):
                tw = max(Float32(24.0), r.right() - Float32(3.0) - tx)
            var tr = RectF(tx, r.y + Float32(3.0), tw, max(Float32(8.0), r.h - Float32(6.0)))
            var is_a = active_idx == i
            var col = self.studio_theme.text_primary if is_a else self.studio_theme.text_secondary
            self.draw_text_in_rect(tr, labels[i], font_sz, col, UI_ALIGN_CENTER, UI_FONT_BOLD if is_a else UI_FONT_REGULAR, Float32(4.0), True)
            tx += tw + Float32(3.0)
        return changed

    def badge_pill(
        mut self,
        text: String,
        bg_color: UInt32,
        fg_color: UInt32,
        x: Float32,
        y: Float32,
        h: Float32 = 20.0,
        glow: Bool = False,
    ) -> Float32:
        """Emits a compact optically centered pill status badge at `(x, y)` and returns its rendered width."""
        var bh = max(Float32(14.0), h if isfinite(h) else Float32(20.0))
        var font_sz = self.studio_theme.font_caption
        var tw = self._measure_text_styled(text, font_sz, UI_FONT_BOLD)
        var bw = max(bh, tw + Float32(14.0))
        var rad = bh * Float32(0.5)
        if glow:
            self.draw_list.add_glow_rect(
                x, y, bw, bh, bg_color, rgba8_scale_alpha(fg_color, 0.45), rad, 5.0, 1.0, UI_FLAG_TOP_BEVEL
            )
        else:
            self.draw_list.add_rect_styled(
                x, y, bw, bh, bg_color, rgba8_with_alpha(fg_color, 72), rad, 1.0, 1.0, UI_FLAG_BORDER | UI_FLAG_TOP_BEVEL
            )
        self.draw_text_in_rect(RectF(x, y, bw, bh), text, font_sz, fg_color, UI_ALIGN_CENTER, UI_FONT_BOLD)
        return bw

    def sparkline(
        mut self,
        samples: List[Float32],
        rect: RectF,
        line_color: UInt32,
        bg_color: UInt32 = 0,
        min_val: Float32 = 0.0,
        max_val: Float32 = 0.0,
    ):
        """Renders a crisp GPU SDF polyline sparkline (e.g., 60-frame GPU ms trace) inside `rect`."""
        var r = RectF(
            rect.x if isfinite(rect.x) else Float32(0.0),
            rect.y if isfinite(rect.y) else Float32(0.0),
            max(Float32(0.0), rect.w) if isfinite(rect.w) else Float32(0.0),
            max(Float32(0.0), rect.h) if isfinite(rect.h) else Float32(0.0),
        )
        if r.w < Float32(4.0) or r.h < Float32(4.0):
            return
        if (bg_color >> 24) != 0:
            self.draw_list.add_rect_styled(
                r.x, r.y, r.w, r.h, bg_color, self.studio_theme.border_subtle, RADIUS_SM, 1.0, 1.0, UI_FLAG_BORDER
            )
        var n = len(samples)
        if n < 2:
            return
        var lo = min_val if isfinite(min_val) else Float32(0.0)
        var hi = max_val if isfinite(max_val) else Float32(0.0)
        if hi <= lo:
            lo = Float32(1.0e30)
            hi = Float32(-1.0e30)
            for i in range(n):
                if isfinite(samples[i]):
                    lo = min(lo, samples[i])
                    hi = max(hi, samples[i])
            if not isfinite(lo) or not isfinite(hi) or hi <= lo:
                lo = Float32(0.0)
                hi = Float32(1.0)
        var span = max(Float32(1.0e-5), hi - lo)
        var pad = Float32(2.0)
        var iw = max(Float32(2.0), r.w - pad * Float32(2.0))
        var ih = max(Float32(2.0), r.h - pad * Float32(2.0))
        var step_x = iw / Float32(n - 1)

        var prev_x = r.x + pad
        var s0 = samples[0] if isfinite(samples[0]) else lo
        var prev_y = r.bottom() - pad - max(Float32(0.0), min(Float32(1.0), (s0 - lo) / span)) * ih
        for i in range(1, n):
            var si = samples[i] if isfinite(samples[i]) else lo
            var cx = r.x + pad + Float32(i) * step_x
            var cy = r.bottom() - pad - max(Float32(0.0), min(Float32(1.0), (si - lo) / span)) * ih
            self.draw_list.add_line(prev_x, prev_y, cx, cy, 1.5, line_color)
            prev_x = cx
            prev_y = cy
        self.draw_list.add_circle(prev_x, prev_y, 2.2, line_color)

    # ========================================================================
    # Fluent/ICU Localization & GPU Liquid-Glass / MotionKit FlexTree Widgets
    # ========================================================================

    def set_locale(mut self, locale: String):
        """Sets the active locale on `self.catalog`."""
        self.catalog.set_locale(locale)

    def tr(self, key: String, default_text: String = "") -> String:
        """Resolves a localized UI string from `self.catalog`."""
        if default_text.byte_length() > 0:
            return self.catalog.message_or(key, default_text)
        return self.catalog.message(key)

    def tr_format(self, key: String, args: Dict[String, String]) -> String:
        """Resolves & interpolates named `{var}` placeholders and inline ICU plurals."""
        return self.catalog.format(key, args)

    def tr_plural(
        self,
        key: String,
        count: Int,
        args: Dict[String, String] = Dict[String, String](),
    ) -> String:
        """Resolves a CLDR-pluralized UI string from `self.catalog`."""
        return self.catalog.format_plural(key, count, args)

    def begin_glass_box(
        mut self,
        id: String,
        style: FlexStyle = FlexStyle.col(8.0, 12.0),
        mat: GlassMaterialParams = GlassMaterialParams.frosted(),
        corner_radius: Float32 = 14.0,
        smin_k: Float32 = 0.0,
    ):
        """Opens a FlexTree-layouted container backed by a GPU `PRIM_GLASS_LENS` surface."""
        var gst = style.with_glass(
            mat.tint_rgba,
            corner_radius,
            mat.ior,
            mat.dispersion,
            Float32(max(2, mat.blur_radius_px * 2)),
            smin_k,
        )
        self.begin_box(id, gst)

    def _draw_glass_focus_ring(mut self, wid: UInt64, r: RectF, radius: Float32, disabled: Bool):
        if (not disabled) and self.show_focus_ring(wid):
            self.draw_list.add_glow_rect(
                r.x - Float32(1.5),
                r.y - Float32(1.5),
                r.w + Float32(3.0),
                r.h + Float32(3.0),
                UInt32(0),
                self.studio_theme.focus_ring,
                radius,
                Float32(4.0),
                Float32(1.75),
                0,
            )

    def glass_button(
        mut self,
        id: String,
        mut btn: GlassButton,
        width: Float32 = 132.0,
        height: Float32 = 34.0,
    ) -> Bool:
        """Lays out a `GlassButton` inside the active `FlexTree` box with modal/disabled/focus gating."""
        var wid = self.widget_id(id)
        var r = self._alloc_item_rect(wid, width, height)
        self.last_item_id = wid
        self.last_item_rect = r
        var dis = self.is_disabled()
        if not dis:
            self._register_focusable(wid)
        var blocked = self._blocked_by_modal() or dis
        var ptr_blocked = blocked or self._is_pointer_blocked_by_popup(wid)
        var hovered = (not ptr_blocked) and r.contains(self.mouse_x, self.mouse_y)
        if hovered:
            self.hovered_id = wid
            self.hovered_rect = self._clip_hovered_rect(r)
            if self.mouse_pressed_l:
                self.active_id = wid
                self._set_focused(wid)
        var pressed = (not blocked) and hovered and self.mouse_down_l
        var clicked = False
        if not blocked:
            if hovered and self.mouse_released_l and (self.active_id == wid or self.active_id == 0):
                clicked = True
            elif self.focused_id == wid and (self.key_enter_pressed or self.key_space_pressed or self.pad_confirm):
                clicked = True
        btn.set_pointer(hovered, pressed)
        btn.step(self.dt, self.animator.mode)
        if not btn.is_settled():
            self.glass_any_unsettled = True
        btn.render_rect(self.draw_list, self.studio_theme, r)
        self._draw_glass_focus_ring(wid, r, r.h * Float32(0.5), dis)
        var lbl = btn.label
        if lbl.byte_length() > 0:
            var tw = self._measure_text(lbl, self.theme.font_size)
            var fg = self.studio_theme.text_muted if dis else self.studio_theme.text_primary
            self._draw_text(
                lbl,
                r.x + (r.w - tw) * Float32(0.5),
                r.y + (r.h - self.theme.font_size) * Float32(0.5),
                self.theme.font_size,
                fg,
            )
        return clicked

    def glass_button(
        mut self,
        id: String,
        label: String,
        width: Float32 = 132.0,
        height: Float32 = 34.0,
        mat: GlassMaterialParams = GlassMaterialParams.clear(),
    ) -> Bool:
        """Zero-boilerplate retained `glass_button(id, label)` stored in `RetainedWidgetState`/`state_map`."""
        var wid = self.widget_id(id)
        var st = self._get_state(wid)
        var btn = GlassButton(label, mat)
        if st.glass_init:
            btn.swell_spring.value = st.glass_val
            btn.swell_spring.velocity = st.glass_vel
            btn.rim_spring.value = st.glass_aux
            btn.rim_spring.velocity = st.glass_aux_vel
        var clicked = self.glass_button(id, btn, width, height)
        st.glass_init = True
        st.glass_val = btn.swell_spring.value
        st.glass_vel = btn.swell_spring.velocity
        st.glass_aux = btn.rim_spring.value
        st.glass_aux_vel = btn.rim_spring.velocity
        self.state_map[wid] = st
        return clicked

    def glass_action_button(
        mut self,
        id: String,
        mut btn: GlassActionButton,
        width: Float32 = 148.0,
        height: Float32 = 36.0,
    ) -> Bool:
        """Lays out a merging-droplet `GlassActionButton` in `FlexTree` with modal/disabled/focus gating."""
        var wid = self.widget_id(id)
        var r = self._alloc_item_rect(wid, width, height)
        self.last_item_id = wid
        self.last_item_rect = r
        var dis = self.is_disabled()
        if not dis:
            self._register_focusable(wid)
        var blocked = self._blocked_by_modal() or dis
        var ptr_blocked = blocked or self._is_pointer_blocked_by_popup(wid)
        var hovered = (not ptr_blocked) and r.contains(self.mouse_x, self.mouse_y)
        if hovered:
            self.hovered_id = wid
            self.hovered_rect = self._clip_hovered_rect(r)
            if self.mouse_pressed_l:
                self.active_id = wid
                self._set_focused(wid)
        var clicked = False
        if not blocked:
            if hovered and self.mouse_released_l and (self.active_id == wid or self.active_id == 0):
                clicked = True
            elif self.focused_id == wid and (self.key_enter_pressed or self.key_space_pressed or self.pad_confirm):
                clicked = True
        if clicked:
            btn.trigger()
        btn.step(self.dt, self.animator.mode)
        if not btn.is_settled():
            self.glass_any_unsettled = True
        btn.render_rect(self.draw_list, self.studio_theme, r)
        self._draw_glass_focus_ring(wid, r, r.h * Float32(0.5), dis)
        if btn.label.byte_length() > 0:
            var tw = self._measure_text(btn.label, self.theme.font_size)
            var fg = self.studio_theme.text_muted if dis else self.studio_theme.text_primary
            self._draw_text(
                btn.label,
                r.x + (r.w - tw) * Float32(0.5),
                r.y + (r.h - self.theme.font_size) * Float32(0.5),
                self.theme.font_size,
                fg,
            )
        return clicked

    def glass_action_button(
        mut self,
        id: String,
        label: String,
        width: Float32 = 148.0,
        height: Float32 = 36.0,
        mat: GlassMaterialParams = GlassMaterialParams.clear(),
    ) -> Bool:
        """Zero-boilerplate retained `glass_action_button(id, label)` stored in `RetainedWidgetState`/`state_map`."""
        var wid = self.widget_id(id)
        var st = self._get_state(wid)
        var btn = GlassActionButton(label, mat)
        if st.glass_init:
            btn.state = st.glass_int
            btn.merge_spring.value = st.glass_val
            btn.merge_spring.velocity = st.glass_vel
            btn.merge_spring.target = Float32(0.0) if st.glass_int == GLASS_ACTION_IDLE else Float32(1.0)
            btn.swell_spring.value = st.glass_aux
            btn.swell_spring.velocity = st.glass_aux_vel
        var clicked = self.glass_action_button(id, btn, width, height)
        st.glass_init = True
        st.glass_int = btn.state
        st.glass_val = btn.merge_spring.value
        st.glass_vel = btn.merge_spring.velocity
        st.glass_aux = btn.swell_spring.value
        st.glass_aux_vel = btn.swell_spring.velocity
        self.state_map[wid] = st
        return clicked

    def glass_tabs(
        mut self,
        id: String,
        mut tabs: GlassTabs,
        width: Float32 = 240.0,
        height: Float32 = 32.0,
    ) -> Int:
        """Lays out a velocity-stretching `GlassTabs` bar in `FlexTree` with modal/disabled/focus gating."""
        var wid = self.widget_id(id)
        var r = self._alloc_item_rect(wid, width, height)
        self.last_item_id = wid
        self.last_item_rect = r
        var dis = self.is_disabled()
        if not dis:
            self._register_focusable(wid)
        var blocked = self._blocked_by_modal() or dis
        var ptr_blocked = blocked or self._is_pointer_blocked_by_popup(wid)
        var hovered = (not ptr_blocked) and r.contains(self.mouse_x, self.mouse_y)
        if hovered:
            self.hovered_id = wid
            self.hovered_rect = self._clip_hovered_rect(r)
        if (not ptr_blocked) and self.mouse_pressed_l and hovered:
            self._set_focused(wid)
            var rel = (self.mouse_x - r.x) / max(Float32(1.0), r.w)
            tabs.select(Int(rel * Float32(tabs.tab_count)))
        elif (not blocked) and self.focused_id == wid:
            if self.key_left_pressed:
                tabs.select(tabs.active_idx - 1)
            elif self.key_right_pressed:
                tabs.select(tabs.active_idx + 1)
        tabs.step(self.dt, self.animator.mode)
        if not tabs.is_settled():
            self.glass_any_unsettled = True
        tabs.render_rect(self.draw_list, self.studio_theme, r)
        self._draw_glass_focus_ring(wid, r, r.h * Float32(0.5), dis)
        return tabs.active_idx

    def glass_tabs(
        mut self,
        id: String,
        labels: List[String],
        initial_idx: Int = 0,
        width: Float32 = 240.0,
        height: Float32 = 32.0,
        mat: GlassMaterialParams = GlassMaterialParams.clear(),
    ) -> Int:
        """Zero-boilerplate retained `glass_tabs(id, labels)` stored in `RetainedWidgetState`/`state_map`."""
        var count = max(1, len(labels))
        var wid = self.widget_id(id)
        var st = self._get_state(wid)
        var init_sel = st.glass_int if st.glass_init else max(0, min(count - 1, initial_idx))
        var tabs = GlassTabs(count, init_sel, mat)
        if st.glass_init:
            tabs.pos_spring.value = st.glass_val
            tabs.pos_spring.velocity = st.glass_vel
        var active = self.glass_tabs(id, tabs, width, height)
        st.glass_init = True
        st.glass_int = active
        st.glass_val = tabs.pos_spring.value
        st.glass_vel = tabs.pos_spring.velocity
        self.state_map[wid] = st
        # Draw tab labels centered inside each segment
        var r = self.last_item_rect
        var dis = self.is_disabled()
        var seg_w = r.w / Float32(count)
        for i in range(len(labels)):
            var lbl = labels[i]
            if lbl.byte_length() > 0:
                var tw = self._measure_text(lbl, self.theme.font_size)
                var fg = self.studio_theme.text_muted if dis else (
                    self.studio_theme.text_primary if i == active else self.studio_theme.text_secondary
                )
                self._draw_text(
                    lbl,
                    r.x + Float32(i) * seg_w + (seg_w - tw) * Float32(0.5),
                    r.y + (r.h - self.theme.font_size) * Float32(0.5),
                    self.theme.font_size,
                    fg,
                )
        return active

    def glass_switch(
        mut self,
        id: String,
        mut sw: GlassSwitch,
        width: Float32 = 52.0,
        height: Float32 = 28.0,
    ) -> Bool:
        """Lays out a `GlassSwitch` in `FlexTree` with modal/disabled/focus gating."""
        var wid = self.widget_id(id)
        var r = self._alloc_item_rect(wid, width, height)
        self.last_item_id = wid
        self.last_item_rect = r
        var dis = self.is_disabled()
        if not dis:
            self._register_focusable(wid)
        var blocked = self._blocked_by_modal() or dis
        var ptr_blocked = blocked or self._is_pointer_blocked_by_popup(wid)
        var hovered = (not ptr_blocked) and r.contains(self.mouse_x, self.mouse_y)
        if hovered:
            self.hovered_id = wid
            self.hovered_rect = self._clip_hovered_rect(r)
            if self.mouse_pressed_l:
                self.active_id = wid
                self._set_focused(wid)
        var toggled = False
        if not blocked:
            if hovered and self.mouse_released_l and (self.active_id == wid or self.active_id == 0):
                sw.toggle()
                toggled = True
            elif self.focused_id == wid and (self.key_enter_pressed or self.key_space_pressed or self.pad_confirm):
                sw.toggle()
                toggled = True
        sw.step(self.dt, self.animator.mode)
        if not sw.is_settled():
            self.glass_any_unsettled = True
        sw.render_rect(self.draw_list, self.studio_theme, r)
        self._draw_glass_focus_ring(wid, r, r.h * Float32(0.5), dis)
        return toggled

    def glass_switch(
        mut self,
        id: String,
        initial_checked: Bool = False,
        width: Float32 = 52.0,
        height: Float32 = 28.0,
        mat: GlassMaterialParams = GlassMaterialParams.clear(),
    ) -> Bool:
        """Zero-boilerplate retained `glass_switch(id)` stored in `RetainedWidgetState`/`state_map`.
        Returns the current checked state."""
        var wid = self.widget_id(id)
        var st = self._get_state(wid)
        var checked = (st.glass_int != 0) if st.glass_init else initial_checked
        var sw = GlassSwitch(checked, mat)
        if st.glass_init:
            sw.pos_spring.value = st.glass_val
            sw.pos_spring.velocity = st.glass_vel
            sw.swell_spring.value = st.glass_aux
            sw.swell_spring.velocity = st.glass_aux_vel
        _ = self.glass_switch(id, sw, width, height)
        st.glass_init = True
        st.glass_int = 1 if sw.checked else 0
        st.glass_val = sw.pos_spring.value
        st.glass_vel = sw.pos_spring.velocity
        st.glass_aux = sw.swell_spring.value
        st.glass_aux_vel = sw.swell_spring.velocity
        self.state_map[wid] = st
        return sw.checked

    def glass_range_slider(
        mut self,
        id: String,
        mut slider: GlassRangeSlider,
        width: Float32 = 200.0,
        height: Float32 = 28.0,
    ) -> Float32:
        """Lays out a `GlassRangeSlider` in `FlexTree` with modal/disabled/focus gating."""
        var wid = self.widget_id(id)
        var r = self._alloc_item_rect(wid, width, height)
        self.last_item_id = wid
        self.last_item_rect = r
        var dis = self.is_disabled()
        if not dis:
            self._register_focusable(wid)
        var blocked = self._blocked_by_modal() or dis
        var ptr_blocked = blocked or self._is_pointer_blocked_by_popup(wid)
        var hit = (not ptr_blocked) and r.contains(self.mouse_x, self.mouse_y)
        if hit:
            self.hovered_id = wid
            self.hovered_rect = self._clip_hovered_rect(r)
            if self.mouse_pressed_l:
                self.active_id = wid
                self._set_focused(wid)
        if (not blocked) and ((hit and self.mouse_down_l) or (self.active_id == wid and self.mouse_down_l)):
            slider.set_holding(True)
            slider.set_value((self.mouse_x - r.x) / max(Float32(1.0), r.w))
        elif (not self.mouse_down_l) or blocked:
            slider.set_holding(False)
        if (not blocked) and self.focused_id == wid:
            if self.key_left_pressed:
                slider.set_value(slider.value_01 - Float32(0.05))
            elif self.key_right_pressed:
                slider.set_value(slider.value_01 + Float32(0.05))
        slider.step(self.dt, self.animator.mode)
        if not slider.is_settled():
            self.glass_any_unsettled = True
        slider.render_rect(self.draw_list, self.studio_theme, r)
        self._draw_glass_focus_ring(wid, r, r.h * Float32(0.5), dis)
        return slider.value_01

    def glass_range_slider(
        mut self,
        id: String,
        initial_01: Float32 = 0.5,
        width: Float32 = 200.0,
        height: Float32 = 28.0,
        mat: GlassMaterialParams = GlassMaterialParams.clear(),
    ) -> Float32:
        """Zero-boilerplate retained `glass_range_slider(id)` stored in `RetainedWidgetState`/`state_map`."""
        var wid = self.widget_id(id)
        var st = self._get_state(wid)
        var init_v = st.drag_start_val if st.glass_init else initial_01
        var slider = GlassRangeSlider(init_v, mat)
        if st.glass_init:
            slider.holding = st.glass_holding
            slider.pos_spring.value = st.glass_val
            slider.pos_spring.velocity = st.glass_vel
            slider.lens_scale_spring.value = st.glass_aux
            slider.lens_scale_spring.velocity = st.glass_aux_vel
        var val = self.glass_range_slider(id, slider, width, height)
        st.glass_init = True
        st.drag_start_val = val
        st.glass_holding = slider.holding
        st.glass_val = slider.pos_spring.value
        st.glass_vel = slider.pos_spring.velocity
        st.glass_aux = slider.lens_scale_spring.value
        st.glass_aux_vel = slider.lens_scale_spring.velocity
        self.state_map[wid] = st
        return val

    def motion_dynamic_island(
        mut self,
        id: String,
        mut island: DynamicIsland,
        width: Float32 = 260.0,
        height: Float32 = 42.0,
    ) -> RectF:
        """Lays out a `DynamicIsland` inside `FlexTree` with modal/popup/disabled gating and
        `glass_any_unsettled` idle-sleep scheduling, rendering via GPU `PRIM_GLASS_LENS`."""
        var wid = self.widget_id(id)
        var r = self._alloc_item_rect(wid, width, height)
        self.last_item_id = wid
        self.last_item_rect = r
        var dis = self.is_disabled()
        var blocked = (
            self._blocked_by_modal()
            or self.pointer_blocked
            or self._is_pointer_blocked_by_popup(wid)
            or dis
        )
        if not blocked and r.contains(self.mouse_x, self.mouse_y):
            self.hovered_id = wid
            self.hovered_rect = self._clip_hovered_rect(r)
        island.step(self.dt, self.animator.mode)
        if not island.is_settled(self.animator.mode):
            self.glass_any_unsettled = True
        island.render_rect(self.draw_list, self.studio_theme, r)
        return r

    def motion_direction_aware_tabs(
        mut self,
        id: String,
        mut tabs: DirectionAwareTabs,
        width: Float32 = 260.0,
        height: Float32 = 34.0,
    ) -> Int:
        """Lays out `DirectionAwareTabs` inside `FlexTree` with modal/popup/disabled gating
        and `glass_any_unsettled` idle-sleep scheduling."""
        var wid = self.widget_id(id)
        var r = self._alloc_item_rect(wid, width, height)
        self.last_item_id = wid
        self.last_item_rect = r
        var dis = self.is_disabled()
        var blocked = (
            self._blocked_by_modal()
            or self.pointer_blocked
            or self._is_pointer_blocked_by_popup(wid)
            or dis
        )
        var hov = (not blocked) and r.contains(self.mouse_x, self.mouse_y)
        if hov:
            self.hovered_id = wid
            self.hovered_rect = self._clip_hovered_rect(r)
            if self.mouse_released_l:
                var hit = tabs.hit_test(self.mouse_x, self.mouse_y, r.x, r.y, r.w, r.h)
                if hit >= 0:
                    tabs.select(hit)
        tabs.step(self.dt, r.x, r.w, self.animator.mode)
        if not tabs.is_settled():
            self.glass_any_unsettled = True
        tabs.render_rect(self.draw_list, self.studio_theme, r)
        return tabs.active_index

    def motion_shift_card(
        mut self,
        id: String,
        mut card: ShiftCard,
        width: Float32 = 240.0,
        height: Float32 = 120.0,
    ) -> Bool:
        """Lays out a `ShiftCard` inside `FlexTree` with modal/popup/disabled-gated hover spring
        response and `glass_any_unsettled` idle-sleep scheduling."""
        var wid = self.widget_id(id)
        var r = self._alloc_item_rect(wid, width, height)
        self.last_item_id = wid
        self.last_item_rect = r
        var dis = self.is_disabled()
        var blocked = (
            self._blocked_by_modal()
            or self.pointer_blocked
            or self._is_pointer_blocked_by_popup(wid)
            or dis
        )
        var hov = (not blocked) and r.contains(self.mouse_x, self.mouse_y)
        if hov:
            self.hovered_id = wid
            self.hovered_rect = self._clip_hovered_rect(r)
        card.set_hovered(hov)
        card.step(self.dt, self.animator.mode)
        if not card.is_settled():
            self.glass_any_unsettled = True
        card.render_rect(self.draw_list, self.studio_theme, r)
        return hov and self.mouse_released_l
