"""The tweak panel: a game's own sliders, toggles, choices and buttons, live while it runs.

A game registers what it wants to tune, once, and reads the values every frame:

    var p = TweakPanel()
    _ = p.number("camera.distance", 10.5, 4.0, 30.0)
    _ = p.toggle("lighting.shadows", True)
    _ = p.choice("look.filter", ["none", "warm", "noir"])
    _ = p.action("enemies.spawn_5")
    _ = p.load()                         # what was saved last time, if anything

    var dist = p.get("camera.distance")  # each frame
    if p.fired("enemies.spawn_5"):       # each frame; true once per click
        ...

F6 shows and hides it. With the mouse: drag a slider, click a toggle or a choice,
click a button, right-click a row to put it back to its default, and use the wheel
over a slider to step it (over the rest of the panel, to scroll). The part of a
name before its first dot is its group; a click on a group's heading folds it.

Save writes `name = value` lines to `tweaks.cfg` beside the game (the file a game
keeps under version control). A/B stores the values as they are as A; tweak, and
the next A/B stores those as B and shows A; after that each A/B swaps the two, so
a change can be judged against what was there before. A right-click on A/B ends
the comparison, keeping what is on screen.

It is presentation: the panel owns plain numbers and never reaches into the
simulation. A game that feeds a tweak into a tick reads it between ticks, as
`ConsoleVars` asks. It draws on a `SimdCanvas`, so it works on every backend.
"""
from std.collections import Dict
from std.math import abs, isfinite, sqrt
from flint.app.engine_app import Resource
from flint.core.cvars import (
    CVAR_FLAG_DEV,
    CVAR_FLAG_READONLY,
    CVAR_FLAG_RENDERER,
    CVAR_TYPE_BOOL,
    CVAR_TYPE_FLOAT,
    CVAR_TYPE_INT,
    CVarHandle,
    CVarRegistry,
)
from flint.core.math import Vec3
from flint.ecs.world import comp_hash64
from flint.platform.input import InputState
from flint.platform.os import read_bytes, write_file_durable
from flint.render.font import SdfFont, bitmap_glyph
from flint.render.simd_canvas import SimdCanvas
from flint.ui.draw_list import UiDrawList

comptime TWEAK_NUMBER: Int = 0
comptime TWEAK_INTEGER: Int = 1
comptime TWEAK_TOGGLE: Int = 2
comptime TWEAK_CHOICE: Int = 3
comptime TWEAK_ACTION: Int = 4

comptime TWEAK_KEY_TOGGLE: Int = 295  # F6
comptime TWEAK_DEFAULT_PATH: String = "tweaks.cfg"

comptime _MOUSE_LEFT: Int = 0
comptime _MOUSE_RIGHT: Int = 1

comptime _ROW_TITLE: Int = 0
comptime _ROW_STATUS: Int = 1
comptime _ROW_GROUP: Int = 2
comptime _ROW_TWEAK: Int = 3

comptime _BTN_NONE: Int = -1
comptime _BTN_AB: Int = 0
comptime _BTN_SAVE: Int = 1
comptime _BTN_RESET: Int = 2
comptime _BTN_CLOSE: Int = 3

comptime _AB_OFF: Int = 0
comptime _AB_SHOWING_A: Int = 1
comptime _AB_SHOWING_B: Int = 2

comptime _COL_PANEL: UInt32 = 0x121317
comptime _COL_LINE: UInt32 = 0x2A2C32
comptime _COL_TEXT: UInt32 = 0xECEDEF
comptime _COL_LABEL: UInt32 = 0xB4B8C0
comptime _COL_DIM: UInt32 = 0x6C717C
comptime _COL_ACCENT: UInt32 = 0xFF7A1A
comptime _COL_ACCENT_TEXT: UInt32 = 0x1B0E04
comptime _COL_TRACK: UInt32 = 0x44474F
comptime _COL_BUTTON: UInt32 = 0x26282D
comptime _COL_BUTTON_HOT: UInt32 = 0x34363C
comptime _COL_KNOB: UInt32 = 0xFFFFFF
comptime _COL_OK: UInt32 = 0x7BD389
comptime _COL_WARN: UInt32 = 0xF2B35C


@fieldwise_init
struct Tweak(Copyable, Movable):
    """One tunable value. Toggles hold 0 or 1, choices the option's index, actions how
    many clicks wait to be read."""
    var name: String
    var kind: Int
    var value: Float32
    var default: Float32
    var min_value: Float32
    var max_value: Float32
    var step: Float32
    var options: List[String]
    var dirty: Bool

    def group(self) -> String:
        var dot = self.name.find(".").or_else(-1)
        return String(self.name[byte=0:dot]) if dot > 0 else String("general")

    def label(self) -> String:
        var dot = self.name.find(".").or_else(-1)
        var short = String(self.name[byte = dot + 1 :]) if dot >= 0 else self.name
        return short.replace("_", " ")

    def shown_value(self) -> String:
        if self.kind == TWEAK_TOGGLE:
            return "on" if self.value != 0 else "off"
        if self.kind == TWEAK_CHOICE:
            var i = Int(self.value)
            if i >= 0 and i < len(self.options):
                return self.options[i]
            return "?"
        if self.kind == TWEAK_INTEGER:
            return String(Int(self.value))
        return show_number(self.value)


@fieldwise_init
struct _Row(Copyable, ImplicitlyCopyable, Movable):
    var kind: Int
    var index: Int  # the tweak's index for a tweak row, the group's for a group row
    var y: Int


def show_number(value: Float32) -> String:
    """Two decimals at most, without trailing zeros: 0.25, 1.5, 12."""
    if not isfinite(value):
        return String(value)
    var negative = value < 0
    var hundredths = Int((value if not negative else -value) * 100.0 + 0.5)
    var whole = hundredths // 100
    var frac = hundredths % 100
    var out = String("-") if negative and hundredths != 0 else String()
    out += String(whole)
    if frac != 0:
        out += "."
        if frac < 10:
            out += "0" + String(frac)
        elif frac % 10 == 0:
            out += String(frac // 10)
        else:
            out += String(frac)
    return out^


def _snap(kind: Int, value: Float32, lo: Float32, hi: Float32, step: Float32) -> Float32:
    var v = value
    if step > 0:
        v = lo + Float32(Int((v - lo) / step + (Float32(0.5) if v >= lo else Float32(-0.5)))) * step
    if kind == TWEAK_INTEGER:
        v = Float32(Int(v + (Float32(0.5) if v >= 0 else Float32(-0.5))))
    return max(lo, min(hi, v))


def _blend(dst: UInt32, color: UInt32, alpha: Int) -> UInt32:
    var a = UInt32(max(0, min(255, alpha)))
    var ia = UInt32(255) - a
    var r = (((dst >> 16) & 0xFF) * ia + ((color >> 16) & 0xFF) * a) // 255
    var g = (((dst >> 8) & 0xFF) * ia + ((color >> 8) & 0xFF) * a) // 255
    var b = ((dst & 0xFF) * ia + (color & 0xFF) * a) // 255
    return UInt32(0xFF000000) | (r << 16) | (g << 8) | b


@always_inline
def _argb(rgb: UInt32, alpha: Int = 255) -> UInt32:
    """Packs 24-bit `0xRRGGBB` + alpha `[0..255]` into `UiDrawList` `0xAARRGGBB`."""
    var a = UInt32(max(0, min(255, alpha)))
    return (a << 24) | (rgb & UInt32(0x00FFFFFF))


def fill_round_rect(mut canvas: SimdCanvas, x: Int, y: Int, w: Int, h: Int, radius: Int, color: UInt32, alpha: Int = 255):
    """A filled rectangle with rounded corners, blended over what is there."""
    _fill_round_rect_clipped(canvas, x, y, w, h, radius, color, alpha, 0, 0, canvas.width, canvas.height)


def _fill_round_rect_clipped(
    mut canvas: SimdCanvas,
    x: Int,
    y: Int,
    w: Int,
    h: Int,
    radius: Int,
    color: UInt32,
    alpha: Int,
    cx0: Int,
    cy0: Int,
    cx1: Int,
    cy1: Int,
):
    if w <= 0 or h <= 0:
        return
    var bx0 = max(0, cx0)
    var by0 = max(0, cy0)
    var bx1 = min(canvas.width, cx1)
    var by1 = min(canvas.height, cy1)
    if bx0 >= bx1 or by0 >= by1:
        return
    var r = max(0, min(radius, min(w, h) // 2))
    for row in range(h):
        var py = y + row
        if py < by0 or py >= by1:
            continue
        var inset = 0
        var dy = -1
        if row < r:
            dy = r - row
        elif row >= h - r:
            dy = row - (h - r - 1)
        if dy > 0:
            var fr = Float32(r)
            var off = fr - Float32(dy) + 0.5
            inset = Int(fr - sqrt(max(Float32(0), fr * fr - (fr - off) * (fr - off))) + 0.5)
        var x0 = max(bx0, x + inset)
        var x1 = min(bx1, x + w - inset)
        var base = py * canvas.width
        if alpha >= 255:
            var solid = color | 0xFF000000
            for px in range(x0, x1):
                canvas.pixels[base + px] = solid
        else:
            for px in range(x0, x1):
                canvas.pixels[base + px] = _blend(canvas.pixels[base + px], color, alpha)


def _draw_rect_clipped(
    mut canvas: SimdCanvas,
    x: Int,
    y: Int,
    w: Int,
    h: Int,
    color: UInt32,
    cx0: Int,
    cy0: Int,
    cx1: Int,
    cy1: Int,
):
    var rx0 = max(cx0, x)
    var ry0 = max(cy0, y)
    var rx1 = min(cx1, x + w)
    var ry1 = min(cy1, y + h)
    if rx0 < rx1 and ry0 < ry1:
        canvas.draw_rect(rx0, ry0, rx1 - rx0, ry1 - ry0, color)


def _draw_text_clipped(
    mut canvas: SimdCanvas,
    x: Int,
    y: Int,
    text: String,
    color: UInt32,
    scale: Int,
    cx0: Int,
    cy0: Int,
    cx1: Int,
    cy1: Int,
):
    if scale <= 0 or text.byte_length() == 0:
        return
    var bx0 = max(0, cx0)
    var by0 = max(0, cy0)
    var bx1 = min(canvas.width, cx1)
    var by1 = min(canvas.height, cy1)
    if bx0 >= bx1 or by0 >= by1:
        return
    var opaque = color | 0xFF000000
    var pen_x = x
    var bytes = text.as_bytes()
    for idx in range(len(bytes)):
        var code = Int(bytes[idx])
        if code == 32:
            pen_x += 6 * scale
            continue
        if pen_x >= bx1:
            break
        if pen_x + 5 * scale > bx0:
            var glyph = bitmap_glyph(code)
            for row in range(7):
                var row_bits = Int((glyph >> UInt64(row * 5)) & 0x1F)
                if row_bits == 0:
                    continue
                for sy in range(scale):
                    var py = y + row * scale + sy
                    if py < by0 or py >= by1:
                        continue
                    var fb_row = py * canvas.width
                    for col in range(5):
                        if ((row_bits >> col) & 1) != 0:
                            for sx in range(scale):
                                var px = pen_x + col * scale + sx
                                if px >= bx0 and px < bx1:
                                    canvas.pixels[fb_row + px] = opaque
        pen_x += 6 * scale


struct TweakPanel(Resource, Movable):
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.devtools.TweakPanel")
    var tweaks: List[Tweak]
    var visible: Bool
    var path: String
    var collapsed: List[String]
    var scroll: Int
    var revision: Int  # goes up whenever any value changes
    var status: String
    var status_color: UInt32
    var ab_mode: Int
    var slot_a: List[Float32]
    var slot_b: List[Float32]
    var dragging: Int  # the tweak whose slider follows the mouse, or -1
    var hot_row: Int
    var hot_button: Int
    # The layout of the last frame drawn: input is read against it.
    var canvas_w: Int
    var canvas_h: Int
    var _has_bounds: Bool
    var _bounds_x0: Int
    var _bounds_y0: Int
    var _bounds_x1: Int
    var _bounds_y1: Int
    var _name_to_idx: Dict[String, Int]
    var _cvar_bound_indices: List[Int]
    var _last_cvar_epoch: UInt64

    def __init__(out self, path: String = TWEAK_DEFAULT_PATH, visible: Bool = False):
        self.tweaks = List[Tweak]()
        self.visible = visible
        self.path = path
        self.collapsed = List[String]()
        self.scroll = 0
        self.revision = 0
        self.status = String("F6 hides  -  right-click resets a row")
        self.status_color = _COL_DIM
        self.ab_mode = _AB_OFF
        self.slot_a = List[Float32]()
        self.slot_b = List[Float32]()
        self.dragging = -1
        self.hot_row = -1
        self.hot_button = _BTN_NONE
        self.canvas_w = 1280
        self.canvas_h = 720
        self._has_bounds = False
        self._bounds_x0 = 0
        self._bounds_y0 = 0
        self._bounds_x1 = 0
        self._bounds_y1 = 0
        self._name_to_idx = Dict[String, Int]()
        self._cvar_bound_indices = List[Int]()
        self._last_cvar_epoch = UInt64(0)

    def set_bounds(mut self, x0: Int, y0: Int, x1: Int, y1: Int):
        """Constrains panel anchoring/sizing inside `(x0, y0)..(x1, y1)`."""
        self._has_bounds = True
        self._bounds_x0 = x0
        self._bounds_y0 = y0
        self._bounds_x1 = max(x0, x1)
        self._bounds_y1 = max(y0, y1)

    def clear_bounds(mut self):
        """Restores default full-canvas anchoring `(0, 0, canvas_w, canvas_h)`."""
        self._has_bounds = False
        self._bounds_x0 = 0
        self._bounds_y0 = 0
        self._bounds_x1 = 0
        self._bounds_y1 = 0

    # ------------------------------------------------------------------
    # Registering and reading
    # ------------------------------------------------------------------

    def find(self, name: String) -> Int:
        var hit = self._name_to_idx.get(name)
        if hit:
            var idx = hit.value()
            if idx >= 0 and idx < len(self.tweaks) and self.tweaks[idx].name == name:
                return idx
        for i in range(len(self.tweaks)):
            if self.tweaks[i].name == name:
                return i
        return -1

    def _add(mut self, var tweak: Tweak) -> Int:
        var existing = self.find(tweak.name)
        if existing >= 0:
            return existing
        var idx = len(self.tweaks)
        var nm = tweak.name
        self.tweaks.append(tweak^)
        self._name_to_idx[nm] = idx
        self._cvar_bound_indices.append(-1)
        return idx

    def project_cvars(
        mut self,
        cvars: CVarRegistry,
        flag_mask: UInt32 = CVAR_FLAG_RENDERER | CVAR_FLAG_DEV,
    ) -> Int:
        """Auto-projects numeric/bool CVars matching `flag_mask` from `CVarRegistry` into `TweakPanel`."""
        var projected = 0
        for ci in range(cvars.count()):
            ref m = cvars.metas[ci]
            if (m.flags & flag_mask) == 0 or (m.flags & CVAR_FLAG_READONLY) != 0:
                continue
            if m.kind != CVAR_TYPE_BOOL and m.kind != CVAR_TYPE_INT and m.kind != CVAR_TYPE_FLOAT:
                continue
            var tidx = self.find(m.name)
            if tidx < 0:
                if m.kind == CVAR_TYPE_BOOL:
                    tidx = self.toggle(m.name, m.default_i64 != 0)
                elif m.kind == CVAR_TYPE_INT:
                    var lo = Int(m.min_val) if m.has_bounds else 0
                    var hi = Int(m.max_val) if m.has_bounds else max(100, Int(m.default_i64) * 2 + 1)
                    tidx = self.integer(m.name, Int(m.default_i64), lo, hi)
                else:
                    var lo = Float32(m.min_val) if m.has_bounds else min(Float32(0.0), m.default_f32)
                    var hi = Float32(m.max_val) if m.has_bounds else max(Float32(100.0), abs(m.default_f32) * Float32(2.0) + Float32(1.0))
                    tidx = self.number(m.name, m.default_f32, lo, hi)
                projected += 1
            if tidx >= 0 and tidx < len(self._cvar_bound_indices):
                var was_bound = self._cvar_bound_indices[tidx] == ci
                self._cvar_bound_indices[tidx] = ci
                if not was_bound and not self.tweaks[tidx].dirty:
                    var cur_v = cvars.get(ci)
                    if self.tweaks[tidx].value != cur_v:
                        _ = self.set_index(tidx, cur_v)
                        self.tweaks[tidx].dirty = False
        return projected

    def sync_cvars(
        mut self,
        mut cvars: CVarRegistry,
        flag_mask: UInt32 = CVAR_FLAG_RENDERER | CVAR_FLAG_DEV,
    ) -> Int:
        """Bidirectionally syncs `TweakPanel` rows with `CVarRegistry`:
        - Newly registered `RENDERER`/`DEV` CVars are auto-projected.
        - Dirty tweak edits push into `CVarRegistry`.
        - External CVar edits (e.g. from `DevConsole` or `GameSettings`) pull into `TweakPanel`.
        Returns the number of values synchronized.
        """
        var prev_epoch = self._last_cvar_epoch
        var synced = self.project_cvars(cvars, flag_mask)
        var n = min(len(self.tweaks), len(self._cvar_bound_indices))
        for ti in range(n):
            var ci = self._cvar_bound_indices[ti]
            if ci < 0 or ci >= cvars.count():
                continue
            if self.tweaks[ti].dirty:
                var h = CVarHandle(ci)
                var k = cvars.metas[ci].kind
                if k == CVAR_TYPE_BOOL:
                    _ = cvars.set_bool(h, self.tweaks[ti].value != 0)
                elif k == CVAR_TYPE_INT:
                    _ = cvars.set_int(h, Int(self.tweaks[ti].value))
                else:
                    _ = cvars.set_float(h, self.tweaks[ti].value)
                self.tweaks[ti].dirty = False
                synced += 1
            elif cvars.dirty_epochs[ci] > prev_epoch:
                var cv = cvars.get(ci)
                if self.tweaks[ti].value != cv:
                    _ = self.set_index(ti, cv)
                    self.tweaks[ti].dirty = False
                    synced += 1
        self._last_cvar_epoch = cvars.global_epoch
        return synced

    def number(mut self, name: String, default: Float32, min_value: Float32, max_value: Float32, step: Float32 = 0) -> Int:
        """A slider for a real number. `step` 0 lets it take any value in the range.
        Registering a name twice returns the first one."""
        var lo = min(min_value, max_value)
        var hi = max(min_value, max_value)
        var d = max(lo, min(hi, default))
        return self._add(Tweak(name, TWEAK_NUMBER, d, d, lo, hi, max(Float32(0), step), List[String](), False))

    def integer(mut self, name: String, default: Int, min_value: Int, max_value: Int) -> Int:
        var lo = Float32(min(min_value, max_value))
        var hi = Float32(max(min_value, max_value))
        var d = max(lo, min(hi, Float32(default)))
        return self._add(Tweak(name, TWEAK_INTEGER, d, d, lo, hi, Float32(1), List[String](), False))

    def toggle(mut self, name: String, default: Bool = False) -> Int:
        var d = Float32(1) if default else Float32(0)
        return self._add(Tweak(name, TWEAK_TOGGLE, d, d, Float32(0), Float32(1), Float32(1), List[String](), False))

    def choice(mut self, name: String, var options: List[String], default: Int = 0) -> Int:
        var n = max(1, len(options))
        var d = Float32(max(0, min(n - 1, default)))
        return self._add(Tweak(name, TWEAK_CHOICE, d, d, Float32(0), Float32(n - 1), Float32(1), options^, False))

    def action(mut self, name: String) -> Int:
        """A button. `fired` reads its clicks."""
        return self._add(Tweak(name, TWEAK_ACTION, Float32(0), Float32(0), Float32(0), Float32(1 << 20), Float32(1), List[String](), False))

    def color(mut self, name: String, default_rgb: Vec3) -> Int:
        """Registers an RGB `[0, 1]` color as three channel sliders (`<name>.r`, `.g`, `.b`)."""
        var r = default_rgb.x if isfinite(default_rgb.x) else Float32(1.0)
        var g = default_rgb.y if isfinite(default_rgb.y) else Float32(1.0)
        var b = default_rgb.z if isfinite(default_rgb.z) else Float32(1.0)
        var idx = self.number(name + ".r", r, Float32(0.0), Float32(1.0), Float32(0.01))
        _ = self.number(name + ".g", g, Float32(0.0), Float32(1.0), Float32(0.01))
        _ = self.number(name + ".b", b, Float32(0.0), Float32(1.0), Float32(0.01))
        return idx

    def vec3(
        mut self,
        name: String,
        default_v3: Vec3,
        min_v: Float32 = -10.0,
        max_v: Float32 = 10.0,
        step: Float32 = 0.0,
    ) -> Int:
        """Registers a 3D vector as three axis sliders (`<name>.x`, `.y`, `.z`)."""
        var x = default_v3.x if isfinite(default_v3.x) else Float32(0.0)
        var y = default_v3.y if isfinite(default_v3.y) else Float32(0.0)
        var z = default_v3.z if isfinite(default_v3.z) else Float32(0.0)
        var idx = self.number(name + ".x", x, min_v, max_v, step)
        _ = self.number(name + ".y", y, min_v, max_v, step)
        _ = self.number(name + ".z", z, min_v, max_v, step)
        return idx

    def get(self, name: String) -> Float32:
        var i = self.find(name)
        return self.tweaks[i].value if i >= 0 else Float32(0)

    def get_int(self, name: String) -> Int:
        return Int(self.get(name))

    def get_color(self, name: String) -> Vec3:
        """Reads an RGB color registered with `color(name, ...)`."""
        return Vec3(self.get(name + ".r"), self.get(name + ".g"), self.get(name + ".b"))

    def set_color(mut self, name: String, rgb: Vec3) -> Bool:
        """Updates an RGB color registered with `color(name, ...)`."""
        var ok_r = self.set(name + ".r", rgb.x)
        var ok_g = self.set(name + ".g", rgb.y)
        var ok_b = self.set(name + ".b", rgb.z)
        return ok_r and ok_g and ok_b

    def get_vec3(self, name: String) -> Vec3:
        """Reads a 3D vector registered with `vec3(name, ...)`."""
        return Vec3(self.get(name + ".x"), self.get(name + ".y"), self.get(name + ".z"))

    def set_vec3(mut self, name: String, v: Vec3) -> Bool:
        """Updates a 3D vector registered with `vec3(name, ...)`."""
        var ok_x = self.set(name + ".x", v.x)
        var ok_y = self.set(name + ".y", v.y)
        var ok_z = self.set(name + ".z", v.z)
        return ok_x and ok_y and ok_z

    def changed(mut self, name: String) -> Bool:
        """True once after `name` (or any channel of a `color`/`vec3` tweak) changes value."""
        var i = self.find(name)
        if i >= 0:
            var was = self.tweaks[i].dirty
            self.tweaks[i].dirty = False
            return was
        var any_dirty = False
        var ir = self.find(name + ".r")
        var ig = self.find(name + ".g")
        var ib = self.find(name + ".b")
        if ir >= 0 and self.tweaks[ir].dirty:
            self.tweaks[ir].dirty = False
            any_dirty = True
        if ig >= 0 and self.tweaks[ig].dirty:
            self.tweaks[ig].dirty = False
            any_dirty = True
        if ib >= 0 and self.tweaks[ib].dirty:
            self.tweaks[ib].dirty = False
            any_dirty = True
        var ix = self.find(name + ".x")
        var iy = self.find(name + ".y")
        var iz = self.find(name + ".z")
        if ix >= 0 and self.tweaks[ix].dirty:
            self.tweaks[ix].dirty = False
            any_dirty = True
        if iy >= 0 and self.tweaks[iy].dirty:
            self.tweaks[iy].dirty = False
            any_dirty = True
        if iz >= 0 and self.tweaks[iz].dirty:
            self.tweaks[iz].dirty = False
            any_dirty = True
        return any_dirty

    def on(self, name: String) -> Bool:
        return self.get(name) != 0

    def option(self, name: String) -> String:
        var i = self.find(name)
        return self.tweaks[i].shown_value() if i >= 0 and self.tweaks[i].kind == TWEAK_CHOICE else String()

    def fired(mut self, name: String) -> Bool:
        """True once for each click of the button since the last read."""
        var i = self.find(name)
        if i < 0 or self.tweaks[i].kind != TWEAK_ACTION or self.tweaks[i].value <= 0:
            return False
        self.tweaks[i].value -= 1
        return True

    def press(mut self, name: String):
        """Clicks a button from code, as a test or a hotkey would."""
        var i = self.find(name)
        if i >= 0 and self.tweaks[i].kind == TWEAK_ACTION:
            self.tweaks[i].value += 1

    def set(mut self, name: String, value: Float32) -> Bool:
        var i = self.find(name)
        if i < 0:
            return False
        return self.set_index(i, value)

    def set_index(mut self, index: Int, value: Float32) -> Bool:
        if index < 0 or index >= len(self.tweaks) or not isfinite(value):
            return False
        var kind = self.tweaks[index].kind
        if kind == TWEAK_ACTION:
            return False
        var lo = self.tweaks[index].min_value
        var hi = self.tweaks[index].max_value
        var v: Float32
        if kind == TWEAK_TOGGLE:
            v = Float32(1) if value != 0 else Float32(0)
        elif kind == TWEAK_CHOICE:
            v = max(Float32(0), min(hi, Float32(Int(value))))
        else:
            var def_v = self.tweaks[index].default
            var step = self.tweaks[index].step
            var tol = min(Float32(1e-6), step * Float32(0.1)) if step > 0 else Float32(1e-6)
            if abs(value - def_v) <= tol:
                v = def_v
            else:
                v = _snap(kind, value, lo, hi, step)
        if v != self.tweaks[index].value:
            self.tweaks[index].value = v
            self.tweaks[index].dirty = True
            self.revision += 1
        return True

    def reset(mut self, name: String):
        var i = self.find(name)
        if i >= 0:
            _ = self.set_index(i, self.tweaks[i].default)

    def reset_all(mut self):
        for i in range(len(self.tweaks)):
            if self.tweaks[i].kind != TWEAK_ACTION:
                _ = self.set_index(i, self.tweaks[i].default)

    def changed_count(self) -> Int:
        """How many values differ from their defaults."""
        var n = 0
        for i in range(len(self.tweaks)):
            ref t = self.tweaks[i]
            if t.kind != TWEAK_ACTION and t.value != t.default:
                n += 1
        return n

    # ------------------------------------------------------------------
    # Saving, loading and A/B
    # ------------------------------------------------------------------

    def text(self) -> String:
        """Every value, one `name = value` line each; buttons have none."""
        var out = String("# Flint tweaks: name = value. Written by the tweak panel (F6, Save).\n")
        for i in range(len(self.tweaks)):
            ref t = self.tweaks[i]
            if t.kind == TWEAK_ACTION:
                continue
            out += t.name + " = " + (t.shown_value() if t.kind == TWEAK_CHOICE else show_number(t.value)) + "\n"
        return out^

    def apply_text(mut self, text: String) -> Int:
        """Sets values from `name = value` lines. Choices take an option's name or its
        number. Unknown names and bad values are skipped; returns how many were set."""
        var applied = 0
        for raw_line in text.split("\n"):
            var line = String(String(raw_line).strip())
            if line.byte_length() == 0 or line.startswith("#"):
                continue
            var eq = line.find("=").or_else(-1)
            if eq <= 0:
                continue
            var name = String(String(line[byte=0:eq]).strip())
            var value_text = String(String(line[byte = eq + 1 :]).strip())
            var i = self.find(name)
            if i < 0 or self.tweaks[i].kind == TWEAK_ACTION:
                continue
            if self.tweaks[i].kind == TWEAK_CHOICE:
                var picked = -1
                for o in range(len(self.tweaks[i].options)):
                    if self.tweaks[i].options[o] == value_text:
                        picked = o
                if picked >= 0:
                    _ = self.set_index(i, Float32(picked))
                    applied += 1
                    continue
            if self.tweaks[i].kind == TWEAK_TOGGLE and (value_text == "on" or value_text == "off"):
                _ = self.set_index(i, Float32(1) if value_text == "on" else Float32(0))
                applied += 1
                continue
            try:
                var v = Float32(Float64(value_text))
                if self.set_index(i, v):
                    applied += 1
            except:
                pass
        return applied

    def save(mut self) -> Bool:
        var body = self.text()
        var bytes = List[UInt8](body.as_bytes())
        var ok = write_file_durable(self.path, bytes)
        if ok:
            self._say("Saved to " + self.path, _COL_OK)
        else:
            self._say("Could not write " + self.path, _COL_WARN)
        return ok

    def load(mut self) -> Int:
        """Applies the saved file, if there is one. Returns how many values it set."""
        var raw = read_bytes(self.path)
        if len(raw) == 0:
            return 0
        var n = self.apply_text(String(unsafe_from_utf8=raw))
        self._say("Loaded " + String(n) + " from " + self.path, _COL_DIM)
        return n

    def _values(self) -> List[Float32]:
        var out = List[Float32](capacity=len(self.tweaks))
        for i in range(len(self.tweaks)):
            out.append(self.tweaks[i].value)
        return out^

    def _restore(mut self, values: List[Float32]):
        for i in range(min(len(values), len(self.tweaks))):
            if self.tweaks[i].kind != TWEAK_ACTION:
                _ = self.set_index(i, values[i])

    def ab_step(mut self):
        """The A/B button: store A, then swap between A and B."""
        if self.ab_mode == _AB_OFF:
            self.slot_a = self._values()
            self.ab_mode = _AB_SHOWING_B
            self._say("A stored - tweak, then A/B", _COL_ACCENT)
        elif self.ab_mode == _AB_SHOWING_B:
            self.slot_b = self._values()
            var a = self.slot_a.copy()
            self._restore(a)
            self.ab_mode = _AB_SHOWING_A
            self._say("Showing A", _COL_ACCENT)
        else:
            self.slot_a = self._values()
            var b = self.slot_b.copy()
            self._restore(b)
            self.ab_mode = _AB_SHOWING_B
            self._say("Showing B", _COL_ACCENT)

    def ab_end(mut self):
        self.ab_mode = _AB_OFF
        self._say("Comparison ended", _COL_DIM)

    def ab_label(self) -> String:
        if self.ab_mode == _AB_SHOWING_A:
            return "A"
        if self.ab_mode == _AB_SHOWING_B:
            return "B"
        return ""

    def _say(mut self, text: String, color: UInt32):
        self.status = text
        self.status_color = color

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------

    def _anchor_bounds(self) -> Tuple[Int, Int, Int, Int]:
        if not self._has_bounds:
            return (0, 0, self.canvas_w, self.canvas_h)
        var x0 = max(0, min(self.canvas_w, self._bounds_x0))
        var y0 = max(0, min(self.canvas_h, self._bounds_y0))
        var x1 = max(x0, min(self.canvas_w, self._bounds_x1))
        var y1 = max(y0, min(self.canvas_h, self._bounds_y1))
        return (x0, y0, x1, y1)

    def _bounds_empty(self) -> Bool:
        if not self._has_bounds:
            return False
        var b = self._anchor_bounds()
        return b[2] <= b[0] or b[3] <= b[1]

    def text_scale(self) -> Int:
        var b = self._anchor_bounds()
        return max(1, ((b[2] - b[0]) + 400) // 1100)

    def panel_width(self) -> Int:
        var want = 44 * 6 * self.text_scale() + 2 * self._pad()
        if not self._has_bounds:
            return want
        var b = self._anchor_bounds()
        return min(want, max(0, b[2] - b[0]))

    def _pad(self) -> Int:
        return 8 * self.text_scale()

    def row_height(self) -> Int:
        return 15 * self.text_scale()

    def panel_x(self) -> Int:
        var b = self._anchor_bounds()
        return max(b[0], b[2] - self.panel_width() - 12 * self.text_scale())

    def panel_y(self) -> Int:
        var b = self._anchor_bounds()
        if not self._has_bounds:
            return b[1] + 12 * self.text_scale()
        return b[1] + min(12 * self.text_scale(), max(0, b[3] - b[1]))

    def _groups(self) -> List[String]:
        var out = List[String]()
        for i in range(len(self.tweaks)):
            var g = self.tweaks[i].group()
            var seen = False
            for j in range(len(out)):
                if out[j] == g:
                    seen = True
                    break
            if not seen:
                out.append(g)
        return out^

    def is_collapsed(self, group: String) -> Bool:
        for i in range(len(self.collapsed)):
            if self.collapsed[i] == group:
                return True
        return False

    def toggle_group(mut self, group: String):
        for i in range(len(self.collapsed)):
            if self.collapsed[i] == group:
                _ = self.collapsed.pop(i)
                return
        self.collapsed.append(group)

    def _content_rows(self) -> List[_Row]:
        """Every row below the title and status, at y offsets from the top of the content."""
        var rows = List[_Row]()
        var rh = self.row_height()
        var y = 0
        var groups = self._groups()
        for g in range(len(groups)):
            rows.append(_Row(_ROW_GROUP, g, y))
            y += rh
            if self.is_collapsed(groups[g]):
                continue
            for i in range(len(self.tweaks)):
                if self.tweaks[i].group() == groups[g]:
                    rows.append(_Row(_ROW_TWEAK, i, y))
                    y += rh
        return rows^

    def _content_top(self) -> Int:
        return self.panel_y() + 2 * self.row_height() + self._pad()

    def _content_height(self) -> Int:
        var rows = self._content_rows()
        return len(rows) * self.row_height()

    def panel_height(self) -> Int:
        var b = self._anchor_bounds()
        var avail_h = max(0, b[3] - self.panel_y())
        var room = max(0, avail_h - 12 * self.text_scale())
        var want = 2 * self.row_height() + self._content_height() + 2 * self._pad()
        if self._has_bounds:
            if self._bounds_empty() or avail_h <= 0:
                return 0
            var min_h = min(4 * self.row_height(), avail_h)
            return min(avail_h, max(min_h, min(room, want)))
        var min_h = min(4 * self.row_height(), max(2 * self.row_height(), avail_h))
        return max(min_h, min(room, want))

    def _visible_content(self) -> Int:
        return max(0, self.panel_height() - 2 * self.row_height() - 2 * self._pad())

    def _clamp_scroll(mut self):
        var most = max(0, self._content_height() - self._visible_content())
        self.scroll = max(0, min(most, self.scroll))

    def _rows_on_screen(self) -> List[_Row]:
        """The rows as drawn: title, status, then the content rows that fit, in canvas y."""
        var out = List[_Row]()
        var rh = self.row_height()
        out.append(_Row(_ROW_TITLE, -1, self.panel_y() + self._pad()))
        out.append(_Row(_ROW_STATUS, -1, self.panel_y() + self._pad() + rh))
        var top = self._content_top()
        var bottom = top + self._visible_content()
        var content = self._content_rows()
        for r in range(len(content)):
            var y = top + content[r].y - self.scroll
            if y >= top and y + rh <= bottom + 1:
                out.append(_Row(content[r].kind, content[r].index, y))
        return out^

    def _control_x(self) -> Int:
        var s = self.text_scale()
        var want = self.panel_x() + self._pad() + 17 * 6 * s
        var limit = self.panel_x() + self.panel_width() - self._pad() - 4 * 6 * s
        return min(want, max(self.panel_x() + self._pad(), limit))

    def _control_w(self) -> Int:
        return max(0, self.panel_x() + self.panel_width() - self._pad() - self._control_x())

    def _slider_track(self) -> Tuple[Int, Int]:
        """The slider track's x and width; the value is written to its right."""
        var s = self.text_scale()
        var value_w = 7 * 6 * s
        return (self._control_x(), max(6 * s, self._control_w() - value_w))

    def _title_buttons(self) -> List[Tuple[Int, Int, Int]]:
        """(button, x, width) for A/B, Save, Reset and close, right to left."""
        var s = self.text_scale()
        var out = List[Tuple[Int, Int, Int]]()
        var right = self.panel_x() + self.panel_width() - self._pad()
        var labels = List[String]()
        labels.append("x")
        labels.append("reset")
        labels.append("save")
        labels.append("a/b")
        var ids = List[Int]()
        ids.append(_BTN_CLOSE)
        ids.append(_BTN_RESET)
        ids.append(_BTN_SAVE)
        ids.append(_BTN_AB)
        for i in range(len(labels)):
            var w = (labels[i].byte_length() + 2) * 6 * s
            right -= w
            out.append((ids[i], right, w))
            right -= 4 * s
        return out^

    def _button_at(self, x: Int, y: Int) -> Int:
        var rh = self.row_height()
        var ty = self.panel_y() + self._pad()
        if y < ty or y >= ty + rh:
            return _BTN_NONE
        var buttons = self._title_buttons()
        for b in range(len(buttons)):
            if x >= buttons[b][1] and x < buttons[b][1] + buttons[b][2]:
                return buttons[b][0]
        return _BTN_NONE

    def contains(self, x: Int, y: Int) -> Bool:
        if self.canvas_w <= 0 or self.canvas_h <= 0:
            return False
        var pw = self.panel_width()
        var ph = self.panel_height()
        if pw <= 0 or ph <= 0:
            return False
        var px = self.panel_x()
        var py = self.panel_y()
        return x >= px and x < px + pw and y >= py and y < py + ph

    def _row_at(self, y: Int) -> _Row:
        var rows = self._rows_on_screen()
        var rh = self.row_height()
        for r in range(len(rows)):
            if y >= rows[r].y and y < rows[r].y + rh:
                return rows[r]
        return _Row(-1, -1, 0)

    # ------------------------------------------------------------------
    # Input
    # ------------------------------------------------------------------

    def _slide_to(mut self, index: Int, x: Int):
        var track = self._slider_track()
        var lo = self.tweaks[index].min_value
        var hi = self.tweaks[index].max_value
        var f = Float32(x - track[0]) / Float32(max(1, track[1] - 6 * self.text_scale()))
        f = max(Float32(0), min(Float32(1), f))
        _ = self.set_index(index, lo + f * (hi - lo))

    def _nudge(mut self, index: Int, steps: Int):
        var step = self.tweaks[index].step
        if step <= 0:
            step = (self.tweaks[index].max_value - self.tweaks[index].min_value) / 100.0
        _ = self.set_index(index, self.tweaks[index].value + Float32(steps) * step)

    def click(mut self, x: Int, y: Int, button: Int = _MOUSE_LEFT) -> Bool:
        """A click at canvas pixel (x, y). True when it landed on the panel."""
        if not self.visible or not self.contains(x, y):
            return False
        var b = self._button_at(x, y)
        if b != _BTN_NONE:
            if b == _BTN_AB:
                if button == _MOUSE_RIGHT:
                    self.ab_end()
                else:
                    self.ab_step()
            elif b == _BTN_SAVE:
                _ = self.save()
            elif b == _BTN_RESET:
                self.reset_all()
                self._say("Every value back to its default", _COL_DIM)
            elif b == _BTN_CLOSE:
                self.visible = False
            return True
        var row = self._row_at(y)
        if row.kind == _ROW_GROUP:
            var groups = self._groups()
            if row.index >= 0 and row.index < len(groups):
                self.toggle_group(groups[row.index])
                self._clamp_scroll()
            return True
        if row.kind != _ROW_TWEAK or row.index < 0:
            return True
        var i = row.index
        var kind = self.tweaks[i].kind
        if button == _MOUSE_RIGHT:
            if kind != TWEAK_ACTION:
                _ = self.set_index(i, self.tweaks[i].default)
            return True
        if kind == TWEAK_ACTION:
            self.tweaks[i].value += 1
            self._say("Ran " + self.tweaks[i].label(), _COL_DIM)
        elif kind == TWEAK_TOGGLE:
            _ = self.set_index(i, Float32(0) if self.tweaks[i].value != 0 else Float32(1))
        elif kind == TWEAK_CHOICE:
            var n = len(self.tweaks[i].options)
            var cur = Int(self.tweaks[i].value)
            var back = x < self._control_x() + self._control_w() // 2
            var next = (cur + (n - 1 if back else 1)) % max(1, n)
            _ = self.set_index(i, Float32(next))
        elif x >= self._control_x():
            self.dragging = i
            self._slide_to(i, x)
        return True

    def handle_input(
        mut self,
        mut input: InputState,
        pointer_scale: Float32 = 1.0,
        toggle_key: Int = TWEAK_KEY_TOGGLE,
    ) -> Bool:
        """Reads `toggle_key` (default F6) and the mouse. True when the panel used the input this
        frame (the pointer is over it or dragging one of its sliders), so the game should not."""
        if toggle_key >= 0 and input.key_pressed(toggle_key):
            self.visible = not self.visible
            self.dragging = -1
            if not self.visible:
                self.hot_row = -1
                self.hot_button = _BTN_NONE
            return True
        if not self.visible:
            self.dragging = -1
            self.hot_row = -1
            self.hot_button = _BTN_NONE
            return False
        var mx = Int(input.last_mouse_x * pointer_scale)
        var my = Int(input.last_mouse_y * pointer_scale)
        if self.dragging >= 0:
            if input.mouse_down(_MOUSE_LEFT):
                self._slide_to(self.dragging, mx)
                return True
            self.dragging = -1
        var over = input.has_mouse_position and self.contains(mx, my)
        self.hot_button = self._button_at(mx, my) if over else _BTN_NONE
        var row = self._row_at(my) if over else _Row(-1, -1, 0)
        self.hot_row = row.index if row.kind == _ROW_TWEAK else -1
        if not over:
            return False
        if input.mouse_pressed(_MOUSE_LEFT):
            _ = self.click(mx, my, _MOUSE_LEFT)
        elif input.mouse_pressed(_MOUSE_RIGHT):
            _ = self.click(mx, my, _MOUSE_RIGHT)
        var wheel = input.mouse_wheel()
        if wheel != 0:
            var steps = 1 if wheel > 0 else -1
            if row.kind == _ROW_TWEAK and row.index >= 0 and (self.tweaks[row.index].kind == TWEAK_NUMBER or self.tweaks[row.index].kind == TWEAK_INTEGER):
                self._nudge(row.index, steps)
            else:
                self.scroll -= steps * self.row_height()
                self._clamp_scroll()
        return True

    # ------------------------------------------------------------------
    # Drawing
    # ------------------------------------------------------------------

    def render(mut self, mut canvas: SimdCanvas):
        self.canvas_w = canvas.width
        self.canvas_h = canvas.height
        if not self.visible or self.panel_width() <= 0 or self.panel_height() <= 0:
            return
        self._clamp_scroll()
        var s = self.text_scale()
        var px = self.panel_x()
        var py = self.panel_y()
        var pw = self.panel_width()
        var ph = self.panel_height()
        var cx0 = px
        var cy0 = py
        var cx1 = px + pw
        var cy1 = py + ph
        var pad = self._pad()
        var rh = self.row_height()
        var text_dy = (rh - 7 * s) // 2

        _fill_round_rect_clipped(canvas, px - 1, py - 1, pw + 2, ph + 2, 10 * s, _COL_LINE, 200, cx0, cy0, cx1, cy1)
        _fill_round_rect_clipped(canvas, px, py, pw, ph, 10 * s, _COL_PANEL, 224, cx0, cy0, cx1, cy1)

        var rows = self._rows_on_screen()
        var groups = self._groups()
        for r in range(len(rows)):
            var row = rows[r]
            var y = row.y
            if row.kind == _ROW_TITLE:
                _draw_text_clipped(canvas, px + pad, y + text_dy, "TWEAKS", _COL_TEXT, s, cx0, cy0, cx1, cy1)
                var ab = self.ab_label()
                if ab.byte_length() > 0:
                    var bx = px + pad + 7 * 6 * s
                    _fill_round_rect_clipped(canvas, bx, y + 2 * s, 3 * 6 * s, rh - 4 * s, 3 * s, _COL_ACCENT, 255, cx0, cy0, cx1, cy1)
                    _draw_text_clipped(canvas, bx + 6 * s, y + text_dy, ab, _COL_ACCENT_TEXT, s, cx0, cy0, cx1, cy1)
                var buttons = self._title_buttons()
                for b in range(len(buttons)):
                    var id = buttons[b][0]
                    var bx = buttons[b][1]
                    var bw = buttons[b][2]
                    var hot = id == self.hot_button
                    var bg = _COL_BUTTON_HOT if hot else _COL_BUTTON
                    var fg = _COL_TEXT if hot else _COL_LABEL
                    if id == _BTN_AB and self.ab_mode != _AB_OFF:
                        bg = _COL_ACCENT
                        fg = _COL_ACCENT_TEXT
                    _fill_round_rect_clipped(canvas, bx, y + 2 * s, bw, rh - 4 * s, 4 * s, bg, 255, cx0, cy0, cx1, cy1)
                    var label = String("x") if id == _BTN_CLOSE else (String("reset") if id == _BTN_RESET else (String("save") if id == _BTN_SAVE else String("a/b")))
                    _draw_text_clipped(canvas, bx + 6 * s, y + text_dy, label, fg, s, cx0, cy0, cx1, cy1)
            elif row.kind == _ROW_STATUS:
                var changed = self.changed_count()
                var line = self.status
                _draw_text_clipped(canvas, px + pad, y + text_dy, _clip(line, 32), self.status_color, s, cx0, cy0, cx1, cy1)
                if changed > 0:
                    var tag = String(changed) + " changed"
                    _draw_text_clipped(canvas, px + pw - pad - tag.byte_length() * 6 * s, y + text_dy, tag, _COL_ACCENT, s, cx0, cy0, cx1, cy1)
                _draw_rect_clipped(canvas, px + pad, y + rh + pad // 2 - 1, pw - 2 * pad, 1, _COL_LINE, cx0, cy0, cx1, cy1)
            elif row.kind == _ROW_GROUP:
                var g = groups[row.index] if row.index >= 0 and row.index < len(groups) else String()
                var mark = String("+ ") if self.is_collapsed(g) else String("- ")
                _draw_text_clipped(canvas, px + pad, y + text_dy, mark + g, _COL_DIM, s, cx0, cy0, cx1, cy1)
            else:
                self._draw_tweak(canvas, row.index, y)

        var content = self._content_height()
        var room = self._visible_content()
        if content > room and room > 0:
            var top = self._content_top()
            var bar_h = max(8 * s, room * room // content)
            var bar_y = top + (room - bar_h) * self.scroll // max(1, content - room)
            _fill_round_rect_clipped(canvas, px + pw - 4 * s, bar_y, 2 * s, bar_h, s, _COL_DIM, 160, cx0, cy0, cx1, cy1)

    def _draw_tweak(self, mut canvas: SimdCanvas, index: Int, y: Int):
        if index < 0 or index >= len(self.tweaks):
            return
        ref t = self.tweaks[index]
        var s = self.text_scale()
        var px = self.panel_x()
        var py = self.panel_y()
        var pw = self.panel_width()
        var ph = self.panel_height()
        var cx0 = px
        var cy0 = py
        var cx1 = px + pw
        var cy1 = py + ph
        var pad = self._pad()
        var rh = self.row_height()
        var text_dy = (rh - 7 * s) // 2
        var hot = index == self.hot_row or index == self.dragging
        if hot:
            _fill_round_rect_clipped(canvas, px + pad // 2, y, pw - pad, rh, 4 * s, 0xFFFFFF, 14, cx0, cy0, cx1, cy1)
        var label_x = px + pad + 2 * 6 * s
        if t.kind != TWEAK_ACTION and t.value != t.default:
            _fill_round_rect_clipped(canvas, px + pad + 3 * s, y + rh // 2 - 2 * s, 4 * s, 4 * s, 2 * s, _COL_ACCENT, 255, cx0, cy0, cx1, cy1)
        var cx = self._control_x()
        var cw = self._control_w()
        if t.kind == TWEAK_ACTION:
            _fill_round_rect_clipped(canvas, label_x - 2 * s, y + 2 * s, cx + cw - label_x + 2 * s, rh - 4 * s, 4 * s, _COL_BUTTON_HOT if hot else _COL_BUTTON, 255, cx0, cy0, cx1, cy1)
            _draw_text_clipped(canvas, label_x + 4 * s, y + text_dy, "> " + _clip(t.label(), 36), _COL_TEXT, s, cx0, cy0, cx1, cy1)
            return
        _draw_text_clipped(canvas, label_x, y + text_dy, _clip(t.label(), 15), _COL_LABEL, s, cx0, cy0, cx1, cy1)
        if t.kind == TWEAK_TOGGLE:
            var tw = 14 * s
            var th = 8 * s
            var tx = cx + cw - tw
            var ty = y + (rh - th) // 2
            var on = t.value != 0
            _fill_round_rect_clipped(canvas, tx, ty, tw, th, th // 2, _COL_ACCENT if on else _COL_TRACK, 255, cx0, cy0, cx1, cy1)
            var knob = th - 2 * s
            _fill_round_rect_clipped(canvas, (tx + tw - knob - s) if on else (tx + s), ty + s, knob, knob, knob // 2, _COL_KNOB, 255, cx0, cy0, cx1, cy1)
            return
        if t.kind == TWEAK_CHOICE:
            _fill_round_rect_clipped(canvas, cx, y + 2 * s, cw, rh - 4 * s, 4 * s, _COL_BUTTON_HOT if hot else _COL_BUTTON, 255, cx0, cy0, cx1, cy1)
            _draw_text_clipped(canvas, cx + 3 * s, y + text_dy, "<", _COL_DIM, s, cx0, cy0, cx1, cy1)
            _draw_text_clipped(canvas, cx + cw - 9 * s, y + text_dy, ">", _COL_DIM, s, cx0, cy0, cx1, cy1)
            var shown = _clip(t.shown_value(), (cw // (6 * s)) - 4)
            _draw_text_clipped(canvas, cx + (cw - shown.byte_length() * 6 * s) // 2, y + text_dy, shown, _COL_TEXT, s, cx0, cy0, cx1, cy1)
            return
        var track = self._slider_track()
        var tx = track[0]
        var tw = track[1] - 6 * s
        var ty = y + rh // 2 - s
        var span = t.max_value - t.min_value
        var f = (t.value - t.min_value) / span if span > 0 else Float32(0)
        var fill = Int(Float32(tw) * max(Float32(0), min(Float32(1), f)))
        _fill_round_rect_clipped(canvas, tx, ty, tw, 2 * s, s, _COL_TRACK, 255, cx0, cy0, cx1, cy1)
        _fill_round_rect_clipped(canvas, tx, ty, fill, 2 * s, s, _COL_ACCENT, 255, cx0, cy0, cx1, cy1)
        var knob = 7 * s
        _fill_round_rect_clipped(canvas, tx + fill - knob // 2, y + (rh - knob) // 2, knob, knob, knob // 2, _COL_KNOB, 255, cx0, cy0, cx1, cy1)
        var shown = t.shown_value()
        _draw_text_clipped(canvas, cx + cw - shown.byte_length() * 6 * s, y + text_dy, shown, _COL_TEXT, s, cx0, cy0, cx1, cy1)

    def render(
        mut self,
        mut ui: UiDrawList,
        width: Int,
        height: Int,
        font_slot: Int = -1,
        font: SdfFont = SdfFont(),
    ):
        self.canvas_w = max(0, width)
        self.canvas_h = max(0, height)
        if not self.visible or width <= 0 or height <= 0 or self.panel_width() <= 0 or self.panel_height() <= 0:
            return
        self._clamp_scroll()
        var s = self.text_scale()
        var px = self.panel_x()
        var py = self.panel_y()
        var pw = self.panel_width()
        var ph = self.panel_height()
        var pad = self._pad()
        var rh = self.row_height()

        if self._has_bounds:
            var b = self._anchor_bounds()
            ui.push_clip(b[0], b[1], b[2], b[3])
        ui.add_rect(
            Float32(px - 1),
            Float32(py - 1),
            Float32(pw + 2),
            Float32(ph + 2),
            _argb(_COL_PANEL, 224),
            Float32(10 * s),
            Float32(1.0),
            _argb(_COL_LINE, 200),
        )
        ui.push_clip(px, py, px + pw, py + ph)

        var rows = self._rows_on_screen()
        var groups = self._groups()
        for r in range(len(rows)):
            var row = rows[r]
            var y = row.y
            if row.kind == _ROW_TITLE:
                _draw_ui_text(ui, Float32(px + pad), y, rh, "TWEAKS", _COL_TEXT, s, font_slot, font)
                var ab = self.ab_label()
                if ab.byte_length() > 0:
                    var bx = Float32(px + pad) + max(
                        Float32(7 * 6 * s),
                        _measure_ui_text(s, "TWEAKS ", font_slot, font),
                    )
                    var badge_w = max(
                        Float32(3 * 6 * s),
                        _measure_ui_text(s, ab, font_slot, font) + Float32(12 * s),
                    )
                    ui.add_rect(bx, Float32(y + 2 * s), badge_w, Float32(rh - 4 * s), _argb(_COL_ACCENT), Float32(3 * s))
                    var ab_w = _measure_ui_text(s, ab, font_slot, font)
                    _draw_ui_text(
                        ui,
                        bx + (badge_w - ab_w) * Float32(0.5),
                        y,
                        rh,
                        ab,
                        _COL_ACCENT_TEXT,
                        s,
                        font_slot,
                        font,
                    )
                var buttons = self._title_buttons()
                for b in range(len(buttons)):
                    var id = buttons[b][0]
                    var bx = buttons[b][1]
                    var bw = buttons[b][2]
                    var hot = id == self.hot_button
                    var bg = _COL_BUTTON_HOT if hot else _COL_BUTTON
                    var fg = _COL_TEXT if hot else _COL_LABEL
                    if id == _BTN_AB and self.ab_mode != _AB_OFF:
                        bg = _COL_ACCENT
                        fg = _COL_ACCENT_TEXT
                    ui.add_rect(Float32(bx), Float32(y + 2 * s), Float32(bw), Float32(rh - 4 * s), _argb(bg), Float32(4 * s))
                    var label = String("x") if id == _BTN_CLOSE else (String("reset") if id == _BTN_RESET else (String("save") if id == _BTN_SAVE else String("a/b")))
                    var lw = _measure_ui_text(s, label, font_slot, font)
                    _draw_ui_text(
                        ui,
                        Float32(bx) + (Float32(bw) - lw) * Float32(0.5),
                        y,
                        rh,
                        label,
                        fg,
                        s,
                        font_slot,
                        font,
                    )
            elif row.kind == _ROW_STATUS:
                var changed = self.changed_count()
                var line = self.status
                _draw_ui_text(ui, Float32(px + pad), y, rh, _clip(line, 32), self.status_color, s, font_slot, font)
                if changed > 0:
                    var tag = String(changed) + " changed"
                    var tag_x = Float32(px + pw - pad) - _measure_ui_text(s, tag, font_slot, font)
                    _draw_ui_text(ui, tag_x, y, rh, tag, _COL_ACCENT, s, font_slot, font)
                var div_w = pw - 2 * pad
                if div_w > 0:
                    ui.add_rect(
                        Float32(px + pad),
                        Float32(y + rh + pad // 2 - 1),
                        Float32(div_w),
                        Float32(1),
                        _argb(_COL_LINE),
                    )
            elif row.kind == _ROW_GROUP:
                var g = groups[row.index] if row.index >= 0 and row.index < len(groups) else String()
                var mark = String("+ ") if self.is_collapsed(g) else String("- ")
                _draw_ui_text(ui, Float32(px + pad), y, rh, mark + g, _COL_DIM, s, font_slot, font)
            else:
                self._draw_tweak_ui(ui, row.index, y, font_slot, font)

        var content = self._content_height()
        var room = self._visible_content()
        if content > room and room > 0:
            var top = self._content_top()
            var bar_h = max(8 * s, room * room // content)
            var bar_y = top + (room - bar_h) * self.scroll // max(1, content - room)
            ui.add_rect(
                Float32(px + pw - 4 * s),
                Float32(bar_y),
                Float32(2 * s),
                Float32(bar_h),
                _argb(_COL_DIM, 160),
                Float32(s),
            )

        ui.pop_clip()
        if self._has_bounds:
            ui.pop_clip()

    def _draw_tweak_ui(
        self,
        mut ui: UiDrawList,
        index: Int,
        y: Int,
        font_slot: Int,
        font: SdfFont,
    ):
        if index < 0 or index >= len(self.tweaks):
            return
        ref t = self.tweaks[index]
        var s = self.text_scale()
        var px = self.panel_x()
        var pad = self._pad()
        var rh = self.row_height()
        var hot = index == self.hot_row or index == self.dragging
        var row_w = self.panel_width() - pad
        if hot and row_w > 0:
            ui.add_rect(
                Float32(px + pad // 2),
                Float32(y),
                Float32(row_w),
                Float32(rh),
                _argb(0xFFFFFF, 14),
                Float32(4 * s),
            )
        var label_x = px + pad + 2 * 6 * s
        if t.kind != TWEAK_ACTION and t.value != t.default:
            ui.add_rect(
                Float32(px + pad + 3 * s),
                Float32(y + rh // 2 - 2 * s),
                Float32(4 * s),
                Float32(4 * s),
                _argb(_COL_ACCENT),
                Float32(2 * s),
            )
        var cx = self._control_x()
        var cw = self._control_w()
        if t.kind == TWEAK_ACTION:
            var btn_w = cx + cw - label_x + 2 * s
            if btn_w > 0:
                ui.add_rect(
                    Float32(label_x - 2 * s),
                    Float32(y + 2 * s),
                    Float32(btn_w),
                    Float32(rh - 4 * s),
                    _argb(_COL_BUTTON_HOT if hot else _COL_BUTTON),
                    Float32(4 * s),
                )
            _draw_ui_text(ui, Float32(label_x + 4 * s), y, rh, "> " + _clip(t.label(), 36), _COL_TEXT, s, font_slot, font)
            return
        _draw_ui_text(ui, Float32(label_x), y, rh, _clip(t.label(), 15), _COL_LABEL, s, font_slot, font)
        if t.kind == TWEAK_TOGGLE:
            var tw = 14 * s
            var th = 8 * s
            var tx = cx + cw - tw
            var ty = y + (rh - th) // 2
            var on = t.value != 0
            ui.add_rect(
                Float32(tx),
                Float32(ty),
                Float32(tw),
                Float32(th),
                _argb(_COL_ACCENT if on else _COL_TRACK),
                Float32(th // 2),
            )
            var knob = th - 2 * s
            var kx = (tx + tw - knob - s) if on else (tx + s)
            ui.add_rect(Float32(kx), Float32(ty + s), Float32(knob), Float32(knob), _argb(_COL_KNOB), Float32(knob // 2))
            return
        if t.kind == TWEAK_CHOICE:
            if cw > 0:
                ui.add_rect(
                    Float32(cx),
                    Float32(y + 2 * s),
                    Float32(cw),
                    Float32(rh - 4 * s),
                    _argb(_COL_BUTTON_HOT if hot else _COL_BUTTON),
                    Float32(4 * s),
                )
            _draw_ui_text(ui, Float32(cx + 3 * s), y, rh, "<", _COL_DIM, s, font_slot, font)
            var gt_x = Float32(cx + cw) - _measure_ui_text(s, ">", font_slot, font) - Float32(3 * s)
            _draw_ui_text(ui, gt_x, y, rh, ">", _COL_DIM, s, font_slot, font)
            var max_chars = max(1, (cw // max(1, 6 * s)) - 4)
            var shown = _clip(t.shown_value(), max_chars)
            var shown_w = _measure_ui_text(s, shown, font_slot, font)
            _draw_ui_text(
                ui,
                Float32(cx) + (Float32(cw) - shown_w) * Float32(0.5),
                y,
                rh,
                shown,
                _COL_TEXT,
                s,
                font_slot,
                font,
            )
            return
        var track = self._slider_track()
        var tx = track[0]
        var tw = max(1, track[1] - 6 * s)
        var ty = y + rh // 2 - s
        var span = t.max_value - t.min_value
        var f = (t.value - t.min_value) / span if span > 0 else Float32(0)
        var fill = Int(Float32(tw) * max(Float32(0), min(Float32(1), f)))
        ui.add_rect(Float32(tx), Float32(ty), Float32(tw), Float32(2 * s), _argb(_COL_TRACK), Float32(s))
        if fill > 0:
            ui.add_rect(Float32(tx), Float32(ty), Float32(fill), Float32(2 * s), _argb(_COL_ACCENT), Float32(s))
        var knob = 7 * s
        ui.add_rect(
            Float32(tx + fill - knob // 2),
            Float32(y + (rh - knob) // 2),
            Float32(knob),
            Float32(knob),
            _argb(_COL_KNOB),
            Float32(knob // 2),
        )
        var shown = t.shown_value()
        var val_x = Float32(cx + cw) - _measure_ui_text(s, shown, font_slot, font)
        _draw_ui_text(ui, val_x, y, rh, shown, _COL_TEXT, s, font_slot, font)


@always_inline
def _ui_font_size(scale: Int) -> Float32:
    return Float32(10 * max(1, scale))


@always_inline
def _ui_text_baseline(row_y: Int, rh: Int, scale: Int, font: SdfFont) -> Float32:
    var fs = _ui_font_size(scale)
    var cap_px = (
        font.cap_height * (fs / font.bake_px)
        if (font.cap_height > Float32(0.0) and font.bake_px > Float32(0.0))
        else fs * Float32(0.72)
    )
    return Float32(row_y) + (Float32(rh) + cap_px) * Float32(0.5)


def _measure_ui_text(scale: Int, text: String, font_slot: Int, font: SdfFont) -> Float32:
    var s = max(1, scale)
    if font_slot >= 0 and font.valid:
        return font.measure(text, _ui_font_size(s))
    return Float32(text.byte_length() * 6 * s)


def _draw_ui_text(
    mut ui: UiDrawList,
    x: Float32,
    row_y: Int,
    rh: Int,
    text: String,
    rgb: UInt32,
    scale: Int,
    font_slot: Int,
    font: SdfFont,
):
    if scale <= 0 or text.byte_length() == 0:
        return
    var rgba = _argb(rgb, 255)
    if font_slot >= 0 and font.valid:
        ui.add_text(font_slot, font, text, x, _ui_text_baseline(row_y, rh, scale, font), _ui_font_size(scale), rgba)
        return
    var text_dy = (rh - 7 * scale) // 2
    var top_y = row_y + text_dy
    var pen_x = Int(x + Float32(0.5))
    var bytes = text.as_bytes()
    for i in range(len(bytes)):
        var code = Int(bytes[i])
        if code == 32:
            pen_x += 6 * scale
            continue
        var glyph = bitmap_glyph(code)
        for row in range(7):
            var row_bits = Int((glyph >> UInt64(row * 5)) & 0x1F)
            var col = 0
            while col < 5:
                if ((row_bits >> col) & 1) == 0:
                    col += 1
                    continue
                var run_start = col
                col += 1
                while col < 5 and ((row_bits >> col) & 1) != 0:
                    col += 1
                ui.add_rect(
                    Float32(pen_x + run_start * scale),
                    Float32(top_y + row * scale),
                    Float32((col - run_start) * scale),
                    Float32(scale),
                    rgba,
                )
        pen_x += 6 * scale


def _clip(text: String, chars: Int) -> String:
    if chars <= 0:
        return String()
    var b = text.as_bytes()
    var n = len(b)
    if n == 0:
        return String()
    var cp_count = 0
    var i = 0
    while i < n:
        if (Int(b[i]) & 0xC0) != 0x80:
            cp_count += 1
        i += 1
    if cp_count <= chars:
        return text
    var keep = chars if chars <= 2 else chars - 2
    var seen = 0
    var cut = 0
    while cut < n:
        if (Int(b[cut]) & 0xC0) != 0x80:
            if seen == keep:
                break
            seen += 1
        cut += 1
    var prefix = String(text[byte=0:cut])
    if chars <= 2:
        return prefix^
    return prefix + ".."
