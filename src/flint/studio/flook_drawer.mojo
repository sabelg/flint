"""Docked `.flook` Lookdev Library Drawer & Interactive Before/After Split-Wipe Curtain
(`flint.studio.flook_drawer`).

Provides `PANEL_FLOOK_DRAWER` (`"Lookdev"`) in Studio's `WORKSPACE_LOOKDEV` & `WORKSPACE_EDIT`:
  - 5 built-in portable `<4 KB` `.flook` Lookdev 2.0 preset cards (`Studio Neutral`,
    `Spider-Verse Halftone`, `Arcane Painterly`, `Ghibli Watercolor`, `Moebius Ink`).
  - Interactive Before/After split-wipe curtain slider (`wipe_x_norm` in `0.0..1.0`) plus live
    viewport overlay (`draw_flook_viewport_wipe_overlay`) draggable directly across the 3D scene.
  - Direct manipulation sliders synced live to `FlookLookdevProfile` (`ink_thickness_px`,
    `ink_strength`, `kuwahara_radius_px`, `object_hatch_scale`, `shadow_tint_strength`,
    `exposure_bias`) and 1-click Save/Load `.flook` file actions.
"""
from std.collections import List
from std.math import abs, isfinite, max, min
from flint.app.engine_app import Resource
from flint.assets.json_write import json_quote
from flint.core.math import Vec3
from flint.render.font import SdfFont
from flint.render.sketch_effects import (
    STYLIZED_FX_CHROMATIC_SHADOW,
    STYLIZED_FX_OBJECT_ANCHORED_HATCH,
    FlookLookdevProfile,
    StylizedLookdevConfig,
)
from flint.ui.context import UiContext
from flint.ui.draw_list import UI_FLAG_BORDER, UI_FLAG_TOP_BEVEL, UiDrawList
from flint.ui.flexbox_dock import RectF
from flint.ui.theme import StudioTheme, rgba8, rgba8_with_alpha

comptime FLOOK_ACT_NONE: Int = 0
comptime FLOOK_ACT_APPLY_PROFILE: Int = 1
comptime FLOOK_ACT_SAVE_FILE: Int = 2
comptime FLOOK_ACT_LOAD_FILE: Int = 3
comptime FLOOK_ACT_WIPE_CHANGED: Int = 4

comptime FLOOK_PRESET_NEUTRAL: Int = 0
comptime FLOOK_PRESET_SPIDERVERSE: Int = 1
comptime FLOOK_PRESET_ARCANE: Int = 2
comptime FLOOK_PRESET_GHIBLI: Int = 3
comptime FLOOK_PRESET_MOEBIUS: Int = 4
comptime FLOOK_PRESET_COUNT: Int = 5


def _fk_fmt_2dp(v: Float32) -> String:
    var c = v if isfinite(v) else Float32(0.0)
    var neg = c < Float32(0.0)
    var av = -c if neg else c
    var scaled = Int(av * Float32(100.0) + Float32(0.5))
    var frac = scaled % 100
    var fs = ("0" + String(frac)) if frac < 10 else String(frac)
    return ("-" if neg else "") + String(scaled // 100) + "." + fs


def _fk_draw_text(
    mut dl: UiDrawList,
    font_slot: Int,
    font: SdfFont,
    text: String,
    x: Float32,
    y: Float32,
    size_px: Float32,
    color: UInt32,
):
    if text.byte_length() == 0:
        return
    if font.valid:
        dl.add_text(font_slot, font, text, x, y + size_px * Float32(0.82), size_px, color)
    else:
        dl.add_rect(
            x,
            y + size_px * Float32(0.22),
            Float32(text.byte_length()) * size_px * Float32(0.50),
            size_px * Float32(0.56),
            rgba8_with_alpha(color, 110),
            Float32(1.5),
        )


def _fk_hit(mx: Float32, my: Float32, x: Float32, y: Float32, w: Float32, h: Float32) -> Bool:
    return mx >= x and mx <= x + w and my >= y and my <= y + h


def build_flook_preset(preset_idx: Int) -> FlookLookdevProfile:
    """Constructs one of the 5 canonical `.flook` Lookdev 2.0 library presets."""
    if preset_idx == FLOOK_PRESET_SPIDERVERSE:
        return FlookLookdevProfile.preset_spiderverse_halftone()
    if preset_idx == FLOOK_PRESET_ARCANE:
        return FlookLookdevProfile.preset_arcane_painterly()
    if preset_idx == FLOOK_PRESET_GHIBLI:
        var p = FlookLookdevProfile("ghibli_watercolor")
        p.tonemapper = String("agx")
        p.config = StylizedLookdevConfig.preset_ghibli_watercolor()
        p.config.enable(STYLIZED_FX_CHROMATIC_SHADOW)
        p.shadow_tint = Vec3(0.54, 0.68, 0.90)
        p.shadow_tint_strength = Float32(0.35)
        return p^
    if preset_idx == FLOOK_PRESET_MOEBIUS:
        var p = FlookLookdevProfile("moebius_ink")
        p.tonemapper = String("agx")
        p.config = StylizedLookdevConfig.preset_moebius_ink()
        p.config.enable(STYLIZED_FX_OBJECT_ANCHORED_HATCH)
        p.object_hatch_scale = Float32(18.0)
        return p^
    var neu = FlookLookdevProfile("studio_neutral")
    neu.tonemapper = String("agx")
    neu.config = StylizedLookdevConfig()
    return neu^


def flook_preset_label(preset_idx: Int) -> String:
    if preset_idx == FLOOK_PRESET_SPIDERVERSE: return "Spider-Verse"
    if preset_idx == FLOOK_PRESET_ARCANE: return "Arcane"
    if preset_idx == FLOOK_PRESET_GHIBLI: return "Ghibli"
    if preset_idx == FLOOK_PRESET_MOEBIUS: return "Moebius"
    return "Neutral"


def flook_preset_swatch(preset_idx: Int) -> UInt32:
    if preset_idx == FLOOK_PRESET_SPIDERVERSE: return rgba8(232, 74, 138, 255)
    if preset_idx == FLOOK_PRESET_ARCANE: return rgba8(88, 152, 224, 255)
    if preset_idx == FLOOK_PRESET_GHIBLI: return rgba8(104, 192, 138, 255)
    if preset_idx == FLOOK_PRESET_MOEBIUS: return rgba8(232, 198, 120, 255)
    return rgba8(146, 156, 174, 255)


struct FlookDrawerAction(Copyable, Movable):
    """Typed interaction emitted by `draw_flook_drawer`."""
    var kind: Int
    var preset_idx: Int
    var file_path: String

    def __init__(out self, kind: Int = FLOOK_ACT_NONE, preset_idx: Int = -1, file_path: String = ""):
        self.kind = kind
        self.preset_idx = preset_idx
        self.file_path = file_path


struct FlookDrawerState(Copyable, Movable, Resource):
    """Live ECS resource backing docked `PANEL_FLOOK_DRAWER` & Viewport A/B Wipe Curtain."""
    comptime RESOURCE_ID: UInt64 = UInt64(0x464C545F464C4F4B)

    var active_preset: Int
    var profile: FlookLookdevProfile
    var before_profile: FlookLookdevProfile
    var wipe_enabled: Bool
    var wipe_x_norm: Float32  # 0.0..1.0 split curtain position
    var wipe_dragging: Bool
    var save_path: String
    var last_io_message: String
    var apply_count: Int

    def __init__(out self):
        self.active_preset = FLOOK_PRESET_NEUTRAL
        self.profile = build_flook_preset(FLOOK_PRESET_NEUTRAL)
        self.before_profile = build_flook_preset(FLOOK_PRESET_NEUTRAL)
        self.wipe_enabled = False
        self.wipe_x_norm = Float32(0.5)
        self.wipe_dragging = False
        self.save_path = String("build/studio_lookdev.flook")
        self.last_io_message = String("")
        self.apply_count = 0

    def set_wipe(mut self, enabled: Bool, x_norm: Float32 = -1.0):
        self.wipe_enabled = enabled
        if x_norm >= Float32(0.0) and isfinite(x_norm):
            self.wipe_x_norm = max(Float32(0.0), min(Float32(1.0), x_norm))

    def active_split_x_norm(self) -> Float32:
        """Returns normalized viewport split curtain X in `[0, 1]` when A/B wipe is active, else `-1`."""
        if not self.wipe_enabled:
            return Float32(-1.0)
        return max(Float32(0.0), min(Float32(1.0), self.wipe_x_norm))

    def describe_ab_delta(self) -> String:
        """Summarizes real lookdev parameter deltas between `before_profile` (A) and `profile` (B)."""
        var out = String()
        if self.profile.tonemapper != self.before_profile.tonemapper:
            out += "TM:" + self.before_profile.tonemapper + "->" + self.profile.tonemapper
        if self.profile.config.flags != self.before_profile.config.flags:
            if out.byte_length() > 0:
                out += " | "
            out += "FX:0x" + String(Int(self.profile.config.flags))
        if abs(self.profile.shadow_tint_strength - self.before_profile.shadow_tint_strength) > Float32(1.0e-3):
            if out.byte_length() > 0:
                out += " | "
            out += "Tint:" + String(Int(self.profile.shadow_tint_strength * Float32(100.0))) + "%"
        if out.byte_length() == 0:
            return "No delta"
        return out^

    def select_preset(mut self, preset_idx: Int):
        var idx = max(0, min(FLOOK_PRESET_COUNT - 1, preset_idx))
        self.active_preset = idx
        self.profile = build_flook_preset(idx)
        self.apply_count += 1

    def save_to_file(mut self, path: String) -> Bool:
        var target = path if path.byte_length() > 0 else self.save_path
        try:
            self.profile.save_flook(target)
            self.save_path = target
            self.last_io_message = "Saved " + target
            return True
        except e:
            self.last_io_message = "Save failed: " + String(e)
            return False

    def load_from_file(mut self, path: String) -> Bool:
        var target = path if path.byte_length() > 0 else self.save_path
        try:
            self.profile = FlookLookdevProfile.load_flook(target)
            self.save_path = target
            self.apply_count += 1
            self.last_io_message = "Loaded " + self.profile.name
            return True
        except e:
            self.last_io_message = "Load failed: " + String(e)
            return False

    def to_json(self) -> String:
        return (
            '{"active_preset":' + String(self.active_preset)
            + ',"profile_name":' + json_quote(self.profile.name)
            + ',"before_name":' + json_quote(self.before_profile.name)
            + ',"wipe_enabled":' + ("true" if self.wipe_enabled else "false")
            + ',"wipe_x_norm":' + _fk_fmt_2dp(self.wipe_x_norm)
            + ',"apply_count":' + String(self.apply_count)
            + ',"save_path":' + json_quote(self.save_path)
            + ',"flook":' + self.profile.to_flook_json()
            + "}"
        )


def _draw_flook_slider(
    mut dl: UiDrawList,
    font_slot: Int,
    font: SdfFont,
    theme: StudioTheme,
    label: String,
    mut val: Float32,
    lo: Float32,
    hi: Float32,
    x: Float32,
    y: Float32,
    w: Float32,
    mx: Float32,
    my: Float32,
    down: Bool,
) -> Bool:
    var row_h = Float32(20.0)
    var lbl_w = Float32(94.0)
    var val_w = Float32(40.0)
    var tr_x = x + lbl_w
    var tr_w = max(Float32(40.0), w - lbl_w - val_w - Float32(6.0))
    var tr_y = y + Float32(5.0)
    var tr_h = Float32(10.0)

    _fk_draw_text(dl, font_slot, font, label, x, y + Float32(3.0), Float32(10.0), theme.text_secondary)
    dl.add_rect(tr_x, tr_y, tr_w, tr_h, theme.l0_canvas, Float32(3.0), Float32(1.0), theme.border_subtle)
    var span = max(Float32(1.0e-5), hi - lo)
    var u = max(Float32(0.0), min(Float32(1.0), (val - lo) / span))
    dl.add_rect(tr_x + Float32(1.0), tr_y + Float32(1.0), max(Float32(2.0), (tr_w - Float32(2.0)) * u), tr_h - Float32(2.0), theme.accent_primary, Float32(2.0))
    _fk_draw_text(dl, font_slot, font, _fk_fmt_2dp(val), tr_x + tr_w + Float32(6.0), y + Float32(3.0), Float32(9.5), theme.text_primary)

    if down and _fk_hit(mx, my, tr_x, y, tr_w, row_h):
        var nu = max(Float32(0.0), min(Float32(1.0), (mx - tr_x) / max(Float32(1.0), tr_w)))
        val = lo + nu * span
        return True
    return False


@no_inline
def draw_flook_drawer(
    mut ui: UiContext,
    mut state: FlookDrawerState,
    rect: RectF,
    theme: StudioTheme,
) -> FlookDrawerAction:
    """Renders the docked `.flook` Lookdev Library Drawer with A/B Split-Wipe slider & 1-click I/O."""
    var act = FlookDrawerAction(FLOOK_ACT_NONE)
    if rect.w < Float32(40.0) or rect.h < Float32(40.0):
        return act^

    ref dl = ui.draw_list
    var font_slot = ui.font_slot
    var mx = ui.mouse_x
    var my = ui.mouse_y
    var click = ui.mouse_pressed_l and (not ui._blocked_by_modal())
    var down = ui.mouse_down_l and (not ui._blocked_by_modal())

    var pad = Float32(8.0)
    var x0 = rect.x + pad
    var y = rect.y + pad
    var w = max(Float32(120.0), rect.w - pad * Float32(2.0))

    # Header: title + A/B Wipe toggle pill
    _fk_draw_text(dl, font_slot, ui.font, ".flook Lookdev 2.0", x0, y + Float32(3.0), Float32(11.5), theme.text_primary)
    var wb_w = Float32(84.0)
    var wb_x = x0 + w - wb_w
    var wb_hov = _fk_hit(mx, my, wb_x, y, wb_w, Float32(20.0))
    dl.add_rect_styled(
        wb_x, y, wb_w, Float32(20.0),
        theme.accent_primary if state.wipe_enabled else (theme.l3_hover if wb_hov else theme.l2_card),
        theme.accent_primary if state.wipe_enabled else theme.border_subtle,
        Float32(4.0), Float32(1.0), Float32(1.0), UI_FLAG_BORDER,
    )
    _fk_draw_text(
        dl, font_slot, ui.font,
        "A/B Wipe ON" if state.wipe_enabled else "A/B Wipe",
        wb_x + Float32(8.0), y + Float32(4.0), Float32(9.5),
        theme.text_on_accent if state.wipe_enabled else theme.text_secondary,
    )
    if click and wb_hov:
        state.wipe_enabled = not state.wipe_enabled
        act.kind = FLOOK_ACT_WIPE_CHANGED
    y += Float32(26.0)

    # Interactive Before/After split-wipe curtain slider (`0.0..1.0`)
    if _draw_flook_slider(
        dl, font_slot, ui.font, theme, "Split Curtain", state.wipe_x_norm,
        Float32(0.0), Float32(1.0), x0, y, w, mx, my, down,
    ):
        state.wipe_enabled = True
        act.kind = FLOOK_ACT_WIPE_CHANGED
    y += Float32(24.0)

    # Visual preset gallery cards
    var card_gap = Float32(5.0)
    var card_w = max(Float32(42.0), (w - card_gap * Float32(FLOOK_PRESET_COUNT - 1)) / Float32(FLOOK_PRESET_COUNT))
    var card_h = Float32(34.0)
    for pi in range(FLOOK_PRESET_COUNT):
        var cx = x0 + Float32(pi) * (card_w + card_gap)
        var sel = state.active_preset == pi
        var hov = _fk_hit(mx, my, cx, y, card_w, card_h)
        dl.add_rect_styled(
            cx, y, card_w, card_h,
            theme.accent_soft if sel else (theme.l3_hover if hov else theme.l2_card),
            theme.accent_primary if sel else theme.border_subtle,
            Float32(4.0), Float32(1.0), Float32(1.0), UI_FLAG_BORDER | UI_FLAG_TOP_BEVEL,
        )
        dl.add_rect(cx + Float32(4.0), y + Float32(4.0), card_w - Float32(8.0), Float32(6.0), flook_preset_swatch(pi), Float32(2.0))
        _fk_draw_text(dl, font_slot, ui.font, flook_preset_label(pi), cx + Float32(4.0), y + Float32(16.0), Float32(9.0), theme.text_primary)
        if click and hov:
            state.select_preset(pi)
            act.kind = FLOOK_ACT_APPLY_PROFILE
            act.preset_idx = pi
    y += card_h + Float32(8.0)

    # Direct manipulation sliders
    var changed = False
    if _draw_flook_slider(dl, font_slot, ui.font, theme, "Ink Width px", state.profile.config.ink_thickness_px, Float32(0.0), Float32(4.0), x0, y, w, mx, my, down):
        changed = True
    y += Float32(22.0)
    if _draw_flook_slider(dl, font_slot, ui.font, theme, "Ink Strength", state.profile.config.ink_strength, Float32(0.0), Float32(1.0), x0, y, w, mx, my, down):
        changed = True
    y += Float32(22.0)
    if _draw_flook_slider(dl, font_slot, ui.font, theme, "Hatch Scale", state.profile.object_hatch_scale, Float32(2.0), Float32(32.0), x0, y, w, mx, my, down):
        changed = True
    y += Float32(22.0)
    if _draw_flook_slider(dl, font_slot, ui.font, theme, "Shadow Tint", state.profile.shadow_tint_strength, Float32(0.0), Float32(1.0), x0, y, w, mx, my, down):
        changed = True
    y += Float32(22.0)
    if _draw_flook_slider(dl, font_slot, ui.font, theme, "Exposure Bias", state.profile.exposure_bias, Float32(-2.0), Float32(2.0), x0, y, w, mx, my, down):
        changed = True
    y += Float32(26.0)
    if changed and act.kind == FLOOK_ACT_NONE:
        state.apply_count += 1
        act.kind = FLOOK_ACT_APPLY_PROFILE

    # 1-Click Save / Load / Apply `.flook` buttons
    var btn_w = max(Float32(58.0), (w - Float32(8.0)) / Float32(3.0))
    var b_h = Float32(22.0)
    var b1_hov = _fk_hit(mx, my, x0, y, btn_w, b_h)
    dl.add_rect_styled(x0, y, btn_w, b_h, theme.accent_soft if b1_hov else theme.l2_card, theme.accent_primary, Float32(4.0), Float32(1.0), Float32(1.0), UI_FLAG_BORDER)
    _fk_draw_text(dl, font_slot, ui.font, "Apply", x0 + Float32(12.0), y + Float32(5.0), Float32(10.0), theme.accent_primary)
    if click and b1_hov:
        state.apply_count += 1
        act.kind = FLOOK_ACT_APPLY_PROFILE

    var b2_x = x0 + btn_w + Float32(4.0)
    var b2_hov = _fk_hit(mx, my, b2_x, y, btn_w, b_h)
    dl.add_rect_styled(b2_x, y, btn_w, b_h, theme.l3_hover if b2_hov else theme.l2_card, theme.border_subtle, Float32(4.0), Float32(1.0), Float32(1.0), UI_FLAG_BORDER)
    _fk_draw_text(dl, font_slot, ui.font, "Save .flook", b2_x + Float32(6.0), y + Float32(5.0), Float32(10.0), theme.text_primary)
    if click and b2_hov:
        act.kind = FLOOK_ACT_SAVE_FILE
        act.file_path = state.save_path

    var b3_x = b2_x + btn_w + Float32(4.0)
    var b3_hov = _fk_hit(mx, my, b3_x, y, btn_w, b_h)
    dl.add_rect_styled(b3_x, y, btn_w, b_h, theme.l3_hover if b3_hov else theme.l2_card, theme.border_subtle, Float32(4.0), Float32(1.0), Float32(1.0), UI_FLAG_BORDER)
    _fk_draw_text(dl, font_slot, ui.font, "Load .flook", b3_x + Float32(6.0), y + Float32(5.0), Float32(10.0), theme.text_primary)
    if click and b3_hov:
        act.kind = FLOOK_ACT_LOAD_FILE
        act.file_path = state.save_path

    if state.last_io_message.byte_length() > 0 and y + Float32(34.0) < rect.bottom():
        _fk_draw_text(dl, font_slot, ui.font, state.last_io_message, x0, y + Float32(26.0), Float32(9.5), theme.text_muted)

    return act^


@no_inline
def draw_flook_viewport_wipe_overlay(
    mut dl: UiDrawList,
    font_slot: Int,
    font: SdfFont,
    theme: StudioTheme,
    vp: RectF,
    mut state: FlookDrawerState,
    mx: Float32,
    my: Float32,
    mouse_pressed: Bool,
    mouse_down: Bool,
) -> Bool:
    """Renders & handles the draggable vertical Before/After A/B wipe curtain directly over the 3D viewport."""
    if not state.wipe_enabled or vp.w < Float32(60.0) or vp.h < Float32(60.0):
        state.wipe_dragging = False
        return False

    var split_x = vp.x + max(Float32(0.0), min(Float32(1.0), state.wipe_x_norm)) * vp.w
    var handle_hit = _fk_hit(mx, my, split_x - Float32(12.0), vp.y, Float32(24.0), vp.h)
    if mouse_pressed and handle_hit:
        state.wipe_dragging = True
    if not mouse_down:
        state.wipe_dragging = False
    var moved = False
    if state.wipe_dragging and mouse_down:
        state.wipe_x_norm = max(Float32(0.0), min(Float32(1.0), (mx - vp.x) / max(Float32(1.0), vp.w)))
        split_x = vp.x + state.wipe_x_norm * vp.w
        moved = True

    # Crisp A/B split curtain bounds + live profile delta badge (no fake tinted overlay wash!)
    var right_w = max(Float32(0.0), vp.right() - split_x)
    if right_w > Float32(2.0):
        dl.add_rect(split_x, vp.y, right_w, Float32(2.0), rgba8_with_alpha(theme.accent_primary, 180))
        dl.add_rect(split_x, vp.bottom() - Float32(2.0), right_w, Float32(2.0), rgba8_with_alpha(theme.accent_primary, 180))

    # Glowing vertical curtain divider + central circular grip handle
    dl.add_rect(split_x - Float32(1.5), vp.y, Float32(3.0), vp.h, theme.accent_primary)
    var cy = vp.y + vp.h * Float32(0.5)
    dl.add_circle(split_x, cy, Float32(12.0), rgba8_with_alpha(theme.accent_primary, 65))
    dl.add_circle(split_x, cy, Float32(8.0), theme.l2_card, Float32(2.0), theme.accent_primary)

    # Floating A / B pill labels + live delta readout
    var lbl_y = vp.y + Float32(42.0)
    if split_x - vp.x > Float32(96.0):
        dl.add_rect(vp.x + Float32(10.0), lbl_y, Float32(86.0), Float32(20.0), rgba8_with_alpha(theme.l0_canvas, 210), Float32(4.0), Float32(1.0), theme.border_subtle)
        _fk_draw_text(dl, font_slot, font, "A: " + state.before_profile.name, vp.x + Float32(16.0), lbl_y + Float32(4.0), Float32(9.5), theme.text_secondary)
    if right_w > Float32(100.0):
        dl.add_rect(split_x + Float32(10.0), lbl_y, Float32(118.0), Float32(20.0), rgba8_with_alpha(theme.l0_canvas, 210), Float32(4.0), Float32(1.0), theme.accent_primary)
        _fk_draw_text(dl, font_slot, font, "B: " + state.profile.name, split_x + Float32(16.0), lbl_y + Float32(4.0), Float32(9.5), theme.accent_primary)
        var delta_s = state.describe_ab_delta()
        if right_w > Float32(150.0):
            dl.add_rect(split_x + Float32(10.0), lbl_y + Float32(24.0), Float32(140.0), Float32(18.0), rgba8_with_alpha(theme.l0_canvas, 195), Float32(4.0), Float32(1.0), theme.border_subtle)
            _fk_draw_text(dl, font_slot, font, delta_s, split_x + Float32(16.0), lbl_y + Float32(28.0), Float32(8.5), theme.text_muted)

    return moved
