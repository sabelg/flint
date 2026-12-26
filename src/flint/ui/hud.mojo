"""Flint v6 Accessible, Localized Gameplay HUD Overlay Helpers (`flint.ui.hud`).

Provides AAA minimal frosted-glass screen-space HUD primitives (`game_hud`, `hud_bar`,
`hud_subtitles`) that emit directly into `UiContext.draw_list` and work safely both inside
and outside an active `UiContext.begin_frame` / `end_frame` scope.

Supports:
  - `HudAccessibilityConfig`: `text_scale`, `hud_scale`, `high_contrast`, and colorblind-safe
    palettes (`COLORBLIND_NONE`, `COLORBLIND_DEUTAN`, `COLORBLIND_PROTAN`, `COLORBLIND_TRITAN`).
  - `HudSubtitleQueue` & `hud_subtitles`: speaker-caption queue and scaled overlay.
  - Full `MessageCatalog` localization (`hud.hp`, `hud.score`, `hud.pause`, `hud.eject`)
    and locale-aware integer formatting via `ctx.catalog`.
"""
from std.collections import List
from std.math import abs, isfinite, max, min
from flint.assets.json import parse_json
from flint.core.cvars import CVarRegistry
from flint.input.input_map import InputMap
from flint.audio.speech import SPEECH_PRIO_HIGH, SPEECH_PRIO_NORMAL, SpeechQueue
from flint.text.catalog import format_locale_int
from flint.text.rich_text import (
    RichLayout,
    RichShapedLayout,
    RichSpan,
    SPAN_BUTTON,
    SPAN_TEXT,
    layout_rich,
    layout_rich_shaped,
    parse_rich,
    resolve_rich_button_prompt,
)
from flint.ui.button_glyphs import (
    ACTION_NONE,
    CTRL_SYM_NONE,
    PAD_LAYOUT_SONY,
    PAD_LAYOUT_SWITCH,
    PAD_LAYOUT_XBOX,
    ResolvedButtonGlyph,
    SHAPE_FACE,
    SHAPE_KEYCAP,
    action_id,
    controller_symbol_id,
    glyph_from_input_map,
    pad_badge_label,
    pad_button,
    resolve_button_glyph_from_input_map,
    resolve_pad_layout,
)
from flint.ui.context import UiContext
from flint.ui.draw_list import UI_FLAG_BORDER, UI_FLAG_TOP_BEVEL
from flint.ui.theme import rgba8, rgba8_with_alpha

comptime COLORBLIND_NONE: Int = 0
comptime COLORBLIND_DEUTAN: Int = 1
comptime COLORBLIND_PROTAN: Int = 2
comptime COLORBLIND_TRITAN: Int = 3


struct HudAccessibilityConfig(Copyable, ImplicitlyCopyable, Movable):
    """Player-facing HUD accessibility settings (scale, high contrast, colorblind palettes, subtitles, caption_size & screen_reader)."""
    var text_scale: Float32
    var hud_scale: Float32
    var high_contrast: Bool
    var colorblind_mode: Int
    var subtitles_enabled: Bool
    var caption_size: Int
    var screen_reader: Bool

    def __init__(
        out self,
        text_scale: Float32 = 1.0,
        hud_scale: Float32 = 1.0,
        high_contrast: Bool = False,
        colorblind_mode: Int = COLORBLIND_NONE,
        subtitles_enabled: Bool = True,
        caption_size: Int = 22,
        screen_reader: Bool = False,
    ):
        self.text_scale = max(Float32(0.75), min(Float32(2.0), text_scale)) if isfinite(text_scale) else Float32(1.0)
        self.hud_scale = max(Float32(0.75), min(Float32(1.75), hud_scale)) if isfinite(hud_scale) else Float32(1.0)
        self.high_contrast = high_contrast
        self.colorblind_mode = max(COLORBLIND_NONE, min(COLORBLIND_TRITAN, colorblind_mode))
        self.subtitles_enabled = subtitles_enabled
        self.caption_size = max(12, min(64, caption_size))
        self.screen_reader = screen_reader

    def effective_text_scale(self) -> Float32:
        var ts = max(Float32(0.75), min(Float32(2.0), self.text_scale)) if isfinite(self.text_scale) else Float32(1.0)
        var hs = max(Float32(0.75), min(Float32(1.75), self.hud_scale)) if isfinite(self.hud_scale) else Float32(1.0)
        return ts * hs

    def effective_hud_scale(self) -> Float32:
        return max(Float32(0.75), min(Float32(1.75), self.hud_scale)) if isfinite(self.hud_scale) else Float32(1.0)

    def effective_caption_px(self) -> Float32:
        """Computes subtitle font size in logical pixels honoring `caption_size`, `text_scale`, and `hud_scale`."""
        var cs = max(12, min(64, self.caption_size))
        var base_px = Float32(13.0) * (Float32(cs) / Float32(22.0))
        return max(Float32(9.0), min(Float32(72.0), base_px * self.effective_text_scale()))

    def accent_color(self, fallback_rgba: UInt32) -> UInt32:
        """Adapts an accent / speaker badge color for colorblind & high-contrast legibility."""
        if self.colorblind_mode == COLORBLIND_DEUTAN or self.colorblind_mode == COLORBLIND_PROTAN:
            return UInt32(0xFF56B4E9) if self.high_contrast else UInt32(0xFFE69F00)
        if self.colorblind_mode == COLORBLIND_TRITAN:
            return UInt32(0xFFCC79A7) if self.high_contrast else UInt32(0xFF009E73)
        if self.high_contrast:
            return UInt32(0xFFFFD866)
        return fallback_rgba

    @staticmethod
    def from_cvars(cvars: CVarRegistry) -> Self:
        """Builds a `HudAccessibilityConfig` directly from `ui.*` CVars (`ui.hud_scale`, `ui.high_contrast`,
        `ui.colorblind_mode`, `ui.subtitles`, `ui.caption_size`, `ui.text_scale`)."""
        var cfg = Self()
        var h_ts = cvars.find_handle("ui.text_scale")
        if h_ts.valid():
            var ts = cvars.get_float(h_ts)
            if isfinite(ts):
                cfg.text_scale = max(Float32(0.75), min(Float32(2.0), ts))
        var h_hs = cvars.find_handle("ui.hud_scale")
        if h_hs.valid():
            var hs = cvars.get_float(h_hs)
            if isfinite(hs):
                cfg.hud_scale = max(Float32(0.75), min(Float32(1.75), hs))
        var h_hc = cvars.find_handle("ui.high_contrast")
        if h_hc.valid():
            cfg.high_contrast = cvars.get_bool(h_hc)
        var h_cb = cvars.find_handle("ui.colorblind_mode")
        if h_cb.valid():
            cfg.colorblind_mode = max(COLORBLIND_NONE, min(COLORBLIND_TRITAN, cvars.get_int(h_cb)))
        var h_sub = cvars.find_handle("ui.subtitles")
        if h_sub.valid():
            cfg.subtitles_enabled = cvars.get_bool(h_sub)
        var h_cap = cvars.find_handle("ui.caption_size")
        if h_cap.valid():
            cfg.caption_size = max(12, min(64, cvars.get_int(h_cap)))
        var h_sr = cvars.find_handle("ui.screen_reader")
        if h_sr.valid():
            cfg.screen_reader = cvars.get_bool(h_sr)
        return cfg

    def hp_color(self, ratio: Float32) -> UInt32:
        """Returns colorblind-safe semantic HP color (high / mid / low) for the active palette."""
        if self.colorblind_mode == COLORBLIND_DEUTAN or self.colorblind_mode == COLORBLIND_PROTAN:
            # Okabe-Ito red-green colorblind-safe palette (Sky Blue -> Yellow -> Vermilion)
            if ratio <= Float32(0.25):
                return UInt32(0xFFD55E00)
            if ratio <= Float32(0.55):
                return UInt32(0xFFF0E442)
            return UInt32(0xFF56B4E9)
        if self.colorblind_mode == COLORBLIND_TRITAN:
            # Tritanopia-safe palette (Teal -> Magenta/Pink -> Vermilion)
            if ratio <= Float32(0.25):
                return UInt32(0xFFD55E00)
            if ratio <= Float32(0.55):
                return UInt32(0xFFCC79A7)
            return UInt32(0xFF009E73)
        # Default Flint Obsidian palette (Emerald -> Amber -> Crimson)
        if ratio <= Float32(0.25):
            return UInt32(0xFFF06A72)
        if ratio <= Float32(0.55):
            return UInt32(0xFFF5B74F)
        return UInt32(0xFF2DD4BF)

    def panel_bg(self) -> UInt32:
        return rgba8(6, 8, 12, 246) if self.high_contrast else rgba8(18, 22, 29, 204)

    def panel_border(self) -> UInt32:
        return rgba8(255, 255, 255, 220) if self.high_contrast else rgba8(255, 255, 255, 42)

    def text_primary(self) -> UInt32:
        return rgba8(255, 255, 255, 255) if self.high_contrast else rgba8(238, 242, 247, 255)

    def text_muted(self) -> UInt32:
        return rgba8(226, 232, 240, 255) if self.high_contrast else rgba8(132, 145, 163, 255)

    def to_json(self) -> String:
        """Serializes this accessibility profile to deterministic JSON for player preferences."""
        var ts = max(Float32(0.75), min(Float32(2.0), self.text_scale)) if isfinite(self.text_scale) else Float32(1.0)
        var hs = max(Float32(0.75), min(Float32(1.75), self.hud_scale)) if isfinite(self.hud_scale) else Float32(1.0)
        var cb = max(COLORBLIND_NONE, min(COLORBLIND_TRITAN, self.colorblind_mode))
        var cs = max(12, min(64, self.caption_size))
        return (
            "{\"text_scale\":" + _hud_fmt_f32(ts)
            + ",\"hud_scale\":" + _hud_fmt_f32(hs)
            + ",\"high_contrast\":" + ("true" if self.high_contrast else "false")
            + ",\"colorblind_mode\":" + String(cb)
            + ",\"subtitles_enabled\":" + ("true" if self.subtitles_enabled else "false")
            + ",\"caption_size\":" + String(cs)
            + ",\"screen_reader\":" + ("true" if self.screen_reader else "false")
            + "}"
        )

    @staticmethod
    def from_json(text: String) -> Self:
        """Parses a player accessibility profile from JSON (fails safely to clamped defaults on malformed input)."""
        var sb = text.as_bytes()
        var buf = List[UInt8](capacity=len(sb))
        for i in range(len(sb)):
            buf.append(sb[i])
        var doc = parse_json(buf)
        if not doc.valid or doc.root < 0:
            return Self()
        var ts = Float32(doc.number(doc.object_get(doc.root, "text_scale"), 1.0))
        var hs = Float32(doc.number(doc.object_get(doc.root, "hud_scale"), 1.0))
        var hc = doc.boolean(doc.object_get(doc.root, "high_contrast"), False)
        var cb_node = doc.object_get(doc.root, "colorblind_mode")
        var cb = doc.integer(cb_node, COLORBLIND_NONE)
        if cb_node >= 0:
            var cb_str = doc.text(cb_node, "")
            if cb_str == "deutan":
                cb = COLORBLIND_DEUTAN
            elif cb_str == "protan":
                cb = COLORBLIND_PROTAN
            elif cb_str == "tritan":
                cb = COLORBLIND_TRITAN
            elif cb_str == "none":
                cb = COLORBLIND_NONE
        cb = max(COLORBLIND_NONE, min(COLORBLIND_TRITAN, cb))
        var subs = doc.boolean(doc.object_get(doc.root, "subtitles_enabled"), True)
        var cs = max(12, min(64, doc.integer(doc.object_get(doc.root, "caption_size"), 22)))
        var sr = doc.boolean(doc.object_get(doc.root, "screen_reader"), False)
        return Self(ts, hs, hc, cb, subs, cs, sr)


comptime AccessibilityProfile = HudAccessibilityConfig


def hud_resolve_locale(cvars: CVarRegistry, fallback_locale: String = "en") -> String:
    """Resolves the active HUD locale from `ui.locale` (preferred) or `ui.language` CVars."""
    var h_loc = cvars.find_handle("ui.locale")
    if h_loc.valid():
        var loc = String(cvars.get_string(h_loc).strip())
        if loc.byte_length() > 0:
            return loc
    var h_lang = cvars.find_handle("ui.language")
    if h_lang.valid():
        var lang = String(cvars.get_string(h_lang).strip())
        if lang.byte_length() > 0:
            return lang
    return fallback_locale if fallback_locale.byte_length() > 0 else String("en")


def apply_hud_cvars_to_context(mut ctx: UiContext, cvars: CVarRegistry) -> HudAccessibilityConfig:
    """Applies `ui.locale`/`ui.language` onto `ctx.catalog` and returns the active `HudAccessibilityConfig`."""
    var loc = hud_resolve_locale(cvars, ctx.catalog.locale)
    if loc.byte_length() > 0 and loc != ctx.catalog.locale:
        ctx.set_locale(loc)
    return HudAccessibilityConfig.from_cvars(cvars)


def _hud_fmt_f32(v: Float32) -> String:
    var fv = v if isfinite(v) else Float32(0.0)
    var neg = fv < Float32(0.0)
    var av = abs(fv)
    var scaled = Int(av * Float32(1000.0) + Float32(0.5))
    var whole = scaled // 1000
    var frac = scaled % 1000
    var fs = String(frac)
    if frac < 10:
        var updated_fs = "00" + fs
        fs = updated_fs^
    elif frac < 100:
        var updated_fs = "0" + fs
        fs = updated_fs^
    return ("-" if neg else "") + String(whole) + "." + fs


struct HudSubtitleEntry(Copyable, Movable):
    """Single timed speaker-caption entry in `HudSubtitleQueue`."""
    var speaker: String
    var text: String
    var remaining_sec: Float32
    var duration_sec: Float32
    var speaker_color_rgba: UInt32
    var seq_id: UInt64

    def __init__(
        out self,
        speaker: String = "",
        text: String = "",
        duration_sec: Float32 = 4.0,
        speaker_color_rgba: UInt32 = 0xFFF5B74F,
        seq_id: UInt64 = 0,
    ):
        var d = max(Float32(0.25), duration_sec) if isfinite(duration_sec) else Float32(4.0)
        self.speaker = speaker
        self.text = text
        self.remaining_sec = d
        self.duration_sec = d
        self.speaker_color_rgba = speaker_color_rgba
        self.seq_id = seq_id


struct HudSubtitleQueue(Copyable, Movable):
    """Bounded speaker-caption queue driving `hud_subtitles` overlay."""
    var entries: List[HudSubtitleEntry]
    var max_visible: Int
    var next_seq_id: UInt64

    def __init__(out self, max_visible: Int = 3):
        self.entries = List[HudSubtitleEntry]()
        self.max_visible = max(1, max_visible)
        self.next_seq_id = UInt64(1)

    def __init__(out self, *, copy: Self):
        self.entries = copy.entries.copy()
        self.max_visible = copy.max_visible
        self.next_seq_id = copy.next_seq_id

    def push(
        mut self,
        speaker: String,
        text: String,
        duration_sec: Float32 = 4.0,
        speaker_color_rgba: UInt32 = 0xFFF5B74F,
    ):
        if text.byte_length() == 0:
            return
        var sid = self.next_seq_id
        self.next_seq_id += UInt64(1)
        self.entries.append(HudSubtitleEntry(speaker, text, duration_sec, speaker_color_rgba, sid))
        while len(self.entries) > self.max_visible:
            _ = self.entries.pop(0)

    def tick(mut self, dt: Float32):
        if not isfinite(dt) or dt <= Float32(0.0):
            return
        var kept = List[HudSubtitleEntry](capacity=len(self.entries))
        for i in range(len(self.entries)):
            var e = self.entries[i].copy()
            e.remaining_sec -= dt
            if e.remaining_sec > Float32(0.0):
                kept.append(e^)
        self.entries = kept^

    def clear(mut self):
        self.entries.clear()

    def active_count(self) -> Int:
        return len(self.entries)


def _wrap_subtitle_words(mut ctx: UiContext, text: String, font_px: Float32, max_line_w: Float32) -> List[String]:
    """Wraps subtitle text into lines no wider than `max_line_w` (word-boundary first, safe char fallback)."""
    var out = List[String]()
    if text.byte_length() == 0:
        return out^
    var lim = max(Float32(48.0), max_line_w)
    if ctx._measure_text(text, font_px) <= lim:
        out.append(text)
        return out^
    var bytes = text.as_bytes()
    var n = len(bytes)
    var words = List[String]()
    var cur = List[UInt8]()
    for i in range(n):
        var b = bytes[i]
        if b == UInt8(32) or b == UInt8(9) or b == UInt8(10):
            if len(cur) > 0:
                words.append(String(unsafe_from_utf8=cur))
                cur.clear()
            if b == UInt8(10):
                words.append(String("\n"))
        else:
            cur.append(b)
    if len(cur) > 0:
        words.append(String(unsafe_from_utf8=cur))
    var line = String("")
    for wi in range(len(words)):
        var w = words[wi]
        if w == "\n":
            out.append(line)
            line = String("")
            continue
        var cand = (line + " " + w) if line.byte_length() > 0 else w
        if line.byte_length() > 0 and ctx._measure_text(cand, font_px) > lim:
            out.append(line)
            line = w
        else:
            line = cand
    if line.byte_length() > 0:
        out.append(line)
    if len(out) == 0:
        out.append(text)
    return out^


def build_subtitle_rich_spans(
    entry: HudSubtitleEntry,
    a11y: HudAccessibilityConfig,
    ctx: UiContext,
) -> List[RichSpan]:
    """Builds subtitle `RichSpan`s with an explicit accent-colored speaker `RichSpan` prepended
    ahead of `parse_rich(entry.text, ...)` so speaker color never bleeds into plain-text body runs
    and stays bound to the speaker across BiDi/RTL reordering (#099)."""
    var spans = List[RichSpan]()
    if entry.speaker.byte_length() > 0:
        var sp_rgb = Int(a11y.accent_color(entry.speaker_color_rgba) & UInt32(0x00FFFFFF))
        spans.append(RichSpan(SPAN_TEXT, entry.speaker + ": ", sp_rgb, -1, 100, ACTION_NONE))
    var body_spans = parse_rich(entry.text, ctx.action_prompts, ctx.action_glyphs)
    for si in range(len(body_spans)):
        spans.append(body_spans[si])
    return spans^


def hud_subtitles(
    mut ctx: UiContext,
    queue: HudSubtitleQueue,
    a11y: HudAccessibilityConfig = HudAccessibilityConfig(),
    vp_x: Float32 = 0.0,
    vp_y: Float32 = 0.0,
    vp_w: Float32 = 0.0,
    vp_h: Float32 = 0.0,
    locale: String = "",
) -> Int:
    """Emits an accessible, scaled, word-wrapped speaker-caption subtitle overlay at bottom-center,
    honoring `caption_size`, `hud_scale`, `high_contrast`, `colorblind_mode`, `subtitles_enabled`, and `locale`."""
    if not a11y.subtitles_enabled or len(queue.entries) == 0:
        return 0
    if locale.byte_length() > 0 and locale != ctx.catalog.locale:
        ctx.set_locale(locale)
    var base_w = ctx.screen_w if (isfinite(ctx.screen_w) and ctx.screen_w > Float32(0.0)) else Float32(1280.0)
    var base_h = ctx.screen_h if (isfinite(ctx.screen_h) and ctx.screen_h > Float32(0.0)) else Float32(720.0)
    var use_vp = isfinite(vp_w) and isfinite(vp_h) and vp_w > Float32(0.0) and vp_h > Float32(0.0)
    var ox = (vp_x if isfinite(vp_x) else Float32(0.0)) if use_vp else Float32(0.0)
    var oy = (vp_y if isfinite(vp_y) else Float32(0.0)) if use_vp else Float32(0.0)
    var sw = vp_w if use_vp else base_w
    var sh = vp_h if use_vp else base_h

    var start_prims = len(ctx.draw_list.prims)
    var font_px = a11y.effective_caption_px()
    var line_h = font_px + Float32(8.0)
    var pad_x = Float32(14.0) * a11y.effective_hud_scale()
    var pad_y = Float32(8.0) * a11y.effective_hud_scale()
    var max_text_w = max(Float32(120.0), sw - Float32(32.0) - pad_x * Float32(2.0))

    var eff_layout = ctx.effective_pad_layout()
    var eff_safe = ctx.safe_area_insets if (not ctx.safe_area_insets.is_zero()) else ctx.safe_area
    var safe_bot = eff_safe.bottom if not use_vp else Float32(0.0)

    # Route through `layout_rich_shaped` whenever a TrueType/shaper font is active so BiDi/RTL,
    # CJK line breaking, and inline `[btn=...]` prompts render accurately in subtitles.
    # Parse & shape each entry ONCE per frame and reuse the cached `RichShapedLayout` (#099).
    if ctx.font.valid and (ctx.font.has_source or len(ctx.font.fallbacks) > 0):
        ctx.font.sync_shaper()
        var has_display = ctx.display_font.valid
        if has_display:
            ctx.display_font.sync_shaper()
        var max_w = Float32(120.0)
        var total_h = Float32(0.0)
        var entry_heights = List[Float32]()
        var layouts = List[RichShapedLayout]()
        for i in range(len(queue.entries)):
            ref e = queue.entries[i]
            var spans = build_subtitle_rich_spans(e, a11y, ctx)
            var rls = layout_rich_shaped(spans, ctx.font, ctx.display_font, font_px, 0, max_text_w, 0, ctx.from_pad, ctx.pad_sony, pad_layout=eff_layout) if has_display else layout_rich_shaped(spans, ctx.font, ctx.font, font_px, 0, max_text_w, 0, ctx.from_pad, ctx.pad_sony, pad_layout=eff_layout)
            if rls.width > max_w:
                max_w = rls.width
            var eh = max(line_h, rls.height)
            entry_heights.append(eh)
            total_h += eh
            layouts.append(rls^)
        var box_w = min(sw - Float32(32.0), max_w + pad_x * Float32(2.0))
        var box_h = max(line_h, total_h) + pad_y * Float32(2.0)
        var bx = ox + (sw - box_w) * Float32(0.5)
        var by = oy + sh - safe_bot - box_h - Float32(44.0) * a11y.effective_hud_scale()
        ctx.draw_list.add_glass_lens(
            bx, by, box_w, box_h, a11y.panel_bg(), a11y.panel_border(),
            Float32(8.0), Float32(1.45), Float32(0.02), Float32(8.0), Float32(0.0),
        )
        var cy = by + pad_y
        for i in range(len(layouts)):
            ref rls = layouts[i]
            for ri in range(len(rls.runs)):
                ref run = rls.runs[ri]
                var rx = bx + pad_x + run.x
                var ry = cy + run.baseline - run.px * Float32(0.82)
                if run.kind == SPAN_BUTTON:
                    ctx._draw_prompt(run.action, run.button_label, rx, ry, run.width, run.px, run.button_shape, run.button_id, run.button_color)
                else:
                    var col = a11y.text_primary()
                    if run.color >= 0:
                        col = rgba8((run.color >> 16) & 0xFF, (run.color >> 8) & 0xFF, run.color & 0xFF, 255)
                    if run.face == 1 and has_display:
                        UiContext._emit_shaped_glyphs(ctx.draw_list, ctx.font_slot, ctx.display_font, run.glyphs, rx, cy + run.baseline, run.px, col)
                    else:
                        UiContext._emit_shaped_glyphs(ctx.draw_list, ctx.font_slot, ctx.font, run.glyphs, rx, cy + run.baseline, run.px, col)
            cy += entry_heights[i]
        return len(ctx.draw_list.prims) - start_prims

    # Pre-baked SdfFont / headless fallback: route through `build_subtitle_rich_spans` + `layout_rich`
    # ONCE per frame and reuse the cached `RichLayout` across box measurement and drawing (#099).
    var has_display_fb = ctx.display_font.valid
    if ctx.font.valid:
        var max_w_pb = Float32(120.0)
        var total_h_pb = Float32(0.0)
        var entry_heights_pb = List[Float32]()
        var layouts_pb = List[RichLayout]()
        for i in range(len(queue.entries)):
            ref e = queue.entries[i]
            var spans = build_subtitle_rich_spans(e, a11y, ctx)
            var rl = layout_rich(spans, ctx.font, ctx.display_font, font_px, 0, max_text_w, 0, ctx.from_pad, ctx.pad_sony, pad_layout=eff_layout) if has_display_fb else layout_rich(spans, ctx.font, ctx.font, font_px, 0, max_text_w, 0, ctx.from_pad, ctx.pad_sony, pad_layout=eff_layout)
            if rl.width > max_w_pb:
                max_w_pb = rl.width
            var eh = max(line_h, rl.height)
            entry_heights_pb.append(eh)
            total_h_pb += eh
            layouts_pb.append(rl^)
        var box_w_pb = min(sw - Float32(32.0), max_w_pb + pad_x * Float32(2.0))
        var box_h_pb = max(line_h, total_h_pb) + pad_y * Float32(2.0)
        var bx_pb = ox + (sw - box_w_pb) * Float32(0.5)
        var by_pb = oy + sh - safe_bot - box_h_pb - Float32(44.0) * a11y.effective_hud_scale()
        ctx.draw_list.add_glass_lens(
            bx_pb, by_pb, box_w_pb, box_h_pb, a11y.panel_bg(), a11y.panel_border(),
            Float32(8.0), Float32(1.45), Float32(0.02), Float32(8.0), Float32(0.0),
        )
        var cy_pb = by_pb + pad_y
        for i in range(len(layouts_pb)):
            ref rl = layouts_pb[i]
            for ri in range(len(rl.runs)):
                ref run = rl.runs[ri]
                var rx = bx_pb + pad_x + run.x
                var ry = cy_pb + run.baseline - run.px * Float32(0.82)
                if run.kind == SPAN_BUTTON:
                    ctx._draw_prompt(run.action, run.button_label, rx, ry, run.width, run.px, run.button_shape, run.button_id, run.button_color)
                else:
                    var col = a11y.text_primary()
                    if run.color >= 0:
                        col = rgba8((run.color >> 16) & 0xFF, (run.color >> 8) & 0xFF, run.color & 0xFF, 255)
                    ctx._draw_text(run.text, rx, ry, run.px, col)
            cy_pb += entry_heights_pb[i]
        return len(ctx.draw_list.prims) - start_prims

    # Fontless fallback (e.g. headless unit tests with no SdfFont loaded): parse_rich strips markup cleanly
    var wrapped_lines = List[String]()
    var wrapped_speakers = List[String]()
    var wrapped_colors = List[UInt32]()
    var max_w = Float32(120.0)
    for i in range(len(queue.entries)):
        ref e = queue.entries[i]
        var sp_tag = (e.speaker + ": ") if e.speaker.byte_length() > 0 else String("")
        var sp_w = ctx._measure_text(sp_tag, font_px) if sp_tag.byte_length() > 0 else Float32(0.0)
        var first_w = max(Float32(64.0), max_text_w - sp_w)
        var spans = parse_rich(e.text, ctx.action_prompts, ctx.action_glyphs)
        var plain = String("")
        for si in range(len(spans)):
            if spans[si].kind == SPAN_BUTTON:
                plain += "[" + spans[si].text + "]"
            else:
                plain += spans[si].text
        var lines = _wrap_subtitle_words(ctx, plain, font_px, first_w)
        for li in range(len(lines)):
            var sp_this = sp_tag if li == 0 else String("")
            var line_w = (sp_w if li == 0 else Float32(0.0)) + ctx._measure_text(lines[li], font_px)
            if line_w > max_w:
                max_w = line_w
            wrapped_lines.append(lines[li])
            wrapped_speakers.append(sp_this)
            wrapped_colors.append(a11y.accent_color(e.speaker_color_rgba))

    var box_w = min(sw - Float32(32.0), max_w + pad_x * Float32(2.0))
    var box_h = Float32(max(1, len(wrapped_lines))) * line_h + pad_y * Float32(2.0)
    var bx = ox + (sw - box_w) * Float32(0.5)
    var by = oy + sh - safe_bot - box_h - Float32(44.0) * a11y.effective_hud_scale()

    ctx.draw_list.add_glass_lens(
        bx,
        by,
        box_w,
        box_h,
        a11y.panel_bg(),
        a11y.panel_border(),
        Float32(8.0),
        Float32(1.45),
        Float32(0.02),
        Float32(8.0),
        Float32(0.0),
    )

    var cy = by + pad_y
    for i in range(len(wrapped_lines)):
        var tx = bx + pad_x
        if wrapped_speakers[i].byte_length() > 0:
            ctx._draw_text(wrapped_speakers[i], tx, cy, font_px, wrapped_colors[i])
            tx += ctx._measure_text(wrapped_speakers[i], font_px)
        ctx._draw_text(wrapped_lines[i], tx, cy, font_px, a11y.text_primary())
        cy += line_h

    return len(ctx.draw_list.prims) - start_prims


def resolve_hud_prompt(
    input_map: InputMap,
    action_name: String,
    fallback_label: String,
    pad_layout: Int = -1,
    a11y: HudAccessibilityConfig = HudAccessibilityConfig(),
) -> Tuple[Int, String, UInt32]:
    """Resolves a HUD `[btn=...]` prompt dynamically via `resolve_rich_button_prompt` / `resolve_button_glyph_from_input_map`,
    adapting prompt colors for `HudAccessibilityConfig` (`colorblind_mode` / `high_contrast`)."""
    var rg = resolve_button_glyph_from_input_map(input_map, action_name, pad_layout)
    var shape: Int
    var label: String
    var col_rgb: UInt32
    if rg.shape != SHAPE_KEYCAP or (rg.label.byte_length() > 0 and rg.label != "?"):
        shape = rg.shape
        label = rg.label
        col_rgb = rg.color_rgb
    else:
        var aid = action_id(action_name)
        var eff_layout = resolve_pad_layout(input_map, pad_layout=pad_layout)
        var fb = resolve_rich_button_prompt(input_map, aid, fallback_label, False, eff_layout)
        shape = fb[0]
        label = fb[1]
        col_rgb = fb[2]
    if a11y.colorblind_mode != COLORBLIND_NONE or a11y.high_contrast:
        col_rgb = a11y.accent_color(UInt32(0xFF000000) | col_rgb) & UInt32(0x00FFFFFF)
    return (shape, label, col_rgb)


def _format_hud_int(val: Int, locale: String = "en") -> String:
    """Formats an integer with locale-appropriate thousands separators (`1,250`, `1.250`, `1 250`)."""
    return format_locale_int(locale, val)


def hud_bar(
    mut ctx: UiContext,
    x: Float32,
    y: Float32,
    w: Float32,
    h: Float32,
    value: Int,
    max_value: Int,
    fill_rgba: UInt32 = 0xFF2DD4BF,
    a11y: HudAccessibilityConfig = HudAccessibilityConfig(),
    use_a11y_color: Bool = False,
):
    """Draws a refined segmented/ticked progress bar with specular leading edge directly onto `ctx.draw_list`,
    honoring `HudAccessibilityConfig` (`high_contrast` track/border/ticks and colorblind-safe fill)."""
    var safe_w = max(Float32(4.0), w) if isfinite(w) else Float32(180.0)
    var safe_h = max(Float32(4.0), h) if isfinite(h) else Float32(9.0)
    var safe_x = x if isfinite(x) else Float32(16.0)
    var safe_y = y if isfinite(y) else Float32(16.0)
    var safe_max = max(1, max_value)
    var safe_val = max(0, min(safe_max, value))
    var ratio = Float32(safe_val) / Float32(safe_max)
    var track_r = min(Float32(4.5), safe_h * Float32(0.5))
    var eff_fill = a11y.hp_color(ratio) if (
        use_a11y_color or (a11y.colorblind_mode != COLORBLIND_NONE and fill_rgba == UInt32(0xFF2DD4BF))
    ) else fill_rgba

    # Recessed obsidian track with subtle (or high-contrast) hairline rim
    var track_bg = rgba8(4, 6, 10, 245) if a11y.high_contrast else rgba8(9, 12, 17, 198)
    var track_brd = rgba8(255, 255, 255, 220) if a11y.high_contrast else rgba8(255, 255, 255, 28)
    ctx.draw_list.add_recessed_well(
        safe_x,
        safe_y,
        safe_w,
        safe_h,
        track_bg,
        track_brd,
        track_r,
        Float32(1.5) if a11y.high_contrast else Float32(1.0),
    )

    var inset = Float32(1.5) if safe_h >= Float32(7.0) else Float32(1.0)
    var inner_h = max(Float32(2.0), safe_h - inset * Float32(2.0))
    var inner_max_w = max(Float32(0.0), safe_w - inset * Float32(2.0))
    var inner_w = inner_max_w * ratio
    var fill_r = min(Float32(3.5), inner_h * Float32(0.5))

    if inner_w > Float32(0.5):
        var fx = safe_x + inset
        var fy = safe_y + inset
        # Subtle low-HP urgency glow when <= 25%
        if ratio <= Float32(0.25):
            ctx.draw_list.add_glow_rect(
                fx,
                fy,
                inner_w,
                inner_h,
                UInt32(0),
                rgba8_with_alpha(eff_fill, 155 if a11y.high_contrast else 125),
                fill_r,
                Float32(4.0),
            )
        ctx.draw_list.add_rect_styled(
            fx,
            fy,
            inner_w,
            inner_h,
            eff_fill,
            UInt32(0),
            fill_r,
            Float32(0.0),
            Float32(1.0),
            UI_FLAG_TOP_BEVEL,
        )
        # Crisp bright leading-edge specular tip
        if ratio > Float32(0.04) and ratio < Float32(0.99) and inner_w >= Float32(4.0):
            var tip_x = fx + inner_w - Float32(2.0)
            ctx.draw_list.add_rect(
                tip_x,
                fy + Float32(0.5),
                Float32(2.0),
                max(Float32(1.5), inner_h - Float32(1.0)),
                rgba8(255, 255, 255, 210 if a11y.high_contrast else 132),
                Float32(1.0),
            )

    # Subtle 25% / 50% / 75% quarter-interval notch ticks for instant readability
    if safe_w >= Float32(64.0) and safe_h >= Float32(6.0):
        var tick_col = rgba8(255, 255, 255, 165) if a11y.high_contrast else rgba8(9, 12, 17, 108)
        for q in range(1, 4):
            var tx = safe_x + safe_w * (Float32(q) * Float32(0.25))
            ctx.draw_list.add_line(
                tx,
                safe_y + Float32(1.5),
                tx,
                safe_y + safe_h - Float32(1.5),
                Float32(1.0),
                tick_col,
            )


def _draw_hud_keycap(
    mut ctx: UiContext,
    key_txt: String,
    x: Float32,
    cy: Float32,
    size_px: Float32,
    high_contrast: Bool = False,
) -> Float32:
    """Draws a compact translucent keycap micro-badge and returns its total width."""
    var tw = ctx._measure_text(key_txt, size_px)
    var kw = max(Float32(20.0), tw + Float32(10.0))
    var kh = max(Float32(15.0), size_px + Float32(5.5))
    var ky = cy - kh * Float32(0.5)
    ctx.draw_list.add_rect_styled(
        x,
        ky,
        kw,
        kh,
        rgba8(14, 18, 24, 245) if high_contrast else rgba8(30, 36, 46, 210),
        rgba8(255, 255, 255, 220) if high_contrast else rgba8(255, 255, 255, 42),
        Float32(3.5),
        Float32(1.0),
        Float32(1.0),
        UI_FLAG_BORDER | UI_FLAG_TOP_BEVEL,
    )
    var base_y = cy + size_px * Float32(0.36)
    ctx._draw_text(
        key_txt,
        x + (kw - tw) * Float32(0.5),
        base_y - size_px * Float32(0.82),
        size_px,
        rgba8(255, 255, 255, 255) if high_contrast else rgba8(226, 232, 240, 230),
    )
    return kw


def game_hud(
    mut ctx: UiContext,
    hp: Int,
    max_hp: Int,
    score: Int = 0,
    vp_x: Float32 = 0.0,
    vp_y: Float32 = 0.0,
    vp_w: Float32 = 0.0,
    vp_h: Float32 = 0.0,
    show_controls_hint: Bool = False,
    pause_key: String = "ESC",
    eject_key: String = "F8",
    a11y: HudAccessibilityConfig = HudAccessibilityConfig(),
    locale: String = "",
) -> Int:
    """Emits an AAA minimal frosted-glass gameplay HUD overlay (localized HP telemetry +
    locale-formatted right-aligned Score + colorblind-safe segmented bar + optional Playtest
    controls micro-hint) honoring `HudAccessibilityConfig`, `ui.locale`, and `ctx.catalog`."""
    if locale.byte_length() > 0 and locale != ctx.catalog.locale:
        ctx.set_locale(locale)
    var base_w = ctx.screen_w if (isfinite(ctx.screen_w) and ctx.screen_w > Float32(0.0)) else Float32(1280.0)
    var base_h = ctx.screen_h if (isfinite(ctx.screen_h) and ctx.screen_h > Float32(0.0)) else Float32(720.0)
    var use_vp = isfinite(vp_w) and isfinite(vp_h) and vp_w > Float32(0.0) and vp_h > Float32(0.0)
    var ox = (vp_x if isfinite(vp_x) else Float32(0.0)) if use_vp else Float32(0.0)
    var oy = (vp_y if isfinite(vp_y) else Float32(0.0)) if use_vp else Float32(0.0)
    var sw = vp_w if use_vp else base_w
    var sh = vp_h if use_vp else base_h
    var eff_safe = ctx.safe_area_insets if (not ctx.safe_area_insets.is_zero()) else ctx.safe_area
    var safe_l = eff_safe.left if not use_vp else Float32(0.0)
    var safe_t = eff_safe.top if not use_vp else Float32(0.0)
    var safe_b = eff_safe.bottom if not use_vp else Float32(0.0)

    var hs = a11y.effective_hud_scale()
    var ts = a11y.effective_text_scale()
    var safe_max = max(1, max_hp)
    var safe_hp = max(0, min(safe_max, hp))
    var ratio = Float32(safe_hp) / Float32(safe_max)
    var bar_color = a11y.hp_color(ratio)

    var start_prims = len(ctx.draw_list.prims)

    var pad = Float32(14.0) * hs
    var panel_w = min(Float32(236.0) * hs, max(Float32(168.0) * hs, sw - Float32(2.0) * pad))
    var panel_h = Float32(52.0) * hs
    var px = ox + safe_l + pad
    var py = oy + safe_t + pad

    ctx.draw_list.add_ambient_shadow(
        px,
        py,
        panel_w,
        panel_h,
        Float32(8.0) * hs,
        Float32(12.0),
        120,
        Float32(2.0),
    )
    ctx.draw_list.add_glass_lens(
        px,
        py,
        panel_w,
        panel_h,
        a11y.panel_bg(),
        a11y.panel_border(),
        Float32(8.0) * hs,
        Float32(1.48),
        Float32(0.03),
        Float32(6.0),
        Float32(0.0),
    )
    ctx.draw_list.add_accent_bar(
        px + Float32(3.5) * hs,
        py + Float32(9.0) * hs,
        Float32(2.5) * hs,
        panel_h - Float32(18.0) * hs,
        bar_color,
        True,
    )

    var base_y = py + Float32(24.0) * hs
    var lbl_sz = Float32(9.5) * ts
    var val_sz = Float32(15.5) * ts
    var max_sz = Float32(10.5) * ts
    var score_sz = Float32(13.5) * ts

    var col_primary = a11y.text_primary()
    var col_secondary = rgba8(230, 236, 245, 255) if a11y.high_contrast else rgba8(169, 180, 196, 255)
    var col_muted = a11y.text_muted()
    var col_ember = rgba8(255, 210, 96, 255) if a11y.high_contrast else rgba8(245, 155, 76, 255)

    # Left: Localized HP label + numeric readout + denominator
    var lx = px + Float32(13.0) * hs
    var hp_tag = ctx.catalog.message_or("hud.hp", "HP")
    ctx._draw_text(hp_tag, lx, base_y - lbl_sz * Float32(0.82), lbl_sz, col_muted)
    lx += ctx._measure_text(hp_tag, lbl_sz) + Float32(5.0) * hs

    var hp_val = ctx.catalog.format_int(safe_hp)
    ctx._draw_text(hp_val, lx, base_y - val_sz * Float32(0.82), val_sz, col_primary)
    lx += ctx._measure_text(hp_val, val_sz) + Float32(4.0) * hs

    var hp_den = "/" + ctx.catalog.format_int(safe_max)
    ctx._draw_text(hp_den, lx, base_y - max_sz * Float32(0.82), max_sz, col_secondary)

    # Right: flush right-aligned localized SCORE label + locale-formatted readout
    var score_val = ctx.catalog.format_int(score)
    var score_val_w = ctx._measure_text(score_val, score_sz)
    var score_tag = ctx.catalog.message_or("hud.score", "SCORE")
    var score_tag_w = ctx._measure_text(score_tag, lbl_sz)
    var rx = px + panel_w - Float32(12.0) * hs - score_val_w
    ctx._draw_text(score_val, rx, base_y - score_sz * Float32(0.82), score_sz, col_ember)
    var tag_x = rx - score_tag_w - Float32(5.0) * hs
    if tag_x > lx + Float32(6.0):
        ctx._draw_text(score_tag, tag_x, base_y - lbl_sz * Float32(0.82), lbl_sz, col_muted)

    # Refined segmented HP bar
    hud_bar(
        ctx,
        px + Float32(13.0) * hs,
        py + Float32(33.0) * hs,
        panel_w - Float32(25.0) * hs,
        Float32(9.0) * hs,
        safe_hp,
        safe_max,
        bar_color,
        a11y,
    )

    # Optional bottom-center Playtest controls micro-hint pill
    if show_controls_hint and sw >= Float32(360.0) and sh >= Float32(150.0):
        var k_sz = Float32(9.5) * ts
        var t_sz = Float32(10.0) * ts
        var lbl1 = ctx.catalog.message_or("hud.pause", "Pause")
        var sep = String("·")
        var lbl2 = ctx.catalog.message_or("hud.eject", "Eject")
        var k1_txt = pause_key if pause_key.byte_length() > 0 else String("ESC")
        var k2_txt = eject_key if eject_key.byte_length() > 0 else String("F8")
        var k1_w = max(Float32(20.0), ctx._measure_text(k1_txt, k_sz) + Float32(10.0))
        var t1_w = ctx._measure_text(lbl1, t_sz)
        var sep_w = ctx._measure_text(sep, t_sz)
        var k2_w = max(Float32(20.0), ctx._measure_text(k2_txt, k_sz) + Float32(10.0))
        var t2_w = ctx._measure_text(lbl2, t_sz)
        var hint_w = Float32(16.0) + k1_w + Float32(5.0) + t1_w + Float32(9.0) + sep_w + Float32(9.0) + k2_w + Float32(5.0) + t2_w
        var hint_h = Float32(23.0) * hs
        var hx = ox + (sw - hint_w) * Float32(0.5)
        var hy = oy + sh - safe_b - hint_h - Float32(12.0) * hs
        var hcy = hy + hint_h * Float32(0.5)

        ctx.draw_list.add_ambient_shadow(hx, hy, hint_w, hint_h, hint_h * Float32(0.5), Float32(8.0), 85, Float32(1.5))
        ctx.draw_list.add_glass_lens(
            hx,
            hy,
            hint_w,
            hint_h,
            a11y.panel_bg(),
            a11y.panel_border(),
            hint_h * Float32(0.5),
            Float32(1.45),
            Float32(0.02),
            Float32(4.0),
            Float32(0.0),
        )
        var cx = hx + Float32(8.0)
        cx += _draw_hud_keycap(ctx, k1_txt, cx, hcy, k_sz, a11y.high_contrast) + Float32(5.0)
        var t_base = hcy + t_sz * Float32(0.34)
        ctx._draw_text(lbl1, cx, t_base - t_sz * Float32(0.82), t_sz, col_secondary)
        cx += t1_w + Float32(9.0)
        ctx._draw_text(sep, cx, t_base - t_sz * Float32(0.82), t_sz, col_muted)
        cx += sep_w + Float32(9.0)
        cx += _draw_hud_keycap(ctx, k2_txt, cx, hcy, k_sz, a11y.high_contrast) + Float32(5.0)
        ctx._draw_text(lbl2, cx, t_base - t_sz * Float32(0.82), t_sz, col_secondary)

    return len(ctx.draw_list.prims) - start_prims


def _draw_hud_prompt_badge(
    mut ctx: UiContext,
    glyph: ResolvedButtonGlyph,
    x: Float32,
    cy: Float32,
    font_px: Float32,
    high_contrast: Bool,
    pad_layout: Int = -1,
) -> Float32:
    """Draws a renderer `PRIM_CONTROLLER_SYMBOL` (0..7) for Xbox/Sony face buttons, a styled pill badge
    for Switch/shoulder/trigger/d-pad/stick buttons, or a keycap for KBM bindings."""
    var eff_layout = pad_layout if pad_layout >= 0 else ctx.effective_pad_layout()
    if glyph.shape != SHAPE_KEYCAP and glyph.button_id >= 0:
        var sym_id = controller_symbol_id(glyph.button_id, eff_layout)
        if sym_id != CTRL_SYM_NONE:
            var sz = font_px * Float32(1.6)
            ctx.draw_list.add_controller_symbol(
                sym_id,
                x,
                cy - sz * Float32(0.5),
                sz,
                sz,
                UInt32(0xFF000000) | glyph.color_rgb,
            )
            return sz
        var lbl = glyph.label if glyph.label.byte_length() > 0 else pad_badge_label(glyph.button_id, eff_layout)
        var tw = ctx._measure_text(lbl, font_px)
        var w = max(font_px * Float32(1.75), tw + Float32(10.0))
        var h = font_px + Float32(6.0)
        var y = cy - h * Float32(0.5)
        var rad = h * Float32(0.5) if (glyph.shape == SHAPE_FACE or eff_layout == PAD_LAYOUT_SWITCH) else Float32(4.0)
        var bg = (UInt32(0xFF000000) | glyph.color_rgb) if glyph.shape == SHAPE_FACE else (
            rgba8(24, 30, 42, 245) if high_contrast else rgba8(24, 30, 44, 232)
        )
        var brd = rgba8(236, 242, 255, 240) if high_contrast else rgba8(130, 148, 178, 170)
        ctx.draw_list.add_rect_styled(
            x, y, w, h, bg, brd, rad, Float32(1.0), Float32(1.0), UI_FLAG_BORDER | UI_FLAG_TOP_BEVEL
        )
        ctx._draw_text(
            lbl,
            x + (w - tw) * Float32(0.5),
            y + (h - font_px) * Float32(0.5),
            font_px,
            rgba8(248, 250, 255, 255),
        )
        return w
    return _draw_hud_keycap(ctx, glyph.label, x, cy, font_px, high_contrast)


def _measure_hud_prompt_badge_w(
    mut ctx: UiContext,
    glyph: ResolvedButtonGlyph,
    font_px: Float32,
    pad_layout: Int,
) -> Float32:
    if glyph.shape != SHAPE_KEYCAP and glyph.button_id >= 0:
        if controller_symbol_id(glyph.button_id, pad_layout) != CTRL_SYM_NONE:
            return font_px * Float32(1.6)
        var lbl = glyph.label if glyph.label.byte_length() > 0 else pad_badge_label(glyph.button_id, pad_layout)
        return max(font_px * Float32(1.75), ctx._measure_text(lbl, font_px) + Float32(10.0))
    return max(Float32(20.0), ctx._measure_text(glyph.label, font_px) + Float32(10.0))


def game_hud_with_input_map(
    mut ctx: UiContext,
    hp: Int,
    max_hp: Int,
    score: Int,
    input_map: InputMap,
    vp_x: Float32 = 0.0,
    vp_y: Float32 = 0.0,
    vp_w: Float32 = 0.0,
    vp_h: Float32 = 0.0,
    show_controls_hint: Bool = True,
    pause_action: String = "pause",
    eject_action: String = "eject",
    a11y: HudAccessibilityConfig = HudAccessibilityConfig(),
    locale: String = "",
) -> Int:
    """Emits `game_hud` with control prompts resolved dynamically via typed `ResolvedButtonGlyph`
    (rendering true controller symbols on gamepad bindings and keycaps on KBM), honoring `a11y` and `locale`."""
    if locale.byte_length() > 0 and locale != ctx.catalog.locale:
        ctx.set_locale(locale)
    var eff_layout = ctx.effective_pad_layout()
    var p_rg = resolve_button_glyph_from_input_map(input_map, pause_action, eff_layout)
    var e_rg = resolve_button_glyph_from_input_map(input_map, eject_action, eff_layout)
    if p_rg.shape == SHAPE_KEYCAP and (p_rg.label.byte_length() == 0 or p_rg.label == "?"):
        var fp = resolve_rich_button_prompt(input_map, action_id(pause_action), "ESC", ctx.from_pad, eff_layout)
        p_rg = ResolvedButtonGlyph(fp[0], pad_button(action_id(pause_action)) if fp[0] != SHAPE_KEYCAP else -1, fp[1], fp[2])
    if e_rg.shape == SHAPE_KEYCAP and (e_rg.label.byte_length() == 0 or e_rg.label == "?"):
        var fe = resolve_rich_button_prompt(input_map, action_id(eject_action), "F8", ctx.from_pad, eff_layout)
        e_rg = ResolvedButtonGlyph(fe[0], pad_button(action_id(eject_action)) if fe[0] != SHAPE_KEYCAP else -1, fe[1], fe[2])

    var has_pad_glyph = (p_rg.shape != SHAPE_KEYCAP and p_rg.button_id >= 0) or (e_rg.shape != SHAPE_KEYCAP and e_rg.button_id >= 0)
    var prims = game_hud(
        ctx,
        hp,
        max_hp,
        score=score,
        vp_x=vp_x,
        vp_y=vp_y,
        vp_w=vp_w,
        vp_h=vp_h,
        show_controls_hint=show_controls_hint and not has_pad_glyph,
        pause_key=p_rg.label,
        eject_key=e_rg.label,
        a11y=a11y,
        locale=locale,
    )
    if show_controls_hint and has_pad_glyph:
        var start_p = len(ctx.draw_list.prims)
        var base_w = ctx.screen_w if (isfinite(ctx.screen_w) and ctx.screen_w > Float32(0.0)) else Float32(1280.0)
        var base_h = ctx.screen_h if (isfinite(ctx.screen_h) and ctx.screen_h > Float32(0.0)) else Float32(720.0)
        var use_vp = isfinite(vp_w) and isfinite(vp_h) and vp_w > Float32(0.0) and vp_h > Float32(0.0)
        var ox = (vp_x if isfinite(vp_x) else Float32(0.0)) if use_vp else Float32(0.0)
        var oy = (vp_y if isfinite(vp_y) else Float32(0.0)) if use_vp else Float32(0.0)
        var sw = vp_w if use_vp else base_w
        var sh = vp_h if use_vp else base_h
        var eff_safe = ctx.safe_area_insets if (not ctx.safe_area_insets.is_zero()) else ctx.safe_area
        var safe_b = eff_safe.bottom if not use_vp else Float32(0.0)
        if sw >= Float32(360.0) and sh >= Float32(150.0):
            var hs = a11y.effective_hud_scale()
            var ts = a11y.effective_text_scale()
            var k_sz = Float32(9.5) * ts
            var t_sz = Float32(10.0) * ts
            var lbl1 = ctx.catalog.message_or("hud.pause", "Pause")
            var sep = String("·")
            var lbl2 = ctx.catalog.message_or("hud.eject", "Eject")
            var k1_w = _measure_hud_prompt_badge_w(ctx, p_rg, k_sz, eff_layout)
            var k2_w = _measure_hud_prompt_badge_w(ctx, e_rg, k_sz, eff_layout)
            var t1_w = ctx._measure_text(lbl1, t_sz)
            var sep_w = ctx._measure_text(sep, t_sz)
            var t2_w = ctx._measure_text(lbl2, t_sz)
            var hint_w = Float32(16.0) + k1_w + Float32(5.0) + t1_w + Float32(9.0) + sep_w + Float32(9.0) + k2_w + Float32(5.0) + t2_w
            var hint_h = Float32(23.0) * hs
            var hx = ox + (sw - hint_w) * Float32(0.5)
            var hy = oy + sh - safe_b - hint_h - Float32(12.0) * hs
            var hcy = hy + hint_h * Float32(0.5)
            var col_secondary = a11y.text_primary() if a11y.high_contrast else rgba8(204, 212, 224, 240)
            var col_muted = rgba8(210, 218, 232, 235) if a11y.high_contrast else rgba8(152, 162, 178, 220)
            ctx.draw_list.add_glass_lens(hx, hy, hint_w, hint_h, a11y.panel_bg(), a11y.panel_border(), hint_h * Float32(0.5), Float32(1.45), Float32(0.02), Float32(4.0), Float32(0.0))
            var cx = hx + Float32(8.0)
            cx += _draw_hud_prompt_badge(ctx, p_rg, cx, hcy, k_sz, a11y.high_contrast, eff_layout) + Float32(5.0)
            var t_base = hcy + t_sz * Float32(0.34)
            ctx._draw_text(lbl1, cx, t_base - t_sz * Float32(0.82), t_sz, col_secondary)
            cx += t1_w + Float32(9.0)
            ctx._draw_text(sep, cx, t_base - t_sz * Float32(0.82), t_sz, col_muted)
            cx += sep_w + Float32(9.0)
            cx += _draw_hud_prompt_badge(ctx, e_rg, cx, hcy, k_sz, a11y.high_contrast, eff_layout) + Float32(5.0)
            ctx._draw_text(lbl2, cx, t_base - t_sz * Float32(0.82), t_sz, col_secondary)
        prims += len(ctx.draw_list.prims) - start_p
    return prims


def game_hud_from_cvars(
    mut ctx: UiContext,
    cvars: CVarRegistry,
    hp: Int,
    max_hp: Int,
    score: Int = 0,
    subtitles: HudSubtitleQueue = HudSubtitleQueue(),
    vp_x: Float32 = 0.0,
    vp_y: Float32 = 0.0,
    vp_w: Float32 = 0.0,
    vp_h: Float32 = 0.0,
    show_controls_hint: Bool = False,
) -> Int:
    """Consumes `ui.hud_scale`, `ui.high_contrast`, `ui.colorblind_mode`, `ui.subtitles`,
    `ui.caption_size`, and `ui.locale`/`ui.language` directly from `CVarRegistry` and emits HUD + subtitles."""
    var a11y = apply_hud_cvars_to_context(ctx, cvars)
    var loc = hud_resolve_locale(cvars, ctx.catalog.locale)
    var prims = game_hud(
        ctx,
        hp,
        max_hp,
        score=score,
        vp_x=vp_x,
        vp_y=vp_y,
        vp_w=vp_w,
        vp_h=vp_h,
        show_controls_hint=show_controls_hint,
        a11y=a11y,
        locale=loc,
    )
    if subtitles.active_count() > 0:
        prims += hud_subtitles(ctx, subtitles, a11y, vp_x, vp_y, vp_w, vp_h, locale=loc)
    return prims


def strip_rich_text_plain(text: String, ctx: UiContext) -> String:
    """Strips Flint rich-text markup tags (`[c=RRGGBB]`, `[d]`, `[s=150]`, `[btn=...]`) into
    clean plain text suitable for screen-reader narration (#035, #099)."""
    if text.byte_length() == 0:
        return String("")
    var spans = parse_rich(text, ctx.action_prompts, ctx.action_glyphs)
    var out = String("")
    for i in range(len(spans)):
        ref sp = spans[i]
        if sp.kind == SPAN_BUTTON:
            if sp.text.byte_length() > 0:
                out += sp.text
        else:
            out += sp.text
    return String(out.strip())


def strip_rich_text_plain(text: String) -> String:
    """Strips rich-text markup tags without an active `UiContext` (#035, #099)."""
    if text.byte_length() == 0:
        return String("")
    var spans = parse_rich(text)
    var out = String("")
    for i in range(len(spans)):
        ref sp = spans[i]
        if sp.kind == SPAN_BUTTON:
            if sp.text.byte_length() > 0:
                out += sp.text
        else:
            out += sp.text
    return String(out.strip())


struct ScreenReaderBridge(Copyable, Movable):
    """Bridges `HudAccessibilityConfig.screen_reader` (`ui.screen_reader`) to
    `flint.platform.speech.SpeechQueue`, emitting stripped plain-text utterances on
    interactive `UiContext` focus transitions and new `HudSubtitleQueue` captions when
    `screen_reader == True` (and staying silent when `False`, #035, #099)."""
    var last_focus_id: UInt64
    var last_focus_label: String
    var last_subtitle_seq_id: UInt64
    var focus_utterances_emitted: Int
    var subtitle_utterances_emitted: Int

    def __init__(out self):
        self.last_focus_id = UInt64(0)
        self.last_focus_label = ""
        self.last_subtitle_seq_id = UInt64(0)
        self.focus_utterances_emitted = 0
        self.subtitle_utterances_emitted = 0

    def __init__(out self, *, copy: Self):
        self.last_focus_id = copy.last_focus_id
        self.last_focus_label = copy.last_focus_label
        self.last_subtitle_seq_id = copy.last_subtitle_seq_id
        self.focus_utterances_emitted = copy.focus_utterances_emitted
        self.subtitle_utterances_emitted = copy.subtitle_utterances_emitted

    def reset(mut self):
        self.last_focus_id = UInt64(0)
        self.last_focus_label = ""
        self.last_subtitle_seq_id = UInt64(0)

    def sync_focus(
        mut self,
        ctx: UiContext,
        a11y: HudAccessibilityConfig,
        mut speech: SpeechQueue,
        interrupt: Bool = True,
    ) -> Int:
        """Emits a high-priority stripped plain-text narration utterance when `ctx.focused_id`
        or `ctx.focused_label` changes and `a11y.screen_reader == True`. Returns utterance ID or 0."""
        if not a11y.screen_reader:
            return 0
        if ctx.focused_id == UInt64(0):
            self.last_focus_id = UInt64(0)
            self.last_focus_label = ""
            return 0
        var plain = strip_rich_text_plain(ctx.focused_label, ctx)
        if plain.byte_length() == 0:
            return 0
        if ctx.focused_id == self.last_focus_id and plain == self.last_focus_label:
            return 0
        self.last_focus_id = ctx.focused_id
        self.last_focus_label = plain
        var uid = speech.enqueue(plain, priority=SPEECH_PRIO_HIGH, interrupt=interrupt)
        if uid > 0:
            self.focus_utterances_emitted += 1
        return uid

    def sync_subtitles(
        mut self,
        ctx: UiContext,
        subtitles: HudSubtitleQueue,
        a11y: HudAccessibilityConfig,
        mut speech: SpeechQueue,
    ) -> Int:
        """Emits stripped plain-text narration utterances for all newly pushed `HudSubtitleQueue`
        entries when `a11y.screen_reader == True`. Returns number of utterances enqueued."""
        if not a11y.screen_reader:
            return 0
        var emitted = 0
        for i in range(len(subtitles.entries)):
            ref e = subtitles.entries[i]
            if e.seq_id != UInt64(0) and e.seq_id <= self.last_subtitle_seq_id:
                continue
            var sp_plain = strip_rich_text_plain(e.speaker, ctx)
            var body_plain = strip_rich_text_plain(e.text, ctx)
            var phrase = (
                (sp_plain + ": " + body_plain)
                if (sp_plain.byte_length() > 0 and body_plain.byte_length() > 0)
                else (body_plain if body_plain.byte_length() > 0 else sp_plain)
            )
            if e.seq_id > self.last_subtitle_seq_id:
                self.last_subtitle_seq_id = e.seq_id
            if phrase.byte_length() > 0:
                var uid = speech.enqueue(phrase, priority=SPEECH_PRIO_NORMAL, interrupt=False)
                if uid > 0:
                    emitted += 1
                    self.subtitle_utterances_emitted += 1
        return emitted

    def sync(
        mut self,
        ctx: UiContext,
        subtitles: HudSubtitleQueue,
        a11y: HudAccessibilityConfig,
        mut speech: SpeechQueue,
        interrupt_focus: Bool = True,
    ) -> Int:
        """Synchronizes both `UiContext` focus narration and `HudSubtitleQueue` captions into `speech`."""
        if not a11y.screen_reader:
            return 0
        var f_uid = self.sync_focus(ctx, a11y, speech, interrupt=interrupt_focus)
        var s_cnt = self.sync_subtitles(ctx, subtitles, a11y, speech)
        return (1 if f_uid > 0 else 0) + s_cnt

    def sync_from_cvars(
        mut self,
        ctx: UiContext,
        subtitles: HudSubtitleQueue,
        cvars: CVarRegistry,
        mut speech: SpeechQueue,
        interrupt_focus: Bool = True,
    ) -> Int:
        """Resolves `HudAccessibilityConfig` from `cvars` (`ui.screen_reader`) and narrates focus + subtitles."""
        var a11y = HudAccessibilityConfig.from_cvars(cvars)
        return self.sync(ctx, subtitles, a11y, speech, interrupt_focus=interrupt_focus)
