"""Cult-UI-Inspired Animated GPU SDF UI Motion Kit (`flint.ui.motion_kit`).

100% Pure Mojo 1.2 design-engineer widget library adapted from *nolly-studio/cult-ui*
(MIT License) directly onto Flint's native GPU SDF `UiDrawList`, analytical `UiSpring`
(`flint.ui.animator`), and `StudioTheme` (`flint.ui.theme`), automatically honoring
`UI_ANIM_NORMAL`, `UI_ANIM_REDUCED`, and `UI_ANIM_INSTANT`:
  1. `DynamicIsland`: spring-morphed top status capsule (`COMPACT`/`PROGRESS`/`ALERT`/`EXPANDED`)
  2. `DirectionAwareTabs` & `SpringDrawer`: sliding-pill signed-direction tabs & multi-view
     height-morphing overlay drawer
  3. `ShiftCard`, `render_texture_card`, `render_fluted_glass`: double-bezel tactile cards &
     vertical ribbed refractive fluted-glass backdrop
  4. `ExpandableDock` & `KanbanBoard`: pointer-proximity magnifying dock & spring-slotted
     drag-and-drop Kanban board
  5. `NumberTicker`, `ScrambleText`, `TextReveal`: spring-smoothed numeric counters,
     deterministic glyph-scramble transitions, and staggered text reveals
"""
from std.collections import List
from std.math import abs, cos, max, min, round

from flint.ui.animator import (
    SpringConfig,
    UI_ANIM_INSTANT,
    UI_ANIM_NORMAL,
    UI_ANIM_REDUCED,
    UiSpring,
    lerp_rgba8,
)
from flint.ui.draw_list import (
    UI_FLAG_HORIZ_GRADIENT,
    UiDrawList,
)
from flint.ui.flexbox_dock import RectF
from flint.ui.theme import StudioTheme, rgba8

comptime _PI: Float32 = 3.14159265


@always_inline
def with_alpha(col: UInt32, a: Int) -> UInt32:
    var ca = UInt32(max(0, min(255, a)))
    return (col & UInt32(0x00FFFFFF)) | (ca << 24)

# DynamicIsland states
comptime ISLAND_COMPACT: Int = 0
comptime ISLAND_PROGRESS: Int = 1
comptime ISLAND_ALERT: Int = 2
comptime ISLAND_EXPANDED: Int = 3


@always_inline
def _pt_in_rect(px: Float32, py: Float32, x: Float32, y: Float32, w: Float32, h: Float32) -> Bool:
    return px >= x and px <= x + w and py >= y and py <= y + h


# ---------------------------------------------------------------------------
# 1. Morphing DynamicIsland Status Capsule
# ---------------------------------------------------------------------------

struct DynamicIsland(Copyable, Movable):
    """Spring-morphed status capsule smoothly transitioning across Compact/Progress/Alert/Expanded."""
    var state: Int
    var title: String
    var detail: String
    var width_spring: UiSpring
    var height_spring: UiSpring
    var radius_spring: UiSpring
    var progress_spring: UiSpring
    var spinner_rad: Float32

    def __init__(out self, title: String = "Flint Studio"):
        self.state = ISLAND_COMPACT
        self.title = title
        self.detail = ""
        self.width_spring = UiSpring.create(Float32(148.0), SpringConfig.snappy())
        self.height_spring = UiSpring.create(Float32(34.0), SpringConfig.snappy())
        self.radius_spring = UiSpring.create(Float32(17.0), SpringConfig.snappy())
        self.progress_spring = UiSpring.create(Float32(0.0), SpringConfig.snappy())
        self.spinner_rad = Float32(0.0)

    def __init__(out self, *, copy: Self):
        self.state = copy.state
        self.title = copy.title
        self.detail = copy.detail
        self.width_spring = copy.width_spring
        self.height_spring = copy.height_spring
        self.radius_spring = copy.radius_spring
        self.progress_spring = copy.progress_spring
        self.spinner_rad = copy.spinner_rad

    def set_state(mut self, state: Int, title: String = "", detail: String = ""):
        self.state = state
        if title.byte_length() > 0:
            self.title = title
        self.detail = detail
        if state == ISLAND_COMPACT:
            self.width_spring.set_target(Float32(148.0))
            self.height_spring.set_target(Float32(34.0))
            self.radius_spring.set_target(Float32(17.0))
        elif state == ISLAND_PROGRESS:
            self.width_spring.set_target(Float32(236.0))
            self.height_spring.set_target(Float32(40.0))
            self.radius_spring.set_target(Float32(20.0))
        elif state == ISLAND_ALERT:
            self.width_spring.set_target(Float32(276.0))
            self.height_spring.set_target(Float32(44.0))
            self.radius_spring.set_target(Float32(16.0))
        else:
            self.width_spring.set_target(Float32(340.0))
            self.height_spring.set_target(Float32(116.0))
            self.radius_spring.set_target(Float32(22.0))

    def set_progress(mut self, progress_01: Float32):
        var p = max(Float32(0.0), min(Float32(1.0), progress_01))
        self.progress_spring.set_target(p)

    def toggle_expanded(mut self):
        if self.state == ISLAND_EXPANDED:
            self.set_state(ISLAND_COMPACT)
        else:
            self.set_state(ISLAND_EXPANDED)

    def step(mut self, dt: Float32, mode: Int = UI_ANIM_NORMAL):
        _ = self.width_spring.step(dt, mode)
        _ = self.height_spring.step(dt, mode)
        _ = self.radius_spring.step(dt, mode)
        _ = self.progress_spring.step(dt, mode)
        if self.state == ISLAND_PROGRESS and mode == UI_ANIM_NORMAL:
            self.spinner_rad += dt * Float32(5.5)
            if self.spinner_rad > Float32(6.2831853):
                self.spinner_rad -= Float32(6.2831853)

    def is_settled(self, mode: Int = UI_ANIM_NORMAL) -> Bool:
        """Returns True when all capsule springs have settled and no spinner is animating."""
        if self.state == ISLAND_PROGRESS and mode == UI_ANIM_NORMAL:
            return False
        return (
            self.width_spring.is_settled()
            and self.height_spring.is_settled()
            and self.radius_spring.is_settled()
            and self.progress_spring.is_settled()
        )

    def bounds(self, anchor_cx: Float32, top_y: Float32) -> Tuple[Float32, Float32, Float32, Float32]:
        var w = self.width_spring.value
        var h = self.height_spring.value
        return (anchor_cx - w * Float32(0.5), top_y, w, h)

    def hit_test(self, px: Float32, py: Float32, anchor_cx: Float32, top_y: Float32) -> Bool:
        var b = self.bounds(anchor_cx, top_y)
        return _pt_in_rect(px, py, b[0], b[1], b[2], b[3])

    def render_rect(self, mut dl: UiDrawList, theme: StudioTheme, r: RectF):
        """Renders `DynamicIsland` centered inside a `FlexTree` / `UiContext` layout rect."""
        self.render(dl, theme, r.x + r.w * Float32(0.5), r.y)

    def render(self, mut dl: UiDrawList, theme: StudioTheme, anchor_cx: Float32, top_y: Float32):
        var b = self.bounds(anchor_cx, top_y)
        var x = b[0]; var y = b[1]; var w = b[2]; var h = b[3]
        var r = min(self.radius_spring.value, min(w, h) * Float32(0.5))

        dl.add_ambient_shadow(x, y, w, h, r, Float32(14.0), 130, Float32(3.0))
        var accent = theme.accent_primary
        if self.state == ISLAND_ALERT:
            accent = theme.status_warn
        elif self.state == ISLAND_PROGRESS:
            accent = theme.agent_active

        if self.state != ISLAND_COMPACT:
            dl.add_glow_rect(x, y, w, h, UInt32(0), with_alpha(accent, 52), r, Float32(8.0))

        dl.add_glass_lens(
            x, y, w, h,
            with_alpha(theme.l4_overlay, 210),
            theme.border_strong,
            r, Float32(1.48), Float32(0.042), Float32(8.0), Float32(4.0),
        )

        # Left status indicator dot / spinner / progress ring
        var ind_cx = x + Float32(18.0)
        var ind_cy = y + min(h * Float32(0.5), Float32(20.0))
        if self.state == ISLAND_PROGRESS:
            dl.add_progress_ring(
                ind_cx, ind_cy, Float32(7.0), Float32(2.2),
                max(Float32(0.15), self.progress_spring.value),
                accent, with_alpha(theme.border_control, 120), Float32(2.0),
            )
        else:
            dl.add_circle(ind_cx, ind_cy, Float32(4.5), accent)

        # Expanded mode inner action tray
        if self.state == ISLAND_EXPANDED and h > Float32(70.0):
            var tray_x = x + Float32(12.0)
            var tray_y = y + Float32(44.0)
            var tray_w = max(Float32(20.0), w - Float32(24.0))
            var tray_h = max(Float32(24.0), h - Float32(56.0))
            dl.add_recessed_well(tray_x, tray_y, tray_w, tray_h, theme.l1_shell, theme.border_subtle, Float32(10.0))
            # Progress bar inside tray
            var bar_w = max(Float32(8.0), (tray_w - Float32(16.0)) * max(Float32(0.1), self.progress_spring.value))
            dl.add_accent_bar(tray_x + Float32(8.0), tray_y + tray_h - Float32(12.0), bar_w, Float32(4.0), accent, True)


# ---------------------------------------------------------------------------
# 2. Direction-Aware Spring Tabs & Multi-View SpringDrawer
# ---------------------------------------------------------------------------

struct DirectionAwareTabs(Copyable, Movable):
    """Tab bar with spring-sliding active pill and signed directional content transition offset."""
    var labels: List[String]
    var active_index: Int
    var prev_index: Int
    var slide_dir: Int  # +1 moving right, -1 moving left, 0 initial
    var pill_x: UiSpring
    var pill_w: UiSpring
    var content_offset_x: UiSpring

    def __init__(out self):
        self.labels = List[String]()
        self.active_index = 0
        self.prev_index = 0
        self.slide_dir = 0
        self.pill_x = UiSpring.create(Float32(0.0), SpringConfig.tab_pill())
        self.pill_w = UiSpring.create(Float32(80.0), SpringConfig.tab_pill())
        self.content_offset_x = UiSpring.create(Float32(0.0), SpringConfig.snappy())

    def __init__(out self, *, copy: Self):
        self.labels = copy.labels.copy()
        self.active_index = copy.active_index
        self.prev_index = copy.prev_index
        self.slide_dir = copy.slide_dir
        self.pill_x = copy.pill_x
        self.pill_w = copy.pill_w
        self.content_offset_x = copy.content_offset_x

    def add_tab(mut self, label: String):
        self.labels.append(label)

    def select(mut self, idx: Int, slide_px: Float32 = 28.0):
        var n = len(self.labels)
        if n == 0:
            return
        var clamped = max(0, min(n - 1, idx))
        if clamped == self.active_index:
            return
        self.prev_index = self.active_index
        self.slide_dir = 1 if clamped > self.active_index else -1
        self.active_index = clamped
        # Kick content offset from incoming direction toward 0
        self.content_offset_x.snap(Float32(self.slide_dir) * slide_px)
        self.content_offset_x.set_target(Float32(0.0))

    def step(mut self, dt: Float32, x: Float32, w: Float32, mode: Int = UI_ANIM_NORMAL):
        var n = max(1, len(self.labels))
        var pad = Float32(3.0)
        var tab_w = max(Float32(16.0), (w - pad * Float32(2.0)) / Float32(n))
        var target_x = x + pad + Float32(self.active_index) * tab_w
        self.pill_x.set_target(target_x, snap_if_uninit=True)
        self.pill_w.set_target(tab_w, snap_if_uninit=True)
        _ = self.pill_x.step(dt, mode)
        _ = self.pill_w.step(dt, mode)
        _ = self.content_offset_x.step(dt, mode)

    def is_settled(self) -> Bool:
        return (
            self.pill_x.is_settled()
            and self.pill_w.is_settled()
            and self.content_offset_x.is_settled()
        )

    def hit_test(self, px: Float32, py: Float32, x: Float32, y: Float32, w: Float32, h: Float32) -> Int:
        var n = len(self.labels)
        if n == 0 or not _pt_in_rect(px, py, x, y, w, h):
            return -1
        var rel = (px - x) / max(Float32(1.0), w)
        return max(0, min(n - 1, Int(rel * Float32(n))))

    def render(self, mut dl: UiDrawList, theme: StudioTheme, x: Float32, y: Float32, w: Float32, h: Float32):
        var r = min(theme.radius_md, h * Float32(0.5))
        dl.add_recessed_well(x, y, w, h, theme.l1_shell, theme.border_subtle, r)
        var pad = Float32(3.0)
        var ph = max(Float32(8.0), h - pad * Float32(2.0))
        dl.add_card_surface(
            self.pill_x.value, y + pad, self.pill_w.value, ph,
            theme.l3_raised, theme.border_control, max(Float32(2.0), r - Float32(2.0)),
            Float32(1.0), True, True,
        )
        # Subtle bottom accent underline inside active pill
        var bar_w = max(Float32(8.0), self.pill_w.value * Float32(0.45))
        var bar_x = self.pill_x.value + (self.pill_w.value - bar_w) * Float32(0.5)
        dl.add_accent_bar(bar_x, y + h - pad - Float32(2.5), bar_w, Float32(2.0), theme.accent_primary, True)

    def render_rect(self, mut dl: UiDrawList, theme: StudioTheme, r: RectF):
        self.render(dl, theme, r.x, r.y, r.w, r.h)


struct DrawerViewSpec(Copyable, Movable):
    var id: String
    var title: String
    var content_height: Float32

    def __init__(out self, id: String = "root", title: String = "Menu", content_height: Float32 = 180.0):
        self.id = id
        self.title = title
        self.content_height = content_height

    def __init__(out self, *, copy: Self):
        self.id = copy.id
        self.title = copy.title
        self.content_height = copy.content_height


struct SpringDrawer(Copyable, Movable):
    """Family-style multi-view height-morphing overlay drawer with spring push/pop transitions."""
    var is_open: Bool
    var width: Float32
    var stack: List[DrawerViewSpec]
    var height_spring: UiSpring
    var open_spring: UiSpring

    def __init__(out self, width: Float32 = 340.0):
        self.is_open = False
        self.width = width
        self.stack = List[DrawerViewSpec]()
        self.height_spring = UiSpring.create(Float32(180.0), SpringConfig.drawer())
        self.open_spring = UiSpring.create(Float32(0.0), SpringConfig.drawer())

    def __init__(out self, *, copy: Self):
        self.is_open = copy.is_open
        self.width = copy.width
        self.stack = copy.stack.copy()
        self.height_spring = copy.height_spring
        self.open_spring = copy.open_spring

    def push_view(mut self, id: String, title: String, content_height: Float32):
        self.stack.append(DrawerViewSpec(id, title, max(Float32(80.0), content_height)))
        self.height_spring.set_target(max(Float32(80.0), content_height))

    def pop_view(mut self) -> Bool:
        if len(self.stack) <= 1:
            return False
        _ = self.stack.pop()
        self.height_spring.set_target(self.stack[len(self.stack) - 1].content_height)
        return True

    def open(mut self):
        self.is_open = True
        self.open_spring.set_target(Float32(1.0))

    def close(mut self):
        self.is_open = False
        self.open_spring.set_target(Float32(0.0))

    def step(mut self, dt: Float32, mode: Int = UI_ANIM_NORMAL):
        _ = self.height_spring.step(dt, mode)
        _ = self.open_spring.step(dt, mode)

    def is_settled(self) -> Bool:
        return self.height_spring.is_settled() and self.open_spring.is_settled()

    def current_rect(self, viewport_w: Float32, viewport_h: Float32) -> Tuple[Float32, Float32, Float32, Float32]:
        var t = max(Float32(0.0), min(Float32(1.0), self.open_spring.value))
        var w = min(self.width, viewport_w - Float32(24.0))
        var h = self.height_spring.value
        var x = (viewport_w - w) * Float32(0.5)
        var y_open = viewport_h - h - Float32(20.0)
        var y_closed = viewport_h + Float32(24.0)
        var y = y_closed + (y_open - y_closed) * t
        return (x, y, w, h)

    def render(self, mut dl: UiDrawList, theme: StudioTheme, viewport_w: Float32, viewport_h: Float32):
        var t = self.open_spring.value
        if t <= Float32(0.01):
            return
        # Dimmed backdrop scrim
        dl.add_rect(Float32(0.0), Float32(0.0), viewport_w, viewport_h, with_alpha(theme.l0_canvas, Int(t * Float32(120.0))))
        var r = self.current_rect(viewport_w, viewport_h)
        dl.add_ambient_shadow(r[0], r[1], r[2], r[3], Float32(18.0), Float32(18.0), Int(t * Float32(150.0)), Float32(4.0))
        dl.add_glass_panel(
            r[0], r[1], r[2], r[3],
            with_alpha(theme.l4_overlay, 236),
            Float32(18.0), Float32(5.0), Float32(1.0), theme.border_strong, True, True,
        )
        # Top grabber pill
        dl.add_accent_bar(r[0] + (r[2] - Float32(36.0)) * Float32(0.5), r[1] + Float32(8.0), Float32(36.0), Float32(4.0), theme.border_control, True)


# ---------------------------------------------------------------------------
# 3. ShiftCard, TextureCard & FlutedGlassBackdrop
# ---------------------------------------------------------------------------

struct ShiftCard(Copyable, Movable):
    """Double-bezel card that springs open on hover/active to reveal a recessed action tray."""
    var title: String
    var subtitle: String
    var hovered: Bool
    var shift_spring: UiSpring

    def __init__(out self, title: String = "Card", subtitle: String = ""):
        self.title = title
        self.subtitle = subtitle
        self.hovered = False
        self.shift_spring = UiSpring.create(Float32(0.0), SpringConfig.snappy())

    def __init__(out self, *, copy: Self):
        self.title = copy.title
        self.subtitle = copy.subtitle
        self.hovered = copy.hovered
        self.shift_spring = copy.shift_spring

    def set_hovered(mut self, hovered: Bool):
        self.hovered = hovered
        self.shift_spring.set_target(Float32(1.0) if hovered else Float32(0.0))

    def step(mut self, dt: Float32, mode: Int = UI_ANIM_NORMAL):
        _ = self.shift_spring.step(dt, mode)

    def is_settled(self) -> Bool:
        return self.shift_spring.is_settled()

    def hit_test(self, px: Float32, py: Float32, x: Float32, y: Float32, w: Float32, h: Float32) -> Bool:
        return _pt_in_rect(px, py, x, y, w, h)

    def render(self, mut dl: UiDrawList, theme: StudioTheme, x: Float32, y: Float32, w: Float32, h: Float32):
        var t = max(Float32(0.0), min(Float32(1.0), self.shift_spring.value))
        var lift_y = y - t * Float32(4.0)
        dl.add_ambient_shadow(x, lift_y, w, h, Float32(14.0), Float32(10.0) + t * Float32(8.0), 90 + Int(t * Float32(60.0)), Float32(2.0) + t * Float32(3.0))
        # Outer tactile bezel
        var border_c = lerp_rgba8(theme.border_subtle, theme.accent_primary, t * Float32(0.65))
        dl.add_card_surface(x, lift_y, w, h, theme.l1_shell, border_c, Float32(14.0), Float32(1.0), True, False)
        # Inner sliding card surface (compresses slightly upward to expose recessed bottom tray)
        var inset = Float32(5.0)
        var tray_h = t * min(Float32(42.0), h * Float32(0.32))
        var inner_w = max(Float32(12.0), w - inset * Float32(2.0))
        var inner_h = max(Float32(16.0), h - inset * Float32(2.0) - tray_h)
        dl.add_card_surface(x + inset, lift_y + inset, inner_w, inner_h, theme.l2_card, theme.border_control, Float32(10.0), Float32(1.0), True, False)
        if tray_h > Float32(6.0):
            dl.add_recessed_well(
                x + inset, lift_y + inset + inner_h + Float32(3.0),
                inner_w, max(Float32(4.0), tray_h - Float32(3.0)),
                theme.l0_canvas, theme.border_subtle, Float32(8.0),
            )
            dl.add_accent_bar(
                x + inset + Float32(10.0), lift_y + inset + inner_h + tray_h * Float32(0.5),
                Float32(24.0) * t, Float32(3.0), theme.accent_primary, True,
            )

    def render_rect(self, mut dl: UiDrawList, theme: StudioTheme, r: RectF):
        self.render(dl, theme, r.x, r.y, r.w, r.h)


def render_texture_card(
    mut dl: UiDrawList,
    theme: StudioTheme,
    x: Float32,
    y: Float32,
    w: Float32,
    h: Float32,
    header_h: Float32 = 34.0,
    footer_h: Float32 = 30.0,
):
    """Double-bezel Cult TextureCard with recessed hairline header/body/footer bands."""
    dl.add_ambient_shadow(x, y, w, h, Float32(16.0), Float32(12.0), 100, Float32(2.0))
    dl.add_card_surface(x, y, w, h, theme.l1_shell, theme.border_strong, Float32(16.0), Float32(1.0), True, False)
    var pad = Float32(4.0)
    var iw = max(Float32(12.0), w - pad * Float32(2.0))
    var ih = max(Float32(12.0), h - pad * Float32(2.0))
    dl.add_card_surface(x + pad, y + pad, iw, ih, theme.l2_card, theme.border_subtle, Float32(12.0), Float32(1.0), True, False)
    if header_h > Float32(0.0) and header_h < ih - Float32(8.0):
        dl.add_rect(x + pad, y + pad + header_h, iw, Float32(1.0), theme.border_subtle)
    if footer_h > Float32(0.0) and footer_h < ih - header_h - Float32(8.0):
        dl.add_rect(x + pad, y + pad + ih - footer_h, iw, Float32(1.0), theme.border_subtle)


def render_fluted_glass(
    mut dl: UiDrawList,
    theme: StudioTheme,
    x: Float32,
    y: Float32,
    w: Float32,
    h: Float32,
    rib_width: Float32 = 14.0,
    corner_radius: Float32 = 12.0,
):
    """Vertical ribbed refractive fluted-glass panel using GPU Kawase scrim + specular rib bands."""
    dl.add_glass_panel(
        x, y, w, h,
        with_alpha(theme.l3_raised, 150),
        corner_radius, Float32(6.0), Float32(1.0), theme.border_control, True, True,
    )
    var rw = max(Float32(6.0), rib_width)
    var n_ribs = max(1, min(64, Int(w / rw)))
    var eff_rw = w / Float32(n_ribs)
    var spec_hi = rgba8(255, 255, 255, 26)
    var spec_lo = rgba8(0, 0, 0, 22)
    dl.push_clip_f(x, y, x + w, y + h)
    for i in range(n_ribs):
        var rx = x + Float32(i) * eff_rw
        dl.add_rect_styled(
            rx, y, eff_rw, h,
            spec_hi, spec_lo, Float32(0.0), Float32(0.0), Float32(1.0),
            UI_FLAG_HORIZ_GRADIENT,
        )
    dl.pop_clip()


# ---------------------------------------------------------------------------
# 4. Proximity-Magnifying ExpandableDock & Spring-Slotted KanbanBoard
# ---------------------------------------------------------------------------

struct DockItem(Copyable, Movable):
    var id: String
    var label: String
    var accent: UInt32
    var scale_spring: UiSpring
    var active: Bool

    def __init__(out self, id: String = "item", label: String = "", accent: UInt32 = 0):
        self.id = id
        self.label = label
        self.accent = accent
        self.scale_spring = UiSpring.create(Float32(1.0), SpringConfig.snappy())
        self.active = False

    def __init__(out self, *, copy: Self):
        self.id = copy.id
        self.label = copy.label
        self.accent = copy.accent
        self.scale_spring = copy.scale_spring
        self.active = copy.active


struct ExpandableDock(Copyable, Movable):
    """Pointer-proximity cosine-magnifying horizontal dock with spring smoothing."""
    var items: List[DockItem]
    var base_size: Float32
    var gap: Float32
    var max_scale: Float32
    var influence_radius: Float32

    def __init__(
        out self,
        base_size: Float32 = 40.0,
        gap: Float32 = 8.0,
        max_scale: Float32 = 1.55,
        influence_radius: Float32 = 120.0,
    ):
        self.items = List[DockItem]()
        self.base_size = base_size
        self.gap = gap
        self.max_scale = max(Float32(1.0), max_scale)
        self.influence_radius = max(Float32(20.0), influence_radius)

    def __init__(out self, *, copy: Self):
        self.items = copy.items.copy()
        self.base_size = copy.base_size
        self.gap = copy.gap
        self.max_scale = copy.max_scale
        self.influence_radius = copy.influence_radius

    def add_item(mut self, id: String, label: String, accent: UInt32 = 0):
        self.items.append(DockItem(id, label, accent))

    def set_active(mut self, index: Int):
        for i in range(len(self.items)):
            self.items[i].active = (i == index)

    def _total_width(self) -> Float32:
        var n = len(self.items)
        if n == 0:
            return Float32(0.0)
        var w = Float32(16.0) + Float32(n - 1) * self.gap
        for i in range(n):
            w += self.base_size * self.items[i].scale_spring.value
        return w

    def step(
        mut self,
        dt: Float32,
        pointer_x: Float32,
        pointer_y: Float32,
        dock_cx: Float32,
        dock_bottom_y: Float32,
        mode: Int = UI_ANIM_NORMAL,
    ):
        var n = len(self.items)
        if n == 0:
            return
        var near_y = abs(pointer_y - (dock_bottom_y - self.base_size * Float32(0.5))) < self.influence_radius
        var base_w = Float32(n) * self.base_size + Float32(n - 1) * self.gap
        var start_x = dock_cx - base_w * Float32(0.5)
        for i in range(n):
            var item_cx = start_x + Float32(i) * (self.base_size + self.gap) + self.base_size * Float32(0.5)
            var target_s = Float32(1.0)
            if near_y and mode == UI_ANIM_NORMAL:
                var dist = abs(pointer_x - item_cx)
                if dist < self.influence_radius:
                    var u = dist / self.influence_radius
                    var bell = Float32(0.5) * (Float32(1.0) + cos(u * _PI))
                    target_s = Float32(1.0) + (self.max_scale - Float32(1.0)) * bell
            self.items[i].scale_spring.set_target(target_s)
            _ = self.items[i].scale_spring.step(dt, mode)

    def is_settled(self) -> Bool:
        for i in range(len(self.items)):
            if not self.items[i].scale_spring.is_settled():
                return False
        return True

    def hit_test(self, px: Float32, py: Float32, dock_cx: Float32, dock_bottom_y: Float32) -> Int:
        var w = self._total_width()
        var cur_x = dock_cx - w * Float32(0.5) + Float32(8.0)
        for i in range(len(self.items)):
            var sz = self.base_size * self.items[i].scale_spring.value
            var iy = dock_bottom_y - Float32(8.0) - sz
            if _pt_in_rect(px, py, cur_x, iy, sz, sz):
                return i
            cur_x += sz + self.gap
        return -1

    def render(self, mut dl: UiDrawList, theme: StudioTheme, dock_cx: Float32, dock_bottom_y: Float32):
        var n = len(self.items)
        if n == 0:
            return
        var w = self._total_width()
        var h = self.base_size + Float32(16.0)
        var x = dock_cx - w * Float32(0.5)
        var y = dock_bottom_y - h
        dl.add_ambient_shadow(x, y, w, h, Float32(18.0), Float32(14.0), 120, Float32(3.0))
        dl.add_glass_panel(x, y, w, h, with_alpha(theme.l4_overlay, 210), Float32(18.0), Float32(4.0), Float32(1.0), theme.border_strong, True, True)

        var cur_x = x + Float32(8.0)
        for i in range(n):
            ref it = self.items[i]
            var sz = self.base_size * it.scale_spring.value
            var iy = dock_bottom_y - Float32(8.0) - sz
            var fill = it.accent if (it.accent >> 24) != 0 else theme.l3_raised
            dl.add_card_surface(cur_x, iy, sz, sz, fill, theme.border_control, sz * Float32(0.26), Float32(1.0), True, True)
            if it.active:
                dl.add_circle(cur_x + sz * Float32(0.5), dock_bottom_y - Float32(3.5), Float32(2.5), theme.accent_primary)
            cur_x += sz + self.gap


struct KanbanCard(Copyable, Movable):
    var id: String
    var title: String
    var column: Int
    var row: Int
    var accent: UInt32
    var y_spring: UiSpring

    def __init__(out self, id: String = "c0", title: String = "", column: Int = 0, row: Int = 0, accent: UInt32 = 0):
        self.id = id
        self.title = title
        self.column = column
        self.row = row
        self.accent = accent
        self.y_spring = UiSpring.create(Float32(row) * Float32(64.0), SpringConfig.snappy())

    def __init__(out self, *, copy: Self):
        self.id = copy.id
        self.title = copy.title
        self.column = copy.column
        self.row = copy.row
        self.accent = copy.accent
        self.y_spring = copy.y_spring


struct KanbanBoard(Copyable, Movable):
    """Multi-column drag-and-drop spring-slotted Kanban board widget."""
    var columns: List[String]
    var cards: List[KanbanCard]
    var dragging_card_idx: Int
    var drag_x: Float32
    var drag_y: Float32

    def __init__(out self):
        self.columns = List[String]()
        self.cards = List[KanbanCard]()
        self.dragging_card_idx = -1
        self.drag_x = Float32(0.0)
        self.drag_y = Float32(0.0)

    def __init__(out self, *, copy: Self):
        self.columns = copy.columns.copy()
        self.cards = copy.cards.copy()
        self.dragging_card_idx = copy.dragging_card_idx
        self.drag_x = copy.drag_x
        self.drag_y = copy.drag_y

    def add_column(mut self, title: String) -> Int:
        var idx = len(self.columns)
        self.columns.append(title)
        return idx

    def _column_count(self, col: Int) -> Int:
        var c = 0
        for i in range(len(self.cards)):
            if self.cards[i].column == col:
                c += 1
        return c

    def add_card(mut self, id: String, title: String, column: Int, accent: UInt32 = 0) -> Int:
        var col = max(0, min(max(0, len(self.columns) - 1), column))
        var row = self._column_count(col)
        var idx = len(self.cards)
        self.cards.append(KanbanCard(id, title, col, row, accent))
        return idx

    def _reindex_columns(mut self):
        for col in range(len(self.columns)):
            var r = 0
            for i in range(len(self.cards)):
                if self.cards[i].column == col:
                    self.cards[i].row = r
                    r += 1

    def move_card(mut self, card_id: String, dst_col: Int) -> Bool:
        if dst_col < 0 or dst_col >= len(self.columns):
            return False
        for i in range(len(self.cards)):
            if self.cards[i].id == card_id:
                self.cards[i].column = dst_col
                self._reindex_columns()
                return True
        return False

    def step(mut self, dt: Float32, mode: Int = UI_ANIM_NORMAL):
        var slot_h = Float32(64.0)
        for i in range(len(self.cards)):
            self.cards[i].y_spring.set_target(Float32(self.cards[i].row) * slot_h)
            _ = self.cards[i].y_spring.step(dt, mode)

    def is_settled(self) -> Bool:
        if self.dragging_card_idx >= 0:
            return False
        for i in range(len(self.cards)):
            if not self.cards[i].y_spring.is_settled():
                return False
        return True

    def render(self, mut dl: UiDrawList, theme: StudioTheme, x: Float32, y: Float32, w: Float32, h: Float32):
        var ncols = len(self.columns)
        if ncols == 0:
            return
        var gap = Float32(10.0)
        var col_w = max(Float32(80.0), (w - gap * Float32(ncols - 1)) / Float32(ncols))
        for ci in range(ncols):
            var cx = x + Float32(ci) * (col_w + gap)
            dl.add_recessed_well(cx, y, col_w, h, theme.l1_shell, theme.border_subtle, Float32(10.0))
            # Column header band
            dl.add_rect(cx + Float32(8.0), y + Float32(28.0), col_w - Float32(16.0), Float32(1.0), theme.border_subtle)
        for i in range(len(self.cards)):
            ref c = self.cards[i]
            var cx = x + Float32(c.column) * (col_w + gap) + Float32(8.0)
            var cy = y + Float32(36.0) + c.y_spring.value
            var cw = max(Float32(40.0), col_w - Float32(16.0))
            var ch = Float32(54.0)
            dl.add_card_surface(cx, cy, cw, ch, theme.l2_card, theme.border_control, Float32(8.0), Float32(1.0), True, True)
            var bar_c = c.accent if (c.accent >> 24) != 0 else theme.accent_primary
            dl.add_accent_bar(cx + Float32(4.0), cy + Float32(8.0), Float32(3.0), ch - Float32(16.0), bar_c, True)


# ---------------------------------------------------------------------------
# 5. Animated Typography: NumberTicker, ScrambleText & TextReveal
# ---------------------------------------------------------------------------

struct NumberTicker(Copyable, ImplicitlyCopyable, Movable):
    """Spring-smoothed numeric HUD/telemetry counter with deterministic formatting."""
    var spring: UiSpring

    def __init__(out self, initial: Float32 = 0.0):
        self.spring = UiSpring.create(initial, SpringConfig.snappy())

    def set_value(mut self, target: Float32):
        self.spring.set_target(target)

    def step(mut self, dt: Float32, mode: Int = UI_ANIM_NORMAL) -> Float32:
        return self.spring.step(dt, mode)

    def is_settled(self) -> Bool:
        return self.spring.is_settled()

    def formatted(self, decimals: Int = 1, suffix: String = "") -> String:
        var d = max(0, min(4, decimals))
        var pow10 = 1
        for _ in range(d):
            pow10 *= 10
        var scaled = Int(round(Float64(self.spring.value) * Float64(pow10)))
        var neg = scaled < 0
        var a = -scaled if neg else scaled
        if d == 0:
            return ("-" if neg else "") + String(a) + suffix
        var whole = a // pow10
        var frac = a % pow10
        var fs = String(frac)
        while fs.byte_length() < d:
            var updated_fs = "0" + fs
            fs = updated_fs^
        return ("-" if neg else "") + String(whole) + "." + fs + suffix


struct ScrambleText(Copyable, Movable):
    """Deterministic left-to-right glyph scramble reveal (snaps cleanly under reduced motion)."""
    var target: String
    var duration: Float32
    var elapsed: Float32
    var seed: UInt32

    def __init__(out self, text: String = "", duration: Float32 = 0.45, seed: UInt32 = 42):
        self.target = text
        self.duration = max(Float32(0.05), duration)
        self.elapsed = Float32(0.0)
        self.seed = seed

    def __init__(out self, *, copy: Self):
        self.target = copy.target
        self.duration = copy.duration
        self.elapsed = copy.elapsed
        self.seed = copy.seed

    def set_target(mut self, text: String):
        self.target = text
        self.elapsed = Float32(0.0)

    def step(mut self, dt: Float32, mode: Int = UI_ANIM_NORMAL):
        if mode == UI_ANIM_INSTANT or mode == UI_ANIM_REDUCED:
            self.elapsed = self.duration
        else:
            self.elapsed = min(self.duration, self.elapsed + max(Float32(0.0), dt))

    def is_done(self) -> Bool:
        return self.elapsed >= self.duration

    def is_settled(self) -> Bool:
        return self.is_done()

    def current_text(self) -> String:
        var b = self.target.as_bytes()
        var n = len(b)
        if n == 0 or self.elapsed >= self.duration:
            return self.target
        var progress = self.elapsed / self.duration
        var locked = Int(progress * Float32(n))
        var frame_tick = UInt32(Int(self.elapsed * Float32(30.0)))
        var out = List[UInt8]()
        var glyphs = String("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789#$%&*+").as_bytes()
        var gn = len(glyphs)
        for i in range(n):
            if i < locked or b[i] == 32:
                out.append(b[i])
            else:
                var h = (UInt32(i) * UInt32(2654435761)) ^ (frame_tick * UInt32(2246822519)) ^ self.seed
                out.append(glyphs[Int(h % UInt32(gn))])
        return String(unsafe_from_utf8=out)


struct TextReveal(Copyable, Movable):
    """Per-character staggered alpha & vertical slide reveal respecting reduced motion."""
    var text: String
    var stagger_sec: Float32
    var char_dur_sec: Float32
    var slide_px: Float32
    var elapsed: Float32

    def __init__(
        out self,
        text: String = "",
        stagger_sec: Float32 = 0.03,
        char_dur_sec: Float32 = 0.18,
        slide_px: Float32 = 8.0,
    ):
        self.text = text
        self.stagger_sec = max(Float32(0.005), stagger_sec)
        self.char_dur_sec = max(Float32(0.02), char_dur_sec)
        self.slide_px = slide_px
        self.elapsed = Float32(0.0)

    def __init__(out self, *, copy: Self):
        self.text = copy.text
        self.stagger_sec = copy.stagger_sec
        self.char_dur_sec = copy.char_dur_sec
        self.slide_px = copy.slide_px
        self.elapsed = copy.elapsed

    def total_duration(self) -> Float32:
        var n = max(1, self.text.byte_length())
        return Float32(n - 1) * self.stagger_sec + self.char_dur_sec

    def step(mut self, dt: Float32, mode: Int = UI_ANIM_NORMAL):
        if mode == UI_ANIM_INSTANT or mode == UI_ANIM_REDUCED:
            self.elapsed = self.total_duration()
        else:
            self.elapsed = min(self.total_duration(), self.elapsed + max(Float32(0.0), dt))

    def char_alpha(self, idx: Int) -> Float32:
        var t0 = Float32(idx) * self.stagger_sec
        var u = max(Float32(0.0), min(Float32(1.0), (self.elapsed - t0) / self.char_dur_sec))
        return u * u * (Float32(3.0) - Float32(2.0) * u)

    def char_offset_y(self, idx: Int) -> Float32:
        return (Float32(1.0) - self.char_alpha(idx)) * self.slide_px

    def is_done(self) -> Bool:
        return self.elapsed >= self.total_duration()

    def is_settled(self) -> Bool:
        return self.is_done()
