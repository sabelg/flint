"""The tweak panel: registering, reading, the mouse, saving, A/B and drawing."""
from std.ffi import external_call
from std.math import abs
from std.testing import assert_equal, assert_false, assert_true
from flint.app.engine_app import AppConfig, EngineApp
from flint.devtools.tweaks import (
    TWEAK_KEY_TOGGLE,
    TweakPanel,
    show_number,
)
from flint.ecs.world import comp_hash64
from flint.platform.input import InputState
from flint.platform.os import make_dirs, read_bytes, remove_file
from flint.render.font import SdfFont
from flint.render.render_world import (
    RENDER_TIER_0_HEADLESS_SIMD,
    RENDER_TIER_2_AAA_VISBUFFER_RT,
    RenderWorld,
    ScalableRenderer,
)
from flint.render.simd_canvas import SimdCanvas
from flint.ui.draw_list import PRIM_GLYPH, UiDrawList


def _panel() -> TweakPanel:
    var p = TweakPanel(path="build/test_tweaks/tweaks.cfg", visible=True)
    _ = p.number("camera.distance", 10.5, 4.0, 30.0, 0.5)
    _ = p.number("camera.fov", 60.0, 30.0, 110.0)
    _ = p.toggle("lighting.shadows", True)
    _ = p.number("lighting.sun_angle", 45.0, 0.0, 90.0, 1.0)
    var filters = List[String]()
    filters.append("none")
    filters.append("warm")
    filters.append("noir")
    _ = p.choice("look.filter", filters^)
    _ = p.integer("enemies.count", 5, 1, 50)
    _ = p.action("enemies.spawn")
    _ = p.action("enemies.clear")
    return p^


def _frame(mut input: InputState, x: Int, y: Int):
    input.begin_frame()
    input.move_mouse(Float32(x), Float32(y))


def _row_y(p: TweakPanel, name: String) -> Int:
    """The middle of the row that shows `name`, as drawn."""
    var rows = p._rows_on_screen()
    var i = p.find(name)
    for r in range(len(rows)):
        if rows[r].kind == 3 and rows[r].index == i:
            return rows[r].y + p.row_height() // 2
    return -1


def test_register_and_read() raises:
    var p = _panel()
    assert_equal(p.get("camera.distance"), Float32(10.5))
    assert_true(p.on("lighting.shadows"))
    assert_equal(p.option("look.filter"), "none")
    assert_equal(p.get_int("enemies.count"), 5)
    # A second registration of a name keeps the first.
    assert_equal(p.number("camera.distance", 99.0, 0.0, 100.0), p.find("camera.distance"))
    assert_equal(p.get("camera.distance"), Float32(10.5))
    assert_equal(p.get("no.such"), Float32(0))
    # Values clamp to their range and snap to their step.
    _ = p.set("camera.distance", 100.0)
    assert_equal(p.get("camera.distance"), Float32(30.0))
    _ = p.set("camera.distance", 7.3)
    assert_equal(p.get("camera.distance"), Float32(7.5))
    _ = p.set("enemies.count", 7.6)
    assert_equal(p.get_int("enemies.count"), 8)
    _ = p.set("lighting.shadows", 0.2)
    assert_true(p.on("lighting.shadows"))
    assert_equal(p.changed_count(), 2)
    p.reset_all()
    assert_equal(p.changed_count(), 0)
    assert_equal(show_number(Float32(1.5)), "1.5")
    assert_equal(show_number(Float32(-0.25)), "-0.25")
    assert_equal(show_number(Float32(12)), "12")


def test_actions_fire_once_per_click() raises:
    var p = _panel()
    assert_false(p.fired("enemies.spawn"))
    p.press("enemies.spawn")
    p.press("enemies.spawn")
    assert_true(p.fired("enemies.spawn"))
    assert_true(p.fired("enemies.spawn"))
    assert_false(p.fired("enemies.spawn"))
    assert_false(p.fired("camera.distance"))


def test_mouse_drives_the_controls() raises:
    var p = _panel()
    var canvas = SimdCanvas(1280, 720)
    p.render(canvas)
    var input = InputState()

    # F6 hides and shows.
    input.begin_frame()
    input.set_key(TWEAK_KEY_TOGGLE, True)
    assert_true(p.handle_input(input))
    assert_false(p.visible)
    input.set_key(TWEAK_KEY_TOGGLE, False)
    input.begin_frame()
    input.set_key(TWEAK_KEY_TOGGLE, True)
    _ = p.handle_input(input)
    assert_true(p.visible)
    input.set_key(TWEAK_KEY_TOGGLE, False)

    # Off the panel the game keeps its input.
    _frame(input, 10, 10)
    assert_false(p.handle_input(input))

    # A click toggles a toggle.
    var ctl_x = p._control_x() + p._control_w() - 4
    var y = _row_y(p, "lighting.shadows")
    assert_true(y > 0)
    _frame(input, ctl_x, y)
    input.set_mouse(0, True)
    assert_true(p.handle_input(input))
    input.set_mouse(0, False)
    assert_false(p.on("lighting.shadows"))

    # A right-click puts the row back.
    _frame(input, ctl_x, y)
    input.set_mouse(1, True)
    _ = p.handle_input(input)
    input.set_mouse(1, False)
    assert_true(p.on("lighting.shadows"))

    # A click on a choice's right half steps forward, its left half back.
    y = _row_y(p, "look.filter")
    _frame(input, ctl_x, y)
    input.set_mouse(0, True)
    _ = p.handle_input(input)
    input.set_mouse(0, False)
    assert_equal(p.option("look.filter"), "warm")
    _frame(input, p._control_x() + 4, y)
    input.set_mouse(0, True)
    _ = p.handle_input(input)
    input.set_mouse(0, False)
    _frame(input, p._control_x() + 4, y)
    input.set_mouse(0, True)
    _ = p.handle_input(input)
    input.set_mouse(0, False)
    assert_equal(p.option("look.filter"), "noir")

    # Dragging a slider follows the pointer to the ends of its range, even off the panel.
    var track = p._slider_track()
    y = _row_y(p, "lighting.sun_angle")
    _frame(input, track[0] + 2, y)
    input.set_mouse(0, True)
    _ = p.handle_input(input)
    assert_true(p.get("lighting.sun_angle") < 5.0)
    _frame(input, 5000, y)
    assert_true(p.handle_input(input))
    assert_equal(p.get("lighting.sun_angle"), Float32(90.0))
    input.set_mouse(0, False)
    _frame(input, 5000, y)
    assert_false(p.handle_input(input))
    assert_equal(p.dragging, -1)

    # The wheel over a slider steps it.
    var before = p.get("lighting.sun_angle")
    _frame(input, track[0] + 10, y)
    input.wheel = -1
    _ = p.handle_input(input)
    assert_equal(p.get("lighting.sun_angle"), before - 1.0)

    # A button click queues one firing.
    y = _row_y(p, "enemies.clear")
    _frame(input, ctl_x, y)
    input.set_mouse(0, True)
    _ = p.handle_input(input)
    input.set_mouse(0, False)
    assert_true(p.fired("enemies.clear"))
    assert_false(p.fired("enemies.clear"))

    # A click on a group heading folds it and its rows leave the screen.
    var rows = p._rows_on_screen()
    var group_y = -1
    for r in range(len(rows)):
        if rows[r].kind == 2:
            group_y = rows[r].y + p.row_height() // 2
            break
    _frame(input, p.panel_x() + 20, group_y)
    input.set_mouse(0, True)
    _ = p.handle_input(input)
    input.set_mouse(0, False)
    assert_true(p.is_collapsed("camera"))
    assert_equal(_row_y(p, "camera.distance"), -1)


def test_save_load_and_ab() raises:
    _ = make_dirs("build/test_tweaks")
    _ = remove_file("build/test_tweaks/tweaks.cfg")
    var p = _panel()
    _ = p.set("camera.fov", 75.0)
    _ = p.set("look.filter", 2.0)
    _ = p.set("lighting.shadows", 0.0)
    assert_true(p.save())
    var written = String(unsafe_from_utf8=read_bytes("build/test_tweaks/tweaks.cfg"))
    assert_true(written.find("camera.fov = 75").or_else(-1) >= 0, written)
    assert_true(written.find("look.filter = noir").or_else(-1) >= 0, written)
    assert_true(written.find("enemies.spawn").or_else(-1) < 0, written)

    var q = _panel()
    assert_equal(q.load(), 6)
    assert_equal(q.get("camera.fov"), Float32(75.0))
    assert_equal(q.option("look.filter"), "noir")
    assert_false(q.on("lighting.shadows"))
    # Unknown names and bad values are skipped.
    assert_equal(q.apply_text("nope = 3\ncamera.fov = banana\n# camera.fov = 40\nlighting.shadows = on\n"), 1)
    assert_true(q.on("lighting.shadows"))

    # A/B: store A, change, then swap between the two.
    var r = _panel()
    r.ab_step()
    _ = r.set("camera.distance", 20.0)
    r.ab_step()
    assert_equal(r.ab_label(), "A")
    assert_equal(r.get("camera.distance"), Float32(10.5))
    r.ab_step()
    assert_equal(r.ab_label(), "B")
    assert_equal(r.get("camera.distance"), Float32(20.0))
    r.ab_end()
    assert_equal(r.ab_label(), "")
    assert_equal(r.get("camera.distance"), Float32(20.0))


def test_drawing() raises:
    var p = _panel()
    var canvas = SimdCanvas(1280, 720)
    p.visible = False
    p.render(canvas)
    var blank = canvas.pixels[200 * 1280 + 1100]
    p.visible = True
    p.render(canvas)
    var x = p.panel_x() + p.panel_width() // 2
    var y = p.panel_y() + p.panel_height() // 2
    assert_true(canvas.pixels[y * 1280 + x] != blank)
    # Small canvases fit the panel; big ones scale its text.
    var tiny = SimdCanvas(320, 200)
    p.render(tiny)
    assert_true(p.panel_height() <= 200)
    var big = SimdCanvas(3708, 2022)
    p.render(big)
    assert_equal(p.text_scale(), 3)
    assert_true(p.panel_x() + p.panel_width() <= 3708)


def test_ui_draw_list_fontless_and_hidden() raises:
    var p = _panel()
    p.visible = False
    var dl_hidden = UiDrawList()
    p.render(dl_hidden, 1920, 1080)
    assert_equal(dl_hidden.count(), 0)
    assert_equal(p.canvas_w, 1920)
    assert_equal(p.canvas_h, 1080)

    p.visible = True
    var dl = UiDrawList()
    p.render(dl, 1280, 720)
    assert_true(dl.count() > 0)
    var glyph_count = 0
    for i in range(len(dl.prims)):
        ref pr = dl.prims[i]
        if Int(pr.header & 0xF) == Int(PRIM_GLYPH):
            glyph_count += 1
        assert_true((pr.fill_rgba8 >> 24) != 0)
    assert_equal(glyph_count, 0)

    var dl_big = UiDrawList()
    p.render(dl_big, 3708, 2022)
    assert_equal(p.text_scale(), 3)
    assert_true(p.panel_x() + p.panel_width() <= 3708)


def test_ui_draw_list_sdf_font() raises:
    var ttf_path = String("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf")
    if len(read_bytes(ttf_path)) == 0:
        ttf_path = String("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    if len(read_bytes(ttf_path)) == 0:
        print("  [SKIP] test_ui_draw_list_sdf_font: DejaVu TTF not found")
        return

    var font = SdfFont()
    assert_true(font.load_ttf(ttf_path, bake_px=44, spread=6))
    var ren = ScalableRenderer(RENDER_TIER_0_HEADLESS_SIMD, width=1280, height=720)
    var slot = ren.register_ui_font(font)
    assert_true(slot >= 0)

    var blank_ui = UiDrawList()
    var rw = RenderWorld()
    _ = ren.render_world(rw, blank_ui)
    var blank_px = ren.readback_pixels()

    var p = _panel()
    var dl_font = UiDrawList()
    p.render(dl_font, 1280, 720, slot, font)
    assert_true(dl_font.count() > 0)
    var glyph_count = 0
    for i in range(len(dl_font.prims)):
        ref pr = dl_font.prims[i]
        if Int(pr.header & 0xF) == Int(PRIM_GLYPH):
            glyph_count += 1
        assert_true((pr.fill_rgba8 >> 24) != 0)
    assert_true(glyph_count > 0)

    _ = ren.render_world(rw, dl_font)
    var px = ren.readback_pixels()
    assert_equal(len(px), 1280 * 720)
    var diff_count = 0
    var x0 = max(0, p.panel_x())
    var y0 = max(0, p.panel_y())
    var x1 = min(1280, p.panel_x() + p.panel_width())
    var y1 = min(720, p.panel_y() + p.panel_height())
    for py in range(y0, y1):
        for px_i in range(x0, x1):
            var idx = py * 1280 + px_i
            if px[idx] != blank_px[idx]:
                diff_count += 1
    assert_true(diff_count > 500)
    ren.shutdown()


def test_anchor_bounds_and_toggle_key() raises:
    var p = _panel()
    p.set_bounds(100, 60, 700, 500)
    var dl = UiDrawList()
    p.render(dl, 1280, 720)
    assert_true(p.panel_x() >= 100)
    assert_true(p.panel_x() + p.panel_width() <= 700)
    assert_true(p.panel_y() >= 60)
    assert_true(p.panel_y() + p.panel_height() <= 500)
    assert_false(p.contains(1200, 30))
    assert_true(p.contains(p.panel_x() + 10, p.panel_y() + 10))

    var input = InputState()
    var ctl_x = p._control_x() + p._control_w() - 4
    var y = _row_y(p, "lighting.shadows")
    assert_true(y >= 60 and y <= 500)
    _frame(input, ctl_x, y)
    input.set_mouse(0, True)
    assert_true(p.handle_input(input))
    input.set_mouse(0, False)
    assert_false(p.on("lighting.shadows"))

    p.clear_bounds()
    var dl2 = UiDrawList()
    p.render(dl2, 1280, 720)
    assert_true(p.panel_x() > 700)
    assert_equal(p.panel_y(), 12 * p.text_scale())

    # Custom toggle_key and disabled (-1) toggle_key.
    input.begin_frame()
    input.set_key(TWEAK_KEY_TOGGLE, True)
    assert_false(p.handle_input(input, 1.0, 296))
    assert_true(p.visible)
    input.set_key(TWEAK_KEY_TOGGLE, False)

    input.begin_frame()
    input.set_key(296, True)
    assert_true(p.handle_input(input, 1.0, 296))
    assert_false(p.visible)
    input.set_key(296, False)

    input.begin_frame()
    input.set_key(TWEAK_KEY_TOGGLE, True)
    assert_false(p.handle_input(input, 1.0, -1))
    assert_false(p.visible)
    input.set_key(TWEAK_KEY_TOGGLE, False)


def test_resource_trait_and_engine_app() raises:
    assert_equal(TweakPanel.RESOURCE_ID, comp_hash64("flint.devtools.TweakPanel"))
    assert_true(TweakPanel.RESOURCE_ID != UInt64(0))
    var cfg = AppConfig(headless=True)
    var app = EngineApp(cfg^)
    var tp = TweakPanel(visible=True)
    _ = tp.number("cam.dist", 10.0, 1.0, 50.0)
    app.insert_resource[TweakPanel](tp^)
    assert_true(app.resources.has[TweakPanel]())
    var ptr_mut = app.resources.get_ptr_mut[TweakPanel]()
    assert_true(Bool(ptr_mut))
    _ = ptr_mut.value()[unsafe_offset=0].set("cam.dist", 22.5)
    var ptr = app.resources.get_ptr[TweakPanel]()
    assert_true(Bool(ptr))
    assert_equal(ptr.value()[unsafe_offset=0].get("cam.dist"), Float32(22.5))
    app.shutdown()


def test_tier0_and_tier2_renderer_pixel_verification() raises:
    var p = _panel()
    var rw = RenderWorld()

    var ren = ScalableRenderer(RENDER_TIER_0_HEADLESS_SIMD, width=1280, height=720)
    var blank_dl = UiDrawList()
    assert_true(ren.render_world(rw, blank_dl))
    var blank_px = ren.readback_pixels()

    var dl = UiDrawList()
    p.render(dl, 1280, 720)
    assert_true(ren.render_world(rw, dl))
    var px = ren.readback_pixels()
    assert_equal(len(px), 1280 * 720)
    var mid_idx = (p.panel_y() + p.panel_height() // 2) * 1280 + (p.panel_x() + p.panel_width() // 2)
    assert_true(px[mid_idx] != blank_px[mid_idx])
    var diff_count = 0
    for py in range(max(0, p.panel_y()), min(720, p.panel_y() + p.panel_height())):
        for px_i in range(max(0, p.panel_x()), min(1280, p.panel_x() + p.panel_width())):
            var idx = py * 1280 + px_i
            if px[idx] != blank_px[idx]:
                diff_count += 1
    assert_true(diff_count > 500)
    assert_equal(px[10 * 1280 + 10], blank_px[10 * 1280 + 10])
    ren.shutdown()

    var gpu_ren = ScalableRenderer(RENDER_TIER_2_AAA_VISBUFFER_RT, width=640, height=360)
    if gpu_ren.uses_vulkan():
        var gpu_blank_dl = UiDrawList()
        assert_true(gpu_ren.render_world(rw, gpu_blank_dl, capture_readback=True, force_readback=True))
        var gpu_blank = gpu_ren.readback_pixels()

        var gpu_dl = UiDrawList()
        p.render(gpu_dl, 640, 360)
        assert_true(gpu_ren.render_world(rw, gpu_dl, capture_readback=True, force_readback=True))
        var gpu_px = gpu_ren.readback_pixels()
        assert_equal(len(gpu_px), 640 * 360)
        var gpu_diff = 0
        for py in range(max(0, p.panel_y()), min(360, p.panel_y() + p.panel_height())):
            for px_i in range(max(0, p.panel_x()), min(640, p.panel_x() + p.panel_width())):
                var idx = py * 640 + px_i
                if gpu_px[idx] != gpu_blank[idx]:
                    gpu_diff += 1
        assert_true(gpu_diff > 500)
    gpu_ren.shutdown()


def test_degenerate_bounds_and_simd_clipping() raises:
    var p = _panel()
    var canvas = SimdCanvas(1280, 720)
    canvas.clear()
    var blank = canvas.pixels.copy()

    # Zero-area, inverted, and offscreen bounds must suppress geometry, hit-testing, and drawing.
    var bad_bounds = List[Tuple[Int, Int, Int, Int]]()
    bad_bounds.append((100, 100, 100, 100))
    bad_bounds.append((500, 500, 100, 100))
    bad_bounds.append((-500, -500, -100, -100))
    bad_bounds.append((2000, 2000, 3000, 3000))
    for i in range(len(bad_bounds)):
        var b = bad_bounds[i]
        p.set_bounds(b[0], b[1], b[2], b[3])
        var dl = UiDrawList()
        p.render(dl, 1280, 720)
        assert_true(p.panel_width() == 0 or p.panel_height() == 0)
        assert_true(p.panel_x() + p.panel_width() <= max(0, min(1280, max(b[0], b[2]))))
        assert_true(p.panel_y() + p.panel_height() <= max(0, min(720, max(b[1], b[3]))))
        assert_false(p.contains(b[0], b[1]))
        assert_false(p.contains(p.panel_x(), p.panel_y()))
        assert_equal(dl.count(), 0)
        p.render(canvas)
        var changed_px = 0
        for k in range(len(canvas.pixels)):
            if canvas.pixels[k] != blank[k]:
                changed_px += 1
        assert_equal(changed_px, 0)

    # 5px tall bounds: panel_y clamps inside bounds, panel_height == 0, 0 prims/pixels.
    p.set_bounds(100, 60, 700, 65)
    var dl_5 = UiDrawList()
    p.render(dl_5, 1280, 720)
    assert_true(p.panel_y() <= 65)
    assert_equal(p.panel_height(), 0)
    assert_true(p.panel_y() + p.panel_height() <= 65)
    assert_false(p.contains(p.panel_x() + 10, 62))
    assert_equal(dl_5.count(), 0)
    p.render(canvas)
    for k in range(len(canvas.pixels)):
        assert_equal(canvas.pixels[k], blank[k])

    # 40px tall bounds: panel_y + panel_height <= 100 and SimdCanvas writes 0 pixels outside (100..700, 60..100).
    p.set_bounds(100, 60, 700, 100)
    var dl_40 = UiDrawList()
    p.render(dl_40, 1280, 720)
    assert_true(p.panel_x() >= 100)
    assert_true(p.panel_x() + p.panel_width() <= 700)
    assert_true(p.panel_y() >= 60)
    assert_true(p.panel_y() + p.panel_height() <= 100)
    p.render(canvas)
    var outside_40 = 0
    for py in range(720):
        for px_i in range(1280):
            var idx = py * 1280 + px_i
            if canvas.pixels[idx] != blank[idx]:
                if px_i < 100 or px_i >= 700 or py < 60 or py >= 100:
                    outside_40 += 1
    assert_equal(outside_40, 0)

    # Narrow 80px bounds: SimdCanvas writes 0 pixels outside (10..90, 50..400) and > 0 inside.
    canvas.clear()
    blank = canvas.pixels.copy()
    p.set_bounds(10, 50, 90, 400)
    p.render(canvas)
    assert_equal(p.panel_x(), 10)
    assert_equal(p.panel_width(), 80)
    assert_true(p.panel_y() >= 50)
    assert_true(p.panel_y() + p.panel_height() <= 400)
    var outside_narrow = 0
    var inside_narrow = 0
    for py in range(720):
        for px_i in range(1280):
            var idx = py * 1280 + px_i
            if canvas.pixels[idx] != blank[idx]:
                if px_i < 10 or px_i >= 90 or py < 50 or py >= 400:
                    outside_narrow += 1
                else:
                    inside_narrow += 1
    assert_equal(outside_narrow, 0)
    assert_true(inside_narrow > 100)


def _check_tier0_bounds_clip(
    mut ren: ScalableRenderer,
    rw: RenderWorld,
    blank_px: List[UInt32],
    bx0: Int,
    by0: Int,
    bx1: Int,
    by1: Int,
    font_slot: Int = -1,
    font: SdfFont = SdfFont(),
) raises:
    var p = _panel()
    p.set_bounds(bx0, by0, bx1, by1)
    var dl = UiDrawList()
    p.render(dl, 1280, 720, font_slot, font)
    assert_equal(len(dl.clip_stack), 0)
    assert_true(dl.count() > 0)
    assert_true(p.panel_x() >= bx0)
    assert_true(p.panel_x() + p.panel_width() <= bx1)
    assert_true(p.panel_y() >= by0)
    assert_true(p.panel_y() + p.panel_height() <= by1)
    assert_true(ren.render_world(rw, dl))
    var px = ren.readback_pixels()
    assert_equal(len(px), 1280 * 720)
    var inside = 0
    var outside = 0
    for py in range(720):
        for px_i in range(1280):
            var idx = py * 1280 + px_i
            if px[idx] != blank_px[idx]:
                if px_i < bx0 or px_i >= bx1 or py < by0 or py >= by1:
                    outside += 1
                else:
                    inside += 1
    assert_equal(outside, 0)
    assert_true(inside > 0)


def test_ui_draw_list_bounds_clipping_and_zero_canvas() raises:
    # Unbounded 0x0 UiDrawList matches SimdCanvas(0, 0): 0 prims and contains(0, 0) == False.
    var p0 = _panel()
    var dl0 = UiDrawList()
    p0.render(dl0, 0, 0)
    assert_equal(dl0.count(), 0)
    assert_equal(len(dl0.clip_stack), 0)
    assert_equal(p0.canvas_w, 0)
    assert_equal(p0.canvas_h, 0)
    assert_false(p0.contains(0, 0))
    assert_false(p0.contains(0, 12))

    var rw = RenderWorld()
    var ren = ScalableRenderer(RENDER_TIER_0_HEADLESS_SIMD, width=1280, height=720)
    var blank_dl = UiDrawList()
    assert_true(ren.render_world(rw, blank_dl))
    var blank_px = ren.readback_pixels()

    var cases = List[Tuple[Int, Int, Int, Int]]()
    cases.append((100, 60, 700, 100))   # short_40px
    cases.append((100, 60, 700, 73))    # short_13px
    cases.append((10, 50, 12, 400))     # ultra_narrow_2px
    cases.append((10, 50, 90, 400))     # narrow_80px
    for i in range(len(cases)):
        var b = cases[i]
        _check_tier0_bounds_clip(ren, rw, blank_px, b[0], b[1], b[2], b[3])

    var ttf_path = String("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf")
    if len(read_bytes(ttf_path)) == 0:
        ttf_path = String("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    if len(read_bytes(ttf_path)) > 0:
        var font = SdfFont()
        assert_true(font.load_ttf(ttf_path, bake_px=44, spread=6))
        var slot = ren.register_ui_font(font)
        assert_true(slot >= 0)
        for i in range(len(cases)):
            var b = cases[i]
            _check_tier0_bounds_clip(ren, rw, blank_px, b[0], b[1], b[2], b[3], slot, font)

    ren.shutdown()


def test_tier5_utf8_clip_narrow_action_rects_and_hidden_drag() raises:
    # 1. Multi-byte UTF-8 clipping in names, choice options, and long paths must not crash.
    var p = TweakPanel(path="/tmp/tést_dir_éééééééééééééééé/tweaks.cfg", visible=True)
    _ = p.number("cam.speed_éééééééééé", 5.0, 0.0, 10.0)
    var opts = List[String]()
    opts.append("日本語のテスト名前です")
    opts.append("🔥🚀✨🎮🎯🎲🧩🎨")
    _ = p.choice("mood.utf8_éééééééé", opts^)
    _ = p.action("act.run_éééééééééé")
    var path_copy = p.path
    p._say(path_copy, 0xECEDEF)

    var dl_utf = UiDrawList()
    p.render(dl_utf, 1280, 720)
    assert_true(dl_utf.count() > 0)
    assert_equal(len(dl_utf.clip_stack), 0)
    var c_utf = SimdCanvas(1280, 720)
    p.render(c_utf)

    # 2. Narrow bounds (pw = 24, 12, 2, 1) must emit strictly positive-area UiDrawList rects.
    p.hot_row = 0
    var widths = List[Int]()
    widths.append(24)
    widths.append(12)
    widths.append(2)
    widths.append(1)
    for wi in range(len(widths)):
        p.set_bounds(10, 50, 10 + widths[wi], 400)
        var dl_narrow = UiDrawList()
        p.render(dl_narrow, 1280, 720)
        for i in range(dl_narrow.count()):
            ref pr = dl_narrow.prims[i]
            assert_true(pr.x1 > pr.x0 and pr.y1 > pr.y0)

    # 3. External visible=False mid-drag must clear dragging so re-showing does not hijack pointer.
    p.clear_bounds()
    var dl_full = UiDrawList()
    p.render(dl_full, 1280, 720)
    var rows = p._rows_on_screen()
    var ry = -1
    for r in range(len(rows)):
        if rows[r].kind == 3 and rows[r].index == 0:
            ry = rows[r].y + p.row_height() // 2
            break
    assert_true(ry > 0)
    var track = p._slider_track()
    var inp = InputState()
    inp.begin_frame()
    inp.move_mouse(Float32(track[0] + 2), Float32(ry))
    inp.set_mouse(0, True)
    _ = p.handle_input(inp)
    assert_equal(p.dragging, 0)
    p.visible = False
    inp.begin_frame()
    inp.move_mouse(Float32(10), Float32(10))
    inp.set_mouse(0, True)
    assert_false(p.handle_input(inp))
    assert_equal(p.dragging, -1)
    p.visible = True
    inp.begin_frame()
    inp.move_mouse(Float32(5000), Float32(10))
    inp.set_mouse(0, True)
    assert_false(p.handle_input(inp))

    # 4. F6 (toggle_key) hide immediately clears hot_row, hot_button, and dragging.
    inp.begin_frame()
    inp.move_mouse(Float32(track[0] + 2), Float32(ry))
    inp.set_mouse(0, False)
    _ = p.handle_input(inp)
    assert_true(p.hot_row >= 0)
    inp.begin_frame()
    inp.set_key(TWEAK_KEY_TOGGLE, True)
    assert_true(p.handle_input(inp))
    assert_false(p.visible)
    assert_equal(p.dragging, -1)
    assert_equal(p.hot_row, -1)
    assert_equal(p.hot_button, -1)
    inp.begin_frame()
    inp.set_key(TWEAK_KEY_TOGGLE, False)
    _ = p.handle_input(inp)

    # Re-open, hover a title button, and hide via F6 to verify hot_button clears immediately too.
    inp.begin_frame()
    inp.set_key(TWEAK_KEY_TOGGLE, True)
    assert_true(p.handle_input(inp))
    assert_true(p.visible)
    inp.begin_frame()
    inp.set_key(TWEAK_KEY_TOGGLE, False)
    _ = p.handle_input(inp)
    var btns = p._title_buttons()
    assert_true(len(btns) > 0)
    var btn_cx = Float32(btns[0][1] + btns[0][2] // 2)
    var btn_cy = Float32(p.panel_y() + p._pad() + p.row_height() // 2)
    inp.begin_frame()
    inp.move_mouse(btn_cx, btn_cy)
    _ = p.handle_input(inp)
    assert_true(p.hot_button != -1)
    inp.begin_frame()
    inp.set_key(TWEAK_KEY_TOGGLE, True)
    assert_true(p.handle_input(inp))
    assert_false(p.visible)
    assert_equal(p.dragging, -1)
    assert_equal(p.hot_row, -1)
    assert_equal(p.hot_button, -1)


def test_tier5_unaligned_default_reset_and_save_load() raises:
    var pid = Int(external_call["getpid", Int32]())
    var tmp_dir = "/tmp/flint_tweaks_r3_" + String(pid)
    var cfg_path = tmp_dir + "/tweaks.cfg"
    _ = remove_file(cfg_path)
    _ = make_dirs(tmp_dir)
    try:
        var p = TweakPanel(path=cfg_path, visible=True)
        _ = p.number("physics.gravity_y", Float32(-9.81), Float32(-30.0), Float32(0.0), Float32(0.1))
        _ = p.number("lighting.exposure", Float32(1.08), Float32(0.1), Float32(4.0), Float32(0.05))
        _ = p.number("camera.distance", Float32(10.5), Float32(4.0), Float32(30.0), Float32(0.5))
        _ = p.toggle("lighting.shadows", True)
        var filters = List[String]()
        filters.append("none")
        filters.append("warm")
        filters.append("noir")
        _ = p.choice("look.filter", filters^, default=1)
        assert_equal(p.changed_count(), 0)

        # Normal non-default set still snaps to step.
        assert_true(p.set("physics.gravity_y", Float32(-9.73)))
        assert_true(p.get("physics.gravity_y") != Float32(-9.73))
        assert_true(abs(p.get("physics.gravity_y") - Float32(-9.7)) < Float32(1e-5))
        assert_true(p.set("lighting.exposure", Float32(1.22)))
        assert_true(p.get("lighting.exposure") != Float32(1.22))
        assert_true(abs(p.get("lighting.exposure") - Float32(1.2)) < Float32(1e-5))
        assert_true(p.set("camera.distance", Float32(14.0)))
        assert_true(p.set("lighting.shadows", Float32(0.0)))
        assert_true(p.set("look.filter", Float32(2.0)))
        assert_equal(p.changed_count(), 5)

        # reset() restores unaligned default exactly without snapping away.
        p.reset("physics.gravity_y")
        assert_equal(p.get("physics.gravity_y"), Float32(-9.81))
        assert_equal(p.tweaks[p.find("physics.gravity_y")].default, Float32(-9.81))
        assert_equal(p.changed_count(), 4)

        # reset_all() restores all defaults (aligned + unaligned + toggle + choice) with changed_count() == 0.
        p.reset_all()
        assert_equal(p.get("physics.gravity_y"), Float32(-9.81))
        assert_equal(p.get("lighting.exposure"), Float32(1.08))
        assert_equal(p.get("camera.distance"), Float32(10.5))
        assert_true(p.on("lighting.shadows"))
        assert_equal(p.option("look.filter"), "warm")
        assert_equal(p.changed_count(), 0)

        # Right-click reset on a rendered row restores unaligned default cleanly.
        var canvas = SimdCanvas(1280, 720)
        p.render(canvas)
        assert_true(p.set("physics.gravity_y", Float32(-5.0)))
        assert_equal(p.changed_count(), 1)
        var gy_y = _row_y(p, "physics.gravity_y")
        assert_true(gy_y > 0)
        var inp = InputState()
        _frame(inp, p._control_x() + 10, gy_y)
        inp.set_mouse(1, True)
        assert_true(p.handle_input(inp))
        inp.set_mouse(1, False)
        assert_equal(p.get("physics.gravity_y"), Float32(-9.81))
        assert_equal(p.changed_count(), 0)

        # save() + load() round-trips unaligned defaults without dirtying changed_count().
        assert_true(p.save())
        var q = TweakPanel(path=cfg_path, visible=True)
        _ = q.number("physics.gravity_y", Float32(-9.81), Float32(-30.0), Float32(0.0), Float32(0.1))
        _ = q.number("lighting.exposure", Float32(1.08), Float32(0.1), Float32(4.0), Float32(0.05))
        _ = q.number("camera.distance", Float32(10.5), Float32(4.0), Float32(30.0), Float32(0.5))
        _ = q.toggle("lighting.shadows", True)
        var filters_q = List[String]()
        filters_q.append("none")
        filters_q.append("warm")
        filters_q.append("noir")
        _ = q.choice("look.filter", filters_q^, default=1)
        assert_equal(q.load(), 5)
        assert_equal(q.get("physics.gravity_y"), Float32(-9.81))
        assert_equal(q.get("lighting.exposure"), Float32(1.08))
        assert_equal(q.get("camera.distance"), Float32(10.5))
        assert_true(q.on("lighting.shadows"))
        assert_equal(q.option("look.filter"), "warm")
        assert_equal(q.changed_count(), 0)
    finally:
        _ = remove_file(cfg_path)
        _ = external_call["rmdir", Int32](tmp_dir.as_c_string_span())


def main() raises:
    test_register_and_read()
    test_actions_fire_once_per_click()
    test_mouse_drives_the_controls()
    test_save_load_and_ab()
    test_drawing()
    test_ui_draw_list_fontless_and_hidden()
    test_ui_draw_list_sdf_font()
    test_anchor_bounds_and_toggle_key()
    test_resource_trait_and_engine_app()
    test_tier0_and_tier2_renderer_pixel_verification()
    test_degenerate_bounds_and_simd_clipping()
    test_ui_draw_list_bounds_clipping_and_zero_canvas()
    test_tier5_utf8_clip_narrow_action_rects_and_hidden_drag()
    test_tier5_unaligned_default_reset_and_save_load()
    print("[PASS] test_flint_v5_tweaks")
