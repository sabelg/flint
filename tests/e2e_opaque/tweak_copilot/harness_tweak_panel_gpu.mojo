"""F1 TweakPanel GPU (UiDrawList + Resource) 4-Tier Opaque-Box E2E Harness.

Covers F1 Tier 1 (6 cases), Tier 2 (8 cases), and Tier 4 (1 scenario) = 15 cases.
Strictly opaque-box: uses only public APIs on TweakPanel, UiDrawList, SdfFont,
ScalableRenderer, EngineApp, and InputState.
"""
from std.collections import List
from std.ffi import external_call
from std.math import isfinite
from std.sys import argv
from std.testing import assert_equal, assert_false, assert_true

from flint.app import (
    AppConfig,
    EngineApp,
    Resources,
    STAGE_UPDATE,
)
from flint.core.jobs import JobPool
from flint.devtools.tweaks import TWEAK_KEY_TOGGLE, TweakPanel
from flint.ecs import ParallelCommands, World, comp_hash64
from flint.platform.input import InputState
from flint.platform.os import env_value, make_dirs, remove_file
from flint.render.font import SdfFont
from flint.render.render_world import (
    RENDER_TIER_0_HEADLESS_SIMD,
    RENDER_TIER_2_AAA_VISBUFFER_RT,
    RenderWorld,
    ScalableRenderer,
)
from flint.render.simd_canvas import SimdCanvas
from flint.render.ui_cpu_raster import rasterize_ui_draw_list_cpu
from flint.text.sdf_bake import bake_font, dsf_bytes
from flint.text.ttf import TrueTypeFont
from flint.ui.draw_list import PRIM_GLYPH, PRIM_SHAPE, UiDrawList

comptime SYSTEM_TTF_PATH: String = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"


def _parse_args() -> Tuple[String, String]:
    var tier = String("all")
    var flt = String("")
    var args = argv()
    var i = 1
    while i < len(args):
        var a = String(args[i])
        if a == "--tier" and i + 1 < len(args):
            tier = String(args[i + 1])
            i += 2
            continue
        elif a == "--filter" and i + 1 < len(args):
            flt = String(args[i + 1])
            i += 2
            continue
        i += 1
    return (tier^, flt^)


def _should_run(id: String, flt: String) -> Bool:
    if flt.byte_length() == 0:
        return True
    return id.find(flt).or_else(-1) >= 0


def _make_sample_panel(path: String = "f1_tweaks.cfg", visible: Bool = True) -> TweakPanel:
    var p = TweakPanel(path=path, visible=visible)
    _ = p.number("camera.distance", 10.5, 4.0, 30.0, 0.5)
    _ = p.integer("enemies.count", 5, 1, 50)
    _ = p.toggle("lighting.shadows", True)
    var opts = List[String]()
    opts.append("none")
    opts.append("warm")
    opts.append("noir")
    _ = p.choice("look.filter", opts^)
    _ = p.action("enemies.spawn")
    return p^


def _load_valid_sdf_font() raises -> SdfFont:
    var paths = List[String]()
    paths.append(SYSTEM_TTF_PATH)
    paths.append("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf")
    paths.append("/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf")
    paths.append("/usr/share/fonts/truetype/noto/NotoSansMono-Regular.ttf")
    var sdf = SdfFont()
    for i in range(len(paths)):
        if sdf.load_ttf(paths[i], 32, 4):
            return sdf^
    var ttf = TrueTypeFont()
    var loaded = False
    for i in range(len(paths)):
        if ttf.load(paths[i]):
            loaded = True
            break
    assert_true(loaded, "failed to load any fallback system TTF")
    var codes = List[Int]()
    for c in range(32, 127):
        codes.append(c)
    var atlas = bake_font(ttf, codes, 32, 4, atlas_width=512)
    var dsf = dsf_bytes(atlas)
    assert_true(sdf.load_bytes(dsf))
    return sdf^


def _count_prims_of_kind(ui: UiDrawList, kind: UInt32) -> Int:
    var cnt = 0
    for i in range(ui.count()):
        if (ui.prims[i].header & UInt32(0xF)) == kind:
            cnt += 1
    return cnt


# ============================================================================
# TIER 1: HAPPY PATH (6 cases)
# ============================================================================

def t1_f1_ui_draw_list_bitmap_fallback_emits_opaque_argb8_rects() raises:
    var p = _make_sample_panel(visible=True)
    var ui = UiDrawList()
    p.render(ui, 1280, 720)
    assert_equal(p.canvas_w, 1280)
    assert_equal(p.canvas_h, 720)
    assert_true(ui.count() > 0)
    assert_equal(len(ui.clip_stack), 0)

    var shapes = _count_prims_of_kind(ui, PRIM_SHAPE)
    var glyphs = _count_prims_of_kind(ui, PRIM_GLYPH)
    assert_true(shapes > 0)
    assert_equal(glyphs, 0)

    for i in range(ui.count()):
        ref pr = ui.prims[i]
        if (pr.header & UInt32(0xF)) == PRIM_SHAPE:
            assert_true((pr.fill_rgba8 >> 24) > UInt32(0), "PRIM_SHAPE alpha must be non-zero 0xAARRGGBB")


def t1_f1_ui_draw_list_with_valid_sdf_font_emits_glyphs() raises:
    var p = _make_sample_panel(visible=True)
    var sdf = _load_valid_sdf_font()
    assert_true(sdf.valid)
    var ui = UiDrawList()
    p.render(ui, 1280, 720, font_slot=0, font=sdf)
    assert_equal(len(ui.clip_stack), 0)
    var shapes = _count_prims_of_kind(ui, PRIM_SHAPE)
    var glyphs = _count_prims_of_kind(ui, PRIM_GLYPH)
    assert_true(shapes > 0)
    assert_true(glyphs > 0, "valid SdfFont must emit PRIM_GLYPH commands")
    for i in range(ui.count()):
        ref pr = ui.prims[i]
        if (pr.header & UInt32(0xF)) == PRIM_GLYPH:
            assert_equal((pr.header >> 4) & UInt32(0xFFF), UInt32(0))


def t1_f1_cpu_rasterizer_and_scalable_renderer_pixels() raises:
    var p = _make_sample_panel(visible=True)
    var ui = UiDrawList()
    p.render(ui, 640, 360)

    var canvas = SimdCanvas(640, 360)
    var blank = canvas.pixels[0]
    var fonts = List[SdfFont]()
    rasterize_ui_draw_list_cpu(canvas, ui, fonts)

    var cx = p.panel_x() + p.panel_width() // 2
    var cy = p.panel_y() + p.panel_height() // 2
    var non_blank = 0
    for y in range(p.panel_y(), min(360, p.panel_y() + p.panel_height())):
        for x in range(p.panel_x(), min(640, p.panel_x() + p.panel_width())):
            if canvas.pixels[y * 640 + x] != blank:
                non_blank += 1
    assert_true(non_blank > 100, "rasterize_ui_draw_list_cpu must draw visible panel pixels")
    assert_true(canvas.pixels[cy * 640 + cx] != blank)

    var ren = ScalableRenderer(RENDER_TIER_0_HEADLESS_SIMD, width=640, height=360)
    var rw = RenderWorld()
    assert_true(ren.render_world(rw, ui, capture_readback=True))
    var px = ren.readback_pixels()
    assert_equal(len(px), 640 * 360)
    assert_true(px[cy * 640 + cx] != blank)
    ren.shutdown()


def _sys_f1_ecs_probe(
    _w: Pointer[World, MutAnyOrigin],
    r_ptr: Pointer[Resources, MutAnyOrigin],
    _p: Pointer[JobPool, MutAnyOrigin],
    _c: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    ref res = r_ptr[unsafe_offset=0]
    var tp = res.get_ptr_mut[TweakPanel]()
    if tp:
        _ = tp.value()[unsafe_offset=0].set("camera.distance", 19.0)


def t1_f1_resource_trait_ecs_integration() raises:
    assert_equal(TweakPanel.RESOURCE_ID, comp_hash64("flint.devtools.TweakPanel"))
    var app = EngineApp(AppConfig(title="F1Resource", headless=True))
    app.insert_resource[TweakPanel](_make_sample_panel(visible=True))
    _ = app.add_system(STAGE_UPDATE, "f1_ecs_probe", _sys_f1_ecs_probe)
    app.step_one_frame(Float32(1.0 / 60.0))
    var tp = app.resources.get_ptr[TweakPanel]()
    assert_true(Bool(tp))
    assert_equal(tp.value()[unsafe_offset=0].get("camera.distance"), Float32(19.0))
    app.shutdown()


def t1_f1_ab_mode_changed_badge_and_hot_states() raises:
    var p = _make_sample_panel(visible=True)
    var ui_base = UiDrawList()
    p.render(ui_base, 1280, 720)
    var base_cnt = ui_base.count()

    assert_true(p.set("camera.distance", 22.0))
    assert_equal(p.changed_count(), 1)
    p.ab_step()

    var inp = InputState()
    inp.begin_frame()
    inp.move_mouse(Float32(p.panel_x() + p.panel_width() // 2), Float32(p.panel_y() + 3 * p.row_height()))
    _ = p.handle_input(inp)

    var ui_rich = UiDrawList()
    p.render(ui_rich, 1280, 720)
    assert_true(ui_rich.count() > base_cnt, "A/B badge + changed badge + hot highlight should add prims")


def t1_f1_vulkan_tier_or_fallback_render_world() raises:
    var sdf = _load_valid_sdf_font()
    var ren = ScalableRenderer(RENDER_TIER_2_AAA_VISBUFFER_RT, width=640, height=360)
    var slot = ren.register_ui_font(sdf)
    assert_true(slot >= 0)
    var p = _make_sample_panel(visible=True)
    var ui = UiDrawList()
    p.render(ui, 640, 360, font_slot=slot, font=sdf)
    var rw = RenderWorld()
    assert_true(ren.tier == RENDER_TIER_0_HEADLESS_SIMD or ren.uses_vulkan())
    assert_true(ren.render_world(rw, ui, capture_readback=True, force_readback=True))
    var px = ren.readback_pixels()
    assert_equal(len(px), 640 * 360)
    ren.shutdown()


# ============================================================================
# TIER 2: BOUNDARY & CORNER CASES (8 cases)
# ============================================================================

def t2_f1_visible_false_emits_zero_prims() raises:
    var p = _make_sample_panel(visible=False)
    var ui = UiDrawList()
    p.render(ui, 1280, 720)
    assert_equal(ui.count(), 0)
    assert_equal(p.canvas_w, 1280)
    assert_equal(p.canvas_h, 720)
    assert_equal(len(ui.clip_stack), 0)


def t2_f1_empty_and_overlong_labels() raises:
    var p = TweakPanel(visible=True)
    _ = p.number("", 1.0, 0.0, 10.0)
    _ = p.toggle(".", False)
    _ = p.toggle("group.", True)
    var long_name = String("verylonggroup.")
    for _ in range(10):
        long_name += "extremely_long_label_"
    var long_opts = List[String]()
    long_opts.append("super_duper_long_option_alpha_beta_gamma_delta")
    long_opts.append("second_long_option")
    _ = p.choice(long_name, long_opts^)

    var ui = UiDrawList()
    p.render(ui, 800, 600)
    assert_equal(len(ui.clip_stack), 0)
    assert_true(ui.count() > 0)
    for i in range(ui.count()):
        ref pr = ui.prims[i]
        assert_true(isfinite(pr.x0) and isfinite(pr.y0) and isfinite(pr.x1) and isfinite(pr.y1))


def t2_f1_tiny_and_degenerate_viewports() raises:
    var p = _make_sample_panel(visible=True)
    var dims = List[Tuple[Int, Int]]()
    dims.append((160, 100))
    dims.append((64, 64))
    dims.append((0, 0))
    dims.append((-32, -32))
    for di in range(len(dims)):
        var ui = UiDrawList()
        p.render(ui, dims[di][0], dims[di][1])
        assert_equal(len(ui.clip_stack), 0)
        for i in range(ui.count()):
            ref pr = ui.prims[i]
            assert_true(isfinite(pr.x0) and isfinite(pr.y0) and isfinite(pr.x1) and isfinite(pr.y1))

    var ui64 = UiDrawList()
    p.render(ui64, 64, 64)
    var canvas = SimdCanvas(64, 64)
    var fonts = List[SdfFont]()
    rasterize_ui_draw_list_cpu(canvas, ui64, fonts)


def t2_f1_font_slot_minus_one_vs_invalid_font() raises:
    var p = _make_sample_panel(visible=True)
    var invalid = SdfFont()
    assert_false(invalid.valid)
    var ui1 = UiDrawList()
    p.render(ui1, 640, 360, font_slot=0, font=invalid)
    assert_equal(_count_prims_of_kind(ui1, PRIM_GLYPH), 0)
    assert_true(_count_prims_of_kind(ui1, PRIM_SHAPE) > 0)

    var valid = _load_valid_sdf_font()
    var ui2 = UiDrawList()
    p.render(ui2, 640, 360, font_slot=-1, font=valid)
    assert_equal(_count_prims_of_kind(ui2, PRIM_GLYPH), 0)
    assert_true(_count_prims_of_kind(ui2, PRIM_SHAPE) > 0)

    var canvas = SimdCanvas(640, 360)
    var fonts = List[SdfFont]()
    rasterize_ui_draw_list_cpu(canvas, ui1, fonts)
    var cx = p.panel_x() + p.panel_width() // 2
    var cy = p.panel_y() + p.panel_height() // 2
    assert_true(canvas.pixels[cy * 640 + cx] != canvas.pixels[0])


def t2_f1_pointer_scale_hidpi_and_downscale() raises:
    var p = TweakPanel(visible=True)
    _ = p.toggle("fx.enabled", False)
    var ui = UiDrawList()
    p.render(ui, 2560, 1440)

    # Logical mouse on 2.0x HiDPI should hit panel right control column; unscaled half-coords outside panel should miss.
    var hit_x = Float32(p.panel_x() + p.panel_width() - 24) / Float32(2.0)
    var hit_found = False
    for y_px in range(p.panel_y() + 2 * p.row_height(), p.panel_y() + p.panel_height(), 4):
        var inp = InputState()
        inp.begin_frame()
        inp.move_mouse(hit_x, Float32(y_px) / Float32(2.0))
        inp.set_mouse(0, True)
        if p.handle_input(inp, pointer_scale=Float32(2.0)):
            if p.on("fx.enabled"):
                hit_found = True
                break
    assert_true(hit_found, "pointer_scale=2.0 should map logical coords onto panel toggle")

    # Downscale 0.5x
    var hit_down = False
    var hit_x_half = Float32(p.panel_x() + p.panel_width() - 24) / Float32(0.5)
    for y_px in range(p.panel_y() + 2 * p.row_height(), p.panel_y() + p.panel_height(), 4):
        var inp = InputState()
        inp.begin_frame()
        inp.move_mouse(hit_x_half, Float32(y_px) / Float32(0.5))
        inp.set_mouse(0, True)
        if p.handle_input(inp, pointer_scale=Float32(0.5)):
            if not p.on("fx.enabled"):
                hit_down = True
                break
    assert_true(hit_down, "pointer_scale=0.5 should map logical coords back onto panel toggle")


def t2_f1_out_of_bounds_clicks_and_slider_drag_off_panel() raises:
    var p = TweakPanel(visible=True)
    _ = p.number("sun.angle", 10.0, 0.0, 90.0, 1.0)
    var ui = UiDrawList()
    p.render(ui, 1280, 720)

    var inp_oob = InputState()
    inp_oob.begin_frame()
    inp_oob.move_mouse(Float32(-50.0), Float32(-50.0))
    inp_oob.set_mouse(0, True)
    assert_false(p.handle_input(inp_oob))

    inp_oob.begin_frame()
    inp_oob.move_mouse(Float32(5000.0), Float32(5000.0))
    inp_oob.set_mouse(0, True)
    assert_false(p.handle_input(inp_oob))

    # Sweep inside control area until slider drag engages (p.dragging >= 0)
    var started_drag = False
    var drag_y = Float32(0.0)
    var x_start = p.panel_x() + (p.panel_width() * 3) // 5
    var x_end = p.panel_x() + p.panel_width() - 40
    for y_px in range(p.panel_y() + 2 * p.row_height(), p.panel_y() + p.panel_height(), 4):
        for x_px in range(x_start, x_end, 8):
            var inp = InputState()
            inp.begin_frame()
            inp.move_mouse(Float32(x_px), Float32(y_px))
            inp.set_mouse(0, True)
            _ = p.handle_input(inp)
            if p.dragging >= 0:
                started_drag = True
                drag_y = Float32(y_px)
                break
        if started_drag:
            break
    assert_true(started_drag, "pressing on slider track must start drag")

    # Move far right off-panel while held: should clamp to 90.0 and return True
    var inp_hold = InputState()
    inp_hold.begin_frame()
    inp_hold.move_mouse(Float32(5000.0), drag_y)
    inp_hold.set_mouse(0, True)
    assert_true(p.handle_input(inp_hold))
    assert_equal(p.get("sun.angle"), Float32(90.0))

    # Release off-panel: returns False and clears dragging
    var inp_rel = InputState()
    inp_rel.begin_frame()
    inp_rel.move_mouse(Float32(5000.0), drag_y)
    inp_rel.set_mouse(0, False)
    assert_false(p.handle_input(inp_rel))
    assert_equal(p.dragging, -1)


def t2_f1_custom_toggle_key_isolation() raises:
    var p = _make_sample_panel(visible=False)
    var inp = InputState()
    inp.begin_frame()
    inp.set_key(TWEAK_KEY_TOGGLE, True)
    assert_false(p.handle_input(inp, Float32(1.0), toggle_key=298))
    assert_false(p.visible)

    inp.begin_frame()
    inp.set_key(TWEAK_KEY_TOGGLE, False)
    inp.set_key(298, True)
    assert_true(p.handle_input(inp, Float32(1.0), toggle_key=298))
    assert_true(p.visible)


def t2_f1_scroll_overflow_and_group_collapse_clip() raises:
    var p = TweakPanel(visible=True)
    for g in range(4):
        for k in range(8):
            _ = p.number("grp" + String(g) + ".val" + String(k), Float32(k), 0.0, 20.0, 0.5)

    var ui = UiDrawList()
    p.render(ui, 1280, 360)
    assert_equal(len(ui.clip_stack), 0)

    var inp = InputState()
    inp.begin_frame()
    # Position pointer over the panel title row (non-numeric) so wheel scrolls the panel
    inp.move_mouse(Float32(p.panel_x() + 20), Float32(p.panel_y() + 8))
    inp.wheel = Float32(-3.0)
    assert_true(p.handle_input(inp))
    assert_true(p.scroll > 0)

    p.toggle_group("grp0")
    assert_true(p.is_collapsed("grp0"))
    var ui2 = UiDrawList()
    p.render(ui2, 1280, 360)
    assert_equal(len(ui2.clip_stack), 0)
    var px0 = Float32(p.panel_x()) - Float32(1.0)
    var py0 = Float32(p.panel_y()) - Float32(1.0)
    var px1 = Float32(p.panel_x() + p.panel_width()) + Float32(1.0)
    var py1 = Float32(p.panel_y() + p.panel_height()) + Float32(1.0)
    for i in range(ui2.count()):
        ref pr = ui2.prims[i]
        if (pr.header & UInt32(0xF)) == PRIM_SHAPE:
            assert_true(pr.x0 >= px0 and pr.y0 >= py0 and pr.x1 <= px1 and pr.y1 <= py1)


# ============================================================================
# TIER 4: REAL-WORLD STANDALONE WORKFLOW (1 scenario)
# ============================================================================

def t4_wf_game_developer_live_tweak_save_reload() raises:
    var tmp_base = env_value("TMPDIR")
    if tmp_base.byte_length() == 0:
        tmp_base = "/tmp"
    var root_dir = tmp_base + "/flint_e2e_tweak_" + String(Int(external_call["getpid", Int32]()))
    var wf_dir = root_dir + "/wf_tweak"
    _ = make_dirs(wf_dir)
    var cfg = wf_dir + "/tweaks.cfg"
    _ = remove_file(cfg)
    try:
        var sdf = _load_valid_sdf_font()

        # Session 1: toggle open via F6, adjust slider, toggle lighting, A/B compare, save
        var p = _make_sample_panel(path=cfg, visible=False)
        var ren = ScalableRenderer(RENDER_TIER_0_HEADLESS_SIMD, width=640, height=360)
        try:
            var slot = ren.register_ui_font(sdf)
            var rw = RenderWorld()

            var inp = InputState()
            inp.begin_frame()
            inp.set_key(TWEAK_KEY_TOGGLE, True)
            assert_true(p.handle_input(inp))
            assert_true(p.visible)

            p.ab_step()
            assert_true(p.set("camera.distance", 21.5))
            assert_true(p.set("lighting.shadows", 0.0))
            p.ab_step()
            assert_equal(p.ab_label(), "A")
            assert_equal(p.get("camera.distance"), Float32(10.5))
            p.ab_step()
            assert_equal(p.ab_label(), "B")
            assert_equal(p.get("camera.distance"), Float32(21.5))
            p.ab_end()
            assert_true(p.save())

            var ui = UiDrawList()
            p.render(ui, 640, 360, font_slot=slot, font=sdf)
            assert_true(ren.render_world(rw, ui, capture_readback=True))
            var live_px = ren.readback_pixels()
            assert_equal(len(live_px), 640 * 360)

            # Golden headless mode (visible=False) emits 0 panel prims even when tweaks.cfg exists
            var p_gold = _make_sample_panel(path=cfg, visible=False)
            assert_equal(p_gold.load(), 4)
            assert_equal(p_gold.get("camera.distance"), Float32(21.5))
            assert_false(p_gold.on("lighting.shadows"))
            var ui_gold = UiDrawList()
            p_gold.render(ui_gold, 640, 360, font_slot=slot, font=sdf)
            assert_equal(ui_gold.count(), 0)
            assert_true(ren.render_world(rw, ui_gold, capture_readback=True))
            var gold_px = ren.readback_pixels()
            var diffs = 0
            for i in range(len(gold_px)):
                if gold_px[i] != live_px[i]:
                    diffs += 1
            assert_true(diffs > 100)
        finally:
            ren.shutdown()
    finally:
        _ = remove_file(cfg)
        _ = external_call["rmdir", Int32](wf_dir.as_c_string_span())
        _ = external_call["rmdir", Int32](root_dir.as_c_string_span())


def main() raises:
    var parsed = _parse_args()
    var tier = parsed[0]
    var flt = parsed[1]
    var passed = 0
    var failed = 0

    if tier == "1" or tier == "all":
        if _should_run("t1_f1_ui_draw_list_bitmap_fallback_emits_opaque_argb8_rects", flt):
            try:
                t1_f1_ui_draw_list_bitmap_fallback_emits_opaque_argb8_rects()
                print("[PASS] t1_f1_ui_draw_list_bitmap_fallback_emits_opaque_argb8_rects")
                passed += 1
            except e:
                print("[FAIL] t1_f1_ui_draw_list_bitmap_fallback_emits_opaque_argb8_rects: " + String(e))
                failed += 1
        if _should_run("t1_f1_ui_draw_list_with_valid_sdf_font_emits_glyphs", flt):
            try:
                t1_f1_ui_draw_list_with_valid_sdf_font_emits_glyphs()
                print("[PASS] t1_f1_ui_draw_list_with_valid_sdf_font_emits_glyphs")
                passed += 1
            except e:
                print("[FAIL] t1_f1_ui_draw_list_with_valid_sdf_font_emits_glyphs: " + String(e))
                failed += 1
        if _should_run("t1_f1_cpu_rasterizer_and_scalable_renderer_pixels", flt):
            try:
                t1_f1_cpu_rasterizer_and_scalable_renderer_pixels()
                print("[PASS] t1_f1_cpu_rasterizer_and_scalable_renderer_pixels")
                passed += 1
            except e:
                print("[FAIL] t1_f1_cpu_rasterizer_and_scalable_renderer_pixels: " + String(e))
                failed += 1
        if _should_run("t1_f1_resource_trait_ecs_integration", flt):
            try:
                t1_f1_resource_trait_ecs_integration()
                print("[PASS] t1_f1_resource_trait_ecs_integration")
                passed += 1
            except e:
                print("[FAIL] t1_f1_resource_trait_ecs_integration: " + String(e))
                failed += 1
        if _should_run("t1_f1_ab_mode_changed_badge_and_hot_states", flt):
            try:
                t1_f1_ab_mode_changed_badge_and_hot_states()
                print("[PASS] t1_f1_ab_mode_changed_badge_and_hot_states")
                passed += 1
            except e:
                print("[FAIL] t1_f1_ab_mode_changed_badge_and_hot_states: " + String(e))
                failed += 1
        if _should_run("t1_f1_vulkan_tier_or_fallback_render_world", flt):
            try:
                t1_f1_vulkan_tier_or_fallback_render_world()
                print("[PASS] t1_f1_vulkan_tier_or_fallback_render_world")
                passed += 1
            except e:
                print("[FAIL] t1_f1_vulkan_tier_or_fallback_render_world: " + String(e))
                failed += 1

    if tier == "2" or tier == "all":
        if _should_run("t2_f1_visible_false_emits_zero_prims", flt):
            try:
                t2_f1_visible_false_emits_zero_prims()
                print("[PASS] t2_f1_visible_false_emits_zero_prims")
                passed += 1
            except e:
                print("[FAIL] t2_f1_visible_false_emits_zero_prims: " + String(e))
                failed += 1
        if _should_run("t2_f1_empty_and_overlong_labels", flt):
            try:
                t2_f1_empty_and_overlong_labels()
                print("[PASS] t2_f1_empty_and_overlong_labels")
                passed += 1
            except e:
                print("[FAIL] t2_f1_empty_and_overlong_labels: " + String(e))
                failed += 1
        if _should_run("t2_f1_tiny_and_degenerate_viewports", flt):
            try:
                t2_f1_tiny_and_degenerate_viewports()
                print("[PASS] t2_f1_tiny_and_degenerate_viewports")
                passed += 1
            except e:
                print("[FAIL] t2_f1_tiny_and_degenerate_viewports: " + String(e))
                failed += 1
        if _should_run("t2_f1_font_slot_minus_one_vs_invalid_font", flt):
            try:
                t2_f1_font_slot_minus_one_vs_invalid_font()
                print("[PASS] t2_f1_font_slot_minus_one_vs_invalid_font")
                passed += 1
            except e:
                print("[FAIL] t2_f1_font_slot_minus_one_vs_invalid_font: " + String(e))
                failed += 1
        if _should_run("t2_f1_pointer_scale_hidpi_and_downscale", flt):
            try:
                t2_f1_pointer_scale_hidpi_and_downscale()
                print("[PASS] t2_f1_pointer_scale_hidpi_and_downscale")
                passed += 1
            except e:
                print("[FAIL] t2_f1_pointer_scale_hidpi_and_downscale: " + String(e))
                failed += 1
        if _should_run("t2_f1_out_of_bounds_clicks_and_slider_drag_off_panel", flt):
            try:
                t2_f1_out_of_bounds_clicks_and_slider_drag_off_panel()
                print("[PASS] t2_f1_out_of_bounds_clicks_and_slider_drag_off_panel")
                passed += 1
            except e:
                print("[FAIL] t2_f1_out_of_bounds_clicks_and_slider_drag_off_panel: " + String(e))
                failed += 1
        if _should_run("t2_f1_custom_toggle_key_isolation", flt):
            try:
                t2_f1_custom_toggle_key_isolation()
                print("[PASS] t2_f1_custom_toggle_key_isolation")
                passed += 1
            except e:
                print("[FAIL] t2_f1_custom_toggle_key_isolation: " + String(e))
                failed += 1
        if _should_run("t2_f1_scroll_overflow_and_group_collapse_clip", flt):
            try:
                t2_f1_scroll_overflow_and_group_collapse_clip()
                print("[PASS] t2_f1_scroll_overflow_and_group_collapse_clip")
                passed += 1
            except e:
                print("[FAIL] t2_f1_scroll_overflow_and_group_collapse_clip: " + String(e))
                failed += 1

    if tier == "4" or tier == "all":
        if _should_run("t4_wf_game_developer_live_tweak_save_reload", flt):
            try:
                t4_wf_game_developer_live_tweak_save_reload()
                print("[PASS] t4_wf_game_developer_live_tweak_save_reload")
                passed += 1
            except e:
                print("[FAIL] t4_wf_game_developer_live_tweak_save_reload: " + String(e))
                failed += 1

    print("[SUMMARY] " + String(passed) + "/" + String(passed + failed) + " passed")
    if failed > 0:
        raise Error("harness_tweak_panel_gpu failed")
