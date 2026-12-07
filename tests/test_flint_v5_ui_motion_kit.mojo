"""Flint Engine v5 Animated UI Motion Kit Verification Suite (`test_flint_v5_ui_motion_kit.mojo`).

Verifies all 5 Cult-UI-inspired GPU SDF UI capabilities (`flint.ui.motion_kit`):
  1. `DynamicIsland`: spring morph across Compact/Progress/Alert/Expanded, hit-test & SDF primitives
  2. `DirectionAwareTabs` & `SpringDrawer`: signed directional slide, pill tracking, multi-view push/pop
  3. `ShiftCard`, `render_texture_card` & `render_fluted_glass`: hover lift tray & ribbed glass ribs
  4. `ExpandableDock` & `KanbanBoard`: pointer-proximity cosine magnification & card slot reindexing
  5. `NumberTicker`, `ScrambleText` & `TextReveal`: spring formatting & reduced/instant motion compliance
"""
from std.math import abs
from std.testing import assert_equal, assert_false, assert_true

from flint.ui.animator import UI_ANIM_INSTANT, UI_ANIM_NORMAL, UI_ANIM_REDUCED
from flint.ui.draw_list import UiDrawList
from flint.ui.motion_kit import (
    ISLAND_ALERT,
    ISLAND_COMPACT,
    ISLAND_EXPANDED,
    ISLAND_PROGRESS,
    DirectionAwareTabs,
    DynamicIsland,
    ExpandableDock,
    KanbanBoard,
    NumberTicker,
    ScrambleText,
    ShiftCard,
    SpringDrawer,
    TextReveal,
    render_fluted_glass,
    render_texture_card,
)
from flint.ui.theme import theme_by_name


def test_dynamic_island_morph_and_render() raises:
    var theme = theme_by_name("Flint Obsidian")
    var dl = UiDrawList()
    var island = DynamicIsland("Cooking Assets")
    assert_equal(island.state, ISLAND_COMPACT)
    assert_true(island.hit_test(Float32(640.0), Float32(24.0), Float32(640.0), Float32(12.0)))
    assert_false(island.hit_test(Float32(100.0), Float32(24.0), Float32(640.0), Float32(12.0)))

    island.set_state(ISLAND_PROGRESS, "Cooking .flpk", "42 / 100")
    island.set_progress(Float32(0.65))
    for _ in range(30):
        island.step(Float32(1.0 / 60.0), UI_ANIM_NORMAL)
    assert_true(island.width_spring.value > Float32(220.0))
    assert_true(island.spinner_rad > Float32(0.5))
    island.render(dl, theme, Float32(640.0), Float32(12.0))
    var n_prog = len(dl.prims)
    assert_true(n_prog >= 4)

    island.toggle_expanded()
    assert_equal(island.state, ISLAND_EXPANDED)
    island.step(Float32(0.016), UI_ANIM_INSTANT)
    assert_true(abs(island.width_spring.value - Float32(340.0)) < Float32(0.5))
    assert_true(abs(island.height_spring.value - Float32(116.0)) < Float32(0.5))
    island.render(dl, theme, Float32(640.0), Float32(12.0))
    assert_true(len(dl.prims) > n_prog + 4)

    island.set_state(ISLAND_ALERT, "Shader Warning")
    island.step(Float32(0.016), UI_ANIM_INSTANT)
    assert_true(abs(island.width_spring.value - Float32(276.0)) < Float32(0.5))


def test_direction_aware_tabs_and_spring_drawer() raises:
    var theme = theme_by_name("Flint Obsidian")
    var dl = UiDrawList()
    var tabs = DirectionAwareTabs()
    tabs.add_tab("Scene")
    tabs.add_tab("Assets")
    tabs.add_tab("Agents")
    tabs.step(Float32(0.016), Float32(20.0), Float32(300.0), UI_ANIM_INSTANT)
    assert_equal(tabs.hit_test(Float32(260.0), Float32(30.0), Float32(20.0), Float32(16.0), Float32(300.0), Float32(32.0)), 2)

    tabs.select(2)
    assert_equal(tabs.slide_dir, 1)
    assert_true(tabs.content_offset_x.value > Float32(10.0))
    for _ in range(30):
        tabs.step(Float32(1.0 / 60.0), Float32(20.0), Float32(300.0), UI_ANIM_NORMAL)
    assert_true(abs(tabs.content_offset_x.value) < Float32(1.0))
    assert_true(tabs.pill_x.value > Float32(200.0))
    tabs.render(dl, theme, Float32(20.0), Float32(16.0), Float32(300.0), Float32(32.0))
    assert_true(len(dl.prims) >= 3)

    tabs.select(0)
    assert_equal(tabs.slide_dir, -1)

    # SpringDrawer push/pop height morph
    var drawer = SpringDrawer(Float32(360.0))
    drawer.push_view("root", "Actions", Float32(160.0))
    drawer.open()
    drawer.step(Float32(0.016), UI_ANIM_INSTANT)
    var r0 = drawer.current_rect(Float32(1280.0), Float32(720.0))
    assert_true(abs(r0[3] - Float32(160.0)) < Float32(1.0))

    drawer.push_view("confirm", "Confirm Export", Float32(280.0))
    drawer.step(Float32(0.016), UI_ANIM_INSTANT)
    var r1 = drawer.current_rect(Float32(1280.0), Float32(720.0))
    assert_true(abs(r1[3] - Float32(280.0)) < Float32(1.0))

    var before = len(dl.prims)
    drawer.render(dl, theme, Float32(1280.0), Float32(720.0))
    assert_true(len(dl.prims) >= before + 4)

    assert_true(drawer.pop_view())
    drawer.step(Float32(0.016), UI_ANIM_INSTANT)
    assert_true(abs(drawer.height_spring.value - Float32(160.0)) < Float32(1.0))


def test_shift_card_texture_card_and_fluted_glass() raises:
    var theme = theme_by_name("Paper Light")
    var dl = UiDrawList()
    var card = ShiftCard("Meshlet Pack", "64v/124t")
    card.set_hovered(True)
    for _ in range(30):
        card.step(Float32(1.0 / 60.0), UI_ANIM_NORMAL)
    assert_true(card.shift_spring.value > Float32(0.9))
    card.render(dl, theme, Float32(40.0), Float32(40.0), Float32(220.0), Float32(140.0))
    var n_card = len(dl.prims)
    assert_true(n_card >= 5)

    render_texture_card(dl, theme, Float32(280.0), Float32(40.0), Float32(220.0), Float32(160.0))
    assert_true(len(dl.prims) >= n_card + 4)

    var before_fg = len(dl.prims)
    render_fluted_glass(dl, theme, Float32(520.0), Float32(40.0), Float32(200.0), Float32(160.0), Float32(16.0))
    assert_true(len(dl.prims) >= before_fg + 10)


def test_expandable_dock_and_kanban_board() raises:
    var theme = theme_by_name("Flint Obsidian")
    var dl = UiDrawList()
    var dock = ExpandableDock(Float32(40.0), Float32(8.0), Float32(1.55), Float32(120.0))
    dock.add_item("scene", "Scene")
    dock.add_item("assets", "Assets")
    dock.add_item("vfx", "VFX")
    dock.add_item("cad", "CAD")
    dock.add_item("rig", "Rig")
    dock.set_active(2)

    # Hover dead-center over item 2 (dock_cx = 640, dock_bottom_y = 700)
    for _ in range(30):
        dock.step(Float32(1.0 / 60.0), Float32(640.0), Float32(680.0), Float32(640.0), Float32(700.0), UI_ANIM_NORMAL)
    assert_true(dock.items[2].scale_spring.value > Float32(1.45))
    assert_true(dock.items[2].scale_spring.value > dock.items[1].scale_spring.value)
    assert_true(dock.items[1].scale_spring.value > dock.items[0].scale_spring.value)
    assert_equal(dock.hit_test(Float32(640.0), Float32(670.0), Float32(640.0), Float32(700.0)), 2)

    dock.render(dl, theme, Float32(640.0), Float32(700.0))
    assert_true(len(dl.prims) >= 8)

    # KanbanBoard column moves & spring slot animation
    var kb = KanbanBoard()
    var c_todo = kb.add_column("Todo")
    var c_prog = kb.add_column("In Progress")
    var c_done = kb.add_column("Done")
    _ = kb.add_card("t1", "Bake NavMesh", c_todo)
    _ = kb.add_card("t2", "Cook .flvfx", c_todo)
    _ = kb.add_card("t3", "Export STEP", c_prog)
    assert_true(kb.move_card("t1", c_done))
    kb.step(Float32(0.016), UI_ANIM_INSTANT)
    assert_equal(kb.cards[0].column, c_done)
    assert_equal(kb.cards[1].row, 0)  # t2 slid up to row 0 in Todo!
    assert_true(abs(kb.cards[1].y_spring.value) < Float32(0.5))
    var before_kb = len(dl.prims)
    kb.render(dl, theme, Float32(20.0), Float32(80.0), Float32(600.0), Float32(360.0))
    assert_true(len(dl.prims) >= before_kb + 10)


def test_animated_typography_and_reduced_motion() raises:
    # NumberTicker
    var tick = NumberTicker(Float32(0.0))
    tick.set_value(Float32(144.5))
    _ = tick.step(Float32(0.016), UI_ANIM_INSTANT)
    assert_equal(tick.formatted(1, " FPS"), "144.5 FPS")

    # ScrambleText: mid-flight preserves length, finishes at exact target, snaps on reduced motion
    var scr = ScrambleText("FLINT ENGINE", Float32(0.40))
    scr.step(Float32(0.15), UI_ANIM_NORMAL)
    assert_equal(scr.current_text().byte_length(), 12)
    assert_false(scr.is_done())
    scr.step(Float32(0.30), UI_ANIM_NORMAL)
    assert_true(scr.is_done())
    assert_equal(scr.current_text(), "FLINT ENGINE")

    var scr_red = ScrambleText("REDUCED MOTION", Float32(0.50))
    scr_red.step(Float32(0.001), UI_ANIM_REDUCED)
    assert_true(scr_red.is_done())
    assert_equal(scr_red.current_text(), "REDUCED MOTION")

    # TextReveal: staggered monotonicity + reduced motion instant complete
    var rev = TextReveal("HELLO", Float32(0.05), Float32(0.20), Float32(10.0))
    rev.step(Float32(0.10), UI_ANIM_NORMAL)
    assert_true(rev.char_alpha(0) > rev.char_alpha(2))
    assert_true(rev.char_offset_y(0) < rev.char_offset_y(2))
    rev.step(Float32(0.001), UI_ANIM_REDUCED)
    assert_true(rev.is_done())
    assert_true(abs(rev.char_alpha(4) - Float32(1.0)) < Float32(1e-5))


def main() raises:
    test_dynamic_island_morph_and_render()
    print("  [PASS] test_dynamic_island_morph_and_render")
    test_direction_aware_tabs_and_spring_drawer()
    print("  [PASS] test_direction_aware_tabs_and_spring_drawer")
    test_shift_card_texture_card_and_fluted_glass()
    print("  [PASS] test_shift_card_texture_card_and_fluted_glass")
    test_expandable_dock_and_kanban_board()
    print("  [PASS] test_expandable_dock_and_kanban_board")
    test_animated_typography_and_reduced_motion()
    print("  [PASS] test_animated_typography_and_reduced_motion")
    print("ALL 5 UI MOTION KIT TESTS PASSED")
