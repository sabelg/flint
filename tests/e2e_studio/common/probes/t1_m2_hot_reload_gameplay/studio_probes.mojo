from std.sys import argv
from flint.app import FLINT_PLUGIN_API_VERSION, PodComponentSchema, PodFieldDesc
from flint.input import ACTION_BOOL, InputContext, InputMap
from flint.platform.input import InputState
from flint.render.font import SdfFont
from flint.render.plugin import PointLightComponent
from flint.render.render_world import RENDER_TIER_0_HEADLESS_SIMD
from flint.studio import (
    FIELD_F32,
    FIELD_INT,
    FlintStudioState,
    GIZMO_MODE_TRANSLATE,
    PIE_PLAYING,
    emit_studio_ui_draw_list,
)
from flint.ui.context import UI_KEY_DELETE
from flint.ui.draw_list import UiDrawList

def _run_pie_hr(project_root: String, so_v1: String, so_v2: String) raises:
    if Int(FLINT_PLUGIN_API_VERSION) != 2:
        raise Error("FLINT_PLUGIN_API_VERSION must be 2")
    var studio = FlintStudioState(headless=True, render_tier=RENDER_TIER_0_HEADLESS_SIMD, width=160, height=120, project_root=project_root)
    var eid = studio.spawn_entity("ReflectionTarget")
    if not studio.is_alive_id(eid):
        raise Error("spawn_entity failed")

    # 1. PodComponentSchema + PodFieldDesc registration & validation
    var schema = PodComponentSchema("GameplayStats", 8, 4)
    if not schema.add_field(PodFieldDesc("hp", FIELD_F32, 0, 4)):
        raise Error("add_field hp failed")
    if not schema.add_field(PodFieldDesc("score", FIELD_INT, 4, 4)):
        raise Error("add_field score failed")
    if not schema.validate() or not studio.register_pod_schema(schema):
        raise Error("PodComponentSchema registration failed")

    # 2. Reflection Inspector Add/Remove Component on live entity (built-in + POD schema)
    if not studio.add_component_by_name(eid, "PointLightComponent"):
        raise Error("add_component_by_name(PointLightComponent) failed")
    var ent = studio.resolve_entity(eid)
    if not studio.app.world.has[PointLightComponent](ent):
        raise Error("PointLightComponent not present after add_component_by_name")
    if not studio.remove_component_by_name(eid, "PointLightComponent"):
        raise Error("remove_component_by_name(PointLightComponent) failed")
    if studio.app.world.has[PointLightComponent](ent):
        raise Error("PointLightComponent still present after remove_component_by_name")
    if not studio.add_component_by_name(eid, "GameplayStats"):
        raise Error("add_component_by_name(GameplayStats) failed")
    if not studio.remove_component_by_name(eid, "GameplayStats"):
        raise Error("remove_component_by_name(GameplayStats) failed")

    # 3. Studio PIE hot-reload v1 -> v2 WITHOUT recreating FlintStudioState
    if not studio.pie_play() or studio.pie.mode != PIE_PLAYING:
        raise Error("pie_play failed")
    if not studio.load_gameplay_plugin(so_v1):
        raise Error("Studio PIE load v1 .so failed: " + studio.hot_reload_host.last_error)
    _ = studio.step_pie_frame(Float32(1.0 / 60.0))
    _ = studio.step_pie_frame(Float32(1.0 / 60.0))
    var r_v1 = studio.app.resources.get_raw_ptr(UInt64(0xE4E26700000000A1))
    if r_v1 == 0 or Pointer[Int64, ImmutAnyOrigin](unsafe_from_address=r_v1)[unsafe_offset=0] != 12:
        raise Error("v1 Studio PIE step behavior did not run (expected counter 12)")

    # Swap to v2 on the SAME FlintStudioState while PIE stays active
    if not studio.reload_gameplay_plugin(so_v2):
        raise Error("Studio PIE hot-reload v2 .so failed: " + studio.hot_reload_host.last_error)
    if studio.pie.mode != PIE_PLAYING or not studio.is_alive_id(eid):
        raise Error("Studio PIE exited or entity lost on hot-reload")
    _ = studio.step_pie_frame(Float32(1.0 / 60.0))
    _ = studio.step_pie_frame(Float32(1.0 / 60.0))
    var r_v2 = studio.app.resources.get_raw_ptr(UInt64(0xE4E26700000000A1))
    if r_v2 == 0 or Pointer[Int64, ImmutAnyOrigin](unsafe_from_address=r_v2)[unsafe_offset=0] != 212:
        raise Error("v2 Studio PIE reload did not preserve state & apply +100 step delta (expected 212)")

    if not studio.pie_stop() or not studio.is_alive_id(eid):
        raise Error("pie_stop failed after hot-reload")
    studio.shutdown()

def _run_input_map() raises:
    var studio = FlintStudioState(headless=True, render_tier=RENDER_TIER_0_HEADLESS_SIMD, width=640, height=480)
    var eid = studio.spawn_entity("InputMapUiTarget")
    studio.select_entity(eid)
    studio.gizmo_mode = GIZMO_MODE_TRANSLATE

    var ctx = InputContext("Gameplay", 0, False)
    ctx.bind_key("Jump", 32)  # Space
    _ = studio.input_map.register_action("Jump", ACTION_BOOL)
    studio.input_map.add_context(ctx^)
    studio.input_map.push_context("Gameplay")

    studio.open_input_map_panel()
    if not studio.begin_input_rebind("Gameplay", "Jump"):
        raise Error("begin_input_rebind failed")

    var ui = UiDrawList()
    var font = SdfFont()
    var inp_neutral = InputState()
    inp_neutral.begin_frame()
    emit_studio_ui_draw_list(ui, studio, 0, font, 640, 480, input=inp_neutral, dt=Float32(1.0 / 60.0))
    if len(studio.ui_ctx.draw_list.prims) == 0:
        raise Error("InputMap UI panel emitted zero draw primitives")
    if not studio.ui_ctx.wants_keyboard():
        raise Error("InputMap UI rebind capture did not assert ui_ctx.wants_keyboard()")

    # Editor hotkeys must be suppressed while UI panel captures keyboard
    var inp_capture = InputState()
    inp_capture.begin_frame()
    inp_capture.set_logical_key(UI_KEY_DELETE, True)
    inp_capture.set_logical_key(69, True)  # 'E' editor rotate hotkey
    _ = studio.process_editor_input(inp_capture, Float32(1.0 / 60.0))
    if not studio.is_alive_id(eid) or studio.gizmo_mode != GIZMO_MODE_TRANSLATE:
        raise Error("editor hotkeys leaked while InputMap UI panel captured keyboard")

    # Rebind to 'K' (75) and verify persistence via save_json/load_json
    var inp_rebind = InputState()
    inp_rebind.begin_frame()
    inp_rebind.set_logical_key(75, True)
    emit_studio_ui_draw_list(ui, studio, 0, font, 640, 480, input=inp_rebind, dt=Float32(1.0 / 60.0))

    var saved_json = studio.input_map.save_json()
    var reloaded = InputMap()
    if not reloaded.load_json(saved_json):
        raise Error("rebound InputMap save_json/load_json failed")
    var inp_test = InputState()
    inp_test.begin_frame()
    inp_test.set_logical_key(75, True)
    reloaded.update(inp_test, Float32(1.0 / 60.0))
    if not reloaded.just_pressed("Jump"):
        raise Error("rebound key 'K' did not trigger Jump after InputMap UI rebind + JSON reload")
    studio.shutdown()

def main() raises:
    var args = argv()
    if len(args) < 2:
        raise Error("usage: studio_probes <pie_hr|input_map> ...")
    var mode = String(args[1])
    if mode == "pie_hr":
        if len(args) < 5:
            raise Error("usage: studio_probes pie_hr <project_root> <so_v1> <so_v2>")
        _run_pie_hr(String(args[2]), String(args[3]), String(args[4]))
    elif mode == "input_map":
        _run_input_map()
    else:
        raise Error("unknown studio_probes mode: " + mode)
