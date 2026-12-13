"""Flint v11-G Live Studio Hardening Regression Tests.

Covers live `FlintStudioState` integration across Tasks 1–4:
  - `#100`: Persistent per-pane offscreen `PaneRenderTarget`s (steady-size reuse, resize-on-change,
            pre-UI `render_viewport_panes_pre_ui`, single-path `pane_pickers[0..4]`).
  - `#089`: `McpServerV2.set_client_peer_pid` auto-triggers `sync_director_auth_sessions` in `poll_jobs`.
  - `#090`: `FlintStudioState.run_live_critic_check` records `GATE_STATUS_UNRENDERED` when web pixels absent.
  - `#101`: Live `StudioCoopBridge` `EDLT_OP_PATCH_COMPONENT` round-trip -> ECS `PointLightComponent` +
            `configure_coop_from_args`.
  - `#063`: Real `CyclesEventTrigger` onset-backed `AudioDeckStepGridCache` + click-toggle `cycles_code` rewrite.
  - `#102`: Live Graph Inspector `GRAPH_MODE_SHADER_IR` sync per selected entity + `apply_world_recipe_eval_to_studio`.
  - `#053`: `MOCAP_BACKEND_RTMPOSE_MBERT` wired into `FlintStudioState._trigger_mocap_capture`.
  - `#075`: `FlintStudioState.sync_brush_sdf_zero_readback_slots` registration hook.
  - `#028`: `FlintStudioState.publish_window_cursor_and_ime` forwarding from generic `UiContext`.
"""
from std.math import abs
from std.testing import assert_equal, assert_false, assert_true
from flint.app.window_plugin import WindowStateResource
from flint.core.math import Vec3
from flint.net.coop_oplog import EDLT_OP_PATCH_COMPONENT, OP_CAP_ALL
from flint.platform.input import InputState
from flint.platform.text_input_v3 import TI3_CONTENT_PURPOSE_NUMBER
from flint.platform.wayland import CURSOR_SHAPE_POINTER, CURSOR_SHAPE_TEXT
from flint.procedural.world_recipe import (
    RECIPE_OP_TERRAIN,
    RECIPE_OP_WFC_SETTLEMENT,
    WorldRecipeGraph,
)
from flint.render.plugin import PointLightComponent
from flint.studio.agent_critic import AgentCritic, GATE_STATUS_UNRENDERED
from flint.studio.audio_deck_panel import AudioDeckPanelState
from flint.studio.graph_inspector_panel import GRAPH_MODE_SHADER_IR, GraphInspectorState
from flint.studio.mocap_panel import MOCAP_BACKEND_RTMPOSE_MBERT
from flint.studio.studio_app import FlintStudioState, StudioStyleComponent
from flint.studio.studio_mcp_handlers import McpServerV2
from flint.studio.studio_ui_panels import (
    AudioDeckStepGridCache,
    apply_world_recipe_eval_to_studio,
    sync_graph_inspector_entity_shader_ir,
)
from flint.studio.studio_undo import StudioCoopBridge
from flint.studio.viewport_controller import (
    MAX_VIEWPORT_PANES,
    PaneRenderTarget,
    StudioViewportController,
)
from flint.ui.context import UI_CURSOR_POINTER
from flint.ui.flexbox_dock import RectF


def test_task1_persistent_pane_targets() raises:
    var tgt = PaneRenderTarget()
    assert_equal(tgt.resize_count, 0)
    assert_true(tgt.ensure_logical_size(640, 360))
    assert_equal(tgt.resize_count, 1)
    for _ in range(10):
        assert_false(tgt.ensure_logical_size(640, 360))
    assert_equal(tgt.resize_count, 1)
    assert_true(tgt.ensure_logical_size(800, 450))
    assert_equal(tgt.resize_count, 2)

    var ctrl = StudioViewportController()
    assert_equal(len(ctrl.pane_targets), MAX_VIEWPORT_PANES)
    assert_equal(len(ctrl.pane_pickers), MAX_VIEWPORT_PANES)

    var studio = FlintStudioState()
    studio.allow_lazy_headless_vulkan = False
    studio.viewport_ctrl.quad_view.enabled = True
    studio.viewport_xf.panel = RectF(Float32(0.0), Float32(0.0), Float32(480.0), Float32(320.0))
    _ = studio.render_viewport_panes_pre_ui(480, 320)
    var r1 = studio.viewport_ctrl.total_pane_resizes()
    assert_equal(r1, 4)  # 4 Quad-View panes allocated once
    for _ in range(5):
        _ = studio.render_viewport_panes_pre_ui(480, 320)
    assert_equal(studio.viewport_ctrl.total_pane_resizes(), r1)  # ZERO resizes on steady size
    studio.viewport_xf.panel = RectF(Float32(0.0), Float32(0.0), Float32(720.0), Float32(480.0))
    _ = studio.render_viewport_panes_pre_ui(720, 480)
    assert_equal(studio.viewport_ctrl.total_pane_resizes(), 8)  # 4 panes resized once on size change
    studio.reset_viewport_panes_after_device_loss()
    studio.shutdown_viewport_panes()


def test_task2_mcp_critic_and_live_coop() raises:
    var studio = FlintStudioState()
    var srv = McpServerV2()
    assert_false(srv._has_new_peer_pid)
    srv.set_client_peer_pid(1, 4242)
    assert_true(srv._has_new_peer_pid)
    srv.poll_jobs(studio)
    assert_false(srv._has_new_peer_pid)

    # #090: Live critic check fails closed to GATE_STATUS_UNRENDERED without web pixels
    _ = studio.run_live_critic_check(auto_rollback=False)
    var ac_opt = studio.app.resources.get_ptr[AgentCritic]()
    assert_true(Bool(ac_opt))
    assert_equal(ac_opt.value()[unsafe_offset=0].last_verdict.web_status, GATE_STATUS_UNRENDERED)

    # #101: Live remote EDLT_OP_PATCH_COMPONENT -> ECS PointLightComponent + CLI peer config
    var s_sender = FlintStudioState()
    var s_recv = FlintStudioState()
    s_sender.coop_bridge = StudioCoopBridge(UInt16(1))
    s_recv.coop_bridge = StudioCoopBridge(UInt16(2))
    s_recv.coop_bridge.oplog.grant_peer_caps(UInt16(1), OP_CAP_ALL)
    var eid_s = s_sender.spawn_entity("CoopLamp", Vec3(0.0, 1.0, 0.0))
    var eid_r = s_recv.spawn_entity("CoopLamp", Vec3(0.0, 1.0, 0.0))
    var eh_s = s_sender.resolve_entity(eid_s)
    var ed_id = s_sender.editor_id_of(eid_s)
    var eh_r = s_recv.resolve_entity(eid_r)
    s_sender.coop_bridge.bind_entity(eh_s, ed_id)
    s_recv.coop_bridge.bind_entity(eh_r, ed_id)
    var rec = s_sender.coop_bridge.record_component_patch(
        eh_s,
        "PointLightComponent",
        "{}",
        '{"intensity":4.25,"radius":18.0,"enabled":true}',
        UInt64(1000),
        s_sender.undo_stack,
    )
    assert_true(rec[0])
    assert_equal(rec[1].op_kind, EDLT_OP_PATCH_COMPONENT)
    var wire_batches = s_sender.coop_bridge.drain_outbound_batches()
    assert_true(len(wire_batches) >= 1)
    var applied = 0
    for bi in range(len(wire_batches)):
        applied += s_recv.coop_bridge.ingest_remote_batch(
            s_recv.app.world, wire_batches[bi], UInt64(1005)
        )
    assert_true(applied >= 1)
    s_recv._apply_coop_post_ingest()
    assert_true(s_recv.app.world.has[PointLightComponent](eh_r))
    var pl = s_recv.app.world.get[PointLightComponent](eh_r)
    assert_true(abs(pl.radiance.x - Float32(4.25)) < Float32(0.01))
    assert_true(abs(pl.radius - Float32(18.0)) < Float32(0.01))

    var args = List[String]()
    args.append("--coop-peer")
    args.append("127.0.0.1:49876")
    assert_true(s_recv.configure_coop_from_args(args))
    assert_equal(s_recv.coop_peer_input, "127.0.0.1:49876")


def test_task3_and_task4_studio_integrations() raises:
    # #063: Real CyclesEventTrigger onset-backed AudioDeckStepGridCache + toggle
    var ad = AudioDeckPanelState()
    var cache = AudioDeckStepGridCache()
    assert_true(cache.sync_from_cycles_code(ad.cycles_code))
    assert_true(len(cache.track_names) >= 1)
    assert_equal(len(cache.track_step_active[0]), cache.num_steps)
    assert_true(cache.num_steps == 8)
    var before_val = cache.track_step_active[0][1]
    var old_code = ad.cycles_code
    assert_true(cache.toggle_step_and_rewrite(0, 1, ad))
    assert_true(ad.cycles_code != old_code)
    assert_equal(cache.track_step_active[0][1], not before_val)

    # #102: Live Graph Inspector shader IR sync + WorldRecipe eval apply
    var studio = FlintStudioState()
    var e1 = studio.spawn_entity("CopperBox", Vec3(1.0, 0.5, 0.0))
    var eh1 = studio.resolve_entity(e1)
    var sty = StudioStyleComponent()
    sty.clearcoat = Float32(0.75)
    _ = studio.app.world.insert[StudioStyleComponent](eh1, sty)
    studio.select_entity(e1)
    var gi = GraphInspectorState()
    gi.mode = GRAPH_MODE_SHADER_IR
    assert_true(sync_graph_inspector_entity_shader_ir(studio, gi))
    assert_equal(gi.bound_entity_id, e1)
    assert_true(len(gi.nodes) > 0)

    var wr = WorldRecipeGraph()
    var t_id = wr.add_node("Terrain", RECIPE_OP_TERRAIN, 1337)
    var w_in = List[Int](capacity=1)
    w_in.append(t_id)
    _ = wr.add_ecology_node("Ecology", "temperate", 4, 16, 1338, w_in)
    _ = wr.add_node("Settlement", RECIPE_OP_WFC_SETTLEMENT, 1339, w_in)
    var wr_out = wr.evaluate()
    var res = apply_world_recipe_eval_to_studio(studio, wr_out)
    assert_true(res[0] > 0 or res[1] > 0 or res[2] > 0)

    # #053: MOCAP_BACKEND_RTMPOSE_MBERT wired into _trigger_mocap_capture
    studio.ensure_mocap_initialized()
    studio.mocap.selected_backend = MOCAP_BACKEND_RTMPOSE_MBERT
    studio.mocap.source_path = "/tmp/nonexistent_v11g_mocap_seq"
    studio._trigger_mocap_capture()
    assert_true(studio.mocap.status_message.find("RTMPose") >= 0)

    # #075: sync_brush_sdf_zero_readback_slots runs cleanly
    assert_equal(studio.sync_brush_sdf_zero_readback_slots(), 0)

    # #028: Studio forwards generic UiContext cursor & IME state to WindowStateResource
    if not studio.app.resources.has[WindowStateResource]():
        studio.app.insert_resource(WindowStateResource(headless=True))
    var inp = InputState()
    studio.ui_ctx.begin_frame(inp, Float32(1280.0), Float32(720.0), Float32(0.016))
    studio.ui_ctx.set_cursor_shape(UI_CURSOR_POINTER)
    studio.publish_window_cursor_and_ime(Float32(1.0))
    var wr_opt = studio.app.resources.get_ptr[WindowStateResource]()
    assert_true(Bool(wr_opt))
    assert_equal(wr_opt.value()[unsafe_offset=0].cursor_shape, CURSOR_SHAPE_POINTER)
    # Focused text input forwards IME surrounding text, content type, and TEXT cursor
    studio.ui_ctx.ime_active = True
    studio.ui_ctx.set_ime_surrounding_text("world", 5, 5)
    studio.ui_ctx.set_ime_content_type(0, TI3_CONTENT_PURPOSE_NUMBER)
    studio.publish_window_cursor_and_ime(Float32(1.0))
    var wr_opt2 = studio.app.resources.get_ptr[WindowStateResource]()
    assert_true(Bool(wr_opt2))
    assert_equal(wr_opt2.value()[unsafe_offset=0].cursor_shape, CURSOR_SHAPE_TEXT)
    assert_equal(wr_opt2.value()[unsafe_offset=0].text_input_surrounding_text, "world")
    assert_equal(wr_opt2.value()[unsafe_offset=0].text_input_content_purpose, TI3_CONTENT_PURPOSE_NUMBER)


def main() raises:
    test_task1_persistent_pane_targets()
    test_task2_mcp_critic_and_live_coop()
    test_task3_and_task4_studio_integrations()
    print("PASS: test_flint_v11g_studio_hardening (3/3)")
