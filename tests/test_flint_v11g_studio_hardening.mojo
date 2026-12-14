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
from std.collections import List
from std.math import abs
from std.testing import assert_equal, assert_false, assert_true
from flint.app.window_plugin import WindowStateResource
from flint.assets.server import AssetServer
from flint.core.jobs import JobPool
from flint.core.math import Quat, Vec3
from flint.net.coop_oplog import EDLT_OP_PATCH_COMPONENT, OP_CAP_ALL, make_coop_editor_id
from flint.net.hub import NetHub
from flint.net.kex import NOISE_PATTERN_XX, NoiseHandshakeState
from flint.net.virtual_sim import VirtualEndpoint, VirtualNetSim
from flint.platform.input import InputState
from flint.platform.os import file_size, read_bytes, remove_file, write_bytes
from flint.platform.text_input_v3 import TI3_CONTENT_PURPOSE_NUMBER
from flint.platform.wayland import CURSOR_SHAPE_POINTER, CURSOR_SHAPE_TEXT
from flint.procedural.world_recipe import (
    RECIPE_OP_TERRAIN,
    RECIPE_OP_WFC_SETTLEMENT,
    WorldRecipeGraph,
)
from flint.render.plugin import PointLightComponent
from flint.render.aaa_renderer import FlintAaaVulkanRenderer
from flint.scene.transform_hierarchy import LocalTransform
from flint.studio.agent_critic import AgentCritic, GATE_STATUS_UNRENDERED
from flint.studio.audio_deck_panel import AudioDeckPanelState, AudioDeckStepGridCache
from flint.studio.code_drawer import CodeDrawer
from flint.studio.graph_inspector_panel import GRAPH_MODE_SHADER_IR, GraphInspectorState
from flint.studio.ide_view import IDE_TERM_CELL_W, ide_terminal_cols
from flint.studio.mocap_panel import MOCAP_BACKEND_RTMPOSE_MBERT
from flint.studio.coop_controller import (
    StudioCoopTransport,
    establish_coop_noise_pfs_transport_pair,
)
from flint.studio.profiler_panel import ProfilerPanelState
from flint.studio.studio_app import (
    FlintStudioState,
    StudioEditorIdComponent,
    StudioStyleComponent,
)
from flint.studio.studio_mcp_handlers import McpServerV2, canonical_siglip_cache_path
from flint.studio.studio_ui_panels import (
    apply_world_recipe_eval_to_studio,
    sync_graph_inspector_entity_shader_ir,
    sync_studio_profiler_timeline,
)
from flint.studio.studio_undo import StudioCoopBridge, establish_coop_noise_pfs_pair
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


def test_v12g_per_pane_coop_acp_kimodo_ide_mcp() raises:
    # 1. #100: Secondary pane isolation saves/restores main-viewport TSR/temporal state + records scissor
    var ctrl = StudioViewportController()
    var gpu = FlintAaaVulkanRenderer()
    gpu.commit_image_history = True
    gpu.image_history_valid = True
    gpu.tsr4_history_valid = True
    gpu.tsr4_parity = 1
    gpu.has_prev_vp = True
    gpu.frame_index = 42
    gpu.tsr_history_weight = Float32(0.85)
    var iso = ctrl.begin_secondary_pane_isolation(1, gpu, 320, 180)
    assert_false(gpu.commit_image_history, "secondary pane must disable main TSR history commit")
    assert_false(gpu.image_history_valid)
    assert_false(gpu.tsr4_history_valid)
    assert_false(gpu.has_prev_vp)
    assert_equal(ctrl.pane_targets[1].scissor_w, 320)
    assert_equal(ctrl.pane_targets[1].scissor_h, 180)
    ctrl.end_secondary_pane_isolation(iso, gpu)
    assert_true(gpu.commit_image_history, "end_secondary_pane_isolation must restore main TSR state")
    assert_true(gpu.image_history_valid)
    assert_true(gpu.tsr4_history_valid)
    assert_equal(gpu.tsr4_parity, 1)
    assert_true(gpu.has_prev_vp)
    assert_equal(gpu.frame_index, 42)
    assert_true(abs(gpu.tsr_history_weight - Float32(0.85)) < Float32(1e-4))
    assert_equal(ctrl.isolated_pane_renders, 1)

    # 2. #054: Persistent lazy-loaded KimodoWorker reused across repeated generations
    var studio_k = FlintStudioState()
    _ = studio_k.run_kimodo_generation("walk forward smoothly", 30, UInt32(7), "/tmp/nonexistent_kimodo_v12g")
    assert_true(Bool(studio_k._kimodo_worker))
    assert_equal(studio_k._kimodo_worker_loads, 1)
    _ = studio_k.run_kimodo_generation("sprint forward", 30, UInt32(9), "/tmp/nonexistent_kimodo_v12g")
    assert_equal(studio_k._kimodo_worker_loads, 1, "repeated Kimodo prompts must reuse persistent worker")

    # 3. #101: Noise-PFS authenticated coop frames + tamper/replay rejection + generic binary BCMP + real undo stack
    var s_a = FlintStudioState()
    var s_b = FlintStudioState()
    s_a.coop_bridge = StudioCoopBridge(UInt16(1))
    s_b.coop_bridge = StudioCoopBridge(UInt16(2))
    var priv_a = List[UInt8](length=32, fill=UInt8(0x11))
    var priv_b = List[UInt8](length=32, fill=UInt8(0x22))
    assert_true(establish_coop_noise_pfs_pair(s_a.coop_bridge, s_b.coop_bridge, priv_a, priv_b))
    assert_true(s_a.coop_bridge.noise_pfs_enabled and s_b.coop_bridge.noise_pfs_enabled)
    var ea = s_a.spawn_entity("SyncedCrate", Vec3(0.0, 0.0, 0.0))
    var eb = s_b.spawn_entity("SyncedCrate", Vec3(0.0, 0.0, 0.0))
    var ed = s_a.editor_id_of(ea)
    var eha = s_a.resolve_entity(ea)
    var ehb = s_b.resolve_entity(eb)
    s_a.coop_bridge.bind_entity(eha, ed)
    s_b.coop_bridge.bind_entity(ehb, ed)
    var lt_before = LocalTransform(Vec3(0.0, 0.0, 0.0), Quat(), Vec3(1.0, 1.0, 1.0))
    var lt_after = LocalTransform(Vec3(3.5, 1.25, -2.0), Quat(), Vec3(1.0, 1.0, 1.0))
    var b_rec = s_a.coop_bridge.record_binary_component_patch[LocalTransform](
        eha, lt_before, lt_after, UInt64(2000), s_a.undo_stack
    )
    assert_true(b_rec)
    var enc_batches = s_a.coop_bridge.drain_outbound_batches()
    assert_equal(len(enc_batches), 1)
    # Envelope magic must be "FNCP" (Noise-PFS AEAD, not cleartext EDLT)
    assert_true(len(enc_batches[0]) > 28 and enc_batches[0][0] == UInt8(ord("F")) and enc_batches[0][1] == UInt8(ord("N")))
    # Tampered packet must be rejected
    var tampered = enc_batches[0].copy()
    tampered[len(tampered) - 1] ^= UInt8(0xFF)
    assert_equal(s_b.coop_bridge.ingest_remote_batch(s_b.app.world, tampered, UInt64(2001)), 0)
    assert_true(s_b.coop_bridge.noise_auth_rejected >= 1)
    # Valid packet decrypts, authenticates, and drains into LocalTransform
    assert_true(s_b.coop_bridge.ingest_remote_batch(s_b.app.world, enc_batches[0], UInt64(2002)) >= 1)
    assert_equal(s_b.coop_bridge.drain_binary_component_applies[LocalTransform](s_b.app.world), 1)
    var got_lt = s_b.app.world.get[LocalTransform](ehb)
    assert_true(abs(got_lt.translation.x - Float32(3.5)) < Float32(1e-3))
    # Replay of same encrypted packet must be rejected by ReplayWindow64
    var rej_before = s_b.coop_bridge.noise_auth_rejected
    assert_equal(s_b.coop_bridge.ingest_remote_batch(s_b.app.world, enc_batches[0], UInt64(2003)), 0)
    assert_true(s_b.coop_bridge.noise_auth_rejected > rej_before)
    # Retired dummy_tx: broadcast_tweak_coop tracks undo_stack properly and coalesces
    var u0 = len(s_a.undo_stack)
    s_a.broadcast_tweak_coop("sun_gain", Float32(1.5))
    assert_equal(len(s_a.undo_stack), u0 + 1)
    s_a.broadcast_tweak_coop("sun_gain", Float32(2.0))
    assert_equal(len(s_a.undo_stack), u0 + 1, "consecutive tweaks for same key must coalesce on undo_stack")

    # 4. #063: Variable step counts (4/8/12/16) & auto-inferred triplet/16th grids in AudioDeckStepGridCache
    var grid = AudioDeckStepGridCache()
    assert_equal(grid.num_steps, 8)
    grid.cycle_num_steps()
    assert_equal(grid.num_steps, 12)
    grid.cycle_num_steps()
    assert_equal(grid.num_steps, 16)
    grid.cycle_num_steps()
    assert_equal(grid.num_steps, 4)
    grid.auto_steps = True
    assert_true(grid.sync_from_cycles_code('d1 $ s "bd sn hh*4" # gain 0.85'))
    assert_equal(grid.num_steps, 12, "auto_steps must resolve 3-division + *4 pattern to 12 steps")

    # 5. #103: Deferred CodeTab._commit_tab_edit (text_dirty/symbols_dirty) + shared IDE_TERM_CELL_W
    assert_true(abs(IDE_TERM_CELL_W - Float32(7.2)) < Float32(1e-3))
    assert_equal(ide_terminal_cols(Float32(736.0)), 100)
    var tmp_src = "build/test_v12g_ide_dirty.mojo"
    var init_src = List[UInt8]("def hello():\n    pass\n".as_bytes())
    assert_true(write_bytes(tmp_src, init_src))
    var cd = CodeDrawer()
    var tidx = cd.open_file(tmp_src, 1)
    assert_true(tidx >= 0)
    assert_false(cd.tabs[tidx].text_dirty)
    assert_true(cd.insert_text_at_cursor("# edit "))
    assert_true(cd.tabs[tidx].text_dirty, "_commit_tab_edit must defer O(N) _join_lines")
    assert_true(cd.tabs[tidx].symbols_dirty, "_commit_tab_edit must defer index_mojo_source")
    assert_true(cd.save_tab(tidx))
    assert_false(cd.tabs[tidx].text_dirty, "save_tab must flush deferred text join")
    _ = remove_file(tmp_src)

    # 6. #090: Providing web preview pixels exits GATE_STATUS_UNRENDERED
    var studio_w = FlintStudioState()
    var web_px = List[UInt32](length=32 * 32, fill=UInt32(0xFF4080C0))
    studio_w.set_web_preview_pixels(web_px, 32, 32)
    _ = studio_w.run_live_critic_check(auto_rollback=False)
    var ac_w = studio_w.app.resources.get_ptr[AgentCritic]()
    assert_true(Bool(ac_w))
    assert_true(
        ac_w.value()[unsafe_offset=0].last_verdict.web_status != GATE_STATUS_UNRENDERED,
        "live critic must evaluate web preview when rendered pixels exist",
    )

    # 7. #017, #073, #074, #079, #089: MCP tools/list, CAD/Render tool calls, world.build_recipe & director.step
    var studio_m = FlintStudioState()
    var assets = AssetServer()
    var pool = JobPool()
    var mcp = McpServerV2()
    mcp.initialized = True
    var list_resp = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}}', studio_m, assets, pool
    )
    assert_true(list_resp.find("render.unrender_fit") >= 0)
    assert_true(list_resp.find("render.certify_asset") >= 0)
    assert_true(list_resp.find("cad.import_step") >= 0)
    assert_true(list_resp.find("cad.assembly_step") >= 0)
    assert_true(list_resp.find("cad.cad_to_dxf_ortho") >= 0)

    var r_fit = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"render.unrender_fit","arguments":{"preset":"sphere","width":24,"height":24,"iters":2}}}',
        studio_m, assets, pool,
    )
    assert_true(r_fit.find('\\"ok\\":true') >= 0 or r_fit.find('"ok":true') >= 0)

    var r_cert = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"render.certify_asset","arguments":{"preset":"box","nbv_budget":4}}}',
        studio_m, assets, pool,
    )
    assert_true(r_cert.find('\\"ok\\":true') >= 0 or r_cert.find('"ok":true') >= 0)

    var r_asm = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"cad.assembly_step","arguments":{"preset":"mounting_plate","count":2,"out_step":"build/test_v12g_asm.step"}}}',
        studio_m, assets, pool,
    )
    assert_true(r_asm.find('\\"ok\\":true') >= 0 or r_asm.find('"ok":true') >= 0)

    var r_imp = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"cad.import_step","arguments":{"step_path":"build/test_v12g_asm.step","spawn":false}}}',
        studio_m, assets, pool,
    )
    assert_true(r_imp.find('\\"ok\\":true') >= 0 or r_imp.find('"ok":true') >= 0)
    _ = remove_file("build/test_v12g_asm.step")

    var r_dxf = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"cad.cad_to_dxf_ortho","arguments":{"preset":"mounting_plate","view":"front"}}}',
        studio_m, assets, pool,
    )
    assert_true(r_dxf.find('\\"ok\\":true') >= 0 or r_dxf.find('"ok":true') >= 0)

    # #079: world.build_recipe lifts 64-instance cap, wires settlement dep, preserves UVs
    var r_wr = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"world.build_recipe","arguments":{"biome":"temperate","ecology_max_plants":96,"grid_size":24,"spawn":true}}}',
        studio_m, assets, pool,
    )
    assert_true(r_wr.find('\\"ok\\":true') >= 0 or r_wr.find('"ok":true') >= 0)
    assert_true(r_wr.find("ecology_uvs_preserved") >= 0)

    # #089: director.step dispatch_ready fans out across single acp_pool
    var r_dir = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":8,"method":"tools/call","params":{"name":"director.step","arguments":{"action":"dispatch_ready","max_parallel":2}}}',
        studio_m, assets, pool,
    )
    assert_true(r_dir.find("dispatched_count") >= 0)
    studio_m.agent_runtime.stop_all_pooled_slots()


def test_v13g_activation_and_deletion() raises:
    # 1. #100: Per-pane resolution cutover during begin_secondary_pane_isolation / end_secondary_pane_isolation
    var ctrl = StudioViewportController()
    var gpu = FlintAaaVulkanRenderer()
    gpu.output_w = 1280
    gpu.output_h = 720
    gpu.render_w = 1280
    gpu.render_h = 720
    gpu.tsr_scale = Float32(1.0)
    gpu.enable_hiz_cull = True
    gpu.hiz_valid = True
    var iso = ctrl.begin_secondary_pane_isolation(2, gpu, 320, 180)
    assert_equal(gpu.output_w, 320, "secondary pane must render at pane output_w, not full window")
    assert_equal(gpu.output_h, 180, "secondary pane must render at pane output_h, not full window")
    assert_equal(gpu.render_w, 320, "secondary pane must render at pane render_w")
    assert_equal(gpu.render_h, 180, "secondary pane must render at pane render_h")
    assert_false(gpu.enable_hiz_cull)
    assert_false(gpu.hiz_valid)
    assert_equal(ctrl.pane_targets[2].width, 320)
    assert_equal(ctrl.pane_targets[2].height, 180)
    ctrl.end_secondary_pane_isolation(iso, gpu)
    assert_equal(gpu.output_w, 1280, "end_secondary_pane_isolation must restore main output_w")
    assert_equal(gpu.output_h, 720, "end_secondary_pane_isolation must restore main output_h")
    assert_equal(gpu.render_w, 1280)
    assert_equal(gpu.render_h, 720)
    assert_true(gpu.enable_hiz_cull)
    assert_true(gpu.hiz_valid)

    # 2. #063: Consolidated AudioDeckPanelState.step_grid + AST/track-level multi-line muting
    var ad = AudioDeckPanelState()
    var multi_code = 'd1 $ s "bd sn"\n  # gain 0.9\nd2 $ s "hh*4"\n  # gain 0.6'
    var ev = ad.eval_and_analyze_cycles(multi_code, bpm=Float32(120.0), duration_sec=Float32(0.1))
    assert_true(ev[0])
    assert_equal(len(ad.step_grid.track_names), 2)
    ad.track_muted[0] = True
    var mprog = ad.compile_masked_program(multi_code)
    assert_equal(len(mprog.tracks), 1, "AST/track-level muting must preserve d2 and mute d1 cleanly")
    assert_equal(mprog.tracks[0].name, "d2")
    var srv_code = ad.muted_cycles_script_for_audio_server(multi_code)
    assert_true(srv_code.find("d1 $ silence") >= 0 and srv_code.find("# gain 0.6") >= 0)
    var prev_step0 = ad.step_grid.is_step_active(0, 0)
    assert_true(ad.toggle_step(0, 0))
    assert_equal(ad.step_grid.is_step_active(0, 0), not prev_step0)

    # 3. #073, #079, #105, #025: Real STEP mesh spawn, Ecology bark/leaf atlases+tint, Live Explainer meshes+Quat+title, HotReloadTrustPolicy
    var studio = FlintStudioState(project_root=".")
    assert_true(studio.hot_reload_host.trust_policy.is_enforced(), "#025: Studio HotReloadHost must enforce workspace-scoped trust policy")
    var outside_check = studio.hot_reload_host.trust_policy.verify_source_path("/tmp/untrusted_v13g_plugin.so")
    assert_false(outside_check[0], "#025: Plugin outside workspace_root must be rejected fail-closed")

    var assets = AssetServer()
    var pool = JobPool()
    var mcp = McpServerV2(workspace_root=".")
    mcp.initialized = True

    # #105: tools/list includes title on studio.build_explainer_and_qa + preset title override works
    var list_j = mcp.handle_jsonrpc('{"jsonrpc":"2.0","id":10,"method":"tools/list","params":{}}', studio, assets, pool)
    var exp_pos = list_j.find("studio.build_explainer_and_qa")
    assert_true(exp_pos >= 0)
    assert_true(list_j.find('\\"title\\"', exp_pos) >= 0 or list_j.find('"title"', exp_pos) >= 0, "explainer schema must advertise title")

    var r_preset = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":11,"method":"tools/call","params":{"name":"studio.build_explainer_and_qa","arguments":{"preset":"turbofan","title":"V13G Custom Jet"}}}',
        studio, assets, pool,
    )
    assert_true(r_preset.find("V13G Custom Jet") >= 0, "title_override must forward to explainer_preset_by_name: " + r_preset)

    # #073: cad.import_step(spawn=true) tessellates B-Rep and registers real mesh (NOT 0.5m placeholder box)
    var r_step_out = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":12,"method":"tools/call","params":{"name":"cad.build_and_export_step","arguments":{"preset":"mounting_plate","out_step":"build/test_v13g_plate.step"}}}',
        studio, assets, pool,
    )
    assert_true(r_step_out.find('\\"ok\\":true') >= 0 or r_step_out.find('"ok":true') >= 0)
    var pre_ents = len(studio.entities)
    var r_step_imp = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":13,"method":"tools/call","params":{"name":"cad.import_step","arguments":{"step_path":"build/test_v13g_plate.step","spawn":true}}}',
        studio, assets, pool,
    )
    _ = remove_file("build/test_v13g_plate.step")
    assert_true(r_step_imp.find('\\"spawned_entities\\":1') >= 0 or r_step_imp.find('"spawned_entities":1') >= 0, r_step_imp)
    assert_true(len(studio.entities) > pre_ents)
    var step_ent = studio.entities[len(studio.entities) - 1].copy()
    assert_true(step_ent.mesh_id > 0, "#073: cad.import_step(spawn=true) must register a real mesh_id > 0, got " + String(step_ent.mesh_id))
    assert_true(
        abs(step_ent.collider_half_extents.x - Float32(0.5)) > Float32(1e-3)
        or abs(step_ent.collider_half_extents.y - Float32(0.5)) > Float32(1e-3),
        "#073: spawned STEP solid must use real B-Rep AABB half-extents rather than 0.5m placeholder",
    )

    # #105: studio.build_explainer_and_qa(scene_path="live") resolves real NativeMesh + rotates by Quat
    studio.entities[step_ent.entity_id].rotation = Quat.from_axis_angle(Vec3(0.0, 1.0, 0.0), Float32(1.5707963))
    var r_live = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":14,"method":"tools/call","params":{"name":"studio.build_explainer_and_qa","arguments":{"scene_path":"live","title":"Live STEP Assembly"}}}',
        studio, assets, pool,
    )
    assert_true(r_live.find('\\"ok\\":true') >= 0 or r_live.find('"ok":true') >= 0, r_live)
    assert_true(r_live.find("Live STEP Assembly") >= 0, r_live)
    assert_true(r_live.find('\\"resolved_live_meshes\\":0') < 0 and r_live.find('"resolved_live_meshes":0') < 0, "#105: must resolve real live NativeMesh: " + r_live)

    # #079: world.build_recipe bakes species atlases, emits separate bark/leaf draws, and propagates inst.tint
    var r_eco = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":15,"method":"tools/call","params":{"name":"world.build_recipe","arguments":{"biome":"temperate","ecology_max_plants":48,"grid_size":20,"spawn":true}}}',
        studio, assets, pool,
    )
    assert_true(r_eco.find('\\"ecology_atlases_baked\\":true') >= 0 or r_eco.find('"ecology_atlases_baked":true') >= 0, r_eco)
    assert_true(r_eco.find('\\"ecology_bark_draws\\":0') < 0 and r_eco.find('"ecology_bark_draws":0') < 0, r_eco)
    assert_true(r_eco.find('\\"ecology_leaf_draws\\":0') < 0 and r_eco.find('"ecology_leaf_draws":0') < 0, r_eco)
    assert_true(r_eco.find('\\"ecology_tint_vertices\\":0') < 0 and r_eco.find('"ecology_tint_vertices":0') < 0, r_eco)


def test_v14g_async_kimodo_mocap_critic_web_coop_and_trust() raises:
    # 1. #025: Trust Hardening — default trusted_roots must NEVER contain bare "."
    var st_trust = FlintStudioState(project_root=".")
    var found_dot = False
    for ti in range(len(st_trust.hot_reload_host.trust_policy.trusted_roots)):
        if st_trust.hot_reload_host.trust_policy.trusted_roots[ti] == ".":
            found_dot = True
    assert_false(found_dot, "#025: Studio default HotReloadTrustPolicy must NEVER trust bare '.'")
    assert_false(
        st_trust.hot_reload_host.trust_policy.verify_source_path("./untrusted_cwd_v14g.so")[0],
        "#025: CWD root plugin must be rejected when only build/plugins subdirectories are trusted",
    )

    # 2. #053: Configurable RGBMocap capture frame limit > 120 + unlimited support
    assert_true(st_trust.mocap_max_frames > 120, "#053: default mocap_max_frames must exceed hardcoded 120")
    assert_equal(st_trust.resolve_mocap_frame_limit(), st_trust.mocap_max_frames)
    assert_equal(st_trust.resolve_mocap_frame_limit(300), 300)
    assert_equal(st_trust.resolve_mocap_frame_limit(0), -1)

    # 3. #054: Non-blocking async Kimodo submit_async + poll_kimodo_generation + MCP async=true/job_id
    var st_k = FlintStudioState(headless=True)
    var keid = st_k.spawn_entity("AsyncKimodoHero", Vec3(0.0, 0.0, 0.0))
    var sub = st_k.submit_kimodo_generation_async("sprint heroically", frames=24, seed=UInt32(19), target_entity_id=keid)
    assert_true(sub[0] and sub[1] > 0 and sub[4] == "queued")
    var done_n = st_k.poll_kimodo_generation()
    assert_equal(done_n, 1, "#054: poll_kimodo_generation must commit ready async Kimodo job")
    var st_job = st_k.get_kimodo_job_status(sub[1])
    assert_true(st_job[0] and st_job[1] and st_job[2] >= 24)

    var assets = AssetServer()
    var pool = JobPool()
    var mcp = McpServerV2(workspace_root=".")
    mcp.initialized = True
    var r_async = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":50,"method":"tools/call","params":{"name":"studio.generate_kimodo_motion","arguments":{"prompt":"jump kick","frames":20,"async":true}}}',
        st_k, assets, pool,
    )
    assert_true(r_async.find("job_id") >= 0 and (r_async.find('\\"async\\":true') >= 0 or r_async.find('"async":true') >= 0), r_async)
    var r_poll = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":51,"method":"tools/call","params":{"name":"studio.generate_kimodo_motion","arguments":{"job_id":2}}}',
        st_k, assets, pool,
    )
    assert_true(r_poll.find('\\"done\\":true') >= 0 or r_poll.find('"done":true') >= 0, r_poll)

    # 4. #090: Critic web preview auto-renders & caches .flint/web_preview.png when absent in workspace session
    var ws_web = "build/test_v14g_web_preview_ws"
    var web_png = ws_web + "/.flint/web_preview.png"
    _ = remove_file(web_png)
    var st_web = FlintStudioState(headless=True, project_root=ws_web)
    _ = st_web.spawn_entity("PreviewBox", Vec3(0.0, 0.5, 0.0))
    _ = st_web.run_live_critic_check(auto_rollback=False)
    assert_true(file_size(web_png) > 0, "#090: run_live_critic_check must auto-render and cache .flint/web_preview.png")
    var ac_web = st_web.app.resources.get_ptr[AgentCritic]()
    assert_true(Bool(ac_web))
    assert_true(
        ac_web.value()[unsafe_offset=0].last_verdict.web_status != GATE_STATUS_UNRENDERED,
        "#090: AgentCritic must exercise web_status instead of staying GATE_STATUS_UNRENDERED",
    )
    _ = remove_file(web_png)

    # 5. #094: Noise-PFS co-op defaults enforce_ownership = True on transport pair
    var b_a = StudioCoopBridge(UInt16(1))
    var b_b = StudioCoopBridge(UInt16(2))
    var t_a = StudioCoopTransport()
    var t_b = StudioCoopTransport()
    var priv_a = List[UInt8](length=32, fill=UInt8(0x31))
    var priv_b = List[UInt8](length=32, fill=UInt8(0x42))
    assert_true(establish_coop_noise_pfs_transport_pair(b_a, t_a, b_b, t_b, priv_a, priv_b))
    assert_true(b_a.oplog.enforce_ownership and b_b.oplog.enforce_ownership, "#094: Noise-PFS co-op must default enforce_ownership=True")
    assert_true(t_a.noise_pfs_required and t_b.noise_pfs_required)
    assert_true(t_a.enforce_ownership_on_noise_pfs and t_b.enforce_ownership_on_noise_pfs)


def test_v15g_live_coop_profiler_reel_siglip_and_featherstone() raises:
    # 1. #094 & #101: Live Noise-PFS NetHub co-op (`pump_nethub_coop`), BCMP binary component sync,
    # and `EDLT_OP_PATCH_META` rename + selective undo across two live `FlintStudioState` peers.
    var sim = VirtualNetSim(seed=1515, one_way_latency_ms=1.0, jitter_ms=0.0, loss_rate=0.0)
    var ep_a = sim.create_ipv4_peer(20, 9600)
    var ep_b = sim.create_ipv4_peer(21, 9601)
    var addr_a = ep_a.local_endpoint()
    var addr_b = ep_b.local_endpoint()
    var hub_a = NetHub[VirtualEndpoint](ep_a^, accept=False)
    var hub_b = NetHub[VirtualEndpoint](ep_b^, accept=True)

    var s_priv_a = List[UInt8](length=32, fill=UInt8(0x51))
    var s_priv_b = List[UInt8](length=32, fill=UInt8(0x62))
    var hs_a = NoiseHandshakeState(NOISE_PATTERN_XX, True, s_priv_a)
    var hs_b = NoiseHandshakeState(NOISE_PATTERN_XX, False, s_priv_b)
    var m1 = hs_a.write_message()
    assert_true(hs_b.read_message(m1[1])[0])
    var m2 = hs_b.write_message()
    assert_true(hs_a.read_message(m2[1])[0])
    var m3 = hs_a.write_message()
    assert_true(hs_b.read_message(m3[1])[0])
    var cid_a = hub_a.install_noise_pfs_session(addr_b, hs_a)
    var cid_b = hub_b.install_noise_pfs_session(addr_a, hs_b)
    assert_true(cid_a >= 0 and cid_b >= 0)
    var auth_b_seen_by_a = hub_a.peer_client_id(cid_a)
    var auth_a_seen_by_b = hub_b.peer_client_id(cid_b)
    assert_true(auth_b_seen_by_a != UInt64(0) and auth_a_seen_by_b != UInt64(0))

    var s_a = FlintStudioState(headless=True)
    var s_b = FlintStudioState(headless=True)
    s_a.coop_bridge = StudioCoopBridge(UInt16(1))
    s_b.coop_bridge = StudioCoopBridge(UInt16(2))
    s_a.coop_bridge.oplog.enable_anti_cheat(enforce_capabilities=True, enforce_ownership=True)
    s_b.coop_bridge.oplog.enable_anti_cheat(enforce_capabilities=True, enforce_ownership=True)
    s_a.coop_bridge.oplog.grant_peer_caps(UInt16(2), OP_CAP_ALL)
    s_b.coop_bridge.oplog.grant_peer_caps(UInt16(1), OP_CAP_ALL)
    s_a.coop_bridge.oplog.bind_peer_client_id(UInt16(2), auth_b_seen_by_a)
    s_b.coop_bridge.oplog.bind_peer_client_id(UInt16(1), auth_a_seen_by_b)

    var ea = s_a.spawn_entity("HeroCrate", Vec3(0.0, 0.0, 0.0))
    var eb = s_b.spawn_entity("HeroCrate", Vec3(0.0, 0.0, 0.0))
    var ed = make_coop_editor_id(UInt16(1), UInt64(9001))
    var eha = s_a.resolve_entity(ea)
    var ehb = s_b.resolve_entity(eb)
    _ = s_a.app.world.insert[StudioEditorIdComponent](eha, StudioEditorIdComponent(ed))
    _ = s_b.app.world.insert[StudioEditorIdComponent](ehb, StudioEditorIdComponent(ed))
    s_a.coop_bridge.bind_entity(eha, ed)
    s_b.coop_bridge.bind_entity(ehb, ed)

    # 1a. Live BCMP binary component patch over Noise-PFS NetHub (`pump_nethub_coop`)
    var lt0 = LocalTransform(Vec3(0.0, 0.0, 0.0), Quat(), Vec3(1.0, 1.0, 1.0))
    var lt1 = LocalTransform(Vec3(4.5, 2.25, -1.5), Quat(), Vec3(1.0, 1.0, 1.0))
    assert_true(s_a.record_binary_component_patch_coop[LocalTransform](ea, lt0, lt1, "Move BCMP"))
    var r_tx = s_a.pump_nethub_coop(hub_a, enforce_ownership=True)
    assert_true(r_tx[0] >= 1, "#094: pump_nethub_coop must transmit outbound BCMP batch")
    hub_a.poll(sim.now_ms())
    sim.advance_ms(5.0)
    hub_b.poll(sim.now_ms())
    var r_rx = s_b.pump_nethub_coop(hub_b, enforce_ownership=True)
    assert_true(r_rx[1] >= 1, "#094: pump_nethub_coop must ingest authenticated BCMP batch")
    var lt_b = s_b.app.world.get[LocalTransform](ehb)
    assert_true(
        abs(lt_b.translation.x - Float32(4.5)) < Float32(1e-3)
        and abs(lt_b.translation.y - Float32(2.25)) < Float32(1e-3),
        "#101: _apply_coop_post_ingest must auto-drain BCMP LocalTransform onto peer B",
    )

    # 1b. Live EDLT_OP_PATCH_META rename + selective undo over Noise-PFS NetHub
    assert_true(s_a.broadcast_meta_rename_coop(ea, "HeroCrate", "RenamedCrate"))
    assert_equal(s_a.entities[ea].name, "RenamedCrate")
    _ = s_a.pump_nethub_coop(hub_a, enforce_ownership=True)
    hub_a.poll(sim.now_ms())
    sim.advance_ms(5.0)
    hub_b.poll(sim.now_ms())
    var r_ren = s_b.pump_nethub_coop(hub_b, enforce_ownership=True)
    assert_true(r_ren[1] >= 1)
    assert_equal(s_b.entities[eb].name, "RenamedCrate", "#101: EDLT_OP_PATCH_META rename must replicate via Noise-PFS NetHub")

    # Selective undo on peer A must revert EDLT_OP_PATCH_META locally AND replicate back to peer B
    assert_true(s_a.selective_undo_local_peer(), "#101: selective_undo_local_peer must support EDLT_OP_PATCH_META")
    assert_equal(s_a.entities[ea].name, "HeroCrate", "#101: selective undo must restore local entity name")
    _ = s_a.pump_nethub_coop(hub_a, enforce_ownership=True)
    hub_a.poll(sim.now_ms())
    sim.advance_ms(5.0)
    hub_b.poll(sim.now_ms())
    _ = s_b.pump_nethub_coop(hub_b, enforce_ownership=True)
    assert_equal(s_b.entities[eb].name, "HeroCrate", "#101: selective undo of EDLT_OP_PATCH_META must replicate to peer B")
    _ = sim.now_ms()

    # 2. #024: Profiler panel wired through `ProfileTimeline` + `attach_profile_timeline`
    var st_prof = FlintStudioState(headless=True)
    st_prof.app.insert_resource(ProfilerPanelState())
    _ = st_prof.app.profiler.start("", overlay=True, async_flush=False)
    var gpu_zone = st_prof.app.profiler.register_zone("GPU.VisBuffer")
    st_prof.app.profiler.begin_frame()
    var f0 = st_prof.app.profiler.frame
    var f0_start = st_prof.app.profiler.frame_started
    st_prof.app.profiler.end_frame()
    st_prof.app.profiler.keep_gpu_span(gpu_zone, f0, f0_start + UInt64(10000), f0_start + UInt64(2100000))
    st_prof.app.profiler.display_frame = f0
    var gpu_prof_test = FlintAaaVulkanRenderer()
    gpu_prof_test.attach_profile_timeline(st_prof.app.profiler)
    assert_true(len(gpu_prof_test.gpu_profiler_zone_ids) > 0, "#024: attach_profile_timeline must register GPU zones")
    sync_studio_profiler_timeline(st_prof, Float32(1.0 / 60.0), 2.09)
    var prof_ptr = st_prof.app.resources.get_ptr[ProfilerPanelState]()
    assert_true(Bool(prof_ptr))
    assert_true(len(prof_ptr.value()[unsafe_offset=0].cpu_events) >= 1, "#024: ProfilerPanelState must receive real timeline spans")
    var saw_gpu_zone = False
    for zi in range(len(prof_ptr.value()[unsafe_offset=0].cpu_zone_names)):
        if prof_ptr.value()[unsafe_offset=0].cpu_zone_names[zi] == "GPU.VisBuffer":
            saw_gpu_zone = True
    assert_true(saw_gpu_zone, "#024: ProfilerPanelState must receive held ProfileTimeline GPU zone names")

    # 3. #105 & #045: MCP `studio.render_product_reel(scene_path="live", mp4_out, codec/use_avc1/mp4_with_audio)`
    # and `pie.run_playtest(mode="rl_explorer")` via `GpuFeatherstoneBatchedWorld`.
    var st_mcp = FlintStudioState(headless=True, project_root=".")
    _ = st_mcp.spawn_entity("ReelCrate", Vec3(0.0, 0.5, 0.0))
    var assets = AssetServer()
    var pool = JobPool()
    var mcp = McpServerV2(workspace_root=".")
    mcp.initialized = True
    var avc_mp4 = "build/test_v15g_live_avc1.mp4"
    var mp4v_mp4 = "build/test_v15g_live_mp4v.mp4"
    _ = remove_file(avc_mp4)
    _ = remove_file(mp4v_mp4)
    var r_reel1 = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":70,"method":"tools/call","params":{"name":"studio.render_product_reel","arguments":{"scene_path":"live","width":32,"height":24,"frames":4,"fps":12,"mp4_out":"'
        + avc_mp4
        + '","codec":"avc1","mp4_with_audio":false}}}',
        st_mcp, assets, pool,
    )
    assert_true(r_reel1.find('\\"ok\\":true') >= 0 or r_reel1.find('"ok":true') >= 0, r_reel1)
    assert_true(r_reel1.find("scene:live") >= 0, "#105: live scene reel must report scene:live: " + r_reel1)
    assert_true(r_reel1.find('\\"wrote_mp4\\":true') >= 0 or r_reel1.find('"wrote_mp4":true') >= 0, r_reel1)
    assert_true(file_size(avc_mp4) > 0, "#105: avc1 MP4 export must write non-empty file")
    _ = remove_file(avc_mp4)

    var r_reel2 = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":71,"method":"tools/call","params":{"name":"studio.render_product_reel","arguments":{"scene_path":"live","width":32,"height":24,"frames":4,"fps":12,"mp4_out":"'
        + mp4v_mp4
        + '","codec":"mp4v","use_avc1":false,"mp4_with_audio":false}}}',
        st_mcp, assets, pool,
    )
    assert_true(r_reel2.find('\\"ok\\":true') >= 0 or r_reel2.find('"ok":true') >= 0, r_reel2)
    assert_true(r_reel2.find('\\"codec\\":\\"mp4v\\"') >= 0 or r_reel2.find('"codec":"mp4v"') >= 0, r_reel2)
    assert_true(file_size(mp4v_mp4) > 0, "#105: mp4v fallback export must write non-empty file")
    _ = remove_file(mp4v_mp4)

    # #045: pie.run_playtest(mode="rl_explorer") runs on GpuFeatherstoneBatchedWorld
    var r_rl = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":72,"method":"tools/call","params":{"name":"pie.run_playtest","arguments":{"mode":"rl_explorer","rl_arenas":4,"max_ticks":8}}}',
        st_mcp, assets, pool,
    )
    assert_true(r_rl.find('\\"ok\\":true') >= 0 or r_rl.find('"ok":true') >= 0, "#045: rl_explorer via GpuFeatherstoneBatchedWorld failed: " + r_rl)

    # 4. #090: Canonical SigLIP cache path `.flint/gen/.siglip_*.flsg` + `.flint/web_preview.png` state-hash invalidation
    var siglip_p = canonical_siglip_cache_path("/tmp/ws_v15g", "siglip2")
    assert_equal(siglip_p, "/tmp/ws_v15g/.flint/gen/.siglip_siglip2.flsg")
    var ws_hash = "build/test_v15g_web_hash_ws"
    var png_p = ws_hash + "/.flint/web_preview.png"
    var hash_p = ws_hash + "/.flint/web_preview.hash"
    _ = remove_file(png_p)
    _ = remove_file(hash_p)
    var st_h = FlintStudioState(headless=True, project_root=ws_hash)
    var eh_box = st_h.spawn_entity("HashBox", Vec3(0.0, 0.5, 0.0))
    _ = st_h.run_live_critic_check(auto_rollback=False)
    assert_true(file_size(png_p) > 0 and file_size(hash_p) > 0, "#090: web_preview.png and web_preview.hash must be written")
    var h1_bytes = read_bytes(hash_p)
    var h1 = String(unsafe_from_utf8=Span(h1_bytes))
    # Mutate scene -> cached preview hash becomes stale -> next critic check invalidates and re-renders
    _ = st_h.set_entity_transform(eh_box, Vec3(3.0, 1.0, -2.0), Quat(), Vec3(1.0, 1.0, 1.0))
    _ = st_h.run_live_critic_check(auto_rollback=False)
    var h2_bytes = read_bytes(hash_p)
    var h2 = String(unsafe_from_utf8=Span(h2_bytes))
    assert_true(h1 != h2 and h2.byte_length() > 0, "#090: mutating scene must invalidate stale .flint/web_preview.png and update state hash")
    _ = remove_file(png_p)
    _ = remove_file(hash_p)


def main() raises:
    test_task1_persistent_pane_targets()
    test_task2_mcp_critic_and_live_coop()
    test_task3_and_task4_studio_integrations()
    test_v14g_async_kimodo_mocap_critic_web_coop_and_trust()
    test_v15g_live_coop_profiler_reel_siglip_and_featherstone()
    test_v12g_per_pane_coop_acp_kimodo_ide_mcp()
    test_v13g_activation_and_deletion()
    print("PASS: test_flint_v11g_studio_hardening (5/5)")
