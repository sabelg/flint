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
from flint.anim.choreography import MotionSequence
from flint.anim.pose import SkeletonInstance
from flint.anim.procedural import Placement
from flint.app.hot_reload import HotReloadTrustPolicyResource
from flint.app.window_plugin import WindowStateResource
from flint.assets.image import decode_png, encode_png, srgb_u8_to_linear
from flint.assets.model import NativeAnimation, NativeChannel, NativeModel, NativeNode
from flint.assets.server import AssetServer
from flint.core.jobs import JobPool
from flint.core.math import Quat, Vec3
from flint.ml.siglip.search import AssetIndex
from flint.net.coop_oplog import (
    EDLT_OP_PATCH_COMPONENT,
    OP_CAP_ADMIN_ANY_ENTITY,
    OP_CAP_ALL,
    coop_editor_id_peer,
    make_coop_editor_id,
)
from flint.net.hub import NetHub
from flint.net.kex import NOISE_PATTERN_XX, NoiseHandshakeState, ed25519_public_key
from flint.net.virtual_sim import VirtualEndpoint, VirtualNetSim
from flint.platform.input import InputState
from flint.platform.os import file_size, make_dirs, read_bytes, remove_file, write_bytes
from flint.platform.text_input_v3 import TI3_CONTENT_PURPOSE_NUMBER
from flint.platform.wayland import CURSOR_SHAPE_POINTER, CURSOR_SHAPE_TEXT
from flint.procedural.shapes import torus
from flint.procedural.world_recipe import (
    RECIPE_OP_TERRAIN,
    RECIPE_OP_WFC_SETTLEMENT,
    WorldRecipeGraph,
)
from flint.render.plugin import PointLightComponent
from flint.render.aaa_renderer import FlintAaaVulkanRenderer
from flint.scene.transform_hierarchy import LocalTransform
from flint.studio.agent_critic import AgentCritic, GATE_STATUS_AMBER, GATE_STATUS_GREEN, GATE_STATUS_UNRENDERED
from flint.studio.agent_director import DIRECTOR_STAGE_LAYOUT, DirectorGraph
from flint.studio.agent_memory import AgentMemoryStore
from flint.studio.asset_index import (
    canonical_studio_siglip_roots,
    prune_missing_entries_for_roots,
    scan_multi_root_assets,
    workspace_relative_asset_path,
)
from flint.audio.server import AudioMixPreset, AudioServer, BUS_MUSIC, BUS_SFX
from flint.cycles.synth import CyclesEngine
from flint.devtools.mcp_transport import MCP_GATE_MUTATING
from flint.ml.motionbricks import MbVec3
from flint.studio.audio_deck_panel import (
    AUDIO_ACT_LOAD_FLMIX,
    AUDIO_ACT_RECALL_SNAPSHOT,
    AUDIO_ACT_SAVE_FLMIX,
    AUDIO_ACT_SCAN_FLMIX,
    AUDIO_TAB_MIXER,
    AudioDeckPanelState,
    AudioDeckStepGridCache,
    draw_audio_deck_panel,
)
import flint.studio.scene_menu as scene_menu
from flint.studio.code_drawer import CodeDrawer, lsp_frame_jsonrpc
from flint.studio.graph_inspector_panel import GRAPH_MODE_SHADER_IR, GraphInspectorState
from flint.studio.html_escape import html_escape, script_safe_json
from flint.studio.ide_view import IDE_TERM_CELL_W, ide_terminal_cols
from flint.studio.mocap_panel import MOCAP_BACKEND_RTMPOSE_MBERT
from flint.studio.coop_controller import (
    COOP_MSG_OPLOG_TAIL,
    COOP_MSG_SNAPSHOT_CHUNK,
    COOP_SNAPSHOT_MAX_PAYLOAD_BYTES,
    CoopSnapshotReassembly,
    StudioCoopTransport,
    decode_coop_catchup_bundle,
    decode_coop_oplog_tail_chunk,
    decode_coop_snapshot_chunk,
    encode_coop_catchup_bundle,
    encode_coop_hex_bytes,
    encode_coop_oplog_tail_chunks,
    encode_coop_snapshot_chunks,
    establish_coop_noise_pfs_transport_pair,
)
from flint.studio.profiler_panel import ProfilerPanelState
from flint.studio.render_reel import ReelConfig, export_reel_preview_html, render_product_reel
from flint.studio.studio_app import (
    FlintStudioState,
    StudioCriticRunner,
    StudioEditorIdComponent,
    StudioStyleComponent,
)
from flint.studio.studio_mcp_handlers import McpServerV2, canonical_siglip_cache_path
from flint.studio.studio_ui_panels import (
    apply_world_recipe_eval_to_studio,
    draw_kimodo_conditioner_section,
    sync_graph_inspector_entity_shader_ir,
    sync_studio_profiler_timeline,
)
from flint.studio.studio_undo import StudioCoopBridge, establish_coop_noise_pfs_pair
from flint.studio.timeline_panel import (
    TRACK_CAMERA_CUT,
    TimelineKeyframe,
    TimelinePanelState,
    TimelineTrack,
)
from flint.studio.viewport_controller import (
    MAX_VIEWPORT_PANES,
    PaneRenderTarget,
    StudioViewportController,
)
from flint.ui.context import (
    UI_CURSOR_POINTER,
    UI_KEY_DOWN,
    UI_KEY_ENTER,
    UI_KEY_UP,
    UiContext,
)
from flint.ui.flexbox_dock import RectF
from flint.ui.theme import StudioTheme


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
    var before_muted = cache.is_step_muted(0, 1)
    var old_code = ad.cycles_code
    assert_true(cache.toggle_step_and_rewrite(0, 1, ad))
    assert_equal(ad.cycles_code, old_code, "#063: toggling step must preserve Tidal combinator syntax non-destructively")
    assert_equal(cache.is_step_muted(0, 1), not before_muted)
    assert_true((cache.track_step_mute_mask[0] & (UInt64(1) << UInt64(1))) != UInt64(0))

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
    assert_true(studio.mocap.status_message.find("RTMPose").or_else(-1) >= 0)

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
    assert_true(list_resp.find("render.unrender_fit").or_else(-1) >= 0)
    assert_true(list_resp.find("render.certify_asset").or_else(-1) >= 0)
    assert_true(list_resp.find("cad.import_step").or_else(-1) >= 0)
    assert_true(list_resp.find("cad.assembly_step").or_else(-1) >= 0)
    assert_true(list_resp.find("cad.cad_to_dxf_ortho").or_else(-1) >= 0)

    var r_fit = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"render.unrender_fit","arguments":{"preset":"sphere","width":24,"height":24,"iters":2}}}',
        studio_m, assets, pool,
    )
    assert_true(r_fit.find('\\"ok\\":true').or_else(-1) >= 0 or r_fit.find('"ok":true').or_else(-1) >= 0)

    var r_cert = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"render.certify_asset","arguments":{"preset":"box","nbv_budget":4}}}',
        studio_m, assets, pool,
    )
    assert_true(r_cert.find('\\"ok\\":true').or_else(-1) >= 0 or r_cert.find('"ok":true').or_else(-1) >= 0)

    var r_asm = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"cad.assembly_step","arguments":{"preset":"mounting_plate","count":2,"out_step":"build/test_v12g_asm.step"}}}',
        studio_m, assets, pool,
    )
    assert_true(r_asm.find('\\"ok\\":true').or_else(-1) >= 0 or r_asm.find('"ok":true').or_else(-1) >= 0)

    var r_imp = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"cad.import_step","arguments":{"step_path":"build/test_v12g_asm.step","spawn":false}}}',
        studio_m, assets, pool,
    )
    assert_true(r_imp.find('\\"ok\\":true').or_else(-1) >= 0 or r_imp.find('"ok":true').or_else(-1) >= 0)
    _ = remove_file("build/test_v12g_asm.step")

    var r_dxf = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"cad.cad_to_dxf_ortho","arguments":{"preset":"mounting_plate","view":"front"}}}',
        studio_m, assets, pool,
    )
    assert_true(r_dxf.find('\\"ok\\":true').or_else(-1) >= 0 or r_dxf.find('"ok":true').or_else(-1) >= 0)

    # #079: world.build_recipe lifts 64-instance cap, wires settlement dep, preserves UVs
    var r_wr = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"world.build_recipe","arguments":{"biome":"temperate","ecology_max_plants":96,"grid_size":24,"spawn":true}}}',
        studio_m, assets, pool,
    )
    assert_true(r_wr.find('\\"ok\\":true').or_else(-1) >= 0 or r_wr.find('"ok":true').or_else(-1) >= 0)
    assert_true(r_wr.find("ecology_uvs_preserved").or_else(-1) >= 0)

    # #089: director.step dispatch_ready fans out across single acp_pool
    var r_dir = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":8,"method":"tools/call","params":{"name":"director.step","arguments":{"action":"dispatch_ready","max_parallel":2}}}',
        studio_m, assets, pool,
    )
    assert_true(r_dir.find("dispatched_count").or_else(-1) >= 0)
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
    assert_true(srv_code.find("d1 $ silence").or_else(-1) >= 0 and srv_code.find("# gain 0.6").or_else(-1) >= 0)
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
    var exp_pos = list_j.find("studio.build_explainer_and_qa").or_else(-1)
    assert_true(exp_pos >= 0)
    assert_true(list_j.find('\\"title\\"', exp_pos).or_else(-1) >= 0 or list_j.find('"title"', exp_pos).or_else(-1) >= 0, "explainer schema must advertise title")

    var r_preset = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":11,"method":"tools/call","params":{"name":"studio.build_explainer_and_qa","arguments":{"preset":"turbofan","title":"V13G Custom Jet"}}}',
        studio, assets, pool,
    )
    assert_true(r_preset.find("V13G Custom Jet").or_else(-1) >= 0, "title_override must forward to explainer_preset_by_name: " + r_preset)

    # #073: cad.import_step(spawn=true) tessellates B-Rep and registers real mesh (NOT 0.5m placeholder box)
    var r_step_out = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":12,"method":"tools/call","params":{"name":"cad.build_and_export_step","arguments":{"preset":"mounting_plate","out_step":"build/test_v13g_plate.step"}}}',
        studio, assets, pool,
    )
    assert_true(r_step_out.find('\\"ok\\":true').or_else(-1) >= 0 or r_step_out.find('"ok":true').or_else(-1) >= 0)
    var pre_ents = len(studio.entities)
    var r_step_imp = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":13,"method":"tools/call","params":{"name":"cad.import_step","arguments":{"step_path":"build/test_v13g_plate.step","spawn":true}}}',
        studio, assets, pool,
    )
    _ = remove_file("build/test_v13g_plate.step")
    assert_true(r_step_imp.find('\\"spawned_entities\\":1').or_else(-1) >= 0 or r_step_imp.find('"spawned_entities":1').or_else(-1) >= 0, r_step_imp)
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
    assert_true(r_live.find('\\"ok\\":true').or_else(-1) >= 0 or r_live.find('"ok":true').or_else(-1) >= 0, r_live)
    assert_true(r_live.find("Live STEP Assembly").or_else(-1) >= 0, r_live)
    assert_true(r_live.find('\\"resolved_live_meshes\\":0').or_else(-1) < 0 and r_live.find('"resolved_live_meshes":0').or_else(-1) < 0, "#105: must resolve real live NativeMesh: " + r_live)

    # #079: world.build_recipe bakes species atlases, emits separate bark/leaf draws, and propagates inst.tint
    var r_eco = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":15,"method":"tools/call","params":{"name":"world.build_recipe","arguments":{"biome":"temperate","ecology_max_plants":48,"grid_size":20,"spawn":true}}}',
        studio, assets, pool,
    )
    assert_true(r_eco.find('\\"ecology_atlases_baked\\":true').or_else(-1) >= 0 or r_eco.find('"ecology_atlases_baked":true').or_else(-1) >= 0, r_eco)
    assert_true(r_eco.find('\\"ecology_bark_draws\\":0').or_else(-1) < 0 and r_eco.find('"ecology_bark_draws":0').or_else(-1) < 0, r_eco)
    assert_true(r_eco.find('\\"ecology_leaf_draws\\":0').or_else(-1) < 0 and r_eco.find('"ecology_leaf_draws":0').or_else(-1) < 0, r_eco)
    assert_true(r_eco.find('\\"ecology_tint_vertices\\":0').or_else(-1) < 0 and r_eco.find('"ecology_tint_vertices":0').or_else(-1) < 0, r_eco)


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
    assert_true(r_async.find("job_id").or_else(-1) >= 0 and (r_async.find('\\"async\\":true').or_else(-1) >= 0 or r_async.find('"async":true').or_else(-1) >= 0), r_async)
    var r_poll = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":51,"method":"tools/call","params":{"name":"studio.generate_kimodo_motion","arguments":{"job_id":2}}}',
        st_k, assets, pool,
    )
    assert_true(r_poll.find('\\"done\\":true').or_else(-1) >= 0 or r_poll.find('"done":true').or_else(-1) >= 0, r_poll)

    # 4. #089/#090: Software fallback caches .flint/web_preview.png with source="software_fallback"
    # and keeps web_status == GATE_STATUS_UNRENDERED until a real tagged WebGPU capture is recorded.
    var ws_web = "build/test_v14g_web_preview_ws"
    var web_png = ws_web + "/.flint/web_preview.png"
    var web_meta = ws_web + "/.flint/web_preview.meta"
    var web_hash = ws_web + "/.flint/web_preview.hash"
    _ = remove_file(web_png)
    _ = remove_file(web_meta)
    _ = remove_file(web_hash)
    var st_web = FlintStudioState(headless=True, project_root=ws_web)
    _ = st_web.spawn_entity("PreviewBox", Vec3(0.0, 0.5, 0.0))
    _ = st_web.run_live_critic_check(auto_rollback=False)
    assert_true(file_size(web_png) > 0, "#090: run_live_critic_check must auto-render and cache .flint/web_preview.png")
    assert_equal(
        FlintStudioState.read_web_preview_source(web_meta),
        "software_fallback",
        "#089: software fallback preview must be tagged source=software_fallback",
    )
    var ac_web = st_web.app.resources.get_ptr[AgentCritic]()
    assert_true(Bool(ac_web))
    assert_equal(
        ac_web.value()[unsafe_offset=0].last_verdict.web_status,
        GATE_STATUS_AMBER,
        "#089: software fallback must map to GATE_STATUS_AMBER (never GATE_STATUS_GREEN)",
    )
    # Now record a real tagged WebGPU capture matching the current rendered viewport pixels
    var dec_web = decode_png(read_bytes(web_png))
    assert_true(dec_web.valid and dec_web.width > 0 and dec_web.height > 0)
    assert_true(st_web.record_webgpu_preview_capture(dec_web.pixels, dec_web.width, dec_web.height, ws_web))
    assert_equal(FlintStudioState.read_web_preview_source(web_meta), "webgpu")
    _ = st_web.run_live_critic_check(auto_rollback=False)
    ac_web = st_web.app.resources.get_ptr[AgentCritic]()
    assert_true(Bool(ac_web))
    assert_equal(
        ac_web.value()[unsafe_offset=0].last_verdict.web_status,
        GATE_STATUS_GREEN,
        "#089: real tagged WebGPU preview capture must promote AgentCritic web_status to green",
    )
    _ = remove_file(web_png)
    _ = remove_file(web_meta)
    _ = remove_file(web_hash)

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
    assert_true(r_reel1.find('\\"ok\\":true').or_else(-1) >= 0 or r_reel1.find('"ok":true').or_else(-1) >= 0, r_reel1)
    assert_true(r_reel1.find("scene:live").or_else(-1) >= 0, "#105: live scene reel must report scene:live: " + r_reel1)
    assert_true(r_reel1.find('\\"wrote_mp4\\":true').or_else(-1) >= 0 or r_reel1.find('"wrote_mp4":true').or_else(-1) >= 0, r_reel1)
    assert_true(file_size(avc_mp4) > 0, "#105: avc1 MP4 export must write non-empty file")
    _ = remove_file(avc_mp4)

    var r_reel2 = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":71,"method":"tools/call","params":{"name":"studio.render_product_reel","arguments":{"scene_path":"live","width":32,"height":24,"frames":4,"fps":12,"mp4_out":"'
        + mp4v_mp4
        + '","codec":"mp4v","use_avc1":false,"mp4_with_audio":false}}}',
        st_mcp, assets, pool,
    )
    assert_true(r_reel2.find('\\"ok\\":true').or_else(-1) >= 0 or r_reel2.find('"ok":true').or_else(-1) >= 0, r_reel2)
    assert_true(r_reel2.find('\\"codec\\":\\"mp4v\\"').or_else(-1) >= 0 or r_reel2.find('"codec":"mp4v"').or_else(-1) >= 0, r_reel2)
    assert_true(file_size(mp4v_mp4) > 0, "#105: mp4v fallback export must write non-empty file")
    _ = remove_file(mp4v_mp4)

    # #045: pie.run_playtest(mode="rl_explorer") runs on GpuFeatherstoneBatchedWorld
    var r_rl = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":72,"method":"tools/call","params":{"name":"pie.run_playtest","arguments":{"mode":"rl_explorer","rl_arenas":4,"max_ticks":8}}}',
        st_mcp, assets, pool,
    )
    assert_true(r_rl.find('\\"ok\\":true').or_else(-1) >= 0 or r_rl.find('"ok":true').or_else(-1) >= 0, "#045: rl_explorer via GpuFeatherstoneBatchedWorld failed: " + r_rl)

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


def test_v16g_last_mile_studio_9_of_10() raises:
    # 1. #054: Off-thread Kimodo prompt encoding via KimodoWorker.submit_prompt_async
    var st = FlintStudioState(headless=True)
    var eid = st.spawn_entity("V16KimodoActor", Vec3(0.0, 0.0, 0.0))
    var sub = st.submit_kimodo_generation_async("cartwheel backflip", frames=20, seed=UInt32(77), target_entity_id=eid)
    assert_true(sub[0] and sub[1] > 0)
    assert_equal(st.poll_kimodo_generation(), 1)
    assert_true(
        len(st._kimodo_jobs) >= 1 and st._kimodo_jobs[0].encoded_off_thread,
        "#054: Kimodo prompt encoding must run off-thread via submit_prompt_async",
    )

    # 2. #053: self.mocap.max_frames wired into resolve_mocap_frame_limit + non-blocking poll_mocap_capture
    st.mocap.max_frames = 420
    assert_equal(st.resolve_mocap_frame_limit(), 420, "#053: self.mocap.max_frames must take precedence in resolve_mocap_frame_limit")
    st.mocap.max_frames = 0
    assert_equal(st.resolve_mocap_frame_limit(), st.mocap_max_frames)
    assert_false(st.poll_mocap_capture(), "#053: idle poll_mocap_capture must return immediately without blocking")

    # 3. #090: Multi-root workspace-relative SigLIP AssetIndex preserves entries across roots
    var ws_sig = "build/test_v16g_multiroot_siglip"
    _ = make_dirs(ws_sig + "/.flint/gen")
    _ = make_dirs(ws_sig + "/creative/runs/r1")
    _ = make_dirs(ws_sig + "/assets")
    var p_gen = ws_sig + "/.flint/gen/hero.png"
    var p_cre = ws_sig + "/creative/runs/r1/prop.png"
    var p_ast = ws_sig + "/assets/crate.png"
    var stub_png = List[UInt8](length=16, fill=UInt8(0x89))
    _ = write_bytes(p_gen, stub_png)
    _ = write_bytes(p_cre, stub_png)
    _ = write_bytes(p_ast, stub_png)
    var roots = canonical_studio_siglip_roots(ws_sig)
    assert_equal(len(roots), 3)
    var scanned = scan_multi_root_assets(ws_sig, roots)
    assert_equal(len(scanned), 3, "#090: multi-root scan must discover assets across .flint/gen, creative/runs, and assets")
    assert_equal(workspace_relative_asset_path(ws_sig, p_gen), ".flint/gen/hero.png")
    assert_equal(workspace_relative_asset_path(ws_sig, p_cre), "creative/runs/r1/prop.png")
    assert_equal(workspace_relative_asset_path(ws_sig, p_ast), "assets/crate.png")
    # Pruning only creative/runs must NEVER wipe .flint/gen or assets entries
    var idx = AssetIndex("siglip_test", 4, 32, Float32(10.0), Float32(-10.0))
    var emb = List[Float32](length=4, fill=Float32(0.5))
    idx.add(".flint/gen/hero.png", 0, 16, 1, emb)
    idx.add("creative/runs/r1/ghost.png", 0, 16, 1, emb)
    idx.add("assets/crate.png", 0, 16, 1, emb)
    var only_cre = List[String]()
    only_cre.append("creative/runs")
    var live_cre = List[String]()
    live_cre.append("creative/runs/r1/prop.png")
    var pruned = prune_missing_entries_for_roots(idx, ws_sig, only_cre, live_cre)
    assert_equal(pruned, 1, "#090: prune must remove only missing file inside scanned root")
    assert_equal(len(idx.paths), 2)
    assert_equal(idx.paths[0], ".flint/gen/hero.png")
    assert_equal(idx.paths[1], "assets/crate.png")
    _ = remove_file(p_gen)
    _ = remove_file(p_cre)
    _ = remove_file(p_ast)

    # 4. #089: studio.publish_web enforces tagged WebGPU preview when require_webgpu_preview=true or execute=true
    var ws_pub = "build/test_v16g_publish_gate"
    var pub_png = ws_pub + "/.flint/web_preview.png"
    var pub_meta = ws_pub + "/.flint/web_preview.meta"
    var pub_hash = ws_pub + "/.flint/web_preview.hash"
    _ = remove_file(pub_png)
    _ = remove_file(pub_meta)
    _ = remove_file(pub_hash)
    var st_pub = FlintStudioState(headless=True, project_root=ws_pub)
    _ = st_pub.spawn_entity("WebGateMesh", Vec3(0.0, 0.5, 0.0))
    _ = st_pub.run_live_critic_check(auto_rollback=False)
    var assets = AssetServer()
    var pool = JobPool()
    var mcp = McpServerV2(workspace_root=ws_pub)
    mcp.initialized = True
    var r_blocked = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":80,"method":"tools/call","params":{"name":"studio.publish_web","arguments":{"target":"web","title":"GateTest","execute":false,"require_webgpu_preview":true}}}',
        st_pub, assets, pool,
    )
    assert_true(r_blocked.find('"isError":true').or_else(-1) >= 0, "#089: studio.publish_web must reject untagged/software_fallback preview: " + r_blocked)
    var px = List[UInt32](length=32 * 24, fill=UInt32(0xFF335577))
    assert_true(st_pub.record_webgpu_preview_capture(px, 32, 24, ws_pub))
    var r_ok = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":81,"method":"tools/call","params":{"name":"studio.publish_web","arguments":{"target":"web","title":"GateTest","execute":false,"require_webgpu_preview":true}}}',
        st_pub, assets, pool,
    )
    assert_true(
        r_ok.find('"isError":false').or_else(-1) >= 0 and (r_ok.find('\\"webgpu_preview_validated\\":true').or_else(-1) >= 0 or r_ok.find('"webgpu_preview_validated":true').or_else(-1) >= 0),
        "#089: studio.publish_web must pass after real tagged WebGPU preview capture: " + r_ok,
    )
    _ = remove_file(pub_png)
    _ = remove_file(pub_meta)
    _ = remove_file(pub_hash)

    # 5. #094: StudioCoopTransport CLI --coop-ed-seed / --coop-ed-pin fail-closed NetHub[UdpSocket]
    var seed_a = List[UInt8](length=32, fill=UInt8(0x2A))
    var seed_b = List[UInt8](length=32, fill=UInt8(0x3B))
    var pub_b = ed25519_public_key(seed_b)
    var st_cli = FlintStudioState(headless=True)
    var cli_args = List[String]()
    cli_args.append("--coop-port")
    cli_args.append("0")
    cli_args.append("--coop-ed-seed")
    cli_args.append(encode_coop_hex_bytes(seed_a))
    cli_args.append("--coop-ed-pin")
    cli_args.append(encode_coop_hex_bytes(pub_b))
    assert_true(st_cli.configure_coop_from_args(cli_args), "#094: configure_coop_from_args must accept --coop-ed-seed and --coop-ed-pin")
    assert_equal(len(st_cli.coop_transport.ed_seed), 32)
    assert_equal(len(st_cli.coop_transport.expected_peer_ed_pub), 32)
    assert_true(st_cli.coop_transport.noise_pfs_required)
    st_cli.coop_transport.close()

    # 6. #101: Diffed BCMP component broadcast + coalesced Studio edit undo integrity
    var st_u = FlintStudioState(headless=True)
    var ue = st_u.spawn_entity("CoalesceTarget", Vec3(1.0, 2.0, 3.0))
    var ueh = st_u.resolve_entity(ue)
    var ued = make_coop_editor_id(UInt16(1), UInt64(16001))
    _ = st_u.app.world.insert[StudioEditorIdComponent](ueh, StudioEditorIdComponent(ued))
    st_u.coop_bridge.bind_entity(ueh, ued)
    _ = st_u.app.world.insert[PointLightComponent](ueh, PointLightComponent(radiance=Vec3(6.0, 4.8, 2.4), radius=Float32(12.0), enabled=True))
    var seq_before = len(st_u.coop_bridge.oplog.log)
    st_u._broadcast_entity_components_coop(ue)
    var seq_after1 = len(st_u.coop_bridge.oplog.log)
    assert_true(seq_after1 > seq_before, "#101: initial BCMP broadcast must emit binary component op")
    st_u._broadcast_entity_components_coop(ue)
    var seq_after2 = len(st_u.coop_bridge.oplog.log)
    assert_equal(seq_after2, seq_after1, "#101: unchanged BCMP broadcast must emit zero duplicate ops")

    # Coalesced drag: 3 rapid transforms with same coalesce_key must preserve original pre-drag before_edlt_v2_op
    var drag_key = UInt64(0xC0A1E5CE)
    assert_true(st_u.set_entity_transform(ue, Vec3(2.0, 2.0, 3.0), Quat(), Vec3(1.0, 1.0, 1.0), coalesce_key=drag_key))
    assert_true(st_u.set_entity_transform(ue, Vec3(3.0, 2.0, 3.0), Quat(), Vec3(1.0, 1.0, 1.0), coalesce_key=drag_key))
    assert_true(st_u.set_entity_transform(ue, Vec3(5.0, 2.0, 3.0), Quat(), Vec3(1.0, 1.0, 1.0), coalesce_key=drag_key))
    assert_true(abs(st_u.entities[ue].translation.x - Float32(5.0)) < Float32(0.01))
    var top_tx = st_u.undo_stack[len(st_u.undo_stack) - 1].copy()
    assert_true(len(top_tx.before_edlt_v2_op) > 0 and len(top_tx.after_edlt_v2_op) > 0)
    assert_true(st_u.undo(), "#101: single undo after coalesced drag must revert to pre-drag position")
    assert_true(
        abs(st_u.entities[ue].translation.x - Float32(1.0)) < Float32(0.01),
        "#101: coalesced undo must restore initial x=1.0, not intermediate x=3.0",
    )
    assert_true(st_u.redo(), "#101: single redo after coalesced undo must restore final drag position")
    assert_true(abs(st_u.entities[ue].translation.x - Float32(5.0)) < Float32(0.01))


def _v17g_str_bytes(s: String) -> List[UInt8]:
    var sb = s.as_bytes()
    var out = List[UInt8](capacity=len(sb))
    for i in range(len(sb)):
        out.append(sb[i])
    return out^


def _v17g_bytes_str(b: List[UInt8]) -> String:
    var out = String("")
    for i in range(len(b)):
        out += chr(Int(b[i]))
    return out


def _v17g_make_motion_model(dur_a: Float32, dur_b: Float32) -> NativeModel:
    var m = NativeModel()
    var root = NativeNode()
    root.name = "hips"
    root.translation = Vec3(0.0, 1.0, 0.0)
    var hand = NativeNode()
    hand.name = "hand_r"
    hand.translation = Vec3(0.2, 0.5, 0.3)
    root.children.append(1)
    m.nodes.append(root^)
    m.nodes.append(hand^)

    var anim_a = NativeAnimation()
    anim_a.name = "jump"
    anim_a.duration = dur_a
    var ch_a = NativeChannel()
    ch_a.node = 0
    ch_a.path = 0
    ch_a.times = [Float32(0.0), dur_a]
    ch_a.values = [Float32(0.0), Float32(1.0), Float32(0.0), Float32(0.0), Float32(1.6), Float32(0.0)]
    anim_a.channels.append(ch_a^)
    m.animations.append(anim_a^)

    var anim_b = NativeAnimation()
    anim_b.name = "grab"
    anim_b.duration = dur_b
    var ch_b = NativeChannel()
    ch_b.node = 0
    ch_b.path = 0
    ch_b.times = [Float32(0.0), dur_b]
    ch_b.values = [Float32(0.0), Float32(1.6), Float32(0.0), Float32(0.0), Float32(2.2), Float32(0.0)]
    anim_b.channels.append(ch_b^)
    m.animations.append(anim_b^)
    return m^


def test_v17g_domain_dispatch_security_kimodo_timeline_lsp_reel() raises:
    # 1. #089: Ordered MCP domain dispatch + extracted asset-IO + WebGPU publish_manifest.json + StudioCriticRunner
    var ws_d = "/tmp/flint_v17g_dispatch"
    _ = make_dirs(ws_d)
    _ = remove_file(ws_d + "/.flint/memory/scene_baseline.json")
    _ = remove_file(ws_d + "/.flint/memory/last_diff.json")
    _ = remove_file(ws_d + "/.flint/memory/last_verdict.json")
    _ = remove_file(ws_d + "/dist_v17g/publish_manifest.json")
    var st_d = FlintStudioState(headless=True, project_root=ws_d)
    var srv_d = McpServerV2(workspace_root=ws_d)
    srv_d.initialized = True
    var assets_d = AssetServer()
    var pool_d = JobPool()

    var r_cad = srv_d.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":101,"method":"tools/call","params":{"name":"cad.plan_and_validate","arguments":{"preset":"workshop_floor"}}}',
        st_d,
        assets_d,
        pool_d,
    )
    assert_true(
        r_cad.find('"isError":false').or_else(-1) >= 0 and r_cad.find("unknown tool").or_else(-1) < 0,
        "#089: cad.plan_and_validate must route cleanly: " + r_cad,
    )
    var r_oct = srv_d.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":102,"method":"tools/call","params":{"name":"render.bake_octa_impostor","arguments":{"preset":"tree","grid_n":2,"cell_res":8}}}',
        st_d,
        assets_d,
        pool_d,
    )
    assert_true(
        r_oct.find('"isError":false').or_else(-1) >= 0 and r_oct.find("unknown tool").or_else(-1) < 0,
        "#089: render.bake_octa_impostor must route cleanly: " + r_oct,
    )
    var r_city = srv_d.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":103,"method":"tools/call","params":{"name":"scene.build_city_world","arguments":{"buildings":12}}}',
        st_d,
        assets_d,
        pool_d,
    )
    assert_true(
        r_city.find('"isError":false').or_else(-1) >= 0 and r_city.find("unknown tool").or_else(-1) < 0,
        "#089: scene.build_city_world must route cleanly: " + r_city,
    )
    var r_alist = srv_d.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":104,"method":"tools/call","params":{"name":"asset.list","arguments":{}}}',
        st_d,
        assets_d,
        pool_d,
    )
    assert_true(
        r_alist.find('"isError":false').or_else(-1) >= 0 and r_alist.find("unknown tool").or_else(-1) < 0,
        "#089: extracted asset.list must route cleanly via mcp_assets: " + r_alist,
    )

    # Real tagged WebGPU preview -> studio.publish_web writes manifest fields directly into publish_manifest.json
    var wg_px = List[UInt32](length=32 * 24, fill=UInt32(0xFF4477AA))
    assert_true(st_d.record_webgpu_preview_capture(wg_px, 32, 24, ws_d))
    var r_pub = srv_d.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":105,"method":"tools/call","params":{"name":"studio.publish_web","arguments":{"target":"web","title":"V17GPub","output_dir":"dist_v17g","execute":false,"require_webgpu_preview":true}}}',
        st_d,
        assets_d,
        pool_d,
    )
    assert_true(r_pub.find('"isError":false').or_else(-1) >= 0, "#089: studio.publish_web must succeed: " + r_pub)
    var manifest_path = ws_d + "/dist_v17g/publish_manifest.json"
    assert_true(file_size(manifest_path) > 0, "#089: publish_manifest.json must be written")
    var manifest_txt = _v17g_bytes_str(read_bytes(manifest_path))
    assert_true(
        manifest_txt.find('"webgpu_preview_validated":true').or_else(-1) >= 0
        and manifest_txt.find('"web_preview_source":"webgpu"').or_else(-1) >= 0
        and manifest_txt.find('"web_parity_flip":').or_else(-1) >= 0,
        "#089: publish_manifest.json must record webgpu_preview_validated, web_preview_source, and web_parity_flip: " + manifest_txt,
    )

    # 2. #090: Persistent Memory & Critic Verdict state across Studio restarts
    var r_snap = srv_d.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":106,"method":"tools/call","params":{"name":"scene.diff_since","arguments":{"set_baseline":true,"label":"v17g_base"}}}',
        st_d,
        assets_d,
        pool_d,
    )
    assert_true(r_snap.find('"isError":false').or_else(-1) >= 0, "#090: scene.diff_since snapshot failed: " + r_snap)
    _ = st_d.spawn_entity("V17GBeacon", Vec3(2.0, 1.0, -1.0))
    var r_diff = srv_d.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":107,"method":"tools/call","params":{"name":"scene.diff_since","arguments":{"set_baseline":false,"label":"v17g_after"}}}',
        st_d,
        assets_d,
        pool_d,
    )
    assert_true(r_diff.find('"isError":false').or_else(-1) >= 0, "#090: scene.diff_since diff failed: " + r_diff)
    # First ratchet_verify sees stale WebGPU hash (after V17GBeacon spawn) -> software_fallback -> GATE_STATUS_AMBER
    var r_ratch_sw = srv_d.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":108,"method":"tools/call","params":{"name":"studio.ratchet_verify","arguments":{"auto_rollback":false}}}',
        st_d,
        assets_d,
        pool_d,
    )
    assert_true(r_ratch_sw.find('"isError":false').or_else(-1) >= 0, "#089/#090: studio.ratchet_verify (stale -> software_fallback) failed: " + r_ratch_sw)
    assert_equal(st_d.last_web_preview_source, "software_fallback")
    var crit_sw = st_d.app.resources.get_ptr[AgentCritic]()
    assert_true(Bool(crit_sw) and crit_sw.value()[unsafe_offset=0].last_verdict.web_status == GATE_STATUS_AMBER)

    # Refresh tagged WebGPU capture for current scene hash -> ratchet_verify records webgpu + persists across restart
    assert_true(st_d.record_webgpu_preview_capture(wg_px, 32, 24, ws_d))
    var r_ratch = srv_d.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":118,"method":"tools/call","params":{"name":"studio.ratchet_verify","arguments":{"auto_rollback":false}}}',
        st_d,
        assets_d,
        pool_d,
    )
    assert_true(r_ratch.find('"isError":false').or_else(-1) >= 0, "#089/#090: studio.ratchet_verify via StudioCriticRunner failed: " + r_ratch)
    assert_true(file_size(ws_d + "/.flint/memory/scene_baseline.json") > 0)
    assert_true(file_size(ws_d + "/.flint/memory/last_diff.json") > 0)
    assert_true(file_size(ws_d + "/.flint/memory/last_verdict.json") > 0)

    # Fresh Studio instance pointing at ws_d restores baseline_snap, last_diff, and last_verdict
    var st_d2 = FlintStudioState(headless=True)
    st_d2.project_root = ws_d
    st_d2.ensure_memory_loaded(ws_d)
    var mem2_opt = st_d2.app.resources.get_ptr[AgentMemoryStore]()
    assert_true(Bool(mem2_opt), "#090: AgentMemoryStore must be loaded on restart")
    assert_true(mem2_opt.value()[unsafe_offset=0].has_baseline_snap, "#090: baseline_snap must persist across restart")
    assert_true(len(mem2_opt.value()[unsafe_offset=0].last_diff.added_names) >= 1, "#090: last_diff must persist across restart")
    var crit2_opt = st_d2.app.resources.get_ptr[AgentCritic]()
    assert_true(Bool(crit2_opt), "#090: AgentCritic must be loaded on restart")
    assert_true(
        crit2_opt.value()[unsafe_offset=0].last_verdict.web_status == GATE_STATUS_GREEN
        or crit2_opt.value()[unsafe_offset=0].last_verdict.health_score > Float64(0.0),
        "#090: AgentCritic.last_verdict must persist across restart",
    )
    assert_equal(st_d2.last_web_preview_source, "webgpu", "#090: web_preview_source must persist across restart")

    # 3. #094 & #101: Non-Admin Default Noise-PFS + Admin Token Elevation + Plaintext FLAD Recovery + commit_node_edit
    var pa = FlintStudioState(headless=True)
    var pb = FlintStudioState(headless=True)
    pa.coop_bridge = StudioCoopBridge(UInt16(1))
    pb.coop_bridge = StudioCoopBridge(UInt16(2))
    var kp_a = List[UInt8](length=32, fill=UInt8(0x71))
    var kp_b = List[UInt8](length=32, fill=UInt8(0x82))
    assert_true(establish_coop_noise_pfs_pair(pa.coop_bridge, pb.coop_bridge, kp_a, kp_b))
    assert_true(pa.coop_bridge.oplog.enforce_ownership and pb.coop_bridge.oplog.enforce_ownership)
    var pa_caps_b = pa.coop_bridge.oplog.peer_capabilities.get(2, UInt32(0))
    assert_equal(
        pa_caps_b & OP_CAP_ADMIN_ANY_ENTITY,
        UInt32(0),
        "#094: Noise-PFS must default to non-admin capabilities without OP_CAP_ADMIN_ANY_ENTITY",
    )
    var ent_a = pa.spawn_entity("OwnedByA", Vec3(0.0, 0.0, 0.0))
    var ent_b = pb.spawn_entity("OwnedByA", Vec3(0.0, 0.0, 0.0))
    var ed_owned_a = pa.editor_id_of(ent_a)
    assert_equal(
        coop_editor_id_peer(ed_owned_a),
        UInt16(1),
        "#094: Noise-PFS spawned entities must carry creator peer_id in editor_id",
    )
    var eh_a = pa.resolve_entity(ent_a)
    var eh_b = pb.resolve_entity(ent_b)
    pa.coop_bridge.bind_entity(eh_a, ed_owned_a)
    pb.coop_bridge.bind_entity(eh_b, ed_owned_a)
    _ = pa.coop_bridge.drain_outbound_batches()
    _ = pb.coop_bridge.drain_outbound_batches()

    # Peer 2 (non-admin) tries to patch Peer 1's entity -> MUST be rejected!
    assert_true(
        pb.coop_bridge.record_binary_component_patch[LocalTransform](
            eh_b,
            LocalTransform(Vec3(0.0, 0.0, 0.0), Quat(), Vec3(1.0, 1.0, 1.0)),
            LocalTransform(Vec3(8.0, 0.0, 0.0), Quat(), Vec3(1.0, 1.0, 1.0)),
            UInt64(3000),
            pb.undo_stack,
        )
    )
    var unauth_batches = pb.coop_bridge.drain_outbound_batches()
    assert_equal(len(unauth_batches), 1)
    assert_equal(
        pa.coop_bridge.ingest_remote_batch(pa.app.world, unauth_batches[0], UInt64(3001)),
        0,
        "#094: non-admin peer 2 must be blocked from mutating peer 1's entity",
    )
    assert_true(pa.coop_bridge.oplog.capability_rejected >= 1)

    # Wrong admin token fails; correct admin token elevates and allows subsequent patch
    assert_false(pa.coop_bridge.elevate_peer_admin_with_token(UInt16(2), "wrong-token", "v17g-admin-secret"))
    assert_true(pa.coop_bridge.elevate_peer_admin_with_token(UInt16(2), "v17g-admin-secret", "v17g-admin-secret"))
    assert_true(
        pb.coop_bridge.record_binary_component_patch[LocalTransform](
            eh_b,
            LocalTransform(Vec3(8.0, 0.0, 0.0), Quat(), Vec3(1.0, 1.0, 1.0)),
            LocalTransform(Vec3(9.0, 1.0, 0.0), Quat(), Vec3(1.0, 1.0, 1.0)),
            UInt64(3010),
            pb.undo_stack,
        )
    )
    var admin_batches = pb.coop_bridge.drain_outbound_batches()
    assert_equal(len(admin_batches), 1)
    assert_true(
        pa.coop_bridge.ingest_remote_batch(pa.app.world, admin_batches[0], UInt64(3011)) >= 1,
        "#094: explicitly token-elevated peer 2 must be allowed to edit peer 1's entity",
    )

    # Plaintext FLAD crash recovery under Noise-PFS + fail-closed network ingest
    var ws_rec = "/tmp/flint_v17g_flad_rec"
    _ = make_dirs(ws_rec)
    var st_rec = FlintStudioState(headless=True)
    st_rec.project_root = ws_rec
    st_rec.scene_file_path = "rec_v17g.flscn"
    st_rec.discard_autosave()
    var rec_e = st_rec.spawn_entity("CrashBox", Vec3(1.0, 0.0, 0.0))
    assert_true(st_rec.write_autosave(), "#101: base autosave snapshot must succeed")
    var dummy_peer = StudioCoopBridge(UInt16(2))
    assert_true(establish_coop_noise_pfs_pair(st_rec.coop_bridge, dummy_peer, kp_a, kp_b))
    assert_true(st_rec.set_entity_transform(rec_e, Vec3(9.5, 2.0, -3.0), Quat(), Vec3(1.0, 1.0, 1.0)))
    assert_true(st_rec.write_autosave(), "#101: incremental FLAD delta journal write must succeed")

    var st_rec2 = FlintStudioState(headless=True)
    st_rec2.project_root = ws_rec
    st_rec2.scene_file_path = "rec_v17g.flscn"
    var dummy_peer2 = StudioCoopBridge(UInt16(2))
    assert_true(establish_coop_noise_pfs_pair(st_rec2.coop_bridge, dummy_peer2, kp_a, kp_b))
    assert_true(st_rec2.recover_autosave(), "#094/#101: recover_autosave must replay FLAD delta frames under Noise-PFS")
    var found_crash_x = Float32(0.0)
    for ei in range(len(st_rec2.entities)):
        if st_rec2.entities[ei].alive and st_rec2.entities[ei].name == "CrashBox":
            found_crash_x = st_rec2.entities[ei].translation.x
    assert_true(
        abs(found_crash_x - Float32(9.5)) < Float32(0.05),
        "#094/#101: recovered CrashBox must have FLAD delta translation x=9.5, got " + String(found_crash_x),
    )
    # Network ingest_coop_batch must STILL reject raw plaintext EDLT packets!
    var plain_st = FlintStudioState(headless=True)
    var pe_plain = plain_st.spawn_entity("PlainNet", Vec3(0.0, 0.0, 0.0))
    assert_true(plain_st.set_entity_transform(pe_plain, Vec3(4.0, 0.0, 0.0), Quat(), Vec3(1.0, 1.0, 1.0)))
    var plain_wire = plain_st.drain_coop_outbound_batches()
    assert_true(len(plain_wire) >= 1)
    var rej_net_before = st_rec2.coop_bridge.noise_auth_rejected
    assert_equal(
        st_rec2.ingest_coop_batch(plain_wire[0]),
        0,
        "#094: network ingest_coop_batch must still reject plaintext EDLT when Noise-PFS is enabled",
    )
    assert_true(st_rec2.coop_bridge.noise_auth_rejected > rej_net_before)

    # commit_node_edit: simultaneous rename + material + transform emits all channels, no double-stamping on coalesce
    var st_edit = FlintStudioState(headless=True)
    var e_multi = st_edit.spawn_entity("OrigName", Vec3(0.0, 0.0, 0.0))
    _ = st_edit.drain_coop_outbound_batches()
    var v_multi = st_edit.entities[e_multi].copy()
    v_multi.name = "MultiEdited"
    v_multi.base_color = Vec3(0.9, 0.2, 0.1)
    v_multi.roughness = Float32(0.15)
    v_multi.translation = Vec3(4.0, 1.0, -2.0)
    assert_true(st_edit.commit_node_edit(e_multi, v_multi^, "Simultaneous Edit"))
    assert_equal(st_edit.entities[e_multi].name, "MultiEdited")
    assert_true(abs(st_edit.entities[e_multi].translation.x - Float32(4.0)) < Float32(0.01))
    assert_true(abs(st_edit.entities[e_multi].roughness - Float32(0.15)) < Float32(0.01))
    assert_true(
        len(st_edit.coop_bridge.outbound_ops) >= 3,
        "#101: simultaneous rename+material+transform must emit all 3 co-op channels (got "
        + String(len(st_edit.coop_bridge.outbound_ops))
        + ")",
    )
    _ = st_edit.drain_coop_outbound_batches()
    var ckey = UInt64(0x17C0A1E5)
    var vc1 = st_edit.entities[e_multi].copy()
    vc1.translation = Vec3(5.0, 1.0, -2.0)
    assert_true(st_edit.commit_node_edit(e_multi, vc1^, "Drag 1", coalesce_key=ckey))
    var ops_after_c1 = len(st_edit.coop_bridge.outbound_ops)
    var vc2 = st_edit.entities[e_multi].copy()
    vc2.translation = Vec3(6.0, 1.0, -2.0)
    assert_true(st_edit.commit_node_edit(e_multi, vc2^, "Drag 2", coalesce_key=ckey))
    var ops_after_c2 = len(st_edit.coop_bridge.outbound_ops)
    assert_equal(ops_after_c1, 1, "#101: commit_node_edit must not double-stamp transform co-op op on edit 1")
    assert_equal(ops_after_c2, 2, "#101: coalesced commit_node_edit must emit exactly 1 co-op op per edit")

    # 4. #054: Kimodo parameters & spatial constraints plumbing via studio.generate_kimodo_motion
    var r_kim = srv_d.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":109,"method":"tools/call","params":{"name":"studio.generate_kimodo_motion","arguments":{"prompt":"vault over hurdle","frames":20,"steps":12,"text_guidance":3.5,"spatial_guidance":4.25,"seed":777,"heading_rad":0.75,"root_waypoints":[{"frame":0,"pos":[0.0,0.0,0.0]},{"frame":15,"pos":[1.0,0.0,2.0]}],"joint_keyframes":[{"frame":5,"joint_index":15,"pos":[0.2,1.6,0.3]}],"async":true}}}',
        st_d,
        assets_d,
        pool_d,
    )
    assert_true(
        r_kim.find('"isError":false').or_else(-1) >= 0
        and (r_kim.find('\\"steps\\":12').or_else(-1) >= 0 or r_kim.find('"steps":12').or_else(-1) >= 0)
        and (r_kim.find('\\"spatial_constraints\\":3').or_else(-1) >= 0 or r_kim.find('"spatial_constraints":3').or_else(-1) >= 0),
        "#054: studio.generate_kimodo_motion must plumb steps/guidance/spatial constraints: " + r_kim,
    )
    assert_true(len(st_d._kimodo_jobs) >= 1)
    assert_equal(st_d._kimodo_jobs[len(st_d._kimodo_jobs) - 1].steps, 12)
    assert_equal(st_d._kimodo_jobs[len(st_d._kimodo_jobs) - 1].spatial_constraint_count, 3)

    # 5. #096 & #102: Rich Camera-Cut .flseq round-trip + cached MotionPlayer/MotionTools + SkeletonInstance write
    var tl = TimelinePanelState()
    tl.tracks.clear()
    var cam_tr = TimelineTrack(10, TRACK_CAMERA_CUT, "DirectorCuts")
    var ckf = TimelineKeyframe(Float32(1.25))
    ckf.label = "HeroClose"
    ckf.blend_sec = Float32(0.45)
    ckf.blend_curve = 2
    ckf.priority = 5
    ckf.target_vcam_id = 7
    cam_tr.keyframes.append(ckf^)
    tl.tracks.append(cam_tr^)
    var flseq_s = tl.to_flseq_json()
    var tl2 = TimelinePanelState()
    assert_true(tl2.load_flseq_json(flseq_s), "#096: TimelinePanelState.load_flseq_json must parse camera-cut metadata")
    var found_cam_kf = False
    for ti in range(len(tl2.tracks)):
        if tl2.tracks[ti].kind == TRACK_CAMERA_CUT and len(tl2.tracks[ti].keyframes) >= 1:
            ref rkf = tl2.tracks[ti].keyframes[0]
            assert_true(abs(rkf.blend_sec - Float32(0.45)) < Float32(0.02))
            assert_equal(rkf.blend_curve, 2)
            assert_equal(rkf.priority, 5)
            assert_equal(rkf.target_vcam_id, 7)
            found_cam_kf = True
    assert_true(found_cam_kf, "#096: camera-cut track keyframe fields must round-trip in .flseq JSON")

    var m_path = ws_d + "/v17g_ledge.motion.json"
    var m_json_bytes = _v17g_str_bytes(
        '{"version":1,"model":"hero.glb","first":"jump","second":"grab","contact":"hand_r",'
        + '"markers":["hand_r"],"support":"","overlap":0.25,"scale":1.0,"start":[0,0,-1],"ledge":[0,2,0],'
        + '"yaw":0,"cameraStart":[2,2,-3],"cameraEnd":[2,2.5,-1],"cameraAim":[0,1.5,0],"cue":0.5,"sound":""}\n'
    )
    assert_true(write_bytes(m_path, m_json_bytes))
    var m_seq = MotionSequence(m_path)
    var m_model = _v17g_make_motion_model(Float32(1.0), Float32(0.8))
    var out_skel = SkeletonInstance(2)
    var wall = Placement(Vec3(0.0, 0.0, 0.0))
    tl2.bind_motion_sequence(m_seq, source_path=m_path)
    var ev1 = tl2.evaluate_cached_motion_player(m_model, UInt64(42), wall, Float32(0.0), Float32(0.1), out_skel, True, True)
    assert_true(ev1[0], "#102: first cached MotionPlayer scrub must succeed")
    var y1 = out_skel.pose.t[0].y
    var ev2 = tl2.evaluate_cached_motion_player(m_model, UInt64(42), wall, Float32(0.1), Float32(0.5), out_skel, True, True)
    assert_true(ev2[0])
    var ev3 = tl2.evaluate_cached_motion_player(m_model, UInt64(42), wall, Float32(0.5), Float32(1.1), out_skel, True, True)
    assert_true(ev3[0])
    var y3 = out_skel.pose.t[0].y
    assert_equal(tl2.cached_motion_player_builds, 1, "#102: MotionPlayer must be built once and cached across scrubs")
    assert_true(abs(y3 - y1) > Float32(0.05), "#102: SkeletonInstance pose must be updated directly on scrub")
    assert_true(tl2.pin_motion_contact_at_current_frame(m_model, UInt64(42), wall, 0))
    assert_true(tl2.motion_contact_gizmo.pin_active, "#102: contact pin gizmo state must reflect pinned marker")

    # 6. #103: CodeDrawer LSP Go-To-Definition (Location + LocationLink)
    var f_caller = ws_d + "/lsp_caller.mojo"
    var f_target = ws_d + "/lsp_target.mojo"
    var b_caller = _v17g_str_bytes("def main():\n    foo_helper()\n")
    var b_target = _v17g_str_bytes("# header\n\ndef foo_helper():\n    pass\n")
    assert_true(write_bytes(f_caller, b_caller))
    assert_true(write_bytes(f_target, b_target))
    var cd = CodeDrawer()
    assert_true(cd.open_file(f_caller, 2) >= 0)
    assert_true(cd.set_cursor(1, 5))
    var def_rid = cd.lsp_request_definition()
    assert_true(def_rid > 0 and len(cd.lsp.outbound_queue) >= 1, "#103: lsp_request_definition must enqueue request")
    var loc_reply = lsp_frame_jsonrpc(
        '{"jsonrpc":"2.0","id":'
        + String(def_rid)
        + ',"result":{"uri":"file://'
        + f_target
        + '","range":{"start":{"line":2,"character":4},"end":{"line":2,"character":14}}}}'
    )
    assert_true(cd.lsp_feed_bytes(_v17g_str_bytes(loc_reply)) >= 1)
    assert_equal(cd.tabs[cd.active_tab].path, f_target, "#103: Location reply must jump to target file")
    assert_equal(cd.tabs[cd.active_tab].cursor_line, 2)
    assert_equal(cd.tabs[cd.active_tab].cursor_col, 4)

    var def_rid2 = cd.lsp_request_definition()
    var link_reply = lsp_frame_jsonrpc(
        '{"jsonrpc":"2.0","id":'
        + String(def_rid2)
        + ',"result":[{"targetUri":"file://'
        + f_caller
        + '","targetSelectionRange":{"start":{"line":1,"character":2},"end":{"line":1,"character":12}}}]}'
    )
    assert_true(cd.lsp_feed_bytes(_v17g_str_bytes(link_reply)) >= 1)
    assert_equal(cd.tabs[cd.active_tab].path, f_caller, "#103: LocationLink reply must jump back to caller file")
    assert_equal(cd.tabs[cd.active_tab].cursor_line, 1)
    assert_equal(cd.tabs[cd.active_tab].cursor_col, 2)

    # 7. #105: Safe HTML escaping/script-safe JSON + single-pass mp4v render_product_reel
    var xss_html = export_reel_preview_html(
        'Hero"><script>alert(1)</script>',
        '{"note":"a</script><script>x"}',
    )
    assert_true(xss_html.find("<script>alert(1)</script>").or_else(-1) < 0, "#105: HTML title/h2 must escape XSS tags")
    assert_true(xss_html.find("&lt;script&gt;alert(1)&lt;/script&gt;").or_else(-1) >= 0)
    assert_true(xss_html.find("</script><script>x").or_else(-1) < 0, "#105: beats_json must escape </script> breakouts")
    assert_true(xss_html.find("\\u003c/script\\u003e").or_else(-1) >= 0)

    var mp4v_rel = "v17g_single_pass_mp4v.mp4"
    var mp4v_out = ws_d + "/" + mp4v_rel
    _ = remove_file(mp4v_out)
    var r_mp4v = srv_d.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":110,"method":"tools/call","params":{"name":"studio.render_product_reel","arguments":{"scene_path":"live","width":32,"height":24,"frames":4,"fps":12,"codec":"mp4v","mp4_with_audio":false,"mp4_out":"'
        + mp4v_rel
        + '"}}}',
        st_d,
        assets_d,
        pool_d,
    )
    assert_true(r_mp4v.find('"isError":false').or_else(-1) >= 0, "#105: single-pass mp4v studio.render_product_reel failed: " + r_mp4v)
    assert_true(file_size(mp4v_out) > 100, "#105: single-pass mp4v output MP4 must be non-empty")
    var mp4v_hdr = read_bytes(mp4v_out)
    assert_true(
        len(mp4v_hdr) > 8
        and mp4v_hdr[4] == UInt8(ord("f"))
        and mp4v_hdr[5] == UInt8(ord("t"))
        and mp4v_hdr[6] == UInt8(ord("y"))
        and mp4v_hdr[7] == UInt8(ord("p")),
        "#105: single-pass mp4v output must start with valid MP4 ftyp box",
    )
    _ = remove_file(mp4v_out)
    _ = remove_file(m_path)
    _ = remove_file(f_caller)
    _ = remove_file(f_target)


def test_v18g_html_scrubber_webgpu_provenance_blend_curve_hot_reload() raises:
    # 1. #105: Shared flint.studio.html_escape + per-frame beat telemetry + interactive Canvas2D reel scrubber
    assert_equal(html_escape('<a href="x">&\'y\'</a>'), "&lt;a href=&quot;x&quot;&gt;&amp;&#39;y&#39;&lt;/a&gt;")
    var sj = script_safe_json('{"s":"</script><!--&"}')
    assert_true(sj.find("</script>").or_else(-1) < 0 and sj.find("\\u003c/script\\u003e").or_else(-1) >= 0 and sj.find("\\u0026").or_else(-1) >= 0)
    var reel_src = _v17g_bytes_str(read_bytes("src/flint/studio/render_reel.mojo"))
    var exp_src = _v17g_bytes_str(read_bytes("src/flint/studio/explainer_html.mojo"))
    assert_true(
        reel_src.find("from flint.studio.html_escape import").or_else(-1) >= 0
        and reel_src.find("def _html_escape(").or_else(-1) < 0
        and reel_src.find("def _script_safe_json(").or_else(-1) < 0,
        "#105: render_reel.mojo must use shared flint.studio.html_escape without local duplicates",
    )
    assert_true(
        exp_src.find("from flint.studio.html_escape import").or_else(-1) >= 0
        and exp_src.find("def _html_escape(").or_else(-1) < 0
        and exp_src.find("def _script_safe_json(").or_else(-1) < 0,
        "#105: explainer_html.mojo must use shared flint.studio.html_escape without local duplicates",
    )

    var ws_r = "/tmp/flint_v18g_reel"
    _ = make_dirs(ws_r)
    var r_mp4 = ws_r + "/demo.mp4"
    var r_gif = ws_r + "/demo.gif"
    var r_tl = ws_r + "/demo_tl.png"
    var r_html = ws_r + "/demo.html"
    var r_beats = ws_r + "/demo_beats.json"
    _ = remove_file(r_mp4)
    _ = remove_file(r_gif)
    _ = remove_file(r_tl)
    _ = remove_file(r_html)
    _ = remove_file(r_beats)
    var t_mesh = torus(Float32(0.8), Float32(0.28), 12, 8, True)
    var rres = render_product_reel(
        t_mesh,
        ReelConfig("v18g_scrubber", 64, 48, 12, 8, Float32(0.15)),
        gif_out=r_gif,
        html_out=r_html,
        beats_out=r_beats,
        timeline_png_out=r_tl,
        mp4_out=r_mp4,
        mp4_with_audio=False,
    )
    assert_true(rres.ok and rres.wrote_mp4 and rres.wrote_gif and rres.wrote_timeline_png and rres.wrote_html)
    assert_true(
        rres.beats_json.find('"motion_energy":[').or_else(-1) >= 0
        and rres.beats_json.find('"brightness":[').or_else(-1) >= 0
        and rres.beats_json.find('"colorfulness":[').or_else(-1) >= 0,
        "#105: reel_beats_to_json must serialize per-frame motion_energy, brightness, and colorfulness arrays",
    )
    var html_disk = _v17g_bytes_str(read_bytes(r_html))
    assert_true(
        html_disk.find("<canvas id='scrubber'").or_else(-1) >= 0
        and html_disk.find("<video id='reel-video'").or_else(-1) >= 0
        and html_disk.find("src='demo.mp4'").or_else(-1) >= 0
        and html_disk.find("<img id='reel-gif' src='demo.gif'").or_else(-1) >= 0
        and html_disk.find("<img id='reel-timeline-img' src='demo_tl.png'").or_else(-1) >= 0
        and html_disk.find("shot-markers").or_else(-1) >= 0
        and html_disk.find("window.__reelScrubber").or_else(-1) >= 0,
        "#105: export_reel_preview_html must render interactive Canvas2D scrubber synced to video/gif/timeline & shots",
    )
    var xss_media_html = export_reel_preview_html(
        'Reel"><svg/onload=1>',
        rres.beats_json,
        mp4_path="a'onerror='alert(1).mp4",
        gif_path='b"onload="x.gif',
        timeline_png_path="<img/src=x>.png",
    )
    assert_true(xss_media_html.find("<svg/onload=1>").or_else(-1) < 0 and xss_media_html.find("onerror='alert(1)").or_else(-1) < 0)
    _ = remove_file(r_mp4)
    _ = remove_file(r_gif)
    _ = remove_file(r_tl)
    _ = remove_file(r_html)
    _ = remove_file(r_beats)

    # 2. #089 & #090: Fail-closed WebGPU critic provenance & dead heavy import purge
    var ws_w = "/tmp/flint_v18g_webgpu_prov"
    _ = make_dirs(ws_w + "/.flint")
    _ = remove_file(ws_w + "/.flint/web_preview.png")
    _ = remove_file(ws_w + "/.flint/web_preview.meta")
    _ = remove_file(ws_w + "/.flint/web_preview.hash")
    _ = remove_file(ws_w + "/untagged_web.png")
    _ = remove_file(ws_w + "/untagged_web.meta")
    var st_w = FlintStudioState(headless=True, project_root=ws_w)
    var box_e = st_w.spawn_entity("ProvBox", Vec3(0.0, 0.5, 0.0))
    var srv_w = McpServerV2(workspace_root=ws_w)
    srv_w.initialized = True
    var assets_w = AssetServer()
    var pool_w = JobPool()

    # 2a. Raw caller-supplied web_parity_flip=0.0 WITHOUT verified WebGPU capture must NEVER self-certify GREEN!
    var r_spoof = srv_w.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":180,"method":"tools/call","params":{"name":"studio.ratchet_verify","arguments":{"auto_rollback":false,"web_parity_flip":0.0}}}',
        st_w,
        assets_w,
        pool_w,
    )
    assert_true(r_spoof.find('"isError":false').or_else(-1) >= 0, r_spoof)
    assert_true(
        r_spoof.find('\\"webgpu_preview_validated\\":false').or_else(-1) >= 0 or r_spoof.find('"webgpu_preview_validated":false').or_else(-1) >= 0,
        "#089/#090: raw caller web_parity_flip must not validate WebGPU provenance: " + r_spoof,
    )
    var ac_spoof = st_w.app.resources.get_ptr[AgentCritic]()
    assert_true(
        Bool(ac_spoof) and ac_spoof.value()[unsafe_offset=0].last_verdict.web_status != GATE_STATUS_GREEN,
        "#089/#090: caller web_parity_flip without .flint/web_preview.meta(source=webgpu) must NOT certify GATE_STATUS_GREEN",
    )

    # 2b. StudioCriticRunner.prepare with caller_has_web_parity=True and no WebGPU meta fails closed
    var prep_spoof = StudioCriticRunner.prepare(
        st_w,
        workspace_root=ws_w,
        caller_has_web_parity=True,
        caller_web_parity_flip=Float64(0.0),
    )
    assert_false(prep_spoof.webgpu_preview_validated, "#089: StudioCriticRunner.prepare must reject spoofed caller web_parity_flip")
    assert_false(prep_spoof.metrics.has_web_parity)

    # 2c. Explicit web_capture_path WITHOUT .meta sidecar must fail closed (unverified -> AMBER, never GREEN)
    var fake_px = List[UInt32](length=32 * 24, fill=UInt32(0xFF446688))
    var fake_png_bytes = encode_png(fake_px, 32, 24, "untagged", alpha=False)
    _ = write_bytes(ws_w + "/untagged_web.png", fake_png_bytes)
    var r_untagged = srv_w.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":181,"method":"tools/call","params":{"name":"studio.ratchet_verify","arguments":{"auto_rollback":false,"web_capture_path":"untagged_web.png","web_parity_flip":0.0}}}',
        st_w,
        assets_w,
        pool_w,
    )
    assert_true(
        r_untagged.find('\\"webgpu_preview_validated\\":false').or_else(-1) >= 0 or r_untagged.find('"webgpu_preview_validated":false').or_else(-1) >= 0,
        "#089/#090: untagged web_capture_path must fail closed: " + r_untagged,
    )
    var ac_untag = st_w.app.resources.get_ptr[AgentCritic]()
    assert_true(Bool(ac_untag) and ac_untag.value()[unsafe_offset=0].last_verdict.web_status == GATE_STATUS_AMBER)

    # 2d. Real WebGPU capture -> mutate scene -> stale hash MUST block studio.publish_web(require_webgpu_preview=true)
    assert_true(st_w.record_webgpu_preview_capture(fake_px, 32, 24, ws_w))
    _ = st_w.set_entity_transform(box_e, Vec3(4.0, 1.5, -2.0), Quat(), Vec3(1.0, 1.0, 1.0))
    var r_pub_stale = srv_w.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":182,"method":"tools/call","params":{"name":"studio.publish_web","arguments":{"target":"web","title":"StaleWeb","output_dir":"dist_v18g","execute":false,"require_webgpu_preview":true}}}',
        st_w,
        assets_w,
        pool_w,
    )
    assert_true(r_pub_stale.find('"isError":true').or_else(-1) >= 0, "#089/#090: stale WebGPU state_hash must block studio.publish_web: " + r_pub_stale)
    # Refresh WebGPU capture for current scene state -> studio.publish_web succeeds!
    assert_true(st_w.record_webgpu_preview_capture(fake_px, 32, 24, ws_w))
    var r_pub_fresh = srv_w.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":183,"method":"tools/call","params":{"name":"studio.publish_web","arguments":{"target":"web","title":"FreshWeb","output_dir":"dist_v18g","execute":false,"require_webgpu_preview":true}}}',
        st_w,
        assets_w,
        pool_w,
    )
    assert_true(
        r_pub_fresh.find('"isError":false').or_else(-1) >= 0
        and (r_pub_fresh.find('\\"webgpu_preview_validated\\":true').or_else(-1) >= 0 or r_pub_fresh.find('"webgpu_preview_validated":true').or_else(-1) >= 0),
        "#089/#090: fresh verified WebGPU capture must unlock studio.publish_web: " + r_pub_fresh,
    )
    _ = remove_file(ws_w + "/.flint/web_preview.png")
    _ = remove_file(ws_w + "/.flint/web_preview.meta")
    _ = remove_file(ws_w + "/.flint/web_preview.hash")
    _ = remove_file(ws_w + "/untagged_web.png")

    # 2e. Dead heavy imports purged from studio_mcp_handlers.mojo
    var h_src = _v17g_bytes_str(read_bytes("src/flint/studio/studio_mcp_handlers.mojo"))
    assert_true(
        h_src.find("from flint.procedural.sdf import").or_else(-1) < 0
        and h_src.find("from flint.ml.diff_material import").or_else(-1) < 0
        and h_src.find("from flint.studio.render_reel import").or_else(-1) < 0
        and h_src.find("from flint.render.material_graph import").or_else(-1) < 0
        and h_src.find("from flint.render.render_world import").or_else(-1) < 0,
        "#089/#090: dead heavy imports must be purged from studio_mcp_handlers.mojo",
    )

    # 3. #096: TimelineKeyframe.blend_curve clamp includes CAM_BLEND_CUBIC_IN_OUT = 5 (0..5) + .flseq roundtrip
    var kf5 = TimelineKeyframe(time_sec=Float32(1.0), blend_sec=Float32(0.5), blend_curve=5)
    assert_equal(kf5.blend_curve, 5, "#096: TimelineKeyframe must preserve CAM_BLEND_CUBIC_IN_OUT = 5")
    var kf_hi = TimelineKeyframe(time_sec=Float32(1.0), blend_curve=99)
    assert_equal(kf_hi.blend_curve, 5, "#096: TimelineKeyframe.blend_curve must clamp upper bound to 5")
    var kf_lo = TimelineKeyframe(time_sec=Float32(1.0), blend_curve=-3)
    assert_equal(kf_lo.blend_curve, 0, "#096: TimelineKeyframe.blend_curve must clamp lower bound to 0")
    var tl_bc = TimelinePanelState()
    tl_bc.tracks.clear()
    var cam_tr = TimelineTrack(18, TRACK_CAMERA_CUT, "CamCubic")
    cam_tr.add_keyframe_sorted(kf5^)
    tl_bc.tracks.append(cam_tr^)
    var bc_json = tl_bc.to_flseq_json()
    var tl_bc2 = TimelinePanelState()
    assert_true(tl_bc2.load_flseq_json(bc_json), "#096: load_flseq_json must roundtrip blend_curve=5")
    assert_equal(tl_bc2.tracks[0].keyframes[0].blend_curve, 5)
    var tl_bc3 = TimelinePanelState()
    assert_true(
        tl_bc3.load_flseq_json(
            '{"name":"StrCurve","duration":2.0,"tracks":[{"name":"C","kind":0,"keyframes":[{"t":0.0,"v":[0,1,2,0,0,0],"fov":50.0,"blend_sec":0.3,"blend_curve":"cubic_in_out"}]}]}'
        )
    )
    assert_equal(tl_bc3.tracks[0].keyframes[0].blend_curve, 5, "#096: string cubic_in_out must parse to 5")

    # 4. #025 & #100: Unified Hot-Reload Host via create_game_hot_reload_host & resolve_effective_plugin_pubkey + studio_app < 13,800 LOC
    var ws_hr = "/tmp/flint_v18g_hot_reload_toml"
    _ = make_dirs(ws_hr)
    var test_pub = String("0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef")
    var toml_bytes = _v17g_str_bytes('[hot_reload]\npubkey = "' + test_pub + '"\n')
    _ = write_bytes(ws_hr + "/flint.toml", toml_bytes)
    var st_hr = FlintStudioState(headless=True, project_root=ws_hr)
    var pol_res = st_hr.app.resources.get_ptr[HotReloadTrustPolicyResource]()
    assert_true(Bool(pol_res), "#025: FlintStudioState must install HotReloadTrustPolicyResource on self.app.resources")
    assert_true(st_hr.hot_reload_host.trust_policy.require_signature, "#025: [hot_reload] pubkey in flint.toml must enable require_signature")
    assert_equal(
        st_hr.hot_reload_host.trust_policy.ed25519_public_key_hex,
        test_pub,
        "#025: Studio HotReloadHost must resolve [hot_reload] pubkey via resolve_effective_plugin_pubkey & create_game_hot_reload_host",
    )
    _ = remove_file(ws_hr + "/flint.toml")

    var app_src = _v17g_bytes_str(read_bytes("src/flint/studio/studio_app.mojo"))
    var app_loc = len(app_src.split("\n"))
    assert_true(app_loc < 13800, "#100: studio_app.mojo must stay strictly < 13,800 LOC, got " + String(app_loc))


def test_v19g_multipeer_coop_catchup_provenance_trust_and_loc() raises:
    # 1. #101: MTU-chunked (<= 1100 B payload) catch-up bundle codec + out-of-order CoopSnapshotReassembly
    var b_enc = StudioCoopBridge(UInt16(1))
    b_enc.coop_to_entity[UInt64(101)] = UInt64(1001)
    b_enc.coop_to_entity[UInt64(202)] = UInt64(2002)
    var fake_flscnb = List[UInt8](capacity=2600)
    for i in range(2600):
        fake_flscnb.append(UInt8((i * 37 + 13) & 0xFF))
    var bundle = encode_coop_catchup_bundle(UInt64(7), fake_flscnb, b_enc)
    var chunks = encode_coop_snapshot_chunks(UInt64(7), UInt32(99), bundle)
    assert_true(len(chunks) >= 3, "#101: 2600 B snapshot bundle must split into >= 3 MTU chunks")
    var reasm = CoopSnapshotReassembly()
    var assembled = List[UInt8]()
    var completed = False
    # Deliver chunks in reverse order + duplicate chunk 0 to verify out-of-order & dedup reassembly
    for ri in range(len(chunks) - 1, -1, -1):
        var dec = decode_coop_snapshot_chunk(chunks[ri])
        assert_true(dec[0])
        assert_true(len(dec[6]) <= COOP_SNAPSHOT_MAX_PAYLOAD_BYTES, "#101: chunk payload must be <= 1100 B")
        var r = reasm.push_chunk(dec[1], dec[2], dec[3], dec[4], dec[5], dec[6])
        if ri > 0:
            assert_false(r[0])
        else:
            assert_true(r[0])
            completed = True
            assembled = r[1].copy()
    assert_true(completed)
    var dec_b = decode_coop_catchup_bundle(assembled)
    assert_true(dec_b[0])
    assert_equal(dec_b[1], UInt64(7))
    assert_equal(len(dec_b[2]), 2600)
    assert_equal(len(dec_b[3]), 2)
    assert_equal(chunks[0][4], COOP_MSG_SNAPSHOT_CHUNK)
    # Direct COOP_MSG_OPLOG_TAIL codec roundtrip check
    var empty_tail = encode_coop_oplog_tail_chunks(UInt64(7), b_enc.oplog.log)
    assert_equal(len(empty_tail), 0)
    assert_true(COOP_MSG_OPLOG_TAIL != COOP_MSG_SNAPSHOT_CHUNK)
    var bad_tail = decode_coop_oplog_tail_chunk(chunks[0])
    assert_false(bad_tail[0])

    # 2. #101: Live 3-peer Noise-PFS UDP multi-peer co-op + late-join catch-up + reconnect catch-up!
    var host = FlintStudioState(headless=True)
    var peer_b = FlintStudioState(headless=True)
    var peer_c = FlintStudioState(headless=True)
    host.coop_bridge = StudioCoopBridge(UInt16(1))
    peer_b.coop_bridge = StudioCoopBridge(UInt16(2))
    peer_c.coop_bridge = StudioCoopBridge(UInt16(3))

    var e_tower = host.spawn_entity("WatchTower", Vec3(2.0, 1.0, -3.0))
    var e_lamp = host.spawn_entity("HarborLamp", Vec3(-1.5, 2.5, 1.0))
    assert_true(host.broadcast_meta_rename_coop(e_lamp, "HarborLamp", "BeaconLamp"))
    host.set_coop_authoritative_host(True)
    assert_true(host.start_coop_udp(0, loopback_only=True))
    assert_true(peer_b.start_coop_udp(0, loopback_only=True))
    assert_true(peer_c.start_coop_udp(0, loopback_only=True))
    var host_port = host.coop_transport.local_port
    assert_true(host_port > 0)

    # Peer B joins late over real loopback Noise-PFS UDP
    peer_b.connect_coop_peer_ipv4(127, 0, 0, 1, host_port)
    for _ in range(40):
        host.ui_time_sec += Float32(0.02)
        peer_b.ui_time_sec += Float32(0.02)
        _ = peer_b.pump_coop_transport(Float32(0.02))
        _ = host.pump_coop_transport(Float32(0.02))
        if peer_b.coop_transport.snapshots_received >= 1 and peer_b.live_entity_count() >= 2:
            break
    assert_true(
        host.coop_transport.snapshots_sent >= 1 and peer_b.coop_transport.snapshots_received >= 1,
        "#101: host must stream authoritative snapshot to late-joining Peer B",
    )
    assert_true(peer_b.coop_transport.snapshot_chunks_received >= 1)
    assert_true(peer_b.coop_transport.oplog_tail_chunks_received >= 1)
    var found_tower_b = False
    var found_beacon_b = False
    for i in range(len(peer_b.entities)):
        if peer_b.entities[i].alive:
            if peer_b.entities[i].name == "WatchTower":
                found_tower_b = True
            elif peer_b.entities[i].name == "BeaconLamp":
                found_beacon_b = True
    assert_true(found_tower_b and found_beacon_b, "#101: late-joining Peer B must receive authoritative .flscnb entities + oplog tail")
    assert_true(len(peer_b.coop_bridge.coop_to_entity) >= 2, "#101: Peer B must restore coop_to_entity ID map")

    # Peer C joins as a second concurrent peer (verifying multi-peer channels on Host A!)
    peer_c.connect_coop_peer_ipv4(127, 0, 0, 1, host_port)
    for _ in range(40):
        host.ui_time_sec += Float32(0.02)
        peer_b.ui_time_sec += Float32(0.02)
        peer_c.ui_time_sec += Float32(0.02)
        _ = peer_c.pump_coop_transport(Float32(0.02))
        _ = host.pump_coop_transport(Float32(0.02))
        _ = peer_b.pump_coop_transport(Float32(0.02))
        if peer_c.coop_transport.snapshots_received >= 1 and peer_c.live_entity_count() >= 2:
            break
    assert_true(host.coop_transport.authenticated_peer_count() >= 2, "#101: Host must maintain >= 2 concurrent Noise-PFS peer channels")
    assert_true(len(host.coop_transport.peers) >= 2, "#101: Host peers list must hold >= 2 CoopPeerChannels")
    assert_true(peer_c.coop_transport.snapshots_received >= 1 and peer_c.live_entity_count() >= 2, "#101: Peer C must also receive late-join catch-up")

    # Reconnect / epoch catch-up: Host spawns a new entity (bumping scene_version) + Peer B reconnects
    _ = host.spawn_entity("ReconnectArch", Vec3(5.0, 0.0, 0.0))
    host.refresh_coop_authoritative_snapshot()
    var prev_b_snaps = peer_b.coop_transport.snapshots_received
    for pi in range(len(host.coop_transport.peers)):
        host.coop_transport.mark_peer_reconnect(pi)
    for _ in range(30):
        host.ui_time_sec += Float32(0.02)
        peer_b.ui_time_sec += Float32(0.02)
        _ = host.pump_coop_transport(Float32(0.02))
        _ = peer_b.pump_coop_transport(Float32(0.02))
        if peer_b.coop_transport.snapshots_received > prev_b_snaps:
            break
    assert_true(peer_b.coop_transport.snapshots_received > prev_b_snaps, "#101: reconnect when synced_epoch < authoritative_epoch must re-stream snapshot")
    var found_arch_b = False
    for i in range(len(peer_b.entities)):
        if peer_b.entities[i].alive and peer_b.entities[i].name == "ReconnectArch":
            found_arch_b = True
    assert_true(found_arch_b, "#101: reconnected Peer B must apply new authoritative entity")
    _ = e_tower
    host.coop_transport.close()
    peer_b.coop_transport.close()
    peer_c.coop_transport.close()

    # 3. #089 & #090: In-band web_preview_source through run_live_critic_check -> finalized DirectorArtifact
    var ws_prov = "/tmp/flint_v19g_live_prov"
    _ = make_dirs(ws_prov + "/.flint")
    _ = remove_file(ws_prov + "/.flint/web_preview.png")
    _ = remove_file(ws_prov + "/.flint/web_preview.meta")
    _ = remove_file(ws_prov + "/.flint/web_preview.hash")
    var st_prov = FlintStudioState(headless=True, project_root=ws_prov)
    _ = st_prov.spawn_entity("ProvCrate", Vec3(0.0, 0.5, 0.0))
    var dg = DirectorGraph.brief_to_playable("v19g live critic", workspace_trusted=True)
    assert_true(dg.begin_stage(DIRECTOR_STAGE_LAYOUT, checkpoint_tx_id=UInt64(99), checkpoint_step_id=0)[0])
    st_prov.app.insert_resource(dg^)
    _ = st_prov.run_live_critic_check(auto_rollback=False)
    var dg_after = st_prov.app.resources.get_ptr[DirectorGraph]()
    assert_true(Bool(dg_after) and len(dg_after.value()[unsafe_offset=0].artifacts) >= 1)
    ref art0 = dg_after.value()[unsafe_offset=0].artifacts[0]
    assert_equal(art0.web_preview_source, "software_fallback", "#089/#090: DirectorArtifact must record in-band web_preview_source")
    assert_true(
        art0.to_json().find('"web_parity":"amber"').or_else(-1) >= 0 and art0.to_json().find('"web_preview_source":"software_fallback"').or_else(-1) >= 0,
        "#089/#090: DirectorArtifact must NEVER serialize pre-finalized provenance: " + art0.to_json(),
    )
    _ = remove_file(ws_prov + "/.flint/web_preview.png")
    _ = remove_file(ws_prov + "/.flint/web_preview.meta")
    _ = remove_file(ws_prov + "/.flint/web_preview.hash")

    # 4. #025: configure_hot_reload_trust_policy scoped to add_standard_plugin_roots (never bare root or ".")
    var ws_trust = "/tmp/flint_v19g_trust_scope"
    _ = make_dirs(ws_trust)
    var st_tr = FlintStudioState(headless=True, project_root=ws_trust)
    ref troots = st_tr.hot_reload_host.trust_policy.trusted_roots
    var has_build_sub = False
    var has_plugins_sub = False
    var has_bare_root = False
    for ri in range(len(troots)):
        if troots[ri] == ws_trust + "/build":
            has_build_sub = True
        if troots[ri] == ws_trust + "/plugins":
            has_plugins_sub = True
        if troots[ri] == ws_trust or troots[ri] == ".":
            has_bare_root = True
    assert_true(has_build_sub and has_plugins_sub, "#025: configure_hot_reload_trust_policy must register standard plugin subdirs")
    assert_false(has_bare_root, "#025: configure_hot_reload_trust_policy must NOT trust bare workspace root or '.'")

    # 5. #085 & #100: Exact srgb_u8_to_linear + studio_app.mojo < 13,800 LOC
    var p_mid = List[UInt32]()
    p_mid.append(UInt32(0xFF4080C0))
    var lin_mid = FlintStudioState._argb_to_linear_hdr_rgb(p_mid)
    assert_true(abs(lin_mid[0] - srgb_u8_to_linear(0x40)) < Float32(1e-5))
    assert_true(abs(lin_mid[1] - srgb_u8_to_linear(0x80)) < Float32(1e-5))
    assert_true(abs(lin_mid[2] - srgb_u8_to_linear(0xC0)) < Float32(1e-5))
    var app_src = _v17g_bytes_str(read_bytes("src/flint/studio/studio_app.mojo"))
    var app_loc = len(app_src.split("\n"))
    assert_true(app_loc < 13800, "#100: studio_app.mojo must stay strictly < 13,800 LOC, got " + String(app_loc))


def test_v20g_audio_flmix_ab_textarea_memory_flush_and_kimodo_menu() raises:
    """V20-G verification:
      1. #063: Non-destructive step-mute mask preserves Tidal `*4` / `[...]` / Euclidean syntax.
      2. #063: A/B Mix Snapshot recall + `.flmix` save/load + Mixer tab toolbar actions.
      3. #063: Multiline `UiContext.text_area` (Enter newline, Up/Down line navigation, cursor).
      4. #090: Passing-turn `advance_turn_ttl(1)` flushes `age_turns` to disk across restarts.
      5. #054: Interactive `SceneMenu` Kimodo frames/seed steppers forwarded into `run_kimodo_generation`.
    """
    # 1. #063: Non-destructive Tidal step mute preserves combinator syntax
    var ad = AudioDeckPanelState()
    var tidal = 'd1 $ s "bd [sn cp] hh*4 bd(3,8)" # gain 0.85\nd2 $ s "pad*2" # n "0 3 7 10"'
    var ev = ad.eval_and_analyze_cycles(tidal, bpm=Float32(124.0), duration_sec=Float32(0.1))
    assert_true(ev[0])
    assert_true(ad.toggle_step(0, 0))
    assert_equal(ad.cycles_code, tidal, "#063: toggle_step must NEVER flatten hh*4 / [sn cp] / bd(3,8)")
    assert_true(ad.step_grid.is_step_muted(0, 0))
    assert_false(ad.step_grid.is_step_active(0, 0))
    assert_true(ad.toggle_step(0, 0))
    assert_false(ad.step_grid.is_step_muted(0, 0))

    # 2. #063: A/B Snapshot recall + .flmix persistence roundtrip
    ad.bpm = Float32(118.0)
    ad.bus_gains[BUS_MUSIC] = Float32(0.82)
    ad.wind = Float32(0.25)
    ad.room_rt60_sec = Float32(1.10)
    ad.capture_snapshot_a()
    assert_equal(ad.active_snapshot, 1)

    ad.bpm = Float32(142.0)
    ad.bus_gains[BUS_MUSIC] = Float32(0.45)
    ad.bus_gains[BUS_SFX] = Float32(1.25)
    ad.wind = Float32(0.80)
    ad.room_rt60_sec = Float32(2.60)
    ad.capture_snapshot_b()
    assert_equal(ad.active_snapshot, 2)

    assert_true(ad.recall_snapshot_a())
    assert_equal(ad.active_snapshot, 1)
    assert_true(abs(ad.bpm - Float32(118.0)) < Float32(0.01))
    assert_true(abs(ad.bus_gains[BUS_MUSIC] - Float32(0.82)) < Float32(0.01))

    assert_true(ad.toggle_ab_snapshot())
    assert_equal(ad.active_snapshot, 2)
    assert_true(abs(ad.bpm - Float32(142.0)) < Float32(0.01))
    assert_true(abs(ad.wind - Float32(0.80)) < Float32(0.01))

    var flmix_p = "/tmp/flint_v20g_deck_test.flmix"
    assert_true(ad.save_flmix(flmix_p))
    var ad2 = AudioDeckPanelState()
    assert_true(ad2.load_flmix(flmix_p))
    assert_equal(ad2.cycles_code, tidal)
    assert_true(abs(ad2.bpm - Float32(142.0)) < Float32(0.01))
    assert_true(abs(ad2.bus_gains[BUS_SFX] - Float32(1.25)) < Float32(0.01))
    assert_true(abs(ad2.room_rt60_sec - Float32(2.60)) < Float32(0.01))
    _ = remove_file(flmix_p)

    # 3. #063: Multiline UiContext.text_area (Enter newline, Up/Down navigation, cursor rendering)
    var ui = UiContext()
    var theme = StudioTheme.flint_obsidian()
    var inp = InputState()
    var ta_text = String('d1 $ s "bd"')
    var ta_wid = ui.widget_id("test_multiline_ta")
    ui.focused_id = ta_wid
    # Frame 1: Move cursor to end and press Enter to insert '\n'
    var st0 = ui._get_state(ta_wid)
    st0.cursor_cp = ta_text.byte_length()
    ui.state_map[ta_wid] = st0
    inp.begin_frame()
    inp.set_key(UI_KEY_ENTER, True)
    ui.begin_frame(inp, 800.0, 600.0, 0.016)
    assert_true(ui.text_area("test_multiline_ta", ta_text, 360.0, 72.0))
    ui.end_frame()
    assert_equal(ta_text, 'd1 $ s "bd"\n')

    # Frame 2: Type second line
    inp.begin_frame()
    inp.set_key(UI_KEY_ENTER, False)
    inp.text_input_utf8 = String('d2 $ s "hh*4"')
    ui.begin_frame(inp, 800.0, 600.0, 0.016)
    assert_true(ui.text_area("test_multiline_ta", ta_text, 360.0, 72.0))
    ui.end_frame()
    assert_equal(ta_text, 'd1 $ s "bd"\nd2 $ s "hh*4"')
    var y_line1 = ui.text_caret_rect.y

    # Frame 3: Press Up arrow -> cursor moves to line 0 (caret y decreases)
    inp.begin_frame()
    inp.set_key(UI_KEY_UP, True)
    ui.begin_frame(inp, 800.0, 600.0, 0.016)
    _ = ui.text_area("test_multiline_ta", ta_text, 360.0, 72.0)
    ui.end_frame()
    var y_line0 = ui.text_caret_rect.y
    assert_true(y_line0 < y_line1, "#063: Up arrow in text_area must move caret up to line 0")

    # Frame 4: Press Down arrow -> cursor returns to line 1
    inp.begin_frame()
    inp.set_key(UI_KEY_UP, False)
    inp.set_key(UI_KEY_DOWN, True)
    ui.begin_frame(inp, 800.0, 600.0, 0.016)
    _ = ui.text_area("test_multiline_ta", ta_text, 360.0, 72.0)
    ui.end_frame()
    assert_true(abs(ui.text_caret_rect.y - y_line1) < Float32(1.0), "#063: Down arrow must move caret back to line 1")

    # Verify draw_audio_deck_panel Tab 1 Save/Load .flmix & A/B buttons emit typed actions
    ad.active_tab = AUDIO_TAB_MIXER
    var deck_rect = RectF(0.0, 0.0, 420.0, 320.0)
    # Click A/B button (x0=8, Set A=42+3, Set B=42+4 -> A/B at x=99..141, y=40..60)
    inp.begin_frame()
    inp.set_key(UI_KEY_DOWN, False)
    inp.move_mouse(115.0, 48.0)
    inp.set_mouse(0, True)
    ui.begin_frame(inp, 800.0, 600.0, 0.016)
    var act_ab = draw_audio_deck_panel(ui, ad, deck_rect, theme)
    ui.end_frame()
    assert_equal(act_ab.kind, AUDIO_ACT_RECALL_SNAPSHOT)

    # Click Save .flmix button (x=147..215, y=40..60)
    inp.begin_frame()
    inp.set_mouse(0, False)
    inp.begin_frame()
    inp.move_mouse(175.0, 48.0)
    inp.set_mouse(0, True)
    ui.begin_frame(inp, 800.0, 600.0, 0.016)
    var act_sv = draw_audio_deck_panel(ui, ad, deck_rect, theme)
    ui.end_frame()
    assert_equal(act_sv.kind, AUDIO_ACT_SAVE_FLMIX)

    # Click Load .flmix button (x=219..287, y=40..60)
    inp.begin_frame()
    inp.set_mouse(0, False)
    inp.begin_frame()
    inp.move_mouse(245.0, 48.0)
    inp.set_mouse(0, True)
    ui.begin_frame(inp, 800.0, 600.0, 0.016)
    var act_ld = draw_audio_deck_panel(ui, ad, deck_rect, theme)
    ui.end_frame()
    assert_equal(act_ld.kind, AUDIO_ACT_LOAD_FLMIX)

    # 4. #090: Passing-turn AgentMemoryStore.advance_turn_ttl(1) must flush age_turns to disk
    var ws_mem = "/tmp/flint_v20g_mem_ttl_flush"
    _ = make_dirs(ws_mem + "/.flint/memory")
    _ = remove_file(ws_mem + "/.flint/memory/decisions.json")
    var st_mem = FlintStudioState(headless=True, project_root=ws_mem)
    st_mem.ensure_memory_loaded()
    var mem_p = st_mem.app.resources.get_ptr_mut[AgentMemoryStore]()
    assert_true(Bool(mem_p))
    _ = mem_p.value()[unsafe_offset=0].upsert_decision(
        key="lighting:v20g_ttl_key",
        value="warm dusk key light",
        category="lighting",
        ttl_turns=5,
        pinned=False,
    )
    assert_true(mem_p.value()[unsafe_offset=0].save_to_disk(ws_mem))
    # Run a passing critic turn (baseline not yet regressed -> passes cleanly)
    var passed = st_mem.run_live_critic_check(auto_rollback=False)
    assert_true(passed, "#090: baseline critic check should pass")
    # Reload from disk into a fresh AgentMemoryStore to verify age_turns persisted across restarts!
    var reloaded = AgentMemoryStore(ws_mem)
    assert_true(reloaded.load_from_disk(ws_mem), "#090: reloaded AgentMemoryStore must read decisions.json")
    var found_aged = False
    for di in range(len(reloaded.decisions)):
        if reloaded.decisions[di].key == "lighting:v20g_ttl_key":
            assert_true(
                reloaded.decisions[di].age_turns >= 1,
                "#090: passing-turn advance_turn_ttl(1) must persist age_turns >= 1 on disk, got "
                + String(reloaded.decisions[di].age_turns),
            )
            found_aged = True
    assert_true(found_aged, "#090: expected TTL decision in reloaded decisions.json")
    _ = remove_file(ws_mem + "/.flint/memory/decisions.json")
    _ = remove_file(ws_mem + "/.flint/memory/style_bible.md")
    _ = remove_file(ws_mem + "/.flint/memory/materials.json")
    _ = remove_file(ws_mem + "/.flint/memory/regressions.json")

    # 5. #054: Interactive SceneMenu Kimodo frames & seed controls plumbed into run_kimodo_generation
    var st_km = FlintStudioState(headless=True)
    assert_equal(st_km.menu.kimodo_frames, 60)
    assert_equal(st_km.menu.kimodo_seed, UInt32(1337))
    assert_equal(st_km.menu.step_kimodo_frames(-15), 45)
    assert_equal(st_km.menu.step_kimodo_frames(-15), 30)
    assert_equal(st_km.menu.step_kimodo_seed(5), UInt32(1342))
    st_km.menu.set_kimodo_params(24, UInt32(4242), "acrobatic leap forward")
    var saw_km_item = False
    var saw_fdec = False
    var saw_snext = False
    for gi in range(len(st_km.menu.bar.groups)):
        for ii in range(len(st_km.menu.bar.groups[gi].items)):
            var cmd = st_km.menu.bar.groups[gi].items[ii].command
            if cmd == scene_menu.KIMODO:
                saw_km_item = st_km.menu.bar.groups[gi].items[ii].title.find("24f, seed 4242").or_else(-1) >= 0
            elif cmd == scene_menu.KIMODO_FRAMES_DEC:
                saw_fdec = True
            elif cmd == scene_menu.KIMODO_SEED_NEXT:
                saw_snext = True
    assert_true(saw_km_item and saw_fdec and saw_snext, "#054: SceneMenu must expose Kimodo frame/seed steppers and live label")
    st_km.menu.kimodo_model_dir = "/tmp/nonexistent_kimodo_v20g"
    st_km.menu.open_kimodo()
    st_km.poll_agent_runtime(Float32(0.016))
    assert_true(len(st_km._kimodo_jobs) >= 1, "#054: poll_agent_runtime must launch Kimodo job from menu")
    if st_km._kimodo_worker:
        st_km._kimodo_worker.value().wait_all(st_km.app.pool)
    _ = st_km.poll_kimodo_generation()
    ref kj = st_km._kimodo_jobs[len(st_km._kimodo_jobs) - 1]
    assert_equal(kj.prompt, "acrobatic leap forward")
    assert_equal(kj.out_frames, 24, "#054: interactive Kimodo menu must forward configurable kimodo_frames")
    assert_equal(kj.seed, UInt32(4242), "#054: interactive Kimodo menu must forward configurable kimodo_seed")


def test_v21g_flmix_browser_mcp_tool_spec_ratchet_schema_and_kimodo_cond() raises:
    """Flint v21-G integration regressions:
      1. #063: Audio Deck `.flmix` named path bar, multi-slot browser (`assets/` + `build/`),
         and live `cycles_code` + `track_step_mute_mask` transition on preset/A-B switch.
      2. #089: Single-source `McpToolSpec` lets read-only Studio 2 inspection tools through
         `MCP_GATE_MUTATING` while gating mutating tools.
      3. #090: `studio.ratchet_verify` `inputSchema` exposes `web_capture_path`,
         `hero_thirds_offset`, `expected_hash`, and `web_parity_flip`.
      4. #054: Configurable `FlintStudioState` `kimodo_steps`, `kimodo_guidance`,
         `kimodo_max_frames`, and `kimodo_conditioner` forwarded into `run_kimodo_generation`.
    """
    # 1. #063: Multi-preset .flmix discovery across assets/ and build/ + Cycles/step-mute transition
    var ws_flmix = "/tmp/flint_v21g_flmix_ws"
    _ = make_dirs(ws_flmix + "/assets/audio")
    _ = make_dirs(ws_flmix + "/build")
    var p_cave = AudioMixPreset("ambient_cave")
    p_cave.cycles_code = String('d1 $ s "pad*2" # gain 0.60')
    p_cave.bpm = Float32(92.0)
    p_cave.step_grid_steps = 8
    p_cave.track_step_mute_mask = [UInt64(0b1010)]
    var cave_path = ws_flmix + "/assets/audio/ambient_cave.flmix"
    assert_true(p_cave.save_to_file(cave_path))

    var p_boss = AudioMixPreset("boss_fight")
    p_boss.cycles_code = String('d1 $ s "bd*4 sn*2 hh*8" # gain 0.90')
    p_boss.bpm = Float32(148.0)
    p_boss.step_grid_steps = 8
    p_boss.track_step_mute_mask = [UInt64(0b0101)]
    var boss_path = ws_flmix + "/build/boss_fight.flmix"
    assert_true(p_boss.save_to_file(boss_path))

    var ad = AudioDeckPanelState()
    var n_found = ad.scan_flmix_presets(ws_flmix)
    assert_true(n_found >= 2, "#063: scan_flmix_presets must discover *.flmix in assets/ and build/")
    var saw_assets = False
    var saw_build = False
    var cave_idx = -1
    var boss_idx = -1
    for i in range(len(ad.preset_paths)):
        if ad.preset_paths[i] == cave_path:
            saw_assets = True
            cave_idx = i
        elif ad.preset_paths[i] == boss_path:
            saw_build = True
            boss_idx = i
    assert_true(saw_assets and saw_build, "#063: preset_paths must include both assets/ and build/ .flmix files")

    # Preset name input derives non-hardcoded target path
    ad.set_preset_name("custom_mix_v21")
    assert_equal(ad.flmix_path, "build/custom_mix_v21.flmix", "#063: set_preset_name must derive custom .flmix path")

    # Live AudioServer + CyclesEngine transition across multi-slot presets
    var srv = AudioServer(sample_rate=48000, quantum_frames=256)
    ad.sync_to_audio_server(srv)
    assert_true(ad.active_stem_id >= 0)
    var prev_transitions = ad.stem_transition_count

    # Even if previous parse failed, loading a valid .flmix restores last_parse_ok and transitions Cycles stem
    ad.last_parse_ok = False
    assert_true(ad.select_preset_slot(cave_idx), "#063: select_preset_slot(cave) must load preset")
    assert_true(ad.last_parse_ok, "#063: valid preset cycles_code must clear prior parse error")
    assert_equal(ad.cycles_code, 'd1 $ s "pad*2" # gain 0.60')
    assert_equal(ad.step_grid.track_step_mute_mask[0], UInt64(0b1010))
    ad.sync_to_audio_server(srv)
    assert_equal(ad.stem_transition_count, prev_transitions + 1, "#063: loading .flmix must transition live Cycles stem")
    assert_equal(ad.last_server_cycles_code, 'd1 $ s "pad*2" # gain 0.60')

    var eng = CyclesEngine(48000)
    assert_true(ad.apply_to_cycles_engine(eng), "#063: apply_to_cycles_engine must load preset program & step mute masks")
    assert_equal(eng.track_step_mute_mask[0], UInt64(0b1010))

    # Switch to second scanned slot -> transitions cycles_code and replaces step_mute_mask
    assert_true(ad.select_preset_slot(boss_idx), "#063: select_preset_slot(boss) must switch preset")
    assert_equal(ad.cycles_code, 'd1 $ s "bd*4 sn*2 hh*8" # gain 0.90')
    assert_equal(ad.step_grid.track_step_mute_mask[0], UInt64(0b0101))
    ad.sync_to_audio_server(srv)
    assert_equal(ad.stem_transition_count, prev_transitions + 2, "#063: switching .flmix slot must fire second Cycles transition")
    assert_true(ad.apply_to_cycles_engine(eng))
    assert_equal(eng.track_step_mute_mask[0], UInt64(0b0101))

    # Verify Tab 1 UI emits AUDIO_ACT_SCAN_FLMIX and slot button click emits AUDIO_ACT_LOAD_FLMIX
    ad.active_tab = AUDIO_TAB_MIXER
    var ui = UiContext()
    var theme = StudioTheme()
    var inp = InputState()
    var deck_rect = RectF(0.0, 0.0, 420.0, 340.0)
    # Click Scan button (x=291..333, y=40..60)
    inp.begin_frame()
    inp.move_mouse(310.0, 48.0)
    inp.set_mouse(0, True)
    ui.begin_frame(inp, 800.0, 600.0, 0.016)
    var act_scan = draw_audio_deck_panel(ui, ad, deck_rect, theme)
    ui.end_frame()
    assert_equal(act_scan.kind, AUDIO_ACT_SCAN_FLMIX, "#063: Scan button must emit AUDIO_ACT_SCAN_FLMIX")

    # Click first scanned preset slot button in Row 3 (y = 40 + 24 + inp_row_h + 4 ~= 92..110)
    var inp_row_h = max(Float32(22.0), ui.theme.row_height + Float32(4.0))
    var slot_click_y = Float32(40.0 + 24.0) + inp_row_h + Float32(4.0 + 9.0)
    inp.begin_frame()
    inp.set_mouse(0, False)
    inp.begin_frame()
    inp.move_mouse(28.0, slot_click_y)
    inp.set_mouse(0, True)
    ui.begin_frame(inp, 800.0, 600.0, 0.016)
    var act_slot = draw_audio_deck_panel(ui, ad, deck_rect, theme)
    ui.end_frame()
    assert_equal(act_slot.kind, AUDIO_ACT_LOAD_FLMIX, "#063: clicking preset slot button must emit AUDIO_ACT_LOAD_FLMIX")
    assert_equal(act_slot.file_path, ad.preset_paths[0], "#063: slot click must carry scanned preset file_path")

    _ = remove_file(cave_path)
    _ = remove_file(boss_path)

    # 2. #089 & #090: Live McpServerV2 read-only gate check + studio.ratchet_verify schema parity
    var st_mcp = FlintStudioState(headless=True)
    var mcp = McpServerV2()
    mcp.gate_mode = MCP_GATE_MUTATING
    var assets_m = AssetServer()
    var pool_m = JobPool()
    _ = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-11-25","clientInfo":{"name":"v21g_test"}}}',
        st_mcp, assets_m, pool_m,
    )
    var r_list = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}',
        st_mcp, assets_m, pool_m,
    )
    assert_true(r_list.find("web_capture_path").or_else(-1) >= 0, "#090: studio.ratchet_verify schema must expose web_capture_path")
    assert_true(r_list.find("hero_thirds_offset").or_else(-1) >= 0, "#090: studio.ratchet_verify schema must expose hero_thirds_offset")
    assert_true(r_list.find("expected_hash").or_else(-1) >= 0, "#090: studio.ratchet_verify schema must expose expected_hash")
    assert_true(r_list.find("web_parity_flip").or_else(-1) >= 0, "#090: studio.ratchet_verify schema must expose web_parity_flip")

    # Read-only Studio 2 inspection tools must pass MCP_GATE_MUTATING without approval_required
    var ro_calls = [
        String('{"jsonrpc":"2.0","id":10,"method":"tools/call","params":{"name":"memory.read","arguments":{"scope":"decisions"}}}'),
        String('{"jsonrpc":"2.0","id":11,"method":"tools/call","params":{"name":"profiler.capture_frame_breakdown","arguments":{}}}'),
        String('{"jsonrpc":"2.0","id":12,"method":"tools/call","params":{"name":"brush.get_ai_region","arguments":{}}}'),
        String('{"jsonrpc":"2.0","id":13,"method":"tools/call","params":{"name":"audio.inspect_spectrum_lufs","arguments":{"duration_sec":0.1}}}'),
        String('{"jsonrpc":"2.0","id":14,"method":"tools/call","params":{"name":"studio.inspect_graph","arguments":{"mode":"shader_ir"}}}'),
        String('{"jsonrpc":"2.0","id":15,"method":"tools/call","params":{"name":"render.certify_asset","arguments":{"preset":"box","nbv_budget":4}}}'),
    ]
    for ci in range(len(ro_calls)):
        var ro_r = mcp.handle_jsonrpc(ro_calls[ci], st_mcp, assets_m, pool_m)
        assert_true(
            ro_r.find("approval_required").or_else(-1) < 0 and ro_r.find('"isError":false').or_else(-1) >= 0,
            "#089: read-only Studio 2 tool must bypass MCP_GATE_MUTATING, got: " + ro_r,
        )

    # Mutating Studio 2 tool must still require approval under MCP_GATE_MUTATING
    var r_mut = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":16,"method":"tools/call","params":{"name":"audio.eval_cycles_pattern","arguments":{"code":"d1 $ s \\"bd sn\\""}}}',
        st_mcp, assets_m, pool_m,
    )
    assert_true(r_mut.find("approval_required").or_else(-1) >= 0, "#089: mutating Studio 2 tool must trigger approval gate")

    # 3. #054: Configurable KimodoConditioner + steps/guidance/max_frames forwarding
    var st_k = FlintStudioState(headless=True)
    assert_equal(st_k.kimodo_steps, 50, "#054: default kimodo_steps must be 50")
    assert_true(abs(st_k.kimodo_guidance - Float32(3.5)) < Float32(1.0e-4), "#054: default kimodo_guidance must be 3.5")
    st_k.kimodo_steps = 32
    st_k.kimodo_guidance = Float32(5.25)
    st_k.kimodo_spatial_guidance = Float32(3.75)
    st_k.kimodo_max_frames = 28
    st_k.kimodo_conditioner.set_heading(Float32(0.5))
    st_k.kimodo_conditioner.add_root_waypoint(0, MbVec3(Float32(0.0), Float32(0.0), Float32(0.0)), Float32(0.5), True)
    st_k.kimodo_conditioner.add_root_waypoint(20, MbVec3(Float32(1.5), Float32(0.0), Float32(2.0)), Float32(0.5), True)

    # Render docked Kimodo conditioner section cleanly
    inp.begin_frame()
    inp.set_mouse(0, False)
    st_k.ui_ctx.begin_frame(inp, 800.0, 600.0, 0.016)
    _ = draw_kimodo_conditioner_section(st_k, Float32(260.0), 0)
    st_k.ui_ctx.end_frame()

    # Calling run_kimodo_generation with default args forwards studio's configured steps, guidance, max_frames & conditioner
    var kres = st_k.run_kimodo_generation(
        "parkour roll forward",
        frames=60,
        seed=UInt32(9001),
        model_dir="/tmp/nonexistent_kimodo_v21g",
    )
    assert_true(kres[0], "#054: run_kimodo_generation must succeed with studio KimodoConditioner")
    assert_true(len(st_k._kimodo_jobs) >= 1)
    ref kjob = st_k._kimodo_jobs[len(st_k._kimodo_jobs) - 1]
    assert_equal(kjob.steps, 32, "#054: studio.kimodo_steps must forward into Kimodo job")
    assert_true(abs(kjob.text_guidance - Float32(5.25)) < Float32(1.0e-3), "#054: studio.kimodo_guidance must forward")
    assert_true(abs(kjob.spatial_guidance - Float32(3.75)) < Float32(1.0e-3), "#054: studio.kimodo_spatial_guidance must forward")
    assert_equal(kjob.spatial_constraint_count, 2, "#054: studio.kimodo_conditioner waypoints must forward")
    assert_equal(kjob.out_frames, 28, "#054: studio.kimodo_max_frames must bound generated frame count")


def main() raises:
    test_task1_persistent_pane_targets()
    test_task2_mcp_critic_and_live_coop()
    test_task3_and_task4_studio_integrations()
    test_v14g_async_kimodo_mocap_critic_web_coop_and_trust()
    test_v15g_live_coop_profiler_reel_siglip_and_featherstone()
    test_v12g_per_pane_coop_acp_kimodo_ide_mcp()
    test_v13g_activation_and_deletion()
    test_v16g_last_mile_studio_9_of_10()
    test_v17g_domain_dispatch_security_kimodo_timeline_lsp_reel()
    test_v18g_html_scrubber_webgpu_provenance_blend_curve_hot_reload()
    test_v19g_multipeer_coop_catchup_provenance_trust_and_loc()
    test_v20g_audio_flmix_ab_textarea_memory_flush_and_kimodo_menu()
    test_v21g_flmix_browser_mcp_tool_spec_ratchet_schema_and_kimodo_cond()
    print("PASS: test_flint_v11g_studio_hardening (13/13)")
