"""Flint Studio MCP v2 Studio 2.0 Autonomous Agent, Director, Critic, World & Audio Handlers
(`flint.studio.mcp_studio2`).

Extracted out of `studio_mcp_handlers.mojo` (`#089`) to isolate persistent `.flint/memory/`,
DirectorGraph planning/stepping, AgentCritic quality gates & ratchets, Brush/CSG editing,
Kimodo motion synthesis (`#054`), procedural world recipes/erosion/WFC, gameplay/destruction,
spatial/Cycles audio, graph inspection, Flook lookdev wipes, and FlintGym RL control.
"""
from std.ffi import external_call
from std.math import (
    abs,
    cos,
    isfinite,
    max,
    min,
    sin,
)
from flint.devtools.mcp_anim import anim_tools_list_json
from flint.devtools.mcp_gen import gen_tools_list_json
from flint.studio.mcp_scan_cad import (
    dispatch_mcp_scan_cad_tool,
    scan_cad_tools_list_json,
)
from flint.studio.mcp_arch import (
    arch_tools_list_json,
    dispatch_mcp_arch_tool,
)
from flint.studio.mcp_char import (
    char_tools_list_json,
    dispatch_mcp_char_tool,
)
from flint.studio.mcp_motion import (
    dispatch_mcp_motion_tool,
    motion_tools_list_json,
)
from flint.assets.image import (
    decode_png,
    write_png,
)
from flint.assets.json import (
    JsonDocument,
    parse_json,
)
from flint.assets.json_write import json_quote
from flint.assets.model import NativeMesh
from flint.audio.server import AudioServer
from flint.core.math import Vec3
from flint.devtools.mcp_transport import (
    MCP_MAX_CAPTURE_DIM,
    _fmt_json_f64,
    _parse_vec3_arg,
    _sanitize_workspace_path,
    sanitize_output_path,
    send_span_bounded,
)
from flint.ai import BehaviorTreeComponent
from flint.audio.ambisonics import FoaBus
from flint.audio.biome_soundscape import (
    BiomeSoundscapeGenerator,
    BiomeWeatherState,
)
from flint.audio.convolution import (
    StereoPartitionedConvolver,
    synthesize_procedural_room_ir,
)
from flint.audio.foley import ModalFoleyBank
from flint.studio.audio_deck_panel import AudioDeckPanelState
from flint.studio.flintgym_panel import FlintGymPanelState
from flint.studio.flook_drawer import (
    FLOOK_PRESET_ARCANE,
    FLOOK_PRESET_GHIBLI,
    FLOOK_PRESET_MOEBIUS,
    FLOOK_PRESET_NEUTRAL,
    FLOOK_PRESET_SPIDERVERSE,
    FlookDrawerState,
)
from flint.studio.graph_inspector_panel import (
    GRAPH_MODE_BEHAVIOR_TREE,
    GRAPH_MODE_SHADER_IR,
    GRAPH_MODE_WORLD_RECIPE,
    GraphInspectorState,
)
from flint.gameplay.combat import (
    CombatStateComponent,
    HitboxComponent,
    HurtboxComponent,
)
from flint.gameplay.dialogue_quest import QuestLogComponent
from flint.gameplay.inventory_save import InventoryComponent
from flint.physics.destruction import fracture_box_voronoi
from flint.procedural.grammar_wfc import (
    WfcGrid3D,
    WfcTileSet,
    build_wfc_settlement_mesh,
)
from flint.procedural.terrain_graph import (
    HydraulicErosionConfig,
    TerrainField,
    ThermalErosionConfig,
)
from flint.procedural.world_recipe import (
    RECIPE_OP_TERRAIN,
    RECIPE_OP_WFC_SETTLEMENT,
    WorldRecipeGraph,
)
from flint.physics.world import PhysicsWorld
from flint.platform.os import (
    env_value,
    file_size,
    make_dirs,
    parent_directory,
    read_bytes,
    real_path,
    run_process_redirected,
    write_file_durable,
)
from flint.procedural.brep import BRepSolid
from flint.render.aaa_renderer import FlintAaaVulkanRenderer
from flint.render.material_graph import MaterialAsset
from flint.render.render_world import ScalableRenderer
from flint.render.surface_shader import (
    SURFACE_SHADING_PBR_STANDARD,
    SurfaceShader,
)
from flint.ml.kimodo import KimodoConditioner
from flint.ml.motionbricks import MbQuat, MbVec3
from flint.studio.agent_critic import (
    AgentCritic,
    CriticVerdict,
    resample_argb_bilinear,
)
from flint.studio.agent_director import (
    ARTIFACT_SCENE_DIGEST,
    DirectorArtifact,
    DirectorGraph,
    McpToolSpec,
    lookup_studio2_tool_spec,
    studio2_tool_is_mutating,
    studio2_tool_is_shared_readonly,
    studio2_tool_specs,
    studio_mcp_tool_is_mutating,
)
from flint.studio.agent_memory import (
    AgentMemoryStore,
    SceneEntitySnap,
    SceneSnapshotDigest,
)
from flint.studio.brush_tool import (
    BrushToolState,
    brush_mode_from_name,
)
from flint.studio.profiler_panel import ProfilerPanelState
from flint.studio.timeline_panel import TimelinePanelState
from flint.studio.studio_app import (
    EditorTransaction,
    FlintStudioState,
    StudioCriticRunner,
    load_memory_scene_state,
    save_critic_verdict_state,
    save_memory_scene_state,
)
from flint.procedural.foliage import PLANT_LOD_IMPOSTOR
from flint.studio.mcp_art import (
    _mcp_eval_shader_pbr,
    _render_studio_software_preview,
)
from flint.studio.mcp_ecs import _resolve_entity_ref

def _ensure_memory_store(workspace_root: String, mut studio: FlintStudioState):
    var eff_root = workspace_root if workspace_root.byte_length() > 0 else studio.project_root
    if not studio.app.resources.has[AgentMemoryStore]():
        var store = AgentMemoryStore(eff_root)
        _ = store.load_from_disk(eff_root)
        var mdir = store.memory_dir(eff_root)
        if mdir.byte_length() > 0:
            _ = load_memory_scene_state(store, mdir)
        studio.app.insert_resource(store^)
    else:
        var mopt = studio.app.resources.get_ptr_mut[AgentMemoryStore]()
        if mopt and not mopt.value()[unsafe_offset=0].has_baseline_snap and eff_root.byte_length() > 0:
            var mdir = mopt.value()[unsafe_offset=0].memory_dir(eff_root)
            if mdir.byte_length() > 0:
                _ = load_memory_scene_state(mopt.value()[unsafe_offset=0], mdir)


@no_inline
def dispatch_mcp_studio2_tool(
    tool_name: String,
    doc: JsonDocument,
    args_node: Int,
    workspace_root: String,
    client_name: String,
    mut studio: FlintStudioState,
    has_renderer: Bool,
    ren_ptr: Int,
    mut needs_sync_auth: Bool,
) -> Tuple[Bool, Bool, String]:
    var r: Tuple[Bool, String]
    if tool_name == "memory.read":
        r = _tool_memory_read(workspace_root, doc, args_node, studio)
        return (True, r[0], r[1])
    if tool_name == "memory.write":
        r = _tool_memory_write(workspace_root, client_name, doc, args_node, studio)
        return (True, r[0], r[1])
    if tool_name == "scene.diff_since":
        r = _tool_scene_diff_since(workspace_root, doc, args_node, studio)
        return (True, r[0], r[1])
    if tool_name == "director.plan":
        r = _tool_director_plan(doc, args_node, studio)
        return (True, r[0], r[1])
    if tool_name == "director.step":
        r = _tool_director_step(needs_sync_auth, doc, args_node, studio)
        return (True, r[0], r[1])
    if tool_name == "director.render_sequence":
        r = _tool_director_render_sequence(workspace_root, doc, args_node)
        return (True, r[0], r[1])
    if tool_name == "director.scrub_and_capture":
        r = _tool_director_scrub_and_capture(workspace_root, doc, args_node, studio, has_renderer, ren_ptr)
        return (True, r[0], r[1])
    if tool_name == "studio.gate_define":
        r = _tool_studio_gate_define(doc, args_node, studio)
        return (True, r[0], r[1])
    if tool_name == "studio.ratchet_verify":
        r = _tool_studio_ratchet_verify(workspace_root, doc, args_node, studio, has_renderer, ren_ptr)
        return (True, r[0], r[1])
    if tool_name == "profiler.capture_frame_breakdown":
        r = _tool_profiler_capture_frame_breakdown(studio, has_renderer, ren_ptr)
        return (True, r[0], r[1])
    if tool_name == "brush.configure_and_stroke":
        r = _tool_brush_configure_and_stroke(doc, args_node, studio)
        return (True, r[0], r[1])
    if tool_name == "brush.get_ai_region":
        r = _tool_brush_get_ai_region(studio)
        return (True, r[0], r[1])
    if tool_name == "brush.csg_import_map":
        r = _tool_brush_csg_import_map(workspace_root, doc, args_node, studio)
        return (True, r[0], r[1])
    if tool_name == "brush.csg_audit":
        r = _tool_brush_csg_audit(doc, args_node, studio)
        return (True, r[0], r[1])
    if tool_name == "brush.csg_export_recipe":
        r = _tool_brush_csg_export_recipe(workspace_root, doc, args_node, studio)
        return (True, r[0], r[1])
    if tool_name == "studio.generate_kimodo_motion":
        r = _tool_studio_generate_kimodo_motion(workspace_root, doc, args_node, studio)
        return (True, r[0], r[1])
    if tool_name == "ide.open":
        r = _tool_ide_open(workspace_root, doc, args_node, studio)
        return (True, r[0], r[1])
    if tool_name == "world.build_recipe":
        r = _tool_world_build_recipe(doc, args_node, studio)
        return (True, r[0], r[1])
    if tool_name == "world.erode_terrain":
        r = _tool_world_erode_terrain(doc, args_node, studio)
        return (True, r[0], r[1])
    if tool_name == "world.generate_wfc":
        r = _tool_world_generate_wfc(doc, args_node, studio)
        return (True, r[0], r[1])
    if tool_name == "gameplay.configure_entity":
        r = _tool_gameplay_configure_entity(doc, args_node, studio)
        return (True, r[0], r[1])
    if tool_name == "physics.make_destructible":
        r = _tool_physics_make_destructible(doc, args_node, studio)
        return (True, r[0], r[1])
    if tool_name == "audio.configure_spatial":
        r = _tool_audio_configure_spatial(doc, args_node, studio)
        return (True, r[0], r[1])
    if tool_name == "audio.eval_cycles_pattern":
        r = _tool_audio_eval_cycles_pattern(doc, args_node, studio)
        return (True, r[0], r[1])
    if tool_name == "audio.inspect_spectrum_lufs":
        r = _tool_audio_inspect_spectrum_lufs(doc, args_node, studio)
        return (True, r[0], r[1])
    if tool_name == "studio.inspect_graph":
        r = _tool_studio_inspect_graph(doc, args_node, studio)
        return (True, r[0], r[1])
    if tool_name == "flook.set_wipe":
        r = _tool_flook_set_wipe(workspace_root, doc, args_node, studio)
        return (True, r[0], r[1])
    if tool_name == "gym.control":
        r = _tool_gym_control(workspace_root, doc, args_node, studio)
        return (True, r[0], r[1])
    if tool_name.startswith("scan."):
        return dispatch_mcp_scan_cad_tool(tool_name, doc, args_node, workspace_root, studio)
    if tool_name.startswith("arch."):
        return dispatch_mcp_arch_tool(tool_name, doc, args_node, workspace_root, studio)
    if tool_name.startswith("char."):
        return dispatch_mcp_char_tool(tool_name, doc, args_node, workspace_root, studio)
    if tool_name.startswith("motion."):
        return dispatch_mcp_motion_tool(tool_name, doc, args_node, workspace_root, studio)
    return (False, False, "")

@no_inline
def _tool_memory_read(workspace_root: String, doc: JsonDocument,
    args_node: Int,
    mut studio: FlintStudioState,
) -> Tuple[Bool, String]:
    _ensure_memory_store(workspace_root, studio)
    var scope = doc.text(doc.object_get(args_node, "scope"), "decisions") if args_node >= 0 else String("decisions")
    var key = doc.text(doc.object_get(args_node, "key"), "") if args_node >= 0 else String("")
    var mem_opt = studio.app.resources.get_ptr[AgentMemoryStore]()
    if not mem_opt:
        return (True, '{"ok":false,"error":"memory store unavailable"}')
    var r = mem_opt.value()[unsafe_offset=0].read_entry(scope, key)
    return (not r[0], r[1])

@no_inline
def _tool_memory_write(workspace_root: String, client_name: String, doc: JsonDocument,
    args_node: Int,
    mut studio: FlintStudioState,
) -> Tuple[Bool, String]:
    _ensure_memory_store(workspace_root, studio)
    var scope = doc.text(doc.object_get(args_node, "scope"), "decisions") if args_node >= 0 else String("decisions")
    var key = doc.text(doc.object_get(args_node, "key"), "") if args_node >= 0 else String("")
    var value = doc.text(doc.object_get(args_node, "value"), "") if args_node >= 0 else String("")
    var category = doc.text(doc.object_get(args_node, "category"), "decision") if args_node >= 0 else String("decision")
    var rationale = doc.text(doc.object_get(args_node, "rationale"), "") if args_node >= 0 else String("")
    var author_role = doc.text(doc.object_get(args_node, "author_role"), client_name) if args_node >= 0 else client_name
    var pinned = doc.boolean(doc.object_get(args_node, "pinned"), False) if args_node >= 0 else False
    var persist = doc.boolean(doc.object_get(args_node, "persist"), True) if args_node >= 0 else True
    var mem_opt = studio.app.resources.get_ptr_mut[AgentMemoryStore]()
    if not mem_opt:
        return (True, '{"ok":false,"error":"memory store unavailable"}')
    var r = mem_opt.value()[unsafe_offset=0].write_entry(
        scope, key, value, category, rationale, author_role, pinned, persist
    )
    return (not r[0], r[1])

@no_inline
def _tool_scene_diff_since(workspace_root: String, doc: JsonDocument,
    args_node: Int,
    mut studio: FlintStudioState,
) -> Tuple[Bool, String]:
    _ensure_memory_store(workspace_root, studio)
    var set_baseline = doc.boolean(doc.object_get(args_node, "set_baseline"), False) if args_node >= 0 else False
    var label = doc.text(doc.object_get(args_node, "label"), "live") if args_node >= 0 else String("live")
    var snap = _capture_studio_scene_snap(studio, label)
    var mem_opt = studio.app.resources.get_ptr_mut[AgentMemoryStore]()
    if not mem_opt:
        return (True, '{"ok":false,"error":"memory store unavailable"}')
    ref store = mem_opt.value()[unsafe_offset=0]
    if set_baseline or not store.has_baseline_snap:
        store.set_baseline_snapshot(snap.copy())
    var diff = store.compute_and_store_diff(snap)
    var eff_root = workspace_root if workspace_root.byte_length() > 0 else studio.project_root
    if eff_root.byte_length() > 0:
        var mdir = store.memory_dir(eff_root)
        _ = save_memory_scene_state(store, mdir)
    return (False, '{"ok":true,"diff":' + diff.to_json() + "}")

@no_inline
def _tool_director_plan(doc: JsonDocument,
    args_node: Int,
    mut studio: FlintStudioState,
) -> Tuple[Bool, String]:
    var wf = doc.text(doc.object_get(args_node, "workflow"), "brief_to_playable") if args_node >= 0 else String("brief_to_playable")
    var goal = doc.text(doc.object_get(args_node, "goal"), "Build polished playable 3D slice") if args_node >= 0 else String("Build polished playable 3D slice")
    var photo = doc.text(doc.object_get(args_node, "photo_path"), "") if args_node >= 0 else String("")
    var trusted = doc.boolean(doc.object_get(args_node, "trust_workspace"), False) if args_node >= 0 else False
    var g: DirectorGraph
    if wf == "photo_to_lookdev":
        g = DirectorGraph.photo_to_lookdev(photo, goal, workspace_trusted=trusted)
    elif wf == "autonomous_bug_hunt":
        g = DirectorGraph.autonomous_bug_hunt(goal, workspace_trusted=trusted)
    elif wf == "concurrent_studio_pipeline":
        g = DirectorGraph.concurrent_studio_pipeline(goal, workspace_trusted=trusted)
    else:
        g = DirectorGraph.brief_to_playable(goal, workspace_trusted=trusted)
    var out_json = g.to_json()
    studio.app.insert_resource(g^)
    return (False, '{"ok":true,"director":' + out_json + "}")

@no_inline
def _tool_director_step(mut needs_sync_auth: Bool, doc: JsonDocument,
    args_node: Int,
    mut studio: FlintStudioState,
) -> Tuple[Bool, String]:
    if not studio.app.resources.has[DirectorGraph]():
        studio.app.insert_resource(DirectorGraph.brief_to_playable("Default Studio Director", workspace_trusted=False))
    var stage_id = doc.integer(doc.object_get(args_node, "stage_id"), 0) if args_node >= 0 else 0
    var action = doc.text(doc.object_get(args_node, "action"), "status") if args_node >= 0 else String("status")
    var tool_q = doc.text(doc.object_get(args_node, "tool_name"), "") if args_node >= 0 else String("")
    var summary = doc.text(doc.object_get(args_node, "summary"), "") if args_node >= 0 else String("")
    var trust_opt = doc.object_get(args_node, "trust_workspace") if args_node >= 0 else -1

    var d_opt = studio.app.resources.get_ptr_mut[DirectorGraph]()
    if not d_opt:
        return (True, '{"ok":false,"error":"director graph unavailable"}')
    ref graph = d_opt.value()[unsafe_offset=0]
    if trust_opt >= 0:
        graph.workspace_trusted = doc.boolean(trust_opt, graph.workspace_trusted)

    if action == "dispatch_ready":
        # Concurrent multi-stage dispatch across `acp_pool` under synced HMAC/SO_PEERCRED MCP auth (`#089`)
        var ready = graph.ready_stages()
        var dispatched_ids = List[Int]()
        for ri in range(len(ready)):
            var sid = ready[ri]
            if studio.dispatch_director_stage(sid):
                dispatched_ids.append(sid)
        needs_sync_auth = True
        var synced_auth_tag = String("__FLINT_SYNC_AUTH__")
        var ids_json = String("[")
        for di in range(len(dispatched_ids)):
            if di > 0:
                ids_json += ","
            ids_json += String(dispatched_ids[di])
        ids_json += "]"
        var d_after = studio.app.resources.get_ptr[DirectorGraph]()
        var g_json_r = d_after.value()[unsafe_offset=0].to_json() if d_after else String("{}")
        return (
            False,
            '{"ok":true,"ready_count":'
            + String(len(ready))
            + ',"dispatched_count":'
            + String(len(dispatched_ids))
            + ',"dispatched_stages":'
            + ids_json
            + ',"pool_size":'
            + String(studio.agent_runtime.pool_size())
            + ',"auth_sessions_synced":'
            + synced_auth_tag
            + ',"director":'
            + g_json_r
            + "}",
        )

    if action == "begin":
        var dispatch_acp = doc.boolean(doc.object_get(args_node, "dispatch_acp"), False) if args_node >= 0 else False
        if dispatch_acp and studio.agent_runtime.agent_configured():
            var ok_disp = studio.dispatch_director_stage(stage_id)
            needs_sync_auth = True
            var synced_auth_tag = String("__FLINT_SYNC_AUTH__")
            var d_after = studio.app.resources.get_ptr[DirectorGraph]()
            var g_json_d = d_after.value()[unsafe_offset=0].to_json() if d_after else String("{}")
            var cp_d = d_after.value()[unsafe_offset=0].stage_checkpoint(stage_id) if d_after else (UInt64(0), 0)
            return (
                not ok_disp,
                '{"ok":'
                + ("true" if ok_disp else "false")
                + ',"session_id":'
                + json_quote(studio.agent_runtime.last_auth_session_id)
                + ',"checkpoint_tx_id":'
                + String(cp_d[0])
                + ',"checkpoint_step_id":'
                + String(cp_d[1])
                + ',"acp_dispatched":'
                + ("true" if ok_disp else "false")
                + ',"pool_size":'
                + String(studio.agent_runtime.pool_size())
                + ',"auth_sessions_synced":'
                + synced_auth_tag
                + ',"director":'
                + g_json_d
                + "}",
            )
        var cp = studio._capture_director_checkpoint("Director stage " + String(stage_id))
        var tx_id = cp[0]
        var step_id = cp[1]
        var d_opt_b = studio.app.resources.get_ptr_mut[DirectorGraph]()
        if not d_opt_b:
            return (True, '{"ok":false,"error":"director graph unavailable"}')
        ref g_beg = d_opt_b.value()[unsafe_offset=0]
        var r = g_beg.begin_stage(stage_id, tx_id, step_id)
        if not r[0]:
            return (True, '{"ok":false,"error":' + json_quote(r[1]) + ',"director":' + g_beg.to_json() + "}")
        var stage_role = g_beg.stage_role(stage_id)
        var g_json_beg = g_beg.to_json()
        studio.agent_runtime.switch_role(stage_role)
        studio.agent_runtime.active_director_stage = stage_id
        needs_sync_auth = True
        var synced_auth_tag = String("__FLINT_SYNC_AUTH__")
        return (
            False,
            '{"ok":true,"session_id":'
            + json_quote(r[1])
            + ',"checkpoint_tx_id":'
            + String(tx_id)
            + ',"checkpoint_step_id":'
            + String(step_id)
            + ',"acp_dispatched":false'
            + ',"auth_sessions_synced":'
            + synced_auth_tag
            + ',"director":'
            + g_json_beg
            + "}",
        )

    if action == "check_tool":
        var chk = graph.check_tool_allowed(stage_id, tool_q)
        return (
            False,
            '{"ok":true,"allowed":'
            + ("true" if chk[0] else "false")
            + ',"reason":'
            + json_quote(chk[1])
            + ',"stage_id":'
            + String(stage_id)
            + ',"tool_name":'
            + json_quote(tool_q)
            + "}",
        )

    if action == "turn":
        var tr = graph.record_turn(stage_id)
        return (not tr[0], '{"ok":' + ("true" if tr[0] else "false") + ',"message":' + json_quote(tr[1]) + ',"director":' + graph.to_json() + "}")

    if action == "complete":
        var verdict = CriticVerdict()
        var c_opt = studio.app.resources.get_ptr[AgentCritic]()
        if c_opt and c_opt.value()[unsafe_offset=0].total_evaluations > 0:
            verdict = c_opt.value()[unsafe_offset=0].last_verdict.copy()
        var force_fail = doc.boolean(doc.object_get(args_node, "force_fail"), False) if args_node >= 0 else False
        if force_fail:
            verdict.passed = False
            verdict.should_rollback = True
            verdict.remediation.append("stage failure requested for verification")
        var art = DirectorArtifact(
            ARTIFACT_SCENE_DIGEST,
            stage_id,
            stage_id + 1,
            summary if summary.byte_length() > 0 else String("Stage completed"),
            '{"entities":' + String(len(studio.entities)) + "}",
            studio.state_hash(),
        )
        var stage_cp = graph.stage_checkpoint(stage_id)
        var res = graph.complete_stage(stage_id, verdict, art^)
        var g_json_done = graph.to_json()
        var rolled_steps = 0
        if not res[0]:
            rolled_steps = studio.rollback_to_checkpoint(stage_cp[0], stage_cp[1])
        studio.agent_runtime.active_director_stage = -1
        return (
            False,
            '{"ok":true,"stage_passed":'
            + ("true" if res[0] else "false")
            + ',"next_stage":'
            + String(res[1])
            + ',"rolled_back_steps":'
            + String(rolled_steps)
            + ',"summary":'
            + json_quote(res[2])
            + ',"director":'
            + g_json_done
            + "}",
        )

    return (False, '{"ok":true,"director":' + graph.to_json() + "}")

@no_inline
def _tool_director_render_sequence(workspace_root: String, doc: JsonDocument, args_node: Int) -> Tuple[Bool, String]:
    var job: String
    var output: String
    try:
        job = _sanitize_workspace_path(workspace_root, doc.text(doc.object_get(args_node, "job")))
        output = sanitize_output_path(workspace_root, doc.text(doc.object_get(args_node, "output")))
    except e:
        return (True, '{"ok":false,"error":' + json_quote(String(e)) + "}")
    if not job.endswith(".json") or file_size(job) <= 0:
        return (True, '{"ok":false,"error":"expected an existing JSON render job"}')
    if file_size(output) >= 0:
        return (True, '{"ok":false,"error":"choose a new output directory"}')
    # Use the engine installation associated with Studio, independent of the open project.
    var engine = env_value("FLINT_ROOT")
    if not engine:
        var exe = real_path("/proc/self/exe")
        if exe[0]:
            engine = parent_directory(parent_directory(exe[1]))
    var launcher = engine + "/tools/flint.sh"
    if not engine or file_size(launcher) <= 0:
        return (True, '{"ok":false,"error":"set FLINT_ROOT to the engine installation"}')
    var args = List[String]()
    args.append("/bin/bash")
    args.append(launcher)
    args.append("render-sequence")
    args.append(job)
    args.append(output)
    args.append("--workspace")
    args.append(workspace_root)
    var sample = doc.object_get(args_node, "frame")
    var artifact = output + "/preview.mp4"
    if sample >= 0:
        var frame = doc.integer(sample, -1)
        if frame < 0:
            return (True, '{"ok":false,"error":"frame must be a nonnegative index"}')
        args.append("--sample")
        args.append(String(frame))
        artifact = output + "/frames/" + String(frame) + ".png"
    if run_process_redirected(args, cwd=workspace_root) != 0 or file_size(artifact) <= 0:
        return (True, '{"ok":false,"error":"render failed; run render-sequence on this job for diagnostics"}')
    return (False, '{"ok":true,"artifact":' + json_quote(artifact) + ',"receipt":' + json_quote(output + "/render.json") + "}")

@no_inline
def _tool_director_scrub_and_capture(workspace_root: String, doc: JsonDocument,
    args_node: Int,
    mut studio: FlintStudioState,
    has_renderer: Bool,
    ren_ptr: Int,
) -> Tuple[Bool, String]:
    if not studio.app.resources.has[TimelinePanelState]():
        var ts = TimelinePanelState()
        ts.seed_default_sequence_if_empty()
        studio.app.insert_resource(ts^)
    var t_sec = Float32(doc.number(doc.object_get(args_node, "time_sec"), 0.0)) if args_node >= 0 else Float32(0.0)
    var cap_w = max(64, min(MCP_MAX_CAPTURE_DIM, doc.integer(doc.object_get(args_node, "width"), 320))) if args_node >= 0 else 320
    var cap_h = max(64, min(MCP_MAX_CAPTURE_DIM, doc.integer(doc.object_get(args_node, "height"), 180))) if args_node >= 0 else 180
    var out_rel = doc.text(doc.object_get(args_node, "output_path"), "") if args_node >= 0 else String("")

    var tl_opt = studio.app.resources.get_ptr_mut[TimelinePanelState]()
    if not tl_opt:
        return (True, '{"ok":false,"error":"timeline unavailable"}')
    ref tl = tl_opt.value()[unsafe_offset=0]
    var ev = tl.scrub_to(t_sec)
    if ev.has_camera:
        studio.cam_pos = ev.cam_eye
        studio.cam_target = ev.cam_target
        studio.fov_y_deg = ev.cam_fov_deg
        studio.update_camera(Float32(0.0))
    for ei in range(len(ev.entity_ids)):
        var eid = ev.entity_ids[ei]
        if eid >= 0 and eid < len(studio.entities) and studio.entities[eid].alive:
            var cur_rot = studio.entities[eid].rotation
            _ = studio.set_entity_transform(
                eid,
                ev.entity_positions[ei],
                cur_rot,
                ev.entity_scales[ei],
                coalesce_key=UInt64(0x544C5343525542),
            )

    var pixels = List[UInt32]()
    if has_renderer and ren_ptr != 0:
        ref ren = Pointer[FlintAaaVulkanRenderer, MutAnyOrigin](unsafe_from_address=ren_ptr)[unsafe_offset=0]
        ren.readback_pixels_into(pixels)
        cap_w = max(1, ren.output_w)
        cap_h = max(1, ren.output_h)
    else:
        var sw_canvas = _render_studio_software_preview(studio, cap_w, cap_h)
        pixels = sw_canvas.pixels.copy()

    var saved_path = String("")
    if out_rel.byte_length() > 0:
        var safe_out: String
        try:
            safe_out = sanitize_output_path(workspace_root, out_rel)
        except e:
            return (True, '{"ok":false,"error":' + json_quote(String(e)) + "}")
        var pdir = parent_directory(safe_out)
        if pdir.byte_length() > 0:
            _ = make_dirs(pdir)
        if not write_png(safe_out, pixels, cap_w, cap_h):
            return (True, '{"ok":false,"error":"failed to write timeline capture PNG"}')
        saved_path = safe_out

    return (
        False,
        '{"ok":true,"width":'
        + String(cap_w)
        + ',"height":'
        + String(cap_h)
        + ',"pixel_count":'
        + String(len(pixels))
        + ',"output_path":'
        + json_quote(saved_path)
        + ',"timeline_eval":'
        + ev.to_json()
        + "}",
    )

@no_inline
def _tool_studio_gate_define(doc: JsonDocument,
    args_node: Int,
    mut studio: FlintStudioState,
) -> Tuple[Bool, String]:
    if not studio.app.resources.has[AgentCritic]():
        studio.app.insert_resource(AgentCritic())
    var c_opt = studio.app.resources.get_ptr_mut[AgentCritic]()
    if not c_opt:
        return (True, '{"ok":false,"error":"critic unavailable"}')
    ref critic = c_opt.value()[unsafe_offset=0]
    if args_node >= 0:
        critic.contract.apply_json_overrides(doc, args_node)
    return (False, '{"ok":true,"contract":' + critic.contract.to_json() + "}")

@no_inline
def _tool_studio_ratchet_verify(workspace_root: String, doc: JsonDocument,
    args_node: Int,
    mut studio: FlintStudioState,
    has_renderer: Bool,
    ren_ptr: Int,
) -> Tuple[Bool, String]:
    """Consolidated MCP ratchet verification routed through `StudioCriticRunner` (`#089`/`#090`)."""
    var mem_root = studio.project_root if studio.project_root.byte_length() > 0 else workspace_root
    var mem_dir = (mem_root + "/.flint/memory") if mem_root.byte_length() > 0 else String("")
    var auto_rb = doc.boolean(doc.object_get(args_node, "auto_rollback"), True) if args_node >= 0 else True
    var ref_rel = doc.text(doc.object_get(args_node, "reference_path"), "") if args_node >= 0 else String("")
    var web_rel = doc.text(doc.object_get(args_node, "web_capture_path"), "") if args_node >= 0 else String("")
    var ab_rel = doc.text(doc.object_get(args_node, "ab_output_path"), "") if args_node >= 0 else String("")
    var cap_w = max(64, min(256, doc.integer(doc.object_get(args_node, "width"), 160))) if args_node >= 0 else 160
    var cap_h = max(64, min(256, doc.integer(doc.object_get(args_node, "height"), 96))) if args_node >= 0 else 96

    var pixels = List[UInt32]()
    if has_renderer and ren_ptr != 0:
        ref ren = Pointer[FlintAaaVulkanRenderer, MutAnyOrigin](unsafe_from_address=ren_ptr)[unsafe_offset=0]
        ren.readback_pixels_into(pixels)
        cap_w = max(1, ren.output_w)
        cap_h = max(1, ren.output_h)
    else:
        var sw_canvas = _render_studio_software_preview(studio, cap_w, cap_h)
        pixels = sw_canvas.pixels.copy()

    var ref_px = List[UInt32]()
    var ref_w = 0
    var ref_h = 0
    var ref_resampled = False
    if ref_rel.byte_length() > 0:
        var rsafe = String("")
        var rok: Bool
        try:
            rsafe = _sanitize_workspace_path(workspace_root, ref_rel)
            rok = True
        except:
            rok = False
        if rok:
            var rimg = decode_png(read_bytes(rsafe))
            if rimg.valid and rimg.width > 0 and rimg.height > 0:
                if rimg.width == cap_w and rimg.height == cap_h:
                    ref_px = rimg.pixels.copy()
                else:
                    ref_px = resample_argb_bilinear(rimg.pixels, rimg.width, rimg.height, cap_w, cap_h)
                    ref_resampled = True
                ref_w = cap_w
                ref_h = cap_h

    # Parse optional caller severity floors (may only raise severity, never lower live defects)
    var min_fl = 0
    var min_pen = 0
    var min_pv = 0
    var min_ht = Float32(0.0)
    var caller_eh = UInt64(0)
    var caller_has_wp = False
    var caller_wp = Float64(0.0)
    if args_node >= 0:
        var fl_n = doc.object_get(args_node, "floating_count")
        if fl_n >= 0:
            min_fl = max(0, doc.integer(fl_n, 0))
        var pen_n = doc.object_get(args_node, "penetration_count")
        if pen_n >= 0:
            min_pen = max(0, doc.integer(pen_n, 0))
        var pv_n = doc.object_get(args_node, "playtest_violations")
        if pv_n >= 0:
            min_pv = max(0, doc.integer(pv_n, 0))
        var ht_n = doc.object_get(args_node, "hero_thirds_offset")
        if ht_n >= 0:
            min_ht = Float32(max(0.0, doc.number(ht_n, 0.0)))
        var eh_n = doc.object_get(args_node, "expected_hash")
        if eh_n >= 0:
            if doc.nodes[eh_n].kind == 3:
                caller_eh = FlintStudioState._parse_u64_hash_str(doc.text(eh_n, "0"))
            else:
                var ehi = doc.integer(eh_n, 0)
                if ehi > 0:
                    caller_eh = UInt64(ehi)
        var wpf_n = doc.object_get(args_node, "web_parity_flip")
        if wpf_n >= 0:
            caller_has_wp = True
            caller_wp = max(0.0, doc.number(wpf_n, 0.0))

    var web_px = List[UInt32]()
    var web_w = 0
    var web_h = 0
    var web_src_hint = String("")
    var web_meta_arg = String("")
    var expected_web_hash = studio.compute_web_preview_state_hash(cap_w, cap_h)
    if web_rel.byte_length() > 0:
        var wsafe = String("")
        var wok: Bool
        try:
            wsafe = _sanitize_workspace_path(workspace_root, web_rel)
            wok = True
        except:
            wok = False
        if wok:
            var wmeta = (
                String(wsafe[byte = 0 : wsafe.byte_length() - 4]) + ".meta"
                if wsafe.endswith(".png")
                else (wsafe + ".meta")
            )
            var whash = (
                String(wsafe[byte = 0 : wsafe.byte_length() - 4]) + ".hash"
                if wsafe.endswith(".png")
                else (wsafe + ".hash")
            )
            var wsrc = FlintStudioState.read_web_preview_source(wmeta)
            if FlintStudioState.verify_webgpu_capture_meta(wmeta, expected_web_hash, whash):
                var wimg = decode_png(read_bytes(wsafe))
                if wimg.valid and wimg.width > 0 and wimg.height > 0:
                    web_px = wimg.pixels.copy()
                    web_w = wimg.width
                    web_h = wimg.height
                    web_src_hint = String("webgpu")
                    web_meta_arg = wmeta
                else:
                    web_src_hint = String("unverified")
            elif wsrc == "software_fallback":
                web_src_hint = String("software_fallback")
            elif wsrc == "webgpu":
                web_src_hint = String("stale_webgpu")
            else:
                web_src_hint = String("unverified")
        else:
            web_src_hint = String("unverified")

    var run_res = StudioCriticRunner.evaluate(
        studio,
        workspace_root=mem_root,
        pixels_in=pixels,
        w_in=cap_w,
        h_in=cap_h,
        ref_pixels=ref_px,
        ref_w=ref_w,
        ref_h=ref_h,
        web_pixels_in=web_px,
        web_w_in=web_w,
        web_h_in=web_h,
        web_source_in=web_src_hint,
        web_meta_path=web_meta_arg,
        min_floating=min_fl,
        min_penetration=min_pen,
        min_playtest_violations=min_pv,
        min_hero_thirds=min_ht,
        caller_expected_hash=caller_eh,
        caller_has_web_parity=caller_has_wp,
        caller_web_parity_flip=caller_wp,
        default_w=cap_w,
        default_h=cap_h,
        persist_verdict=False,
    )
    var verdict = run_res.verdict.copy()
    var c_opt = studio.app.resources.get_ptr_mut[AgentCritic]()
    if not c_opt:
        return (True, '{"ok":false,"error":"critic unavailable"}')
    ref critic = c_opt.value()[unsafe_offset=0]
    var prev_px = run_res.prev_baseline_pixels.copy()
    var prev_w = run_res.prev_baseline_w
    var prev_h = run_res.prev_baseline_h
    var base_tx = run_res.prev_baseline_tx_id
    var base_step = run_res.prev_baseline_step_id

    if ab_rel.byte_length() > 0 and len(prev_px) > 0 and prev_w > 0 and prev_h > 0:
        var ab_prev = (
            prev_px.copy()
            if (prev_w == cap_w and prev_h == cap_h and len(prev_px) == cap_w * cap_h)
            else resample_argb_bilinear(prev_px, prev_w, prev_h, cap_w, cap_h)
        )
        var ab_safe = String("")
        var ab_ok: Bool
        try:
            ab_safe = sanitize_output_path(workspace_root, ab_rel)
            ab_ok = True
        except:
            ab_ok = False
        if ab_ok and len(ab_prev) == cap_w * cap_h:
            var ab_dir = parent_directory(ab_safe)
            if ab_dir.byte_length() > 0:
                _ = make_dirs(ab_dir)
            if critic.write_ab_proof(ab_prev, pixels, cap_w, cap_h, ab_safe):
                verdict.ab_split_png_path = ab_safe
                critic.last_verdict.ab_split_png_path = ab_safe

    var ratchet_step = critic.ratchet_step
    var rolled_steps = 0
    if verdict.passed:
        var cp = studio._capture_director_checkpoint("Critic ratchet pass #" + String(ratchet_step))
        var c_upd = studio.app.resources.get_ptr_mut[AgentCritic]()
        if c_upd:
            c_upd.value()[unsafe_offset=0].baseline_tx_id = cp[0]
            c_upd.value()[unsafe_offset=0].baseline_step_id = cp[1]
            if mem_dir.byte_length() > 0:
                _ = c_upd.value()[unsafe_offset=0].save_baselines(mem_dir)
    elif verdict.should_rollback and auto_rb:
        rolled_steps = studio.rollback_to_checkpoint(base_tx, base_step)
        if rolled_steps > 0:
            verdict.rolled_back = True
            var c_upd = studio.app.resources.get_ptr_mut[AgentCritic]()
            if c_upd:
                c_upd.value()[unsafe_offset=0].last_verdict.rolled_back = True

    if mem_dir.byte_length() > 0:
        var c_save = studio.app.resources.get_ptr[AgentCritic]()
        if c_save:
            _ = save_critic_verdict_state(
                c_save.value()[unsafe_offset=0],
                run_res.web_preview_source,
                run_res.web_parity_flip,
                mem_dir,
            )
    var m_save = studio.app.resources.get_ptr_mut[AgentMemoryStore]()
    if m_save:
        var snap_now = _capture_studio_scene_snap(studio, "ratchet_verify")
        _ = m_save.value()[unsafe_offset=0].compute_and_store_diff(snap_now, flip_delta=verdict.flip_mean)
        _ = m_save.value()[unsafe_offset=0].advance_turn_ttl(1)
        if mem_dir.byte_length() > 0:
            _ = save_memory_scene_state(m_save.value()[unsafe_offset=0], mem_dir)
            _ = m_save.value()[unsafe_offset=0].save_to_disk(mem_root)
        elif m_save.value()[unsafe_offset=0].workspace_root.byte_length() > 0:
            _ = m_save.value()[unsafe_offset=0].save_to_disk()

    return (
        False,
        '{"ok":true,"ratchet_step":'
        + String(ratchet_step)
        + ',"live_floating":'
        + String(run_res.health.floating_count)
        + ',"live_penetrations":'
        + String(run_res.health.penetration_count)
        + ',"webgpu_preview_validated":'
        + ("true" if run_res.webgpu_preview_validated else "false")
        + ',"web_preview_source":'
        + json_quote(run_res.web_preview_source)
        + ',"web_parity_flip":'
        + _fmt_json_f64(run_res.web_parity_flip)
        + ',"reference_resampled":'
        + ("true" if ref_resampled else "false")
        + ',"rolled_back_steps":'
        + String(rolled_steps)
        + ',"verdict":'
        + verdict.to_json()
        + "}",
    )

@no_inline
def _tool_profiler_capture_frame_breakdown(mut studio: FlintStudioState,
    has_renderer: Bool,
    ren_ptr: Int,
) -> Tuple[Bool, String]:
    if not studio.app.resources.has[ProfilerPanelState]():
        studio.app.insert_resource(ProfilerPanelState())
    var p_opt = studio.app.resources.get_ptr_mut[ProfilerPanelState]()
    if not p_opt:
        return (True, '{"ok":false,"error":"profiler state unavailable"}')
    ref prof = p_opt.value()[unsafe_offset=0]
    if has_renderer and ren_ptr != 0:
        ref ren = Pointer[FlintAaaVulkanRenderer, MutAnyOrigin](unsafe_from_address=ren_ptr)[unsafe_offset=0]
        var timings = ren.get_gpu_pass_timings()
        var alias = ren.get_render_graph_aliasing_metrics()
        var sum_gpu_ms = Float32(0.0)
        for ti in range(len(timings)):
            sum_gpu_ms += Float32(timings[ti].gpu_ms)
        var real_cpu_ms = studio.last_frame_cpu_ms
        prof.push_frame(real_cpu_ms, sum_gpu_ms, timings, alias)
        prof.sync_render_graph_snapshot(
            ren.render_graph.resources,
            ren.render_graph.passes,
            ren.render_graph.barriers,
            alias,
        )
    return (False, prof.to_breakdown_json())

@no_inline
def _tool_brush_configure_and_stroke(doc: JsonDocument,
    args_node: Int,
    mut studio: FlintStudioState,
) -> Tuple[Bool, String]:
    if not studio.app.resources.has[BrushToolState]():
        studio.app.insert_resource(BrushToolState())
    var stroked = False
    var b_opt = studio.app.resources.get_ptr_mut[BrushToolState]()
    if not b_opt:
        return (True, '{"ok":false,"error":"brush state unavailable"}')
    if b_opt:
        ref brush = b_opt.value()[unsafe_offset=0]
        brush.active = True
        if args_node >= 0:
            var mn = doc.object_get(args_node, "mode")
            if mn >= 0:
                brush.set_mode(brush_mode_from_name(doc.text(mn, "foliage")))
            var rn = doc.object_get(args_node, "radius_m")
            if rn >= 0:
                brush.radius_m = max(Float32(0.15), Float32(doc.number(rn, Float64(brush.radius_m))))
            var sn = doc.object_get(args_node, "strength")
            if sn >= 0:
                brush.strength = max(Float32(0.05), min(Float32(1.0), Float32(doc.number(sn, Float64(brush.strength)))))
            var sub_n = doc.object_get(args_node, "subtractive")
            if sub_n >= 0:
                brush.sdf_subtractive = doc.boolean(sub_n, brush.sdf_subtractive)
            var hint_n = doc.object_get(args_node, "prompt_hint")
            if hint_n >= 0:
                brush.ai_lasso.prompt_hint = doc.text(hint_n, "")

            var pts_n = doc.object_get(args_node, "points")
            if pts_n >= 0 and doc.nodes[pts_n].kind == 4 and doc.array_size(pts_n) > 0:
                for pi in range(doc.array_size(pts_n)):
                    var pn = doc.at(pts_n, pi)
                    if pn >= 0 and doc.nodes[pn].kind == 4 and doc.array_size(pn) >= 3:
                        var pt = Vec3(
                            Float32(doc.number(doc.at(pn, 0), 0.0)),
                            Float32(doc.number(doc.at(pn, 1), 0.0)),
                            Float32(doc.number(doc.at(pn, 2), 0.0)),
                        )
                        if pi == 0:
                            _ = brush.begin_stroke(pt, Vec3(0.0, 1.0, 0.0))
                        else:
                            _ = brush.apply_stamp(pt, Vec3(0.0, 1.0, 0.0))
                var epos = List[Vec3]()
                var eids = List[UInt64]()
                for ei in range(len(studio.entities)):
                    if studio.entities[ei].alive:
                        epos.append(studio.entities[ei].translation)
                        eids.append(studio.editor_id_of(ei))
                brush.end_stroke(epos, eids)
                stroked = True
    var committed = studio.flush_brush_strokes_to_scene() if stroked else (0, 0, 0)
    var b_json = String("{}")
    var b_read = studio.app.resources.get_ptr[BrushToolState]()
    if b_read:
        b_json = b_read.value()[unsafe_offset=0].to_json()
    return (
        False,
        '{"ok":true,"committed_foliage":'
        + String(committed[0])
        + ',"committed_decals":'
        + String(committed[1])
        + ',"committed_sdf":'
        + String(committed[2])
        + ',"brush":'
        + b_json
        + "}",
    )

@no_inline
def _tool_brush_get_ai_region(mut studio: FlintStudioState) -> Tuple[Bool, String]:
    if not studio.app.resources.has[BrushToolState]():
        studio.app.insert_resource(BrushToolState())
    var b_opt = studio.app.resources.get_ptr[BrushToolState]()
    if not b_opt:
        return (True, '{"ok":false,"error":"brush state unavailable"}')
    return (False, '{"ok":true,"region":' + b_opt.value()[unsafe_offset=0].ai_lasso.to_mcp_json() + "}")

@no_inline
def _tool_brush_csg_import_map(workspace_root: String, doc: JsonDocument,
    args_node: Int,
    mut studio: FlintStudioState,
) -> Tuple[Bool, String]:
    """Imports a Quake / TrenchBroom Valve 220 `.map` text or workspace file into Studio's CSG whitebox
    and materializes per-material submeshes + static BVH colliders."""
    if not studio.app.resources.has[BrushToolState]():
        studio.app.insert_resource(BrushToolState())
    var map_text = doc.text(doc.object_get(args_node, "map_text"), "") if args_node >= 0 else String("")
    var raw_path = doc.text(doc.object_get(args_node, "map_path"), "") if args_node >= 0 else String("")
    var lvl_name = doc.text(doc.object_get(args_node, "name"), "studio_imported") if args_node >= 0 else String("studio_imported")
    var materialize = doc.boolean(doc.object_get(args_node, "materialize"), True) if args_node >= 0 else True
    if map_text.byte_length() == 0 and raw_path.byte_length() > 0:
        var sp: String
        try:
            sp = _sanitize_workspace_path(workspace_root, raw_path, allow_root_dir=False)
        except e:
            return (True, '{"ok":false,"error":' + json_quote("sandbox rejected map_path: " + String(e)) + "}")
        var mb = read_bytes(sp)
        if len(mb) == 0:
            return (True, '{"ok":false,"error":"failed to read map_path"}')
        map_text = String(unsafe_from_utf8=mb)
    if map_text.byte_length() == 0:
        return (True, '{"ok":false,"error":"brush.csg_import_map requires map_text or map_path"}')
    var imported = 0
    var b_opt = studio.app.resources.get_ptr_mut[BrushToolState]()
    if b_opt:
        imported = b_opt.value()[unsafe_offset=0].import_csg_map(map_text, lvl_name)
    var spawned_submeshes = 0
    if materialize and imported > 0:
        var flushed = studio.flush_brush_strokes_to_scene()
        spawned_submeshes = flushed[2]
    var eids_json = String("[")
    var b_read = studio.app.resources.get_ptr[BrushToolState]()
    if b_read:
        ref cids = b_read.value()[unsafe_offset=0].csg_entity_ids
        for ci in range(len(cids)):
            if ci > 0:
                eids_json += ","
            eids_json += String(cids[ci])
    eids_json += "]"
    return (
        False,
        '{"ok":true,"name":' + json_quote(lvl_name)
        + ',"imported_brushes":' + String(imported)
        + ',"spawned_submeshes":' + String(spawned_submeshes)
        + ',"entity_ids":' + eids_json + "}",
    )

@no_inline
def _tool_brush_csg_audit(doc: JsonDocument,
    args_node: Int,
    mut studio: FlintStudioState,
) -> Tuple[Bool, String]:
    """Runs CSG sightline LOS, hard-cover, and player-capsule clearance audit on Studio's CSG whitebox."""
    if not studio.app.resources.has[BrushToolState]():
        studio.app.insert_resource(BrushToolState())
    var obs = Vec3(0.0, 0.0, -4.0)
    var tgt = Vec3(0.0, 0.0, 4.0)
    var cap_r = Float32(0.4)
    var cap_h = Float32(1.8)
    if args_node >= 0:
        var obs_n = doc.object_get(args_node, "observer")
        if obs_n >= 0:
            var pv = _parse_vec3_arg(doc, obs_n, obs)
            if pv[0]:
                obs = pv[1]
        var tgt_n = doc.object_get(args_node, "target")
        if tgt_n >= 0:
            var pv2 = _parse_vec3_arg(doc, tgt_n, tgt)
            if pv2[0]:
                tgt = pv2[1]
        cap_r = max(Float32(0.1), Float32(doc.number(doc.object_get(args_node, "capsule_radius"), 0.4)))
        cap_h = max(Float32(0.5), Float32(doc.number(doc.object_get(args_node, "capsule_height"), 1.8)))
    var b_opt = studio.app.resources.get_ptr_mut[BrushToolState]()
    if not b_opt:
        return (True, '{"ok":false,"error":"brush state unavailable"}')
    var rep = b_opt.value()[unsafe_offset=0].run_csg_sightline_clearance_audit(obs, tgt, cap_r, cap_h)
    return (
        False,
        '{"ok":true,"direct_los":' + ("true" if rep.direct_los else "false")
        + ',"los_blocked_distance_m":' + String(Float64(rep.los_blocked_distance_m))
        + ',"cover_ratio":' + String(Float64(rep.cover_ratio))
        + ',"longest_sightline_m":' + String(Float64(rep.longest_sightline_m))
        + ',"clearance_ok":' + ("true" if rep.clearance_ok else "false")
        + ',"solid_brush_count":' + String(rep.solid_brush_count)
        + ',"subtractive_brush_count":' + String(rep.subtractive_brush_count) + "}",
    )

@no_inline
def _tool_brush_csg_export_recipe(workspace_root: String, doc: JsonDocument,
    args_node: Int,
    mut studio: FlintStudioState,
) -> Tuple[Bool, String]:
    """Exports Studio's CSG whitebox brushes as a deterministic Pure-Mojo `BrushLevel` recipe and Valve 220 `.map` text."""
    if not studio.app.resources.has[BrushToolState]():
        studio.app.insert_resource(BrushToolState())
    var raw_out = doc.text(doc.object_get(args_node, "out_path"), "") if args_node >= 0 else String("")
    var raw_map_out = doc.text(doc.object_get(args_node, "map_out_path"), "") if args_node >= 0 else String("")
    var b_opt = studio.app.resources.get_ptr[BrushToolState]()
    if not b_opt:
        return (True, '{"ok":false,"error":"brush state unavailable"}')
    ref lvl = b_opt.value()[unsafe_offset=0].csg_level
    var map_txt = lvl.to_valve220_map()
    var mojo_src = String(
        '"""Auto-exported Pure-Mojo CSG BrushLevel recipe (`brush.csg_export_recipe`)."""\n'
        "from flint.procedural.brush_level import BrushLevel, import_quake_map_brushes\n\n\n"
        "def build_csg_brush_level() -> BrushLevel:\n"
        '    var map_text = String('
        + json_quote(map_txt)
        + ")\n"
        + "    return import_quake_map_brushes(map_text, "
        + json_quote(lvl.name)
        + ")\n"
    )
    var wrote_recipe = False
    if raw_out.byte_length() > 0:
        var so: String
        try:
            so = sanitize_output_path(workspace_root, raw_out)
        except e:
            return (True, '{"ok":false,"error":' + json_quote("sandbox rejected out_path: " + String(e)) + "}")
        var mb = List[UInt8](capacity=mojo_src.byte_length())
        for b in mojo_src.as_bytes():
            mb.append(b)
        wrote_recipe = write_file_durable(so, mb)
    var wrote_map = False
    if raw_map_out.byte_length() > 0:
        var smo: String
        try:
            smo = sanitize_output_path(workspace_root, raw_map_out)
        except e:
            return (True, '{"ok":false,"error":' + json_quote("sandbox rejected map_out_path: " + String(e)) + "}")
        var mmb = List[UInt8](capacity=map_txt.byte_length())
        for b in map_txt.as_bytes():
            mmb.append(b)
        wrote_map = write_file_durable(smo, mmb)
    return (
        False,
        '{"ok":true,"name":' + json_quote(lvl.name)
        + ',"brush_count":' + String(len(lvl.brushes))
        + ',"wrote_recipe":' + ("true" if wrote_recipe else "false")
        + ',"wrote_map":' + ("true" if wrote_map else "false")
        + ',"mojo_source":' + json_quote(mojo_src)
        + ',"valve220_map":' + json_quote(map_txt) + "}",
    )

@no_inline
def _tool_studio_generate_kimodo_motion(workspace_root: String, doc: JsonDocument,
    args_node: Int,
    mut studio: FlintStudioState,
) -> Tuple[Bool, String]:
    """Generates a Pure-Mojo Kimodo text-to-motion clip in-process (ONNX when `model_dir` has Kimodo weights,
    procedural SOMA fallback otherwise) and binds it onto the target or selected entity (`#054`).

    Supports non-blocking async submission (`async=true`) returning `job_id`, and non-blocking polling
    via `job_id=<id>`, while preserving synchronous execution when `async` is omitted or false.
    """
    var poll_job_id = doc.integer(doc.object_get(args_node, "job_id"), 0) if args_node >= 0 else 0
    if poll_job_id > 0:
        var st = studio.get_kimodo_job_status(poll_job_id)
        if not st[0]:
            return (True, '{"ok":false,"job_id":' + String(poll_job_id) + ',"error":"unknown kimodo job_id"}')
        return (
            False,
            '{"ok":true'
            + ',"job_id":' + String(poll_job_id)
            + ',"pending":' + ("false" if st[1] else "true")
            + ',"done":' + ("true" if st[1] else "false")
            + ',"frames":' + String(st[2])
            + ',"channels":' + String(st[3])
            + ',"used_onnx":' + ("true" if st[4] else "false")
            + ',"entity_id":' + String(st[5])
            + ',"status":' + json_quote(st[6]) + "}",
        )
    var prompt = doc.text(doc.object_get(args_node, "prompt"), "walk forward") if args_node >= 0 else String("walk forward")
    var raw_model_dir = doc.text(doc.object_get(args_node, "model_dir"), "") if args_node >= 0 else String("")
    var frames = max(8, min(600, doc.integer(doc.object_get(args_node, "frames"), 60))) if args_node >= 0 else 60
    var fps = Float32(max(10.0, min(120.0, doc.number(doc.object_get(args_node, "fps"), 30.0)))) if args_node >= 0 else Float32(30.0)
    var steps = max(2, min(100, doc.integer(doc.object_get(args_node, "steps"), 20))) if args_node >= 0 else 20
    var text_guidance = Float32(max(0.0, min(15.0, doc.number(doc.object_get(args_node, "text_guidance"), 2.0)))) if args_node >= 0 else Float32(2.0)
    var spatial_guidance = Float32(max(0.0, min(15.0, doc.number(doc.object_get(args_node, "spatial_guidance"), 2.0)))) if args_node >= 0 else Float32(2.0)
    var seed_i = max(0, doc.integer(doc.object_get(args_node, "seed"), 1337)) if args_node >= 0 else 1337
    var seed = UInt32(seed_i)
    var heading_rad = Float32(doc.number(doc.object_get(args_node, "heading_rad"), 0.0)) if args_node >= 0 else Float32(0.0)
    var is_async = doc.boolean(doc.object_get(args_node, "async"), False) if args_node >= 0 else False
    var target_eid = _resolve_entity_ref(studio, doc, args_node, "entity_id", "editor_id") if args_node >= 0 else -1

    var cond = KimodoConditioner()
    cond.set_heading(heading_rad)
    if args_node >= 0:
        var wp_arr = doc.object_get(args_node, "root_waypoints")
        if wp_arr >= 0 and doc.nodes[wp_arr].kind == 4:
            for wi in range(doc.array_size(wp_arr)):
                var wn = doc.at(wp_arr, wi)
                if wn < 0 or doc.nodes[wn].kind != 5:
                    continue
                var wf = max(0, min(frames - 1, doc.integer(doc.object_get(wn, "frame"), 0)))
                var p_n = doc.object_get(wn, "pos")
                if p_n < 0:
                    p_n = doc.object_get(wn, "position")
                var wx = Float32(doc.number(doc.at(p_n, 0), 0.0)) if (p_n >= 0 and doc.nodes[p_n].kind == 4) else Float32(0.0)
                var wy = Float32(doc.number(doc.at(p_n, 1), 0.0)) if (p_n >= 0 and doc.nodes[p_n].kind == 4) else Float32(0.0)
                var wz = Float32(doc.number(doc.at(p_n, 2), 0.0)) if (p_n >= 0 and doc.nodes[p_n].kind == 4) else Float32(0.0)
                var h_n = doc.object_get(wn, "heading_rad")
                var has_h = h_n >= 0
                var wh = Float32(doc.number(h_n, 0.0)) if has_h else Float32(0.0)
                cond.add_root_waypoint(wf, MbVec3(wx, wy, wz), wh, constrain_heading=has_h)
        var jk_arr = doc.object_get(args_node, "joint_keyframes")
        if jk_arr >= 0 and doc.nodes[jk_arr].kind == 4:
            for ji in range(doc.array_size(jk_arr)):
                var jn = doc.at(jk_arr, ji)
                if jn < 0 or doc.nodes[jn].kind != 5:
                    continue
                var jf = max(0, min(frames - 1, doc.integer(doc.object_get(jn, "frame"), 0)))
                var jidx = doc.integer(doc.object_get(jn, "joint_index"), -1)
                if jidx < 0:
                    continue
                var p_n = doc.object_get(jn, "pos")
                if p_n < 0:
                    p_n = doc.object_get(jn, "position")
                var jx = Float32(doc.number(doc.at(p_n, 0), 0.0)) if (p_n >= 0 and doc.nodes[p_n].kind == 4) else Float32(0.0)
                var jy = Float32(doc.number(doc.at(p_n, 1), 0.0)) if (p_n >= 0 and doc.nodes[p_n].kind == 4) else Float32(0.0)
                var jz = Float32(doc.number(doc.at(p_n, 2), 0.0)) if (p_n >= 0 and doc.nodes[p_n].kind == 4) else Float32(0.0)
                var r_n = doc.object_get(jn, "rot")
                if r_n < 0:
                    r_n = doc.object_get(jn, "rotation")
                var has_r = r_n >= 0 and doc.nodes[r_n].kind == 4 and doc.array_size(r_n) >= 4
                var jrot = MbQuat.identity()
                if has_r:
                    jrot = MbQuat(
                        Float32(doc.number(doc.at(r_n, 0), 0.0)),
                        Float32(doc.number(doc.at(r_n, 1), 0.0)),
                        Float32(doc.number(doc.at(r_n, 2), 0.0)),
                        Float32(doc.number(doc.at(r_n, 3), 1.0)),
                    )
                cond.add_joint_keyframe(jf, jidx, MbVec3(jx, jy, jz), jrot, constrain_rot=has_r)
    var n_spatial = len(cond.spatial_constraints)

    var safe_model_dir = String("")
    if raw_model_dir.byte_length() > 0:
        try:
            safe_model_dir = _sanitize_workspace_path(workspace_root, raw_model_dir, allow_root_dir=True)
        except e:
            return (True, '{"ok":false,"error":' + json_quote("sandbox rejected model_dir: " + String(e)) + "}")
    if is_async:
        var sub = studio.submit_kimodo_generation_async(
            prompt,
            frames,
            seed,
            safe_model_dir,
            fps,
            target_eid,
            steps=steps,
            text_guidance=text_guidance,
            spatial_guidance=spatial_guidance,
            conditioner=cond,
        )
        return (
            not sub[0],
            '{"ok":' + ("true" if sub[0] else "false")
            + ',"async":true'
            + ',"pending":' + ("true" if sub[0] else "false")
            + ',"done":false'
            + ',"job_id":' + String(sub[1])
            + ',"slot":' + String(sub[2])
            + ',"prompt":' + json_quote(prompt)
            + ',"steps":' + String(steps)
            + ',"text_guidance":' + _fmt_json_f64(Float64(text_guidance))
            + ',"spatial_guidance":' + _fmt_json_f64(Float64(spatial_guidance))
            + ',"seed":' + String(seed)
            + ',"spatial_constraints":' + String(n_spatial)
            + ',"used_onnx":' + ("true" if sub[3] else "false")
            + ',"entity_id":' + String(target_eid if target_eid >= 0 else studio.selected_entity_id)
            + ',"status":' + json_quote(sub[4]) + "}",
        )
    var res = studio.run_kimodo_generation(
        prompt,
        frames,
        seed,
        safe_model_dir,
        fps,
        target_eid,
        async_mode=False,
        steps=steps,
        text_guidance=text_guidance,
        spatial_guidance=spatial_guidance,
        conditioner=cond,
    )
    return (
        False,
        '{"ok":' + ("true" if res[0] else "false")
        + ',"prompt":' + json_quote(prompt)
        + ',"frames":' + String(res[1])
        + ',"channels":' + String(res[2])
        + ',"steps":' + String(steps)
        + ',"text_guidance":' + _fmt_json_f64(Float64(text_guidance))
        + ',"spatial_guidance":' + _fmt_json_f64(Float64(spatial_guidance))
        + ',"seed":' + String(seed)
        + ',"spatial_constraints":' + String(n_spatial)
        + ',"used_onnx":' + ("true" if res[3] else "false")
        + ',"entity_id":' + String(target_eid if target_eid >= 0 else studio.selected_entity_id)
        + ',"status":' + json_quote(res[4]) + "}",
    )

@no_inline
def _tool_ide_open(workspace_root: String, doc: JsonDocument,
    args_node: Int,
    mut studio: FlintStudioState,
) -> Tuple[Bool, String]:
    var raw_path = doc.text(doc.object_get(args_node, "path"), "") if args_node >= 0 else String("")
    if raw_path.byte_length() == 0:
        return (True, '{"ok":false,"error":"ide.open requires non-empty path"}')
    var line = max(1, doc.integer(doc.object_get(args_node, "line"), 1)) if args_node >= 0 else 1
    var col = max(1, doc.integer(doc.object_get(args_node, "col"), 1)) if args_node >= 0 else 1
    var open_ext = doc.boolean(doc.object_get(args_node, "open_external"), False) if args_node >= 0 else False
    var bridge_url = doc.text(doc.object_get(args_node, "bridge_url"), "") if args_node >= 0 else String("")
    var bridge_token = doc.text(doc.object_get(args_node, "bridge_token"), "") if args_node >= 0 else String("")

    var safe_path: String
    try:
        safe_path = _sanitize_workspace_path(workspace_root, raw_path)
    except e:
        return (True, '{"ok":false,"error":' + json_quote(String(e)) + "}")
    var opened_drawer = studio.open_code_location(safe_path, line)
    if open_ext:
        _ = studio.source_editor.start_docked_shell(80, 18)

    # Resolve loopback dev-bridge URL/token from args -> env -> `.flint/ide_bridge.json`
    if bridge_url.byte_length() == 0:
        bridge_url = env_value("FLINT_IDE_BRIDGE_URL")
    if bridge_token.byte_length() == 0:
        bridge_token = env_value("FLINT_IDE_BRIDGE_TOKEN")
    if bridge_url.byte_length() == 0 and workspace_root.byte_length() > 0:
        var bmeta = read_bytes(workspace_root + "/.flint/ide_bridge.json")
        if len(bmeta) > 0:
            var bdoc = parse_json(bmeta)
            if bdoc.valid and bdoc.nodes[bdoc.root].kind == 5:
                bridge_url = bdoc.text(bdoc.object_get(bdoc.root, "url"), "")
                if bridge_token.byte_length() == 0:
                    bridge_token = bdoc.text(bdoc.object_get(bdoc.root, "token"), "")

    var forwarded = False
    if bridge_url.byte_length() > 0 and bridge_token.byte_length() > 0:
        forwarded = _post_loopback_ide_open(bridge_url, bridge_token, safe_path, line, col)

    var vscode_uri = "vscode://file/" + safe_path + ":" + String(line) + ":" + String(col)
    return (
        False,
        '{"ok":true,"path":'
        + json_quote(safe_path)
        + ',"line":'
        + String(line)
        + ',"col":'
        + String(col)
        + ',"opened_in_drawer":'
        + ("true" if opened_drawer else "false")
        + ',"external_requested":'
        + ("true" if open_ext else "false")
        + ',"bridge_forwarded":'
        + ("true" if forwarded else "false")
        + ',"uri":'
        + json_quote(vscode_uri)
        + ',"bridge_endpoint":"/api/ide/open"}',
    )

@no_inline
def _tool_world_build_recipe(doc: JsonDocument,
    args_node: Int,
    mut studio: FlintStudioState,
) -> Tuple[Bool, String]:
    """Wave 2 MCP v2 Bridge: builds & evaluates a deterministic `WorldRecipeGraph` DAG into live Studio meshes."""
    var grid_size = max(8, min(64, doc.integer(doc.object_get(args_node, "grid_size") if args_node >= 0 else -1, 16)))
    var cell_m = Float32(doc.number(doc.object_get(args_node, "cell_size_m") if args_node >= 0 else -1, 2.0))
    var amp_m = Float32(doc.number(doc.object_get(args_node, "amplitude_m") if args_node >= 0 else -1, 6.0))
    var rain_drops = max(0, min(5000, doc.integer(doc.object_get(args_node, "droplets") if args_node >= 0 else -1, 200)))
    var wfc_nx = max(0, min(8, doc.integer(doc.object_get(args_node, "wfc_nx") if args_node >= 0 else -1, 3)))
    var wfc_nz = max(0, min(8, doc.integer(doc.object_get(args_node, "wfc_nz") if args_node >= 0 else -1, 3)))
    var seed = doc.integer(doc.object_get(args_node, "seed") if args_node >= 0 else -1, 42)
    var spawn_ents = doc.boolean(doc.object_get(args_node, "spawn") if args_node >= 0 else -1, True)
    var do_ecology = doc.boolean(doc.object_get(args_node, "ecology") if args_node >= 0 else -1, True)
    var biome_name = doc.text(doc.object_get(args_node, "biome") if args_node >= 0 else -1, "temperate")
    var eco_gens = max(1, min(12, doc.integer(doc.object_get(args_node, "ecology_generations") if args_node >= 0 else -1, 4)))
    var eco_max = max(16, min(1024, doc.integer(doc.object_get(args_node, "ecology_max_plants") if args_node >= 0 else -1, 128)))

    var graph = WorldRecipeGraph()
    var t_id = graph.add_node("terrain", RECIPE_OP_TERRAIN, seed)
    _ = graph.set_param(t_id, "grid_size", Float32(grid_size), 8.0, 64.0)
    _ = graph.set_param(t_id, "cell_size", max(Float32(0.5), cell_m), 0.5, 16.0)
    _ = graph.set_param(t_id, "height_scale", max(Float32(0.5), amp_m), 0.5, 64.0)
    _ = graph.set_param(t_id, "erosion_droplets", Float32(rain_drops), 0.0, 5000.0)

    var w_id = -1
    if wfc_nx > 0 and wfc_nz > 0:
        graph.wfc_tileset = WfcTileSet.settlement_preset()
        var deps = List[Int]()
        deps.append(t_id)
        w_id = graph.add_node("settlement", RECIPE_OP_WFC_SETTLEMENT, seed, deps)
        _ = graph.set_param(w_id, "nx", Float32(wfc_nx), 1.0, 8.0)
        _ = graph.set_param(w_id, "ny", Float32(2.0), 1.0, 4.0)
        _ = graph.set_param(w_id, "nz", Float32(wfc_nz), 1.0, 8.0)

    if do_ecology:
        var eco_deps = List[Int](capacity=2)
        eco_deps.append(t_id)
        if w_id >= 0:
            eco_deps.append(w_id)
        _ = graph.add_ecology_node("ecology", biome_name, eco_gens, eco_max, seed + 17, eco_deps)

    var out = graph.evaluate()
    var terrain_eid = -1
    var wfc_eid = -1
    var terrain_tris = out.terrain_mesh.triangle_count()
    var wfc_tris = out.settlement_mesh.triangle_count()
    var eco_plants = len(out.ecology_result.plants)
    var eco_batches = len(out.ecology_batches.batches)
    var eco_entities_spawned = 0
    var eco_instances_placed = 0
    var eco_textures_uploaded = 0
    var eco_uvs_preserved = 0
    var eco_bark_draws = 0
    var eco_leaf_draws = 0
    var eco_tint_vertices = 0
    var eco_atlases_baked = False
    if do_ecology and eco_batches > 0:
        out.ecology_batches.cache.ensure_species_atlases()
        eco_atlases_baked = out.ecology_batches.cache.atlases_baked
    if spawn_ents:
        var rend_opt = studio.app.resources.get_ptr_mut[ScalableRenderer]()
        if terrain_tris > 0:
            var t_mid = 0
            if rend_opt:
                var mat_id = rend_opt.value()[unsafe_offset=0].register_material(
                    MaterialAsset(base_color=Vec3(0.42, 0.52, 0.36), roughness=0.88, metallic=0.0)
                )
                t_mid = rend_opt.value()[unsafe_offset=0].register_mesh(out.terrain_mesh, mat_id, build_lods=False)
            terrain_eid = studio.spawn_entity(
                name="WorldRecipe_Terrain",
                position=Vec3(0.0, 0.0, 0.0),
                collider_half_extents=Vec3(Float32(grid_size) * cell_m * Float32(0.5), amp_m * Float32(0.5), Float32(grid_size) * cell_m * Float32(0.5)),
                base_color=Vec3(0.42, 0.52, 0.36),
                roughness=Float32(0.88),
                metallic=Float32(0.0),
                mesh_id=t_mid,
                record_undo=True,
            )
        if wfc_tris > 0:
            var w_mid = 0
            if rend_opt:
                var wmat_id = rend_opt.value()[unsafe_offset=0].register_material(
                    MaterialAsset(base_color=Vec3(0.72, 0.66, 0.58), roughness=0.76, metallic=0.05)
                )
                w_mid = rend_opt.value()[unsafe_offset=0].register_mesh(out.settlement_mesh, wmat_id, build_lods=False)
            wfc_eid = studio.spawn_entity(
                name="WorldRecipe_Settlement",
                position=Vec3(0.0, 0.0, 0.0),
                collider_half_extents=Vec3(Float32(wfc_nx) * Float32(3.0), Float32(4.0), Float32(wfc_nz) * Float32(3.0)),
                base_color=Vec3(0.72, 0.66, 0.58),
                roughness=Float32(0.76),
                metallic=Float32(0.05),
                mesh_id=w_mid,
                record_undo=True,
            )

        # Upload SpeciesAssetCache bark + sprig albedo/normal textures once when renderer is live (`#079`)
        var bark_albedo_slot = -1
        var bark_normal_slot = -1
        var sprig_oak_slot = -1
        var sprig_oak_nrm_slot = -1
        var sprig_conifer_slot = -1
        var sprig_conifer_nrm_slot = -1
        var sprig_palm_slot = -1
        var sprig_palm_nrm_slot = -1
        var r_tex = studio.app.resources.get_ptr_mut[ScalableRenderer]()
        if r_tex and out.ecology_batches.cache.atlases_baked:
            ref cache = out.ecology_batches.cache
            if len(cache.bark_rgba_256) >= 256 * 256:
                var b_bytes = List[UInt8](capacity=256 * 256 * 4)
                for pi in range(256 * 256):
                    var c = cache.bark_rgba_256[pi]
                    b_bytes.append(UInt8((c >> 16) & 255))
                    b_bytes.append(UInt8((c >> 8) & 255))
                    b_bytes.append(UInt8(c & 255))
                    b_bytes.append(UInt8((c >> 24) & 255))
                bark_albedo_slot = r_tex.value()[unsafe_offset=0].upload_rgba8_texture(b_bytes, 256, 256)
                if bark_albedo_slot >= 0:
                    eco_textures_uploaded += 1
            if len(cache.bark_normals_256) >= 256 * 256:
                bark_normal_slot = r_tex.value()[unsafe_offset=0].upload_bc5_normal_texture(cache.bark_normals_256, 256, 256)
                if bark_normal_slot >= 0:
                    eco_textures_uploaded += 1
            if len(cache.oak_sprig_rgba_512) >= 512 * 512:
                var s_bytes = List[UInt8](capacity=512 * 512 * 4)
                for pi in range(512 * 512):
                    var c = cache.oak_sprig_rgba_512[pi]
                    s_bytes.append(UInt8((c >> 16) & 255))
                    s_bytes.append(UInt8((c >> 8) & 255))
                    s_bytes.append(UInt8(c & 255))
                    s_bytes.append(UInt8((c >> 24) & 255))
                sprig_oak_slot = r_tex.value()[unsafe_offset=0].upload_rgba8_texture(s_bytes, 512, 512)
                if sprig_oak_slot >= 0:
                    eco_textures_uploaded += 1
            if len(cache.oak_sprig_normals_512) >= 512 * 512:
                sprig_oak_nrm_slot = r_tex.value()[unsafe_offset=0].upload_bc5_normal_texture(cache.oak_sprig_normals_512, 512, 512)
                if sprig_oak_nrm_slot >= 0:
                    eco_textures_uploaded += 1
            if len(cache.conifer_sprig_rgba_512) >= 512 * 512:
                var s_bytes = List[UInt8](capacity=512 * 512 * 4)
                for pi in range(512 * 512):
                    var c = cache.conifer_sprig_rgba_512[pi]
                    s_bytes.append(UInt8((c >> 16) & 255))
                    s_bytes.append(UInt8((c >> 8) & 255))
                    s_bytes.append(UInt8(c & 255))
                    s_bytes.append(UInt8((c >> 24) & 255))
                sprig_conifer_slot = r_tex.value()[unsafe_offset=0].upload_rgba8_texture(s_bytes, 512, 512)
                if sprig_conifer_slot >= 0:
                    eco_textures_uploaded += 1
            if len(cache.conifer_sprig_normals_512) >= 512 * 512:
                sprig_conifer_nrm_slot = r_tex.value()[unsafe_offset=0].upload_bc5_normal_texture(cache.conifer_sprig_normals_512, 512, 512)
                if sprig_conifer_nrm_slot >= 0:
                    eco_textures_uploaded += 1
            if len(cache.palm_sprig_rgba_512) >= 512 * 512:
                var s_bytes = List[UInt8](capacity=512 * 512 * 4)
                for pi in range(512 * 512):
                    var c = cache.palm_sprig_rgba_512[pi]
                    s_bytes.append(UInt8((c >> 16) & 255))
                    s_bytes.append(UInt8((c >> 8) & 255))
                    s_bytes.append(UInt8(c & 255))
                    s_bytes.append(UInt8((c >> 24) & 255))
                sprig_palm_slot = r_tex.value()[unsafe_offset=0].upload_rgba8_texture(s_bytes, 512, 512)
                if sprig_palm_slot >= 0:
                    eco_textures_uploaded += 1
            if len(cache.palm_sprig_normals_512) >= 512 * 512:
                sprig_palm_nrm_slot = r_tex.value()[unsafe_offset=0].upload_bc5_normal_texture(cache.palm_sprig_normals_512, 512, 512)
                if sprig_palm_nrm_slot >= 0:
                    eco_textures_uploaded += 1

        # Materialize ALL `out.ecology_batches` instances with separate Bark/Leaf draws & `inst.tint` (`#079`)
        for bi in range(eco_batches):
            ref batch = out.ecology_batches.batches[bi]
            if len(batch.instances) == 0 or batch.asset_idx < 0 or batch.asset_idx >= len(out.ecology_batches.cache.assets):
                continue
            ref asset = out.ecology_batches.cache.assets[batch.asset_idx]
            var is_impostor = batch.lod_state == PLANT_LOD_IMPOSTOR
            var sub_protos = List[NativeMesh](capacity=2)
            var sub_kinds = List[Int](capacity=2)  # 0=Impostor, 1=Bark, 2=Leaf
            if is_impostor:
                var proto = NativeMesh()
                var rad = max(Float32(0.6), asset.impostor_radius)
                var c = asset.impostor_center
                var pts = [
                    Vec3(-rad, c.y - rad, 0.0), Vec3(rad, c.y - rad, 0.0),
                    Vec3(rad, c.y + rad, 0.0), Vec3(-rad, c.y + rad, 0.0),
                    Vec3(0.0, c.y - rad, -rad), Vec3(0.0, c.y - rad, rad),
                    Vec3(0.0, c.y + rad, rad), Vec3(0.0, c.y + rad, -rad),
                ]
                var uvs = [
                    Float32(0.0), Float32(1.0), Float32(1.0), Float32(1.0),
                    Float32(1.0), Float32(0.0), Float32(0.0), Float32(0.0),
                    Float32(0.0), Float32(1.0), Float32(1.0), Float32(1.0),
                    Float32(1.0), Float32(0.0), Float32(0.0), Float32(0.0),
                ]
                for pi in range(8):
                    proto.positions.append(pts[pi].x)
                    proto.positions.append(pts[pi].y)
                    proto.positions.append(pts[pi].z)
                    proto.normals.append(Float32(0.0))
                    proto.normals.append(Float32(1.0))
                    proto.normals.append(Float32(0.0))
                    proto.texcoords.append(uvs[pi * 2])
                    proto.texcoords.append(uvs[pi * 2 + 1])
                    proto.colors.append(UInt8(255))
                    proto.colors.append(UInt8(255))
                    proto.colors.append(UInt8(255))
                    proto.colors.append(UInt8(255))
                var qidx = [0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7]
                for qi in range(12):
                    proto.indices.append(qidx[qi])
                sub_protos.append(proto^)
                sub_kinds.append(0)
            else:
                if asset.trunk_mesh.triangle_count() > 0:
                    sub_protos.append(asset.trunk_mesh.copy())
                    sub_kinds.append(1)
                if asset.leaf_mesh.triangle_count() > 0:
                    sub_protos.append(asset.leaf_mesh.copy())
                    sub_kinds.append(2)
            if len(sub_protos) == 0:
                continue

            var imp_tex_slot = -1
            var r_imp = studio.app.resources.get_ptr_mut[ScalableRenderer]()
            if is_impostor and r_imp and asset.impostor_dim > 0 and len(asset.impostor_rgba) >= asset.impostor_dim * asset.impostor_dim:
                var idim = asset.impostor_dim
                var ibytes = List[UInt8](capacity=idim * idim * 4)
                for pi in range(idim * idim):
                    var c = asset.impostor_rgba[pi]
                    ibytes.append(UInt8((c >> 16) & 255))
                    ibytes.append(UInt8((c >> 8) & 255))
                    ibytes.append(UInt8(c & 255))
                    ibytes.append(UInt8((c >> 24) & 255))
                imp_tex_slot = r_imp.value()[unsafe_offset=0].upload_rgba8_texture(ibytes, idim, idim)
                if imp_tex_slot >= 0:
                    eco_textures_uploaded += 1

            var total_inst = len(batch.instances)
            eco_instances_placed += total_inst
            for sp_i in range(len(sub_protos)):
                ref proto = sub_protos[sp_i]
                var sub_kind = sub_kinds[sp_i]
                var nv = len(proto.positions) // 3
                var has_uvs = len(proto.texcoords) == nv * 2
                var has_cols = len(proto.colors) == nv * 4
                var chunk_inst = max(1, 200000 // max(1, nv))
                var chunk_idx = 0
                var start_i = 0
                while start_i < total_inst:
                    var end_i = min(total_inst, start_i + chunk_inst)
                    var batch_mesh = NativeMesh()
                    var v_off = 0
                    for ii in range(start_i, end_i):
                        ref inst = batch.instances[ii]
                        var cy = cos(inst.yaw_rad)
                        var sy = sin(inst.yaw_rad)
                        var sc = max(Float32(0.2), inst.scale)
                        var tr = max(Float32(0.0), min(Float32(2.0), inst.tint.x))
                        var tg = max(Float32(0.0), min(Float32(2.0), inst.tint.y))
                        var tb = max(Float32(0.0), min(Float32(2.0), inst.tint.z))
                        for vi in range(nv):
                            var lx = proto.positions[vi * 3 + 0] * sc
                            var ly = proto.positions[vi * 3 + 1] * sc
                            var lz = proto.positions[vi * 3 + 2] * sc
                            batch_mesh.positions.append(inst.x + lx * cy - lz * sy)
                            batch_mesh.positions.append(inst.y + ly)
                            batch_mesh.positions.append(inst.z + lx * sy + lz * cy)
                            if len(proto.normals) == nv * 3:
                                var nx = proto.normals[vi * 3 + 0]
                                var ny = proto.normals[vi * 3 + 1]
                                var nz = proto.normals[vi * 3 + 2]
                                batch_mesh.normals.append(nx * cy - nz * sy)
                                batch_mesh.normals.append(ny)
                                batch_mesh.normals.append(nx * sy + nz * cy)
                            else:
                                batch_mesh.normals.append(Float32(0.0))
                                batch_mesh.normals.append(Float32(1.0))
                                batch_mesh.normals.append(Float32(0.0))
                            if has_uvs:
                                batch_mesh.texcoords.append(proto.texcoords[vi * 2 + 0])
                                batch_mesh.texcoords.append(proto.texcoords[vi * 2 + 1])
                            var base_r = Float32(Int(proto.colors[vi * 4 + 0])) if has_cols else Float32(255.0)
                            var base_g = Float32(Int(proto.colors[vi * 4 + 1])) if has_cols else Float32(255.0)
                            var base_b = Float32(Int(proto.colors[vi * 4 + 2])) if has_cols else Float32(255.0)
                            var base_a = proto.colors[vi * 4 + 3] if has_cols else UInt8(255)
                            batch_mesh.colors.append(UInt8(max(0, min(255, Int(base_r * tr + Float32(0.5))))))
                            batch_mesh.colors.append(UInt8(max(0, min(255, Int(base_g * tg + Float32(0.5))))))
                            batch_mesh.colors.append(UInt8(max(0, min(255, Int(base_b * tb + Float32(0.5))))))
                            batch_mesh.colors.append(base_a)
                            eco_tint_vertices += 1
                        for ti in range(len(proto.indices)):
                            batch_mesh.indices.append(proto.indices[ti] + v_off)
                        v_off += nv
                    if len(batch_mesh.texcoords) > 0:
                        eco_uvs_preserved += len(batch_mesh.texcoords) // 2
                    var e_col = (
                        Vec3(0.38, 0.29, 0.22) if sub_kind == 1
                        else (Vec3(0.24, 0.48, 0.24) if sub_kind == 2 else Vec3(0.28, 0.44, 0.26))
                    )
                    var e_rough = Float32(0.88) if sub_kind == 1 else (Float32(0.72) if sub_kind == 2 else Float32(0.84))
                    var e_mid = 0
                    var r_eco = studio.app.resources.get_ptr_mut[ScalableRenderer]()
                    if r_eco:
                        var ma = MaterialAsset(base_color=e_col, roughness=e_rough, metallic=0.0)
                        if sub_kind == 0:
                            if imp_tex_slot >= 0:
                                ma.set_albedo_slot(imp_tex_slot)
                            ma.alpha_cutoff = Float32(0.45)
                        elif sub_kind == 1:
                            if bark_albedo_slot >= 0:
                                ma.set_albedo_slot(bark_albedo_slot)
                            if bark_normal_slot >= 0:
                                ma.set_normal_slot(bark_normal_slot)
                        else:
                            var sprig_slot = (
                                sprig_conifer_slot if asset.foliage_style == 1
                                else (sprig_palm_slot if asset.foliage_style == 2 else sprig_oak_slot)
                            )
                            var sprig_nrm = (
                                sprig_conifer_nrm_slot if asset.foliage_style == 1
                                else (sprig_palm_nrm_slot if asset.foliage_style == 2 else sprig_oak_nrm_slot)
                            )
                            if sprig_slot >= 0:
                                ma.set_albedo_slot(sprig_slot)
                            if sprig_nrm >= 0:
                                ma.set_normal_slot(sprig_nrm)
                            ma.alpha_cutoff = Float32(0.45)
                        var emat_id = r_eco.value()[unsafe_offset=0].register_material(ma)
                        e_mid = r_eco.value()[unsafe_offset=0].register_mesh(batch_mesh, emat_id, build_lods=False)
                    var tag = "Bark" if sub_kind == 1 else ("Leaf" if sub_kind == 2 else "Impostor")
                    var suffix = ("_C" + String(chunk_idx)) if chunk_idx > 0 else String("")
                    var eeid = studio.spawn_entity(
                        name="WorldRecipe_Ecology_" + tag + "_B" + String(bi) + suffix,
                        position=Vec3(0.0, 0.0, 0.0),
                        collider_half_extents=Vec3(Float32(1.0), Float32(1.5), Float32(1.0)),
                        base_color=e_col,
                        roughness=e_rough,
                        metallic=Float32(0.0),
                        mesh_id=e_mid,
                        record_undo=True,
                    )
                    if eeid >= 0:
                        eco_entities_spawned += 1
                        if sub_kind == 1:
                            eco_bark_draws += 1
                        elif sub_kind == 2:
                            eco_leaf_draws += 1
                    start_i = end_i
                    chunk_idx += 1
        studio.invalidate_capture_cache()

    # Sync live WorldRecipeGraph + RecipeCache HIT/MISS badges into PANEL_GRAPH_INSPECTOR
    if not studio.app.resources.has[GraphInspectorState]():
        studio.app.insert_resource(GraphInspectorState())
    var gi_wr_opt = studio.app.resources.get_ptr_mut[GraphInspectorState]()
    if gi_wr_opt:
        gi_wr_opt.value()[unsafe_offset=0].load_world_recipe(graph)

    return (
        False,
        '{"ok":true,"node_count":'
        + String(len(graph.nodes))
        + ',"cache_hits":'
        + String(out.nodes_cached)
        + ',"cooked_nodes":'
        + String(out.nodes_recomputed)
        + ',"terrain_triangles":'
        + String(terrain_tris)
        + ',"wfc_triangles":'
        + String(wfc_tris)
        + ',"ecology_plants":'
        + String(eco_plants)
        + ',"ecology_batches":'
        + String(eco_batches)
        + ',"ecology_entities_spawned":'
        + String(eco_entities_spawned)
        + ',"ecology_instances_placed":'
        + String(eco_instances_placed)
        + ',"ecology_textures_uploaded":'
        + String(eco_textures_uploaded)
        + ',"ecology_uvs_preserved":'
        + String(eco_uvs_preserved)
        + ',"ecology_atlases_baked":'
        + ("true" if eco_atlases_baked else "false")
        + ',"ecology_bark_draws":'
        + String(eco_bark_draws)
        + ',"ecology_leaf_draws":'
        + String(eco_leaf_draws)
        + ',"ecology_tint_vertices":'
        + String(eco_tint_vertices)
        + ',"settlement_wired_into_ecology":'
        + ("true" if (do_ecology and w_id >= 0) else "false")
        + ',"terrain_entity_id":'
        + String(terrain_eid)
        + ',"wfc_entity_id":'
        + String(wfc_eid)
        + ',"recipe_bytes":'
        + String(graph.to_json().byte_length())
        + ',"state_hash":'
        + json_quote(String(studio.state_hash()))
        + "}",
    )

@no_inline
def _tool_world_erode_terrain(doc: JsonDocument,
    args_node: Int,
    mut studio: FlintStudioState,
) -> Tuple[Bool, String]:
    """Wave 2 MCP v2 Bridge: creates and hydraulically/thermally erodes a `TerrainField` into a live Studio mesh."""
    var grid_size = max(8, min(64, doc.integer(doc.object_get(args_node, "grid_size") if args_node >= 0 else -1, 24)))
    var cell_m = Float32(doc.number(doc.object_get(args_node, "cell_size_m") if args_node >= 0 else -1, 1.5))
    var amp_m = Float32(doc.number(doc.object_get(args_node, "amplitude_m") if args_node >= 0 else -1, 8.0))
    var droplets = max(0, min(10000, doc.integer(doc.object_get(args_node, "droplets") if args_node >= 0 else -1, 500)))
    var thermal_iters = max(0, min(64, doc.integer(doc.object_get(args_node, "thermal_iters") if args_node >= 0 else -1, 8)))
    var seed = doc.integer(doc.object_get(args_node, "seed") if args_node >= 0 else -1, 1337)
    var name = doc.text(doc.object_get(args_node, "name") if args_node >= 0 else -1, "ErodedTerrain")

    var tf = TerrainField.from_procedural_noise(
        grid_size, grid_size, max(Float32(0.25), cell_m), max(Float32(0.5), amp_m), Float32(0.06), Float32(0.35), seed
    )
    var mass_before = tf.total_mass()
    var hcfg = HydraulicErosionConfig()
    hcfg.num_droplets = droplets
    hcfg.seed = max(1, seed)
    var hstats = tf.erode_hydraulic(hcfg)
    var tcfg = ThermalErosionConfig()
    tcfg.iterations = thermal_iters
    var tstats = tf.erode_thermal(tcfg)
    tf.compute_splat_weights_u24()
    var mesh = tf.to_native_mesh()
    var mass_after = tf.total_mass()

    var mesh_id = 0
    var rend_opt = studio.app.resources.get_ptr_mut[ScalableRenderer]()
    if rend_opt and mesh.triangle_count() > 0:
        var mat_id = rend_opt.value()[unsafe_offset=0].register_material(
            MaterialAsset(base_color=Vec3(0.46, 0.50, 0.38), roughness=0.90, metallic=0.0)
        )
        mesh_id = rend_opt.value()[unsafe_offset=0].register_mesh(mesh, mat_id, build_lods=False)
    var eid = studio.spawn_entity(
        name=name,
        position=Vec3(0.0, 0.0, 0.0),
        collider_half_extents=Vec3(Float32(grid_size) * cell_m * Float32(0.5), amp_m * Float32(0.5), Float32(grid_size) * cell_m * Float32(0.5)),
        base_color=Vec3(0.46, 0.50, 0.38),
        roughness=Float32(0.90),
        metallic=Float32(0.0),
        mesh_id=mesh_id,
        record_undo=True,
    )
    studio.invalidate_capture_cache()
    return (
        False,
        '{"ok":true,"name":'
        + json_quote(name)
        + ',"grid_size":'
        + String(grid_size)
        + ',"droplets":'
        + String(droplets)
        + ',"thermal_iters":'
        + String(thermal_iters)
        + ',"eroded_mass":'
        + _fmt_json_f64(Float64(hstats.total_eroded + tstats.total_eroded))
        + ',"mass_before":'
        + _fmt_json_f64(mass_before)
        + ',"mass_after":'
        + _fmt_json_f64(mass_after)
        + ',"vertex_count":'
        + String(mesh.vertex_count())
        + ',"triangle_count":'
        + String(mesh.triangle_count())
        + ',"entity_id":'
        + String(eid)
        + ',"state_hash":'
        + json_quote(String(studio.state_hash()))
        + "}",
    )

@no_inline
def _tool_world_generate_wfc(doc: JsonDocument,
    args_node: Int,
    mut studio: FlintStudioState,
) -> Tuple[Bool, String]:
    """Wave 2 MCP v2 Bridge: solves a 3D `WfcGrid3D` architectural settlement and spawns its live mesh."""
    var nx = max(1, min(12, doc.integer(doc.object_get(args_node, "nx") if args_node >= 0 else -1, 4)))
    var ny = max(1, min(4, doc.integer(doc.object_get(args_node, "ny") if args_node >= 0 else -1, 2)))
    var nz = max(1, min(12, doc.integer(doc.object_get(args_node, "nz") if args_node >= 0 else -1, 4)))
    var cell_size = Float32(doc.number(doc.object_get(args_node, "cell_size") if args_node >= 0 else -1, 4.0))
    var seed = doc.integer(doc.object_get(args_node, "seed") if args_node >= 0 else -1, 42)
    var name = doc.text(doc.object_get(args_node, "name") if args_node >= 0 else -1, "WfcSettlement")
    var origin_r = _parse_vec3_arg(doc, doc.object_get(args_node, "origin") if args_node >= 0 else -1, Vec3(0.0, 0.0, 0.0))

    var tileset = WfcTileSet.settlement_preset()
    var grid = WfcGrid3D(nx, ny, nz, tileset)
    var solved = grid.solve(seed=seed, max_backtracks=512)
    var mesh = build_wfc_settlement_mesh(grid, solved, origin_r[1], max(Float32(1.0), cell_size), Float32(3.5))
    var mesh_id = 0
    var rend_opt = studio.app.resources.get_ptr_mut[ScalableRenderer]()
    if rend_opt and mesh.triangle_count() > 0:
        var mat_id = rend_opt.value()[unsafe_offset=0].register_material(
            MaterialAsset(base_color=Vec3(0.74, 0.68, 0.60), roughness=0.78, metallic=0.04)
        )
        mesh_id = rend_opt.value()[unsafe_offset=0].register_mesh(mesh, mat_id, build_lods=False)
    var eid = studio.spawn_entity(
        name=name,
        position=origin_r[1],
        collider_half_extents=Vec3(Float32(nx) * cell_size * Float32(0.5), Float32(ny) * Float32(1.75), Float32(nz) * cell_size * Float32(0.5)),
        base_color=Vec3(0.74, 0.68, 0.60),
        roughness=Float32(0.78),
        metallic=Float32(0.04),
        mesh_id=mesh_id,
        record_undo=True,
    )
    studio.invalidate_capture_cache()
    return (
        False,
        '{"ok":true,"name":'
        + json_quote(name)
        + ',"solved":'
        + ("true" if solved.solved else "false")
        + ',"backtracks":'
        + String(solved.backtracks)
        + ',"tile_count":'
        + String(len(solved.cells))
        + ',"vertex_count":'
        + String(mesh.vertex_count())
        + ',"triangle_count":'
        + String(mesh.triangle_count())
        + ',"entity_id":'
        + String(eid)
        + ',"state_hash":'
        + json_quote(String(studio.state_hash()))
        + "}",
    )

@no_inline
def _tool_gameplay_configure_entity(doc: JsonDocument,
    args_node: Int,
    mut studio: FlintStudioState,
) -> Tuple[Bool, String]:
    """Wave 2 MCP v2 Bridge: attaches/configures `flint.gameplay` Combat, Hitbox/Hurtbox, QuestLog & Inventory ECS components."""
    var eid = _resolve_entity_ref(studio, doc, args_node, "entity_id", "editor_id")
    if eid < 0 or not studio.is_alive_id(eid):
        return (True, '{"ok":false,"error":"gameplay.configure_entity requires a valid entity_id or editor_id"}')
    var ent = studio.resolve_entity(eid)
    if not ent.valid() or not studio.app.world.is_alive(ent):
        return (True, '{"ok":false,"error":"entity handle not alive in ECS world"}')

    var max_hp = Float32(doc.number(doc.object_get(args_node, "max_hp") if args_node >= 0 else -1, 100.0))
    var max_stamina = Float32(doc.number(doc.object_get(args_node, "max_stamina") if args_node >= 0 else -1, 100.0))
    var add_hitbox = doc.boolean(doc.object_get(args_node, "hitbox") if args_node >= 0 else -1, True)
    var add_hurtbox = doc.boolean(doc.object_get(args_node, "hurtbox") if args_node >= 0 else -1, True)
    var add_quest = doc.boolean(doc.object_get(args_node, "quest_log") if args_node >= 0 else -1, False)
    var add_inv = doc.boolean(doc.object_get(args_node, "inventory") if args_node >= 0 else -1, False)
    var dmg = Float32(doc.number(doc.object_get(args_node, "base_damage") if args_node >= 0 else -1, 20.0))
    var quest_id = doc.text(doc.object_get(args_node, "quest_id") if args_node >= 0 else -1, "")

    _ = studio.app.world.register_component[CombatStateComponent]()
    var cs = CombatStateComponent(max(Float32(1.0), max_hp), max(Float32(1.0), max_stamina))
    _ = studio.app.world.insert[CombatStateComponent](ent, cs^)

    if add_hitbox:
        _ = studio.app.world.register_component[HitboxComponent]()
        var hb = HitboxComponent()
        hb.base_damage = max(Float32(0.0), dmg)
        _ = studio.app.world.insert[HitboxComponent](ent, hb^)
    if add_hurtbox:
        _ = studio.app.world.register_component[HurtboxComponent]()
        _ = studio.app.world.insert[HurtboxComponent](ent, HurtboxComponent())
    if add_quest or quest_id.byte_length() > 0:
        _ = studio.app.world.register_component[QuestLogComponent]()
        var ql = QuestLogComponent()
        if quest_id.byte_length() > 0:
            ql.set_quest_state(quest_id, 1)
        _ = studio.app.world.insert[QuestLogComponent](ent, ql^)
    if add_inv:
        _ = studio.app.world.register_component[InventoryComponent]()
        _ = studio.app.world.insert[InventoryComponent](ent, InventoryComponent())

    return (
        False,
        '{"ok":true,"entity_id":'
        + String(eid)
        + ',"editor_id":'
        + String(studio.editor_id_of(eid))
        + ',"max_hp":'
        + _fmt_json_f64(Float64(max_hp))
        + ',"max_stamina":'
        + _fmt_json_f64(Float64(max_stamina))
        + ',"hitbox":'
        + ("true" if add_hitbox else "false")
        + ',"hurtbox":'
        + ("true" if add_hurtbox else "false")
        + ',"quest_log":'
        + ("true" if (add_quest or quest_id.byte_length() > 0) else "false")
        + ',"inventory":'
        + ("true" if add_inv else "false")
        + ',"state_hash":'
        + json_quote(String(studio.state_hash()))
        + "}",
    )

@no_inline
def _tool_physics_make_destructible(doc: JsonDocument,
    args_node: Int,
    mut studio: FlintStudioState,
) -> Tuple[Bool, String]:
    """Wave 2 MCP v2 Bridge: fractures a Studio entity into Voronoi shards (`fracture_box_voronoi`) with optional blast test."""
    var eid = _resolve_entity_ref(studio, doc, args_node, "entity_id", "editor_id")
    if eid < 0 or not studio.is_alive_id(eid):
        return (True, '{"ok":false,"error":"physics.make_destructible requires a valid entity_id or editor_id"}')
    var shard_count = max(2, min(32, doc.integer(doc.object_get(args_node, "shard_count") if args_node >= 0 else -1, 8)))
    var density = Float32(doc.number(doc.object_get(args_node, "density") if args_node >= 0 else -1, 2400.0))
    var bond_str = Float32(doc.number(doc.object_get(args_node, "bond_strength") if args_node >= 0 else -1, 15.0))
    var blast_imp = Float32(doc.number(doc.object_get(args_node, "blast_impulse") if args_node >= 0 else -1, 0.0))
    var spawn_shards = doc.boolean(doc.object_get(args_node, "spawn_shards") if args_node >= 0 else -1, False)
    var seed = max(1, doc.integer(doc.object_get(args_node, "seed") if args_node >= 0 else -1, 77))

    var pos = studio.entities[eid].translation
    var he = Vec3(
        max(Float32(0.1), abs(studio.entities[eid].collider_half_extents.x * studio.entities[eid].scale.x)),
        max(Float32(0.1), abs(studio.entities[eid].collider_half_extents.y * studio.entities[eid].scale.y)),
        max(Float32(0.1), abs(studio.entities[eid].collider_half_extents.z * studio.entities[eid].scale.z)),
    )
    var cluster = fracture_box_voronoi(
        Vec3(-he.x, -he.y, -he.z),
        he,
        shard_count,
        max(Float32(10.0), density),
        max(Float32(0.1), bond_str),
        seed,
    )
    var detached = 0
    if blast_imp > Float32(0.0):
        var phys = PhysicsWorld()
        var foley_bank = ModalFoleyBank()
        var foley = cluster.apply_blast_impulse(
            Vec3(0.0, 0.0, 0.0), he.length() * Float32(2.0), blast_imp, phys, foley_bank
        )
        detached = cluster.detached_count()
        _ = foley
    var spawned_n = 0
    if spawn_shards:
        var rend_opt = studio.app.resources.get_ptr_mut[ScalableRenderer]()
        var col = studio.entities[eid].base_color
        for si in range(len(cluster.shards)):
            ref sh = cluster.shards[si]
            var sh_mid = 0
            if rend_opt and sh.mesh.triangle_count() > 0:
                var mat_id = rend_opt.value()[unsafe_offset=0].register_material(
                    MaterialAsset(base_color=col, roughness=0.82, metallic=0.05)
                )
                sh_mid = rend_opt.value()[unsafe_offset=0].register_mesh(sh.mesh, mat_id, build_lods=False)
            var s_eid = studio.spawn_entity(
                name=studio.entities[eid].name + "_Shard_" + String(si),
                position=pos + sh.center_of_mass,
                collider_half_extents=Vec3(0.18, 0.18, 0.18),
                base_color=col,
                roughness=Float32(0.82),
                metallic=Float32(0.05),
                mesh_id=sh_mid,
                record_undo=True,
            )
            if s_eid >= 0:
                spawned_n += 1
        studio.invalidate_capture_cache()

    return (
        False,
        '{"ok":true,"entity_id":'
        + String(eid)
        + ',"shard_count":'
        + String(len(cluster.shards))
        + ',"bond_count":'
        + String(len(cluster.bonds))
        + ',"intact_bonds":'
        + String(cluster.intact_bond_count())
        + ',"detached_shards":'
        + String(detached)
        + ',"spawned_shards":'
        + String(spawned_n)
        + ',"state_hash":'
        + json_quote(String(studio.state_hash()))
        + "}",
    )

@no_inline
def _tool_audio_configure_spatial(doc: JsonDocument,
    args_node: Int,
    mut studio: FlintStudioState,
) -> Tuple[Bool, String]:
    """Wave 2 MCP v2 Bridge: configures FOA Ambisonics biome soundscape + procedural room convolution IR."""
    var wind = Float32(doc.number(doc.object_get(args_node, "wind") if args_node >= 0 else -1, 0.45))
    var rain = Float32(doc.number(doc.object_get(args_node, "rain") if args_node >= 0 else -1, 0.25))
    var biome_blend = Float32(doc.number(doc.object_get(args_node, "biome_blend") if args_node >= 0 else -1, 0.5))
    var rt60 = Float32(doc.number(doc.object_get(args_node, "rt60_sec") if args_node >= 0 else -1, 1.4))
    var wet_mix = Float32(doc.number(doc.object_get(args_node, "wet_mix") if args_node >= 0 else -1, 0.35))
    var seed_i = max(1, doc.integer(doc.object_get(args_node, "seed") if args_node >= 0 else -1, 42))
    var wind_clamped = max(Float32(0.0), min(Float32(1.0), wind))
    var rain_clamped = max(Float32(0.0), min(Float32(1.0), rain))
    var blend_clamped = max(Float32(0.0), min(Float32(1.0), biome_blend))

    var weather = BiomeWeatherState()
    weather.wind_speed_mps = wind_clamped * Float32(25.0)
    weather.rain_intensity = rain_clamped
    weather.foliage_density = blend_clamped
    weather.wetness = min(Float32(1.0), rain_clamped * Float32(0.85))

    var gen = BiomeSoundscapeGenerator(48000.0, UInt64(seed_i))
    var bus = FoaBus(256)
    gen.render_foa(weather, bus)
    var foa_energy = bus.total_energy()

    var ir_l = synthesize_procedural_room_ir(max(Float32(0.1), rt60), Float32(12.0), Float32(48000.0), 4096, seed_i)
    var ir_r = synthesize_procedural_room_ir(max(Float32(0.1), rt60), Float32(12.0), Float32(48000.0), 4096, seed_i + 1)
    var conv = StereoPartitionedConvolver(256, max(Float32(0.0), min(Float32(1.0), wet_mix)))
    conv.load_stereo_ir(ir_l, ir_r)

    _ = studio.pie_tweaks.number("audio.wind", wind_clamped, Float32(0.0), Float32(1.0))
    _ = studio.pie_tweaks.number("audio.rain", rain_clamped, Float32(0.0), Float32(1.0))
    _ = studio.pie_tweaks.number("audio.rt60_sec", rt60, Float32(0.1), Float32(6.0))
    _ = studio.pie_tweaks.number("audio.wet_mix", wet_mix, Float32(0.0), Float32(1.0))

    return (
        False,
        '{"ok":true,"wind":'
        + _fmt_json_f64(Float64(wind_clamped))
        + ',"rain":'
        + _fmt_json_f64(Float64(rain_clamped))
        + ',"biome_blend":'
        + _fmt_json_f64(Float64(blend_clamped))
        + ',"rt60_sec":'
        + _fmt_json_f64(Float64(rt60))
        + ',"wet_mix":'
        + _fmt_json_f64(Float64(wet_mix))
        + ',"foa_energy":'
        + _fmt_json_f64(foa_energy)
        + ',"ir_samples":'
        + String(len(ir_l))
        + "}",
    )

@no_inline
def _tool_audio_eval_cycles_pattern(doc: JsonDocument,
    args_node: Int,
    mut studio: FlintStudioState,
) -> Tuple[Bool, String]:
    """Audio Copilot MCP v2: parses & evaluates a Cycles pattern into PANEL_AUDIO_DECK + live
    AudioServer and returns real Hann-FFT band energies, BS.1770 LUFS & clipping diagnostics."""
    var code = doc.text(doc.object_get(args_node, "code") if args_node >= 0 else -1, "")
    if code.byte_length() == 0:
        return (True, '{"ok":false,"error":"audio.eval_cycles_pattern requires non-empty code"}')
    var bpm = Float32(doc.number(doc.object_get(args_node, "bpm") if args_node >= 0 else -1, -1.0))
    var dur = Float32(doc.number(doc.object_get(args_node, "duration_sec") if args_node >= 0 else -1, 0.35))
    var cutoff = Float32(doc.number(doc.object_get(args_node, "cutoff_scale") if args_node >= 0 else -1, -1.0))
    var bus_gain = Float32(doc.number(doc.object_get(args_node, "bus_gain") if args_node >= 0 else -1, -1.0))

    if not studio.app.resources.has[AudioDeckPanelState]():
        studio.app.insert_resource(AudioDeckPanelState())
    var ad_opt = studio.app.resources.get_ptr_mut[AudioDeckPanelState]()
    if not ad_opt:
        return (True, '{"ok":false,"error":"AudioDeckPanelState unavailable"}')
    ref ad = ad_opt.value()[unsafe_offset=0]
    if cutoff > Float32(0.05) and isfinite(cutoff):
        ad.cutoff_scale = max(Float32(0.1), min(Float32(4.0), cutoff))
    if bus_gain >= Float32(0.0) and isfinite(bus_gain):
        ad.bus_gains[2] = max(Float32(0.0), min(Float32(2.0), bus_gain))

    var ev = ad.eval_and_analyze_cycles(code, bpm, dur, 48000)
    if not ev[0]:
        return (True, '{"ok":false,"error":' + json_quote(ev[1]) + "}")
    var srv_opt = studio.app.resources.get_ptr_mut[AudioServer]()
    if srv_opt:
        ad.sync_to_audio_server(srv_opt.value()[unsafe_offset=0])

    return (
        False,
        '{"ok":true,"bpm":'
        + _fmt_json_f64(Float64(ad.bpm))
        + ',"track_count":'
        + String(ad.track_count)
        + ',"eval_count":'
        + String(ad.eval_count)
        + ',"cycle_phase":'
        + _fmt_json_f64(Float64(ad.cycle_phase))
        + ',"spectrum_lufs":'
        + ad.last_report.to_json()
        + "}",
    )

@no_inline
def _tool_audio_inspect_spectrum_lufs(doc: JsonDocument,
    args_node: Int,
    mut studio: FlintStudioState,
) -> Tuple[Bool, String]:
    """Audio Copilot MCP v2: inspects active AudioDeck Cycles + FOA soundscape mix via real
    Hann-FFT 8-band energy, BS.1770-4 LUFS, true peak dBTP & clipping diagnostics."""
    var dur = Float32(doc.number(doc.object_get(args_node, "duration_sec") if args_node >= 0 else -1, 0.35))
    var inc_biome = doc.boolean(doc.object_get(args_node, "include_biome") if args_node >= 0 else -1, True)
    var target_lufs = Float32(doc.number(doc.object_get(args_node, "target_lufs") if args_node >= 0 else -1, -16.0))
    var lufs_tol = max(Float32(0.5), Float32(doc.number(doc.object_get(args_node, "lufs_tolerance") if args_node >= 0 else -1, 6.0)))
    var max_peak = Float32(doc.number(doc.object_get(args_node, "max_peak_dbtp") if args_node >= 0 else -1, -0.1))

    if not studio.app.resources.has[AudioDeckPanelState]():
        studio.app.insert_resource(AudioDeckPanelState())
    var ad_opt = studio.app.resources.get_ptr_mut[AudioDeckPanelState]()
    if not ad_opt:
        return (True, '{"ok":false,"error":"AudioDeckPanelState unavailable"}')
    ref ad = ad_opt.value()[unsafe_offset=0]
    var rep = ad.inspect_mix_spectrum_lufs(dur, 48000, inc_biome)
    var lufs_ok = abs(rep.integrated_lufs - target_lufs) <= lufs_tol
    var peak_ok = (not rep.has_clipping()) and rep.true_peak_dbtp <= max_peak

    return (
        False,
        '{"ok":true,"loudness_in_range":'
        + ("true" if lufs_ok else "false")
        + ',"peak_ok":'
        + ("true" if peak_ok else "false")
        + ',"target_lufs":'
        + _fmt_json_f64(Float64(target_lufs))
        + ',"report":'
        + rep.to_json()
        + "}",
    )

@no_inline
def _tool_studio_inspect_graph(doc: JsonDocument,
    args_node: Int,
    mut studio: FlintStudioState,
) -> Tuple[Bool, String]:
    """Read/Debug-First `PANEL_GRAPH_INSPECTOR` MCP: inspects live SurfaceShader SSA IR,
    BehaviorTree node states, or WorldRecipeGraph DAG caches + safe F6 param tweak & Eject to Mojo."""
    var raw_mode = String(doc.text(doc.object_get(args_node, "mode") if args_node >= 0 else -1, "").strip()).lower()
    var eject_mojo = doc.boolean(doc.object_get(args_node, "eject_mojo") if args_node >= 0 else -1, False)
    var param_name = doc.text(doc.object_get(args_node, "param_name") if args_node >= 0 else -1, "")
    var param_val = Float32(doc.number(doc.object_get(args_node, "param_value") if args_node >= 0 else -1, 0.0))

    if not studio.app.resources.has[GraphInspectorState]():
        studio.app.insert_resource(GraphInspectorState())
    var gi_opt = studio.app.resources.get_ptr_mut[GraphInspectorState]()
    if not gi_opt:
        return (True, '{"ok":false,"error":"GraphInspectorState unavailable"}')
    ref gi = gi_opt.value()[unsafe_offset=0]

    if raw_mode == "shader_ir" or (raw_mode.byte_length() == 0 and gi.mode == GRAPH_MODE_SHADER_IR and len(gi.nodes) == 0):
        var sh = SurfaceShader(
            studio.active_shader_name if studio.active_shader_name.byte_length() > 0 else String("studio_pbr"),
            _mcp_eval_shader_pbr,
            shading_model=SURFACE_SHADING_PBR_STANDARD,
        )
        var ir = sh.compile_ir()
        gi.load_shader_ir(ir)
    elif raw_mode == "behavior_tree":
        var eid = _resolve_entity_ref(studio, doc, args_node, "entity_id", "editor_id")
        if eid < 0:
            for i in range(len(studio.entities)):
                if studio.entities[i].alive:
                    var e = studio.resolve_entity(i)
                    if e.valid() and studio.app.world.has[BehaviorTreeComponent](e):
                        eid = i
                        break
        if eid >= 0 and studio.is_alive_id(eid):
            var e = studio.resolve_entity(eid)
            var bt_opt = studio.app.world.get_ptr[BehaviorTreeComponent](e)
            if bt_opt:
                ref btc = bt_opt.value()[unsafe_offset=0]
                gi.load_behavior_tree(btc.tree, btc.state, btc.blackboard, studio.entities[eid].name)
            else:
                gi.mode = GRAPH_MODE_BEHAVIOR_TREE
        else:
            gi.mode = GRAPH_MODE_BEHAVIOR_TREE
    elif raw_mode == "world_recipe":
        if gi.mode != GRAPH_MODE_WORLD_RECIPE or len(gi.nodes) == 0:
            var g = WorldRecipeGraph()
            var t_id = g.add_node("Terrain", RECIPE_OP_TERRAIN, 1337)
            _ = g.set_param(t_id, "amplitude_m", Float32(10.0), Float32(1.0), Float32(40.0))
            var w_in = List[Int](capacity=1)
            w_in.append(t_id)
            _ = g.add_node("Settlement", RECIPE_OP_WFC_SETTLEMENT, 1338, w_in)
            _ = g.evaluate()
            gi.load_world_recipe(g)

    var param_updated = False
    if param_name.byte_length() > 0:
        for pi in range(len(gi.params)):
            if gi.params[pi].name == param_name:
                var clamped = max(gi.params[pi].min_val, min(gi.params[pi].max_val, param_val))
                gi.params[pi].value = clamped
                _ = studio.pie_tweaks.number("graph." + param_name, clamped, gi.params[pi].min_val, gi.params[pi].max_val)
                param_updated = True
                break

    var ejected_path = String("")
    var ejected_src = String("")
    if eject_mojo:
        var ej = gi.eject_to_mojo()
        ejected_path = ej[0]
        ejected_src = ej[1]

    return (
        False,
        '{"ok":true,"param_updated":'
        + ("true" if param_updated else "false")
        + ',"ejected_path":'
        + json_quote(ejected_path)
        + ',"ejected_source":'
        + json_quote(ejected_src)
        + ',"graph":'
        + gi.to_json()
        + "}",
    )

@no_inline
def _tool_flook_set_wipe(workspace_root: String, doc: JsonDocument,
    args_node: Int,
    mut studio: FlintStudioState,
) -> Tuple[Bool, String]:
    """Controls docked `.flook` Lookdev 2.0 Drawer, A/B wipe curtain slider (`0.0..1.0`),
    presets, and `.flook` save/load."""
    if not studio.app.resources.has[FlookDrawerState]():
        var init_fk = FlookDrawerState()
        init_fk.profile = studio.flook_profile.copy()
        studio.app.insert_resource(init_fk^)
    var fk_opt = studio.app.resources.get_ptr_mut[FlookDrawerState]()
    if not fk_opt:
        return (True, '{"ok":false,"error":"FlookDrawerState unavailable"}')
    ref fk = fk_opt.value()[unsafe_offset=0]

    var en_n = doc.object_get(args_node, "enabled") if args_node >= 0 else -1
    if en_n >= 0:
        fk.wipe_enabled = doc.boolean(en_n, fk.wipe_enabled)
    var wx_n = doc.object_get(args_node, "wipe_x_norm") if args_node >= 0 else -1
    if wx_n >= 0:
        var wx = Float32(doc.number(wx_n, Float64(fk.wipe_x_norm)))
        if isfinite(wx):
            fk.wipe_x_norm = max(Float32(0.0), min(Float32(1.0), wx))

    var preset_s = String(doc.text(doc.object_get(args_node, "preset") if args_node >= 0 else -1, "").strip()).lower()
    var applied = False
    if preset_s == "spiderverse" or preset_s == "spiderverse_halftone":
        fk.select_preset(FLOOK_PRESET_SPIDERVERSE)
        applied = True
    elif preset_s == "arcane" or preset_s == "arcane_painterly":
        fk.select_preset(FLOOK_PRESET_ARCANE)
        applied = True
    elif preset_s == "ghibli" or preset_s == "ghibli_watercolor":
        fk.select_preset(FLOOK_PRESET_GHIBLI)
        applied = True
    elif preset_s == "moebius" or preset_s == "moebius_ink":
        fk.select_preset(FLOOK_PRESET_MOEBIUS)
        applied = True
    elif preset_s == "neutral" or preset_s == "studio_neutral":
        fk.select_preset(FLOOK_PRESET_NEUTRAL)
        applied = True

    var load_p = doc.text(doc.object_get(args_node, "load_path") if args_node >= 0 else -1, "")
    if load_p.byte_length() > 0:
        try:
            var abs_l = _sanitize_workspace_path(workspace_root, load_p)
            if not fk.load_from_file(abs_l):
                return (True, '{"ok":false,"error":' + json_quote(fk.last_io_message) + "}")
            applied = True
        except e:
            return (True, '{"ok":false,"error":' + json_quote(String(e)) + "}")

    if applied:
        studio.flook_profile = fk.profile.copy()
        studio.stylized_lookdev = fk.profile.config.copy()
        var rpost_opt = studio.app.resources.get_ptr_mut[ScalableRenderer]()
        if rpost_opt:
            rpost_opt.value()[unsafe_offset=0].set_stylized_lookdev(studio.stylized_lookdev)

    var save_p = doc.text(doc.object_get(args_node, "save_path") if args_node >= 0 else -1, "")
    var saved_ok = False
    if save_p.byte_length() > 0:
        try:
            var abs_s = sanitize_output_path(workspace_root, save_p)
            var pdir = parent_directory(abs_s)
            if pdir.byte_length() > 0 and pdir != ".":
                _ = make_dirs(pdir)
            saved_ok = fk.save_to_file(abs_s)
        except e:
            return (True, '{"ok":false,"error":' + json_quote(String(e)) + "}")

    return (
        False,
        '{"ok":true,"saved":'
        + ("true" if saved_ok else "false")
        + ',"drawer":'
        + fk.to_json()
        + "}",
    )

@no_inline
def _tool_gym_control(workspace_root: String, doc: JsonDocument,
    args_node: Int,
    mut studio: FlintStudioState,
) -> Tuple[Bool, String]:
    """Controls live 64-arena `PANEL_FLINTGYM` (step, pause/resume, reward sculpting, `.safetensors` export)."""
    var action = String(doc.text(doc.object_get(args_node, "action") if args_node >= 0 else -1, "status").strip()).lower()
    var num_arenas = max(4, min(256, doc.integer(doc.object_get(args_node, "num_arenas") if args_node >= 0 else -1, 64)))
    if not studio.app.resources.has[FlintGymPanelState]():
        studio.app.insert_resource(FlintGymPanelState(num_arenas=num_arenas))
    var fg_opt = studio.app.resources.get_ptr_mut[FlintGymPanelState]()
    if not fg_opt:
        return (True, '{"ok":false,"error":"FlintGymPanelState unavailable"}')
    ref fg = fg_opt.value()[unsafe_offset=0]

    var p_n = doc.object_get(args_node, "pose_track") if args_node >= 0 else -1
    if p_n >= 0: fg.w_pose_track = max(Float32(0.0), min(Float32(5.0), Float32(doc.number(p_n, 1.0))))
    var v_n = doc.object_get(args_node, "velocity_track") if args_node >= 0 else -1
    if v_n >= 0: fg.w_velocity_track = max(Float32(0.0), min(Float32(5.0), Float32(doc.number(v_n, 1.0))))
    var e_n = doc.object_get(args_node, "energy_penalty") if args_node >= 0 else -1
    if e_n >= 0: fg.w_energy_penalty = max(Float32(0.0), min(Float32(2.0), Float32(doc.number(e_n, 0.15))))
    var u_n = doc.object_get(args_node, "upright_bonus") if args_node >= 0 else -1
    if u_n >= 0: fg.w_upright_bonus = max(Float32(0.0), min(Float32(5.0), Float32(doc.number(u_n, 1.0))))
    var a_n = doc.object_get(args_node, "amp_style") if args_node >= 0 else -1
    if a_n >= 0: fg.w_amp_style = max(Float32(0.0), min(Float32(3.0), Float32(doc.number(a_n, 0.5))))

    if action == "pause":
        fg.running = False
    elif action == "resume":
        fg.running = True
    elif action == "step":
        var iters = max(1, min(8, doc.integer(doc.object_get(args_node, "iterations") if args_node >= 0 else -1, 1)))
        _ = fg.step_training_iterations(iters)
    elif action == "export_policy":
        var raw_ep = doc.text(doc.object_get(args_node, "export_path") if args_node >= 0 else -1, "build/flintgym_policy.safetensors")
        try:
            var abs_ep = sanitize_output_path(workspace_root, raw_ep)
            var pdir = parent_directory(abs_ep)
            if pdir.byte_length() > 0 and pdir != ".":
                _ = make_dirs(pdir)
            _ = fg.export_policy_safetensors(abs_ep)
        except e:
            return (True, '{"ok":false,"error":' + json_quote("policy export failed: " + String(e)) + "}")

    return (False, '{"ok":true,"action":' + json_quote(action) + ',"gym":' + fg.to_json() + "}")



@no_inline
def _post_loopback_ide_open(
    bridge_url: String,
    token: String,
    safe_path: String,
    line: Int,
    col: Int,
) -> Bool:
    """Sends an authenticated HTTP POST `/api/ide/open` strictly to a loopback `127.0.0.1:<port>` dev-bridge."""
    var rest = bridge_url
    if rest.startswith("http://"):
        var stripped = String(rest[byte=7:])
        rest = stripped^
    var slash = rest.find("/").or_else(-1)
    if slash >= 0:
        var hostport = String(rest[byte=0:slash])
        rest = hostport^
    var colon = rest.find(":").or_else(-1)
    if colon <= 0:
        return False
    var host = String(rest[byte=0:colon])
    if host != "127.0.0.1" and host != "localhost":
        return False
    var port_s = String(rest[byte = colon + 1 :])
    var port = 0
    for b in port_s.as_bytes():
        if b < 48 or b > 57:
            return False
        port = port * 10 + Int(b - 48)
    if port <= 0 or port > 65535:
        return False

    var sock = external_call["socket", Int32](Int32(2), Int32(1), Int32(0))  # AF_INET, SOCK_STREAM
    if sock < 0:
        return False
    # Set 1s send/recv timeout (struct timeval { tv_sec=1, tv_usec=0 } = 16 bytes on 64-bit Linux)
    var tv = List[UInt8](length=16, fill=0)
    tv[0] = 1
    _ = external_call["setsockopt", Int32](sock, Int32(1), Int32(20), tv.unsafe_ptr(), UInt32(16))  # SO_RCVTIMEO
    _ = external_call["setsockopt", Int32](sock, Int32(1), Int32(21), tv.unsafe_ptr(), UInt32(16))  # SO_SNDTIMEO

    var addr = List[UInt8](length=16, fill=0)
    addr[0] = 2  # AF_INET (LE)
    addr[1] = 0
    addr[2] = UInt8((port >> 8) & 0xFF)
    addr[3] = UInt8(port & 0xFF)
    addr[4] = 127
    addr[5] = 0
    addr[6] = 0
    addr[7] = 1
    var cr = external_call["connect", Int32](sock, addr.unsafe_ptr(), UInt32(16))
    if cr != 0:
        _ = external_call["close", Int32](sock)
        return False

    var authority = "127.0.0.1:" + String(port)
    var body = (
        '{"path":' + json_quote(safe_path) + ',"line":' + String(line) + ',"col":' + String(col) + "}"
    )
    var req = (
        "POST /api/ide/open HTTP/1.1\r\n"
        + "Host: " + authority + "\r\n"
        + "X-Flint-Token: " + token + "\r\n"
        + "Content-Type: application/json\r\n"
        + "Content-Length: " + String(body.byte_length()) + "\r\n"
        + "Connection: close\r\n\r\n"
        + body
    )
    var req_bytes = List[UInt8](capacity=req.byte_length())
    for b in req.as_bytes():
        req_bytes.append(b)
    var sent_ok = send_span_bounded(Int(sock), Span(req_bytes), timeout_ms=1000, is_socket=True)
    var ok = False
    if sent_ok:
        var resp_buf = List[UInt8](length=256, fill=0)
        var rn = Int(external_call["read", Int64](sock, resp_buf.unsafe_ptr(), Int64(255)))
        if rn > 0:
            var resp_trim = List[UInt8](capacity=rn)
            for ri in range(rn):
                resp_trim.append(resp_buf[ri])
            var head = String(unsafe_from_utf8=resp_trim)
            ok = head.find(" 200 ").or_else(-1) >= 0
    _ = external_call["close", Int32](sock)
    return ok


@no_inline
def _studio2_tool_is_mutating(tool_name: String) -> Bool:
    """Delegates Studio 2 mutating classification to single-source `McpToolSpec` (`#089`)."""
    return studio2_tool_is_mutating(tool_name)


@no_inline
def _capture_studio_scene_snap(studio: FlintStudioState, label: String) -> SceneSnapshotDigest:
    var snap = SceneSnapshotDigest(label)
    snap.mood_name = studio.art_env.mood_name
    snap.exposure = studio.art_env.exposure
    snap.fog_density = studio.art_env.fog_density
    snap.state_hash = studio.state_hash()
    for i in range(len(studio.entities)):
        ref e = studio.entities[i]
        if not e.alive:
            continue
        snap.entities.append(
            SceneEntitySnap(
                studio.editor_id_of(i),
                e.name,
                e.translation,
                e.scale,
                e.material_id,
                e.visible,
                e.enabled,
            )
        )
    return snap^


@no_inline
def _studio2_augment_tools_list_json(base: String, structured: Bool) -> String:
    var extra = String("")
    extra += ',{"name":"memory.read","description":"Reads persistent git-committable project memory from .flint/memory/ (decisions, style_bible, materials, regressions, digest, scene_diff).","inputSchema":{"type":"object","properties":{"scope":{"type":"string"},"key":{"type":"string"}}}}'
    extra += ',{"name":"memory.write","description":"Writes a persistent decision, style_bible note, material recipe, or pinned .flrp regression into .flint/memory/ JSON/Markdown files.","inputSchema":{"type":"object","required":["scope","value"],"properties":{"scope":{"type":"string"},"key":{"type":"string"},"value":{"type":"string"},"category":{"type":"string"},"rationale":{"type":"string"},"author_role":{"type":"string"},"pinned":{"type":"boolean"},"persist":{"type":"boolean"}}}}'
    extra += ',{"name":"scene.diff_since","description":"Computes a deterministic semantic scene diff (added/removed/moved entities, material/mood/exposure deltas) since the stored baseline checkpoint.","inputSchema":{"type":"object","properties":{"set_baseline":{"type":"boolean"},"label":{"type":"string"}}}}'
    extra += ',{"name":"director.plan","description":"Initializes a checkpointed 4-stage Multi-Role ACP Director DAG (Layout -> LookDev -> Gameplay -> QA Playtest) with per-role tool allowlists and turn budgets.","inputSchema":{"type":"object","properties":{"workflow":{"type":"string"},"goal":{"type":"string"},"photo_path":{"type":"string"},"trust_workspace":{"type":"boolean"}}}}'
    extra += ',{"name":"director.step","description":"Advances, checks role tool allowlists, or critic-completes a stage in the active Multi-Role ACP Director DAG with automatic EditorTransaction rollback on regression.","inputSchema":{"type":"object","properties":{"stage_id":{"type":"integer"},"action":{"type":"string"},"tool_name":{"type":"string"},"summary":{"type":"string"},"trust_workspace":{"type":"boolean"},"force_fail":{"type":"boolean"}}}}'
    extra += ',{"name":"director.render_sequence","description":"Render a saved GLB and Director camera sequence job in a separate native renderer. Supply frame for one review PNG, or omit it for a numbered sequence and MP4. Waits for completion.","inputSchema":{"type":"object","properties":{"job":{"type":"string"},"output":{"type":"string"},"frame":{"type":"integer","minimum":0}},"required":["job","output"]}}'
    extra += ',{"name":"director.scrub_and_capture","description":"Deterministically scrubs the docked Director Timeline to time_sec, evaluates camera/TRS/curve/MotionBricks tracks, updates Studio, and captures the viewport frame.","inputSchema":{"type":"object","properties":{"time_sec":{"type":"number"},"width":{"type":"integer"},"height":{"type":"integer"},"output_path":{"type":"string"}}}}'
    extra += ',{"name":"studio.gate_define","description":"Configures deterministic QualityGateContract thresholds for AgentCritic (spatial floating/penetration, exposure, FLIP mean, PIE violations).","inputSchema":{"type":"object","properties":{"max_floating":{"type":"integer"},"max_penetrations":{"type":"integer"},"max_flip_mean":{"type":"number"},"max_playtest_violations":{"type":"integer"}}}}'
    extra += ',{"name":"studio.ratchet_verify","description":"Runs deterministic AgentCritic evaluation (FLIP diff + exposure + semantic + PIE invariants + WebGPU parity), ratcheting baseline forward with optional A/B split PNG or rolling back regressions.","inputSchema":{"type":"object","properties":{"reference_path":{"type":"string"},"web_capture_path":{"type":"string"},"ab_output_path":{"type":"string"},"auto_rollback":{"type":"boolean"},"floating_count":{"type":"integer"},"penetration_count":{"type":"integer"},"playtest_violations":{"type":"integer"},"hero_thirds_offset":{"type":"number"},"expected_hash":{"type":["string","integer"]},"web_parity_flip":{"type":"number"},"width":{"type":"integer"},"height":{"type":"integer"}}}}'
    extra += ',{"name":"profiler.capture_frame_breakdown","description":"Returns live CPU/GPU frame timings, AaaRenderGraph VkQueryPool pass timings (AaaGpuPassTiming), OffsetAllocator VRAM aliasing savings (RgAliasingMetrics), and bottleneck summary.","inputSchema":{"type":"object","properties":{}}}'
    extra += ',{"name":"brush.configure_and_stroke","description":"Configures the Viewport Brush Suite (foliage, decal, sdf, ai_lasso, csg) and applies deterministic world-space strokes.","inputSchema":{"type":"object","properties":{"mode":{"type":"string"},"radius_m":{"type":"number"},"strength":{"type":"number"},"subtractive":{"type":"boolean"},"prompt_hint":{"type":"string"},"points":{"type":"array"}}}}'
    extra += ',{"name":"brush.get_ai_region","description":"Returns the active painted 3D AI-region lasso bounding volume, polygon, and contained editor_ids for targeted agent scene dressing.","inputSchema":{"type":"object","properties":{}}}'
    extra += ',{"name":"brush.csg_import_map","description":"Imports a Quake / TrenchBroom Valve 220 .map text or workspace file into Studio CSG whitebox brushes and materializes per-material submeshes + static BVH colliders.","inputSchema":{"type":"object","properties":{"map_text":{"type":"string"},"map_path":{"type":"string"},"name":{"type":"string"},"materialize":{"type":"boolean"}}}}'
    extra += ',{"name":"brush.csg_audit","description":"Runs CSG sightline LOS, hard-cover ratio, and standing capsule clearance audit on Studio CSG whitebox brushes.","inputSchema":{"type":"object","properties":{"observer":{"type":"array"},"target":{"type":"array"},"capsule_radius":{"type":"number"},"capsule_height":{"type":"number"}}}}'
    extra += ',{"name":"brush.csg_export_recipe","description":"Exports Studio CSG whitebox brushes as a deterministic Pure-Mojo BrushLevel recipe and Valve 220 .map text.","inputSchema":{"type":"object","properties":{"out_path":{"type":"string"},"map_out_path":{"type":"string"}}}}'
    extra += ',{"name":"studio.generate_kimodo_motion","description":"Generates a Pure-Mojo Kimodo text-to-motion clip in-process (ONNX when model_dir is provided, procedural SOMA fallback otherwise) and binds it to the target or selected entity. Supports steps (2..100, default 20), text_guidance, spatial_guidance, seed, heading_rad, root_waypoints, joint_keyframes, and async=true/job_id polling.","inputSchema":{"type":"object","properties":{"prompt":{"type":"string"},"model_dir":{"type":"string"},"frames":{"type":"integer"},"fps":{"type":"number"},"steps":{"type":"integer"},"text_guidance":{"type":"number"},"spatial_guidance":{"type":"number"},"seed":{"type":"integer"},"heading_rad":{"type":"number"},"root_waypoints":{"type":"array"},"joint_keyframes":{"type":"array"},"entity_id":{"type":"integer"},"editor_id":{"type":"integer"},"async":{"type":"boolean"},"job_id":{"type":"integer"}}}}'
    extra += ',{"name":"ide.open","description":"Opens a workspace-confined Mojo source location (path, line, col) in Studio CodeDrawer and forwards an authenticated HTTP POST to sketch_live.py /api/ide/open when connected.","inputSchema":{"type":"object","required":["path"],"properties":{"path":{"type":"string"},"line":{"type":"integer"},"col":{"type":"integer"},"open_external":{"type":"boolean"},"bridge_url":{"type":"string"},"bridge_token":{"type":"string"}}}}'
    extra += ',{"name":"world.build_recipe","description":"Builds and evaluates a deterministic WorldRecipeGraph DAG (terrain, erosion, forest succession ecology, WFC settlement) into live Studio entities.","inputSchema":{"type":"object","properties":{"grid_size":{"type":"integer"},"cell_size_m":{"type":"number"},"amplitude_m":{"type":"number"},"droplets":{"type":"integer"},"wfc_nx":{"type":"integer"},"wfc_nz":{"type":"integer"},"ecology":{"type":"boolean"},"biome":{"type":"string"},"ecology_generations":{"type":"integer"},"ecology_max_plants":{"type":"integer"},"seed":{"type":"integer"},"spawn":{"type":"boolean"}}}}'
    extra += ',{"name":"world.erode_terrain","description":"Generates a TerrainField and runs hydraulic + thermal erosion, spawning the resulting live NativeMesh in Studio.","inputSchema":{"type":"object","properties":{"name":{"type":"string"},"grid_size":{"type":"integer"},"cell_size_m":{"type":"number"},"amplitude_m":{"type":"number"},"droplets":{"type":"integer"},"thermal_iters":{"type":"integer"},"seed":{"type":"integer"}}}}'
    extra += ',{"name":"world.generate_wfc","description":"Runs 3D WfcGrid3D settlement Wave Function Collapse and spawns the merged architectural mesh into Studio.","inputSchema":{"type":"object","properties":{"name":{"type":"string"},"nx":{"type":"integer"},"ny":{"type":"integer"},"nz":{"type":"integer"},"cell_size":{"type":"number"},"seed":{"type":"integer"},"origin":{"type":"array"}}}}'
    extra += ',{"name":"gameplay.configure_entity","description":"Attaches/configures flint.gameplay CombatStateComponent, HitboxComponent, HurtboxComponent, QuestLogComponent, and InventoryComponent on a live Studio entity.","inputSchema":{"type":"object","properties":{"entity_id":{"type":"integer"},"editor_id":{"type":"integer"},"max_hp":{"type":"number"},"max_stamina":{"type":"number"},"base_damage":{"type":"number"},"hitbox":{"type":"boolean"},"hurtbox":{"type":"boolean"},"quest_log":{"type":"boolean"},"quest_id":{"type":"string"},"inventory":{"type":"boolean"}}}}'
    extra += ',{"name":"physics.make_destructible","description":"Fractures a Studio entity into Voronoi shards (fracture_box_voronoi), optionally testing a blast impulse and spawning shard meshes.","inputSchema":{"type":"object","properties":{"entity_id":{"type":"integer"},"editor_id":{"type":"integer"},"shard_count":{"type":"integer"},"density":{"type":"number"},"bond_strength":{"type":"number"},"blast_impulse":{"type":"number"},"spawn_shards":{"type":"boolean"},"seed":{"type":"integer"}}}}'
    extra += ',{"name":"audio.configure_spatial","description":"Configures FOA Ambisonics BiomeSoundscapeGenerator weather and StereoPartitionedConvolver procedural room IR, registering live F6 tweaks.","inputSchema":{"type":"object","properties":{"wind":{"type":"number"},"rain":{"type":"number"},"biome_blend":{"type":"number"},"rt60_sec":{"type":"number"},"wet_mix":{"type":"number"},"seed":{"type":"integer"}}}}'
    extra += ',{"name":"audio.eval_cycles_pattern","description":"Audio Copilot MCP: parses and hot-swaps a Cycles live-coding pattern into PANEL_AUDIO_DECK + live AudioServer and returns real Hann-FFT band energies, BS.1770 LUFS loudness & clipping diagnostics.","inputSchema":{"type":"object","required":["code"],"properties":{"code":{"type":"string"},"bpm":{"type":"number"},"duration_sec":{"type":"number"},"cutoff_scale":{"type":"number"},"bus_gain":{"type":"number"}}}}'
    extra += ',{"name":"audio.inspect_spectrum_lufs","description":"Audio Copilot MCP: renders the active AudioDeck Cycles + FOA soundscape mix and returns real 8-band Hann-FFT energies, BS.1770-4 momentary/integrated LUFS, true peak dBTP, spectral centroid & clipping diagnostics.","inputSchema":{"type":"object","properties":{"duration_sec":{"type":"number"},"include_biome":{"type":"boolean"},"target_lufs":{"type":"number"},"lufs_tolerance":{"type":"number"},"max_peak_dbtp":{"type":"number"}}}}'
    extra += ',{"name":"studio.inspect_graph","description":"Read/Debug-First Graph Inspector MCP: inspects live SurfaceShader SSA IR, BehaviorTree execution states, or WorldRecipeGraph DAG caches with safe F6 parameter tweaks and 1-click Eject to Mojo source generation.","inputSchema":{"type":"object","properties":{"mode":{"type":"string"},"entity_id":{"type":"integer"},"editor_id":{"type":"integer"},"param_name":{"type":"string"},"param_value":{"type":"number"},"eject_mojo":{"type":"boolean"}}}}'
    extra += ',{"name":"flook.set_wipe","description":"Controls the docked .flook Lookdev 2.0 Drawer and live Before/After viewport split-wipe curtain slider (0.0..1.0), presets, and .flook file save/load.","inputSchema":{"type":"object","properties":{"enabled":{"type":"boolean"},"wipe_x_norm":{"type":"number"},"preset":{"type":"string"},"save_path":{"type":"string"},"load_path":{"type":"string"}}}}'
    extra += ',{"name":"gym.control","description":"Drives the live 64-arena PANEL_FLINTGYM RL training deck (status, step, pause, resume, live reward weights, and 1-click .safetensors policy export).","inputSchema":{"type":"object","properties":{"action":{"type":"string"},"iterations":{"type":"integer"},"num_arenas":{"type":"integer"},"pose_track":{"type":"number"},"velocity_track":{"type":"number"},"energy_penalty":{"type":"number"},"upright_bonus":{"type":"number"},"amp_style":{"type":"number"},"export_path":{"type":"string"}}}}'
    extra += ',{"name":"assets.process_mesh","description":"Runs the geometry kit on every mesh of a GLB inside workspace_root: stats, QEM lod (ratio), meshlets, xatlas-style UV unwrap, or isotropic remesh; writes output_glb_path and returns before/after numbers.","inputSchema":{"type":"object","required":["input_glb_path","op"],"properties":{"input_glb_path":{"type":"string"},"op":{"type":"string"},"output_glb_path":{"type":"string"},"ratio":{"type":"number"},"target_vertices":{"type":"integer"},"resolution":{"type":"integer"},"padding":{"type":"integer"}}}}'
    extra += ',{"name":"assets.semantic_search","description":"SigLIP 2 text-to-image search over the PNG and GLB files under assets_dir (GLBs rendered to thumbnails); embeddings are cached in cache_path and only new or changed files are embedded.","inputSchema":{"type":"object","required":["query"],"properties":{"query":{"type":"string"},"assets_dir":{"type":"string"},"k":{"type":"integer"},"model_dir":{"type":"string"},"cache_path":{"type":"string"},"update_index":{"type":"boolean"},"use_gpu":{"type":"boolean"}}}}'
    extra += ',{"name":"render.unrender_fit","description":"Closed-loop SPSA + NNLS inverse-rendering solver fitting 6-DoF perspective camera, PBR albedo/roughness/metallic, and 4-basis light weights against a reference PNG or synthetic target.","inputSchema":{"type":"object","properties":{"image_path":{"type":"string"},"glb_path":{"type":"string"},"mesh_preset":{"type":"string"},"width":{"type":"integer"},"height":{"type":"integer"},"iters":{"type":"integer"},"perspective_6dof":{"type":"boolean"},"entity_id":{"type":"integer"},"editor_id":{"type":"integer"}}}}'
    extra += ',{"name":"render.certify_asset","description":"Certifies a 3D mesh or workspace GLB for watertight manifold topology, polyhedral volume, resting stability, and Next-Best-View (NBV) surface coverage.","inputSchema":{"type":"object","properties":{"glb_path":{"type":"string"},"preset":{"type":"string"},"name":{"type":"string"},"nbv_budget":{"type":"integer"},"min_coverage":{"type":"number"}}}}'
    extra += ',{"name":"cad.import_step","description":"Imports an ISO 10303-21 STEP AP214 solid or instanced assembly (from step_path or step_text) into analytic BRepSolid/BRepAssembly bodies and optionally spawns entities.","inputSchema":{"type":"object","properties":{"step_path":{"type":"string"},"step_text":{"type":"string"},"z_up_input":{"type":"boolean"},"spawn":{"type":"boolean"}}}}'
    extra += ',{"name":"cad.assembly_step","description":"Builds an instanced BRepAssembly sharing prototype solids with NEXT_ASSEMBLY_USAGE_OCCURRENCE transforms and exports ISO 10303-21 STEP AP214.","inputSchema":{"type":"object","properties":{"assembly_name":{"type":"string"},"presets":{"type":"array"},"preset":{"type":"string"},"count":{"type":"integer"},"spacing_m":{"type":"number"},"units":{"type":"string"},"up_axis":{"type":"string"},"out_step":{"type":"string"}}}}'
    extra += ',{"name":"cad.cad_to_dxf_ortho","description":"Projects 3D CAD B-Rep solids into layered orthographic DXF drawings with 2D triangle hidden-line removal (OUTLINE/HIDDEN/SECTION) and optional HTML viewer export.","inputSchema":{"type":"object","properties":{"preset":{"type":"string"},"view":{"type":"string"},"section_axis":{"type":"string"},"section_offset":{"type":"number"},"out_dxf":{"type":"string"},"out_html":{"type":"string"}}}}'
    extra += anim_tools_list_json()
    extra += gen_tools_list_json()
    extra += scan_cad_tools_list_json()
    extra += arch_tools_list_json()
    extra += char_tools_list_json()
    extra += motion_tools_list_json()
    if structured:
        extra = extra.replace('"inputSchema":', '"outputSchema":{"type":"object"},"inputSchema":')
    if base.endswith("]}"):
        return String(base[byte = 0 : base.byte_length() - 2]) + extra + "]}"
    return base


@no_inline
def _studio2_augment_resources_list_json(base: String) -> String:
    var extra = String("")
    extra += ',{"uri":"flint://memory/decisions","name":"Project Memory Decisions","description":"Git-committable .flint/memory/decisions.json recording approvals, rejections, and project rules.","mimeType":"application/json"}'
    extra += ',{"uri":"flint://memory/style_bible","name":"Project Style Bible","description":"Human-editable .flint/memory/style_bible.md art direction & quality rules.","mimeType":"text/markdown"}'
    extra += ',{"uri":"flint://memory/material_library","name":"Saved Material Library","description":"Git-committable .flint/memory/materials.json storing fitted PBR material recipes.","mimeType":"application/json"}'
    extra += ',{"uri":"flint://memory/regressions","name":"Pinned Regression Suite","description":"Git-committable .flint/memory/regressions.json listing pinned .flrp playtest regressions.","mimeType":"application/json"}'
    extra += ',{"uri":"flint://memory/digest","name":"Active Memory Digest","description":"Compact <1.5 KB project memory summary for ACP agent session preambles.","mimeType":"text/markdown"}'
    extra += ',{"uri":"flint://memory/scene_diff","name":"Semantic Scene Diff","description":"Latest structured semantic scene diff computed against the baseline checkpoint.","mimeType":"application/json"}'
    if base.endswith("]}"):
        return String(base[byte = 0 : base.byte_length() - 2]) + extra + "]}"
    return base


