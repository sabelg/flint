"""Flint Studio Docked UI Panels & Draw-List Emitter (`studio_ui_panels.mojo`).

Extracted from `studio_app.mojo`:
  - `emit_studio_ui_draw_list` (header bar, dockspace, Scene Viewport HUD & 3D gizmos/agent theatre,
    Hierarchy / Outliner, single & bulk Inspector, Project Asset Browser, InputMap, Code Drawer,
    Agents Mission Control, Mocap panel, Command Palette, Toasts, Modals, and Status Bar).
  - Re-exported by `flint.studio.studio_app` for seamless backwards compatibility.
"""
from std.collections import Dict
from std.math import abs, ceil, floor, isfinite, max, min
from flint.ai import BehaviorTreeComponent
from flint.ai.behavior_tree import BtExecutionState
from flint.anim.choreography import MotionSequence
from flint.anim.combat_timing import CombatTiming
from flint.anim.plugin import AnimAssetCache, AnimatorComponent, BoneSocketComponent, RigComponent, SkeletonComponent
from flint.app.engine_app import Resource
from flint.app.hot_reload import (
    POD_FIELD_BOOL,
    POD_FIELD_COLOR_RGB,
    POD_FIELD_F32,
    POD_FIELD_INT,
    POD_FIELD_QUAT,
    POD_FIELD_STRING,
    POD_FIELD_VEC3,
    PodSchemaRegistryResource,
)
from flint.app.window_plugin import WindowStateResource
from flint.assets.asset_ref import AssetRef
from flint.assets.image import linear_to_srgb_u8
from flint.assets.flmat import FlmatAsset, load_flmat_file, save_flmat_file
from flint.assets.flpk_v3 import ASSET_KIND_MESH, ASSET_KIND_RAW, ASSET_KIND_TEXTURE
from flint.render.material_graph import MaterialAsset
from flint.audio.plugin import AudioEmitterComponent
from flint.audio.server import AudioServer
from flint.cycles.pattern import CyclesEventTrigger, Frac, extract_cycle_triggers
from flint.cycles.script import run_program
from flint.camera.rig import CAM_MODE_FREE_FLY, CAM_MODE_ORBIT_FOLLOW
from flint.core.detmath import PI
from flint.core.math import Quat, Vec3
from flint.devtools.tweaks import TWEAK_ACTION, TWEAK_KEY_TOGGLE
from flint.ecs.world import Entity
from flint.input.input_map import (
    BIND_KEY,
    BIND_MOUSE_BUTTON,
    BIND_PAD_BUTTON,
    MOD_ALT,
    MOD_CTRL,
    MOD_NONE,
    MOD_SHIFT,
    _keycode_display_name,
)
from flint.platform.input import InputState
from flint.platform.os import file_stamp, is_directory, make_dirs, read_bytes, write_bytes
from flint.render.font import SdfFont
from flint.render.plugin import (
    CameraComponent,
    EnvironmentComponent,
    MaterialOverrideComponent,
    MeshRendererComponent,
    PointLightComponent,
    SpotLightComponent,
)
from flint.render.render_world import make_rh_look_at, make_rh_reverse_z_perspective
from flint.scene.scene import PrefabInstanceComponent, UnknownComponentsComponent
from flint.studio import scene_menu
from flint.studio.agent_bus import (
    AGENT_STATUS_BUILDING,
    AGENT_STATUS_EDITING_SCENE,
    AGENT_STATUS_ERROR,
    AGENT_STATUS_IDLE,
    AGENT_STATUS_PLANNING,
    AGENT_STATUS_TESTING_PIE,
    AGENT_STATUS_THINKING,
    AGENT_STATUS_WAITING_APPROVAL,
    AGENT_STATUS_WRITING_CODE,
    APPROVAL_SRC_ACP_WRITE,
    ROLE_GAMEPLAY_CODER,
)
from flint.studio.agent_panel import (
    AgentPanelAction,
    PANEL_ACT_APPROVE,
    PANEL_ACT_FOCUS_ENTITY,
    PANEL_ACT_REJECT,
    PANEL_ACT_RUN_PROMPT,
    PANEL_ACT_TOGGLE_AB_WIPE,
)
from flint.studio.agent_theatre_3d import (
    HIT_KIND_APPROVE,
    HIT_KIND_CALLOUT_FOCUS,
    HIT_KIND_PRESENCE,
    HIT_KIND_REJECT,
    TheatrePillHit,
    emit_agent_viewport_3d_overlays,
    emit_agent_viewport_hud_overlays_with_font,
    emit_coop_peer_hud_overlays,
)
from flint.studio.code_drawer import (
    BUILD_STATUS_BUILDING,
    BUILD_STATUS_ERROR,
    CODE_ACT_ACCEPT_ALL_DIFF,
    CODE_ACT_ACCEPT_HUNK,
    CODE_ACT_ASK_AGENT_FIX,
    CODE_ACT_BUILD_HOT_RELOAD,
    CODE_ACT_CLOSE_TAB,
    CODE_ACT_JUMP_DIAGNOSTIC,
    CODE_ACT_OPEN_EXTERNAL_IDE,
    CODE_ACT_REJECT_ALL_DIFF,
    CODE_ACT_REJECT_HUNK,
    CODE_ACT_RELOAD_FROM_DISK,
    CODE_ACT_SAVE_TAB,
)
from flint.studio.gizmo import (
    GIZMO_AXIS_NONE,
    GIZMO_MODE_ROTATE,
    GIZMO_MODE_SCALE,
    GIZMO_MODE_SELECT,
    GIZMO_MODE_TRANSLATE,
    GIZMO_TARGET_PX,
    emit_gizmo_draw_list,
)
from flint.studio.mocap_panel import (
    draw_mocap_panel,
    emit_mocap_viewport_overlay,
)
from flint.studio.rig_panel import (
    draw_rig_panel,
    emit_rig_viewport_overlay,
    handle_rig_viewport_input,
    rig_gizmo_pivot,
    rig_panel_sync,
)
from flint.studio.notifications import (
    draw_job_progress_pills,
    draw_toast_stack,
)
from flint.studio.palette import (
    PALETTE_ALL,
    PALETTE_SPAWN,
    draw_command_palette,
    draw_key_chord_hud,
)
from flint.studio.palette_registry import (
    PAL_CMD_AGENT_TOGGLE_PANEL,
    PAL_CMD_BAKE_NAVMESH,
    PAL_CMD_BIOME_SCATTER,
    PAL_CMD_BUILD_HOT_RELOAD,
    PAL_CMD_CAPTURE_TURNTABLE_GIF,
    PAL_CMD_FIT_MATERIAL_PHOTO,
    PAL_CMD_LOOKDEV_STYLIZED_PRESET,
    PAL_CMD_NEW_SCENE,
    PAL_CMD_OPEN_PALETTE,
    PAL_CMD_OPEN_QUICK_SPAWN,
    PAL_CMD_PIE_EJECT_CAMERA,
    PAL_CMD_PIE_PAUSE,
    PAL_CMD_PIE_PLAY,
    PAL_CMD_PIE_STEP,
    PAL_CMD_PIE_STOP,
    PAL_CMD_PIE_TWEAKS,
    PAL_CMD_PUBLISH_WEB,
    PAL_CMD_SAVE_SCENE,
    PAL_CMD_SHARE_HUB,
    PAL_CMD_SNAP_VIEW_FRONT,
    PAL_CMD_SNAP_VIEW_RIGHT,
    PAL_CMD_SNAP_VIEW_TOP,
    PAL_CMD_SPAWN_SDF_SCULPT,
    PAL_CMD_THEME_CYCLE,
    PAL_CMD_TOGGLE_COLLIDER_OVERLAY,
    PAL_CMD_TOGGLE_GIZMO_SPACE,
    PAL_CMD_TOGGLE_GRID_OVERLAY,
    PAL_CMD_TOGGLE_NAVMESH_OVERLAY,
    PAL_CMD_TOGGLE_ORTHO_CAMERA,
    PAL_CMD_TOGGLE_PERF_SPARKLINE,
    PAL_CMD_TOGGLE_SNAP,
    PAL_CMD_TOOL_MOVE,
    PAL_CMD_TOOL_ROTATE,
    PAL_CMD_TOOL_SCALE,
    PAL_CMD_TOOL_SELECT,
    PAL_CMD_WORKSPACE_AGENT_STUDIO,
    PAL_CMD_WORKSPACE_CODE_SCENE,
    PAL_CMD_WORKSPACE_EDIT,
    PAL_CMD_WORKSPACE_LOOKDEV,
    PAL_CMD_WORKSPACE_PLAY,
)
from flint.studio.hero_library import HeroAssetEntry, search_hero_library
from flint.studio.model_source import StudioModelSource
from flint.studio.studio_app import (
    COLLIDER_BOX,
    COLLIDER_CAPSULE,
    COLLIDER_NONE,
    COLLIDER_SPHERE,
    COLLIDER_STATIC_MESH,
    FIELD_BOOL,
    FIELD_COLOR_RGB,
    FIELD_F32,
    FIELD_INT,
    FIELD_STRING,
    FIELD_VEC3,
    PIE_PAUSED,
    PIE_PLAYING,
    PIE_STOPPED,
    SHADING_NPR_CEL,
    SHADING_PBR,
    SHADING_STYLIZED_VFX,
    FieldVisitor,
    FlintStudioState,
    InspectedField,
    StudioEntityMetaComponent,
    StudioStyleComponent,
    _euler_deg_to_quat,
    _fmt_f32_2dp,
    _quat_to_euler_deg,
    _studio_format_input_binding,
    _ui_coalesce_key,
)
from flint.studio.studio_panels import (
    OutlinerRowView,
    asset_filter_accent,
    classify_asset_filter,
    draw_asset_empty_deck,
    draw_inspector_identity,
    draw_outliner_panel_v2,
    draw_studio_stats_panel,
    outliner_row_window,
)
from flint.studio.studio_scene_io import (
    _is_internal_structural_component,
    _parse_signed_int64,
    _studio_pod_read_f32,
    _studio_pod_read_i32,
    _studio_pod_read_i64,
    _studio_pod_read_u32,
    _studio_pod_read_u8,
    _studio_pod_write_f32,
    _studio_pod_write_i32,
    _studio_pod_write_i64,
    _studio_pod_write_u32,
    _studio_pod_write_u8,
    scene_display_name,
)
from flint.core.profiler import DisplayEvent
from flint.ml.flintgym import NeuralPolicyComponent
from flint.ml.neural_motion_bridge import MotionBricksBridgeResource
from flint.render.aaa_render_graph import AaaGpuPassTiming, RgAliasingMetrics
from flint.render.render_world import ScalableRenderer
from flint.studio.model_inspector import THUMB_H, THUMB_W
from flint.studio.agent_critic import AgentCritic
from flint.studio.agent_director import DirectorGraph
from flint.studio.agent_memory import AgentMemoryStore
from flint.studio.audio_deck_panel import (
    AUDIO_ACT_AUDITION_FOLEY,
    AUDIO_ACT_EVAL_CYCLES,
    AUDIO_ACT_INSPECT_SPECTRUM,
    AUDIO_ACT_MIXER_CHANGED,
    AUDIO_ACT_NONE,
    AUDIO_SPECTRUM_BANDS,
    AUDIO_TAB_CYCLES,
    AudioDeckAction,
    AudioDeckPanelState,
    draw_audio_deck_panel,
)
from flint.studio.ide_view import ide_terminal_cols
from flint.studio.brush_tool import BrushToolState, draw_brush_viewport_overlay
from flint.studio.flintgym_panel import (
    GYM_ACT_BIND_ENTITY,
    GYM_ACT_EXPORT_POLICY,
    GYM_ACT_STEP_ONCE,
    FlintGymPanelState,
    draw_flintgym_panel,
)
from flint.studio.flook_drawer import (
    FLOOK_ACT_APPLY_PROFILE,
    FLOOK_ACT_LOAD_FILE,
    FLOOK_ACT_SAVE_FILE,
    FlookDrawerState,
    draw_flook_drawer,
    draw_flook_viewport_wipe_overlay,
)
from flint.procedural.world_recipe import (
    RECIPE_OP_TERRAIN,
    RECIPE_OP_WFC_SETTLEMENT,
    WorldRecipeGraph,
    WorldRecipeOutput,
)
from flint.render.shader_dsl import SHADER_PARAM_KIND_FLOAT, SHADER_PARAM_KIND_VEC3, ShaderDsl
from flint.render.surface_shader import (
    SURFACE_SHADING_PBR_MULTILOBE,
    SURFACE_SHADING_PBR_STANDARD,
    SURFACE_SHADING_UNLIT,
    SurfaceShader,
    SurfaceShaderInputs,
    SurfaceShaderOutputs,
)
from flint.studio.graph_inspector_panel import (
    GRAPH_ACT_EJECT_MOJO,
    GRAPH_ACT_PARAM_TWEAKED,
    GRAPH_ACT_REEVAL_RECIPE,
    GRAPH_MODE_BEHAVIOR_TREE,
    GRAPH_MODE_SHADER_IR,
    GRAPH_MODE_WORLD_RECIPE,
    GraphInspectorState,
    draw_graph_inspector_panel,
)
from flint.studio.profiler_panel import (
    PROF_ACT_CAPTURE_BASELINE,
    PROF_ACT_SEND_TO_AGENT,
    ProfilerPanelState,
    draw_profiler_panel,
)
from flint.studio.timeline_panel import TimelinePanelState, draw_timeline_panel
from flint.studio.studio_workspace import (
    PANEL_AGENTS,
    PANEL_ASSET_BROWSER,
    PANEL_AUDIO_DECK,
    PANEL_CODE_DRAWER,
    PANEL_FLINTGYM,
    PANEL_FLOOK_DRAWER,
    PANEL_GRAPH_INSPECTOR,
    PANEL_HIERARCHY,
    PANEL_INPUT_MAP,
    PANEL_INSPECTOR,
    PANEL_MOCAP,
    PANEL_RIG,
    PANEL_PROFILER,
    PANEL_SCENE_VIEWPORT,
    PANEL_TIMELINE,
    WorkspacePresetManager,
)
from flint.studio.viewport_hud import (
    HDR_ACT_AGENT_TOGGLE,
    HDR_ACT_BUILD,
    HDR_ACT_COMMAND_PALETTE,
    HDR_ACT_MENU,
    HDR_ACT_NONE,
    HDR_ACT_SAVE,
    HDR_ACT_SHARE,
    HDR_ACT_THEME_CYCLE,
    HDR_ACT_WIN_CLOSE,
    HDR_ACT_WIN_DRAG_MOVE,
    HDR_ACT_WIN_MAXIMIZE,
    HDR_ACT_WIN_MINIMIZE,
    HDR_ACT_WORKSPACE,
    HDR_ACT_WORKSPACE_PICKER,
    STUDIO_HEADER_BAR_H,
    STUDIO_STATUS_BAR_H,
    VHUD_ACT_BRUSH_MODE,
    VHUD_ACT_CAM_MODE,
    VHUD_ACT_NONE,
    VHUD_ACT_OPEN_PROFILER,
    VHUD_ACT_PIE_EJECT,
    VHUD_ACT_PIE_PAUSE,
    VHUD_ACT_PIE_PLAY,
    VHUD_ACT_PIE_STEP,
    VHUD_ACT_PIE_STOP,
    VHUD_ACT_PIE_TWEAKS,
    VHUD_ACT_SNAP_VIEW,
    VHUD_ACT_TOGGLE_COLLIDERS,
    VHUD_ACT_TOGGLE_GRID,
    VHUD_ACT_TOGGLE_NAVMESH,
    VHUD_ACT_TOGGLE_ORTHO,
    VHUD_ACT_TOGGLE_PERF,
    VHUD_ACT_TOGGLE_SNAP,
    VHUD_ACT_TOGGLE_SPACE,
    VHUD_ACT_TOOL_BRUSH,
    VHUD_ACT_TOOL_MOVE,
    VHUD_ACT_TOOL_ROTATE,
    VHUD_ACT_TOOL_SCALE,
    VHUD_ACT_TOOL_SELECT,
    VHUD_PIE_PAUSED,
    VHUD_PIE_PLAYING,
    VHUD_PIE_STOPPED,
    VHUD_TOOL_BRUSH,
    VHUD_TOOL_MOVE,
    VHUD_TOOL_ROTATE,
    VHUD_TOOL_SCALE,
    VHUD_TOOL_SELECT,
    WORKSPACE_AGENT_STUDIO,
    WORKSPACE_CODE_SCENE,
    WORKSPACE_EDIT,
    WORKSPACE_LOOKDEV,
    WORKSPACE_PLAY,
)
from flint.studio.viewport_transform import ViewportTransform
from flint.ui.animator import UI_ANIM_INSTANT
from flint.ui.context import (
    BTN_DANGER,
    BTN_GHOST,
    BTN_PRIMARY,
    BTN_SECONDARY,
    UI_ALIGN_CENTER,
    UI_ALIGN_LEFT,
    UI_ALIGN_RIGHT,
    UI_FONT_BOLD,
    UI_FONT_MONO,
    UI_FONT_REGULAR,
    UI_KEY_BACKSPACE,
    UI_KEY_ENTER,
    UI_KEY_ESCAPE,
    UiContext,
    pack_rgba8,
    utf8_drop_last_char,
)
from flint.ui.draw_list import PRIM_GLYPH, UI_FLAG_BORDER, UI_FLAG_TOP_BEVEL, UiDrawList
from flint.ui.flexbox_dock import FlexStyle, RectF, RectF as _RectF
from flint.ui.hud import game_hud
from flint.ui.icons import draw_studio_chevron, draw_studio_icon
from flint.ui.theme import (
    AGENT_STATE_BUILDING,
    AGENT_STATE_EDITING_SCENE,
    AGENT_STATE_ERROR,
    AGENT_STATE_IDLE,
    AGENT_STATE_PLANNING,
    AGENT_STATE_TESTING_PIE,
    AGENT_STATE_THINKING,
    AGENT_STATE_WAITING_APPROVAL,
    AGENT_STATE_WRITING_CODE,
    ICON_AUDIO,
    ICON_CAMERA,
    ICON_COLLIDER,
    ICON_CUBE,
    ICON_EMPTY,
    ICON_FOCUS_CAM,
    ICON_FOLDER,
    ICON_FOLIAGE,
    ICON_GRID,
    ICON_LIGHT_POINT,
    ICON_LIGHT_SPOT,
    ICON_MATERIAL,
    ICON_MOVE,
    ICON_PLUS,
    ICON_REFRESH,
    ICON_REVERT,
    ICON_SPARK,
    RADIUS_MD,
    RADIUS_SM,
    RADIUS_XS,
    StudioTheme,
    icon_for_path,
    rgba8,
    rgba8_scale_alpha,
    rgba8_with_alpha,
)


def _ui_default_pbr_shader_eval(mut dsl: ShaderDsl, inp: SurfaceShaderInputs) -> SurfaceShaderOutputs:
    var tint = dsl.param_color("base_color", Vec3(0.75, 0.72, 0.68))
    var rgh = dsl.param_float("roughness", Float32(0.45), Float32(0.04), Float32(1.0))
    var met = dsl.param_float("metallic", Float32(0.05), Float32(0.0), Float32(1.0))
    var opa = dsl.param_float("opacity", Float32(1.0), Float32(0.0), Float32(1.0))
    var tex = inp.sample_grad(inp.uv)
    return SurfaceShaderOutputs(base_color=tex * tint, roughness=rgh, metallic=met, opacity=opa)


def _ui_multilobe_clearcoat_shader_eval(mut dsl: ShaderDsl, inp: SurfaceShaderInputs) -> SurfaceShaderOutputs:
    var tint = dsl.param_color("base_color", Vec3(0.75, 0.72, 0.68))
    var rgh = dsl.param_float("roughness", Float32(0.35), Float32(0.04), Float32(1.0))
    var met = dsl.param_float("metallic", Float32(0.10), Float32(0.0), Float32(1.0))
    var cc = dsl.param_float("clearcoat", Float32(0.65), Float32(0.0), Float32(1.0))
    var opa = dsl.param_float("opacity", Float32(1.0), Float32(0.0), Float32(1.0))
    var tex = inp.sample_grad(inp.uv)
    return SurfaceShaderOutputs(base_color=tex * tint, roughness=rgh, metallic=met, clearcoat=cc, opacity=opa)


def _ui_unlit_vfx_shader_eval(mut dsl: ShaderDsl, inp: SurfaceShaderInputs) -> SurfaceShaderOutputs:
    var tint = dsl.param_color("base_color", Vec3(0.95, 0.55, 0.20))
    var ero = dsl.param_float("erosion", Float32(0.25), Float32(0.0), Float32(1.0))
    var opa = dsl.param_float("opacity", Float32(0.85), Float32(0.0), Float32(1.0))
    var tex = inp.sample_grad(inp.uv)
    return SurfaceShaderOutputs(base_color=tex * tint, emissive=tex * tint * ero, opacity=opa)


def sync_graph_inspector_entity_shader_ir(
    studio: FlintStudioState,
    mut gi_state: GraphInspectorState,
) -> Bool:
    """Builds a live `SurfaceShader` reflecting the currently selected entity's real material
    (`MaterialOverrideComponent` + `StudioStyleComponent`) and binds it into `GraphInspectorState`."""
    var eid = studio.selected_entity_id
    var sh_name = studio.active_shader_name if studio.active_shader_name.byte_length() > 0 else String("studio_pbr")
    var base_col = Vec3(0.75, 0.72, 0.68)
    var rough = Float32(0.45)
    var metal = Float32(0.05)
    var clearcoat = Float32(0.0)
    var opacity = Float32(1.0)
    var erosion = Float32(0.25)
    var shading_mode = SHADING_PBR

    if eid >= 0 and studio.is_alive_id(eid):
        var ename = studio.entities[eid].name if eid < len(studio.entities) else ("entity_" + String(eid))
        if ename.byte_length() > 0:
            sh_name = ename + "_mat"
        base_col = studio.entities[eid].base_color
        rough = studio.entities[eid].roughness
        metal = studio.entities[eid].metallic
        shading_mode = studio.entities[eid].shading_mode
        var eh = studio.resolve_entity(eid)
        if eh.valid():
            var mo = studio.app.world.get_ptr[MaterialOverrideComponent](eh)
            if mo:
                ref m = mo.value()[unsafe_offset=0]
                base_col = m.base_color
                rough = m.roughness
                metal = m.metallic
                clearcoat = m.clearcoat
                opacity = m.opacity
            var st = studio.app.world.get_ptr[StudioStyleComponent](eh)
            if st:
                ref sc = st.value()[unsafe_offset=0]
                shading_mode = sc.shading_mode
                if sc.clearcoat > clearcoat:
                    clearcoat = sc.clearcoat
                erosion = sc.vfx_erosion

    var sh = (
        SurfaceShader(sh_name, _ui_unlit_vfx_shader_eval, shading_model=SURFACE_SHADING_UNLIT)
        if shading_mode == SHADING_STYLIZED_VFX
        else (
            SurfaceShader(sh_name, _ui_multilobe_clearcoat_shader_eval, shading_model=SURFACE_SHADING_PBR_MULTILOBE)
            if clearcoat > Float32(0.01)
            else SurfaceShader(sh_name, _ui_default_pbr_shader_eval, shading_model=SURFACE_SHADING_PBR_STANDARD)
        )
    )
    var sh_ir = sh.compile_ir()
    for pi in range(len(sh_ir.params.specs)):
        ref sp = sh_ir.params.specs[pi]
        if sp.kind == SHADER_PARAM_KIND_FLOAT and sp.slot >= 0 and sp.slot < 16:
            if sp.name == "roughness":
                sh_ir.params.values[sp.slot] = rough
            elif sp.name == "metallic":
                sh_ir.params.values[sp.slot] = metal
            elif sp.name == "clearcoat":
                sh_ir.params.values[sp.slot] = clearcoat
            elif sp.name == "opacity":
                sh_ir.params.values[sp.slot] = opacity
            elif sp.name == "erosion":
                sh_ir.params.values[sp.slot] = erosion
        elif sp.kind == SHADER_PARAM_KIND_VEC3 and sp.slot >= 0 and sp.slot + 2 < 16:
            if sp.name == "base_color":
                sh_ir.params.values[sp.slot + 0] = base_col.x
                sh_ir.params.values[sp.slot + 1] = base_col.y
                sh_ir.params.values[sp.slot + 2] = base_col.z
    gi_state.load_shader_ir(sh_ir)
    gi_state.bound_entity_id = eid
    return True


def _find_studio_entity_by_name(studio: FlintStudioState, name: String) -> Int:
    for i in range(len(studio.entities)):
        if studio.is_alive_id(i) and studio.entities[i].name == name:
            return i
    return -1


def apply_world_recipe_eval_to_studio(
    mut studio: FlintStudioState,
    wr_eval: WorldRecipeOutput,
) -> Tuple[Int, Int, Int]:
    """Applies `WorldRecipeGraph.evaluate()` outputs (terrain mesh, settlement mesh, and ecology plants)
    directly into the live Studio scene. Returns `(terrain_tris, settlement_tris, plants_applied)`."""
    var terrain_tris = wr_eval.terrain_mesh.triangle_count()
    var settlement_tris = wr_eval.settlement_mesh.triangle_count()
    var plants_applied = 0

    if terrain_tris > 0:
        var t_mesh_id = 0
        var r_opt = studio.app.resources.get_ptr_mut[ScalableRenderer]()
        if r_opt:
            var mat_id = r_opt.value()[unsafe_offset=0].register_material(
                MaterialAsset(base_color=Vec3(0.46, 0.56, 0.38), roughness=0.88, metallic=0.02)
            )
            t_mesh_id = r_opt.value()[unsafe_offset=0].register_mesh(wr_eval.terrain_mesh, mat_id, build_lods=False)
        var tid = _find_studio_entity_by_name(studio, "WorldRecipe_Terrain")
        if tid >= 0:
            var cur = studio.entities[tid].copy()
            if t_mesh_id != 0:
                cur.mesh_id = t_mesh_id
            _ = studio.commit_node_edit(tid, cur^, "WorldRecipe Terrain")
        else:
            _ = studio.spawn_entity(
                name="WorldRecipe_Terrain",
                position=Vec3(0.0, 0.0, 0.0),
                base_color=Vec3(0.46, 0.56, 0.38),
                roughness=Float32(0.88),
                metallic=Float32(0.02),
                mesh_id=t_mesh_id,
                record_undo=True,
            )

    if settlement_tris > 0:
        var s_mesh_id = 0
        var r_opt = studio.app.resources.get_ptr_mut[ScalableRenderer]()
        if r_opt:
            var mat_id = r_opt.value()[unsafe_offset=0].register_material(
                MaterialAsset(base_color=Vec3(0.72, 0.66, 0.58), roughness=0.72, metallic=0.08)
            )
            s_mesh_id = r_opt.value()[unsafe_offset=0].register_mesh(wr_eval.settlement_mesh, mat_id, build_lods=False)
        var sid = _find_studio_entity_by_name(studio, "WorldRecipe_Settlement")
        if sid >= 0:
            var cur = studio.entities[sid].copy()
            if s_mesh_id != 0:
                cur.mesh_id = s_mesh_id
            _ = studio.commit_node_edit(sid, cur^, "WorldRecipe Settlement")
        else:
            _ = studio.spawn_entity(
                name="WorldRecipe_Settlement",
                position=Vec3(0.0, 0.0, 0.0),
                base_color=Vec3(0.72, 0.66, 0.58),
                roughness=Float32(0.72),
                metallic=Float32(0.08),
                mesh_id=s_mesh_id,
                record_undo=True,
            )

    var max_plants = min(12, len(wr_eval.ecology_result.plants))
    for pi in range(max_plants):
        ref pl = wr_eval.ecology_result.plants[pi]
        var pname = "WorldRecipe_Plant_" + String(pi)
        var peid = _find_studio_entity_by_name(studio, pname)
        var sc = max(Float32(0.25), pl.scale)
        var ppos = Vec3(pl.x, pl.y, pl.z)
        if peid >= 0:
            var cur = studio.entities[peid].copy()
            cur.translation = ppos
            cur.scale = Vec3(sc, sc, sc)
            _ = studio.commit_node_edit(peid, cur^, "WorldRecipe Ecology")
        else:
            _ = studio.spawn_entity(
                name=pname,
                position=ppos,
                scale=Vec3(sc, sc, sc),
                base_color=Vec3(0.24, 0.54, 0.28),
                roughness=Float32(0.82),
                metallic=Float32(0.0),
                record_undo=False,
            )
        plants_applied += 1

    if terrain_tris > 0 or settlement_tris > 0 or plants_applied > 0:
        studio.mark_dirty(True)
        studio.invalidate_capture_cache()
    return (terrain_tris, settlement_tris, plants_applied)


struct AudioDeckStepGridCache(Copyable, Movable, Resource):
    """Cached per-track `CyclesEventTrigger` onset grid powering Tab 0 of `PANEL_AUDIO_DECK`
    with real pattern steps, variable step counts (4/8/12/16), and click-to-toggle `cycles_code` editing."""
    comptime RESOURCE_ID: UInt64 = UInt64(0x464C545F41555354)

    var cached_code: String
    var num_steps: Int
    var auto_steps: Bool
    var track_names: List[String]
    var track_triggers: List[List[CyclesEventTrigger]]
    var track_step_active: List[List[Bool]]
    var track_step_sounds: List[List[String]]
    var track_default_sounds: List[String]
    var track_suffixes: List[String]

    def __init__(out self):
        self.cached_code = String("")
        self.num_steps = 8
        self.auto_steps = False
        self.track_names = List[String]()
        self.track_triggers = List[List[CyclesEventTrigger]]()
        self.track_step_active = List[List[Bool]]()
        self.track_step_sounds = List[List[String]]()
        self.track_default_sounds = List[String]()
        self.track_suffixes = List[String]()

    def __init__(out self, *, copy: Self):
        self.cached_code = copy.cached_code
        self.num_steps = copy.num_steps
        self.auto_steps = copy.auto_steps
        self.track_names = copy.track_names.copy()
        self.track_triggers = List[List[CyclesEventTrigger]](capacity=len(copy.track_triggers))
        for i in range(len(copy.track_triggers)):
            self.track_triggers.append(copy.track_triggers[i].copy())
        self.track_step_active = List[List[Bool]](capacity=len(copy.track_step_active))
        for i in range(len(copy.track_step_active)):
            self.track_step_active.append(copy.track_step_active[i].copy())
        self.track_step_sounds = List[List[String]](capacity=len(copy.track_step_sounds))
        for i in range(len(copy.track_step_sounds)):
            self.track_step_sounds.append(copy.track_step_sounds[i].copy())
        self.track_default_sounds = copy.track_default_sounds.copy()
        self.track_suffixes = copy.track_suffixes.copy()

    def set_num_steps(mut self, steps: Int):
        """Pins step resolution (clamped to `[4, 32]`) and invalidates cached quantization."""
        self.num_steps = max(4, min(32, steps))
        self.auto_steps = False
        self.cached_code = String("")

    def cycle_num_steps(mut self):
        """Cycles step resolution across 4 -> 8 -> 12 -> 16 -> 4."""
        if self.num_steps < 8:
            self.set_num_steps(8)
        elif self.num_steps < 12:
            self.set_num_steps(12)
        elif self.num_steps < 16:
            self.set_num_steps(16)
        else:
            self.set_num_steps(4)

    @staticmethod
    def _infer_step_count(all_trigs: List[List[CyclesEventTrigger]]) -> Int:
        """Selects the smallest step grid in `{8, 12, 16}` that resolves all trigger positions cleanly
        (preserving 8-step default resolution while expanding to 12 for triplets or 16 for 16th notes)."""
        var candidates = [8, 12, 16]
        var max_trigs = 0
        for ti in range(len(all_trigs)):
            if len(all_trigs[ti]) > max_trigs:
                max_trigs = len(all_trigs[ti])
        for ci in range(len(candidates)):
            var cand = candidates[ci]
            if cand < max_trigs:
                continue
            var aligned = True
            for ti in range(len(all_trigs)):
                for ei in range(len(all_trigs[ti])):
                    var scaled = all_trigs[ti][ei].cycle_pos * Float64(cand)
                    var nearest = Float64(Int(scaled + 0.5))
                    if abs(scaled - nearest) > 0.06:
                        aligned = False
                        break
                if not aligned:
                    break
            if aligned:
                return cand
        return 16

    @staticmethod
    def _extract_track_suffixes(code: String, n_tracks: Int) -> List[String]:
        var out = List[String](length=n_tracks, fill=String(""))
        var lines = code.split("\n")
        var ti = 0
        for li in range(len(lines)):
            var ln = String(lines[li].strip())
            if ln.byte_length() == 0 or ln.startswith("--"):
                continue
            if ti < n_tracks:
                var hash_pos = ln.find("#")
                if hash_pos >= 0:
                    out[ti] = String(ln[byte=hash_pos:])
                ti += 1
        return out^

    def sync_from_cycles_code(mut self, code: String) -> Bool:
        """Parses `code` via `run_program` and caches per-track `CyclesEventTrigger` onsets in `[0, 1)`."""
        if code == self.cached_code and len(self.track_step_active) > 0:
            return False
        var prog = run_program(code)
        if len(prog.errors) > 0 or len(prog.tracks) == 0:
            return False
        self.cached_code = code
        self.track_names.clear()
        self.track_triggers.clear()
        self.track_step_active.clear()
        self.track_step_sounds.clear()
        self.track_default_sounds.clear()
        var n_tr = len(prog.tracks)
        self.track_suffixes = Self._extract_track_suffixes(code, n_tr)
        var raw_trigs = List[List[CyclesEventTrigger]](capacity=n_tr)
        for ti in range(n_tr):
            raw_trigs.append(extract_cycle_triggers(prog.pat, prog.tracks[ti].root, Frac(0, 1), Frac(1, 1)))
        if self.auto_steps:
            self.num_steps = Self._infer_step_count(raw_trigs)
        var n_steps = max(4, min(32, self.num_steps))
        for ti in range(n_tr):
            var tname = prog.tracks[ti].name if prog.tracks[ti].name.byte_length() > 0 else ("d" + String(ti + 1))
            ref trigs = raw_trigs[ti]
            var active_row = List[Bool](length=n_steps, fill=False)
            var sound_row = List[String](length=n_steps, fill=String("~"))
            var def_snd = String("bd")
            var got_def = False
            for ei in range(len(trigs)):
                var cp = trigs[ei].cycle_pos
                if cp < 0.0 or cp >= 1.0:
                    continue
                var si = max(0, min(n_steps - 1, Int(floor(cp * Float64(n_steps) + 1.0e-6))))
                active_row[si] = True
                var snd = trigs[ei].sound if trigs[ei].sound.byte_length() > 0 else String("bd")
                sound_row[si] = snd
                if not got_def:
                    def_snd = snd
                    got_def = True
            self.track_names.append(tname)
            self.track_triggers.append(trigs.copy())
            self.track_step_active.append(active_row^)
            self.track_step_sounds.append(sound_row^)
            self.track_default_sounds.append(def_snd)
        return True

    def is_step_active(self, lane_idx: Int, step_idx: Int) -> Bool:
        if lane_idx < 0 or lane_idx >= len(self.track_step_active):
            return False
        if step_idx < 0 or step_idx >= len(self.track_step_active[lane_idx]):
            return False
        return self.track_step_active[lane_idx][step_idx]

    def toggle_step_and_rewrite(
        mut self,
        lane_idx: Int,
        step_idx: Int,
        mut ad_state: AudioDeckPanelState,
    ) -> Bool:
        """Click-toggles step `(lane_idx, step_idx)` and writes the updated pattern back into `ad_state.cycles_code`."""
        _ = self.sync_from_cycles_code(ad_state.cycles_code)
        if lane_idx < 0 or lane_idx >= len(self.track_step_active):
            return False
        if step_idx < 0 or step_idx >= len(self.track_step_active[lane_idx]):
            return False
        var next_on = not self.track_step_active[lane_idx][step_idx]
        self.track_step_active[lane_idx][step_idx] = next_on
        if next_on:
            var def_s = self.track_default_sounds[lane_idx] if lane_idx < len(self.track_default_sounds) else String("bd")
            self.track_step_sounds[lane_idx][step_idx] = def_s
        else:
            self.track_step_sounds[lane_idx][step_idx] = String("~")
        var new_code = String("")
        for ti in range(len(self.track_names)):
            if ti > 0:
                new_code += "\n"
            var pat_s = String("")
            for si in range(len(self.track_step_active[ti])):
                if si > 0:
                    pat_s += " "
                if self.track_step_active[ti][si]:
                    var tok = self.track_step_sounds[ti][si]
                    pat_s += tok if (tok.byte_length() > 0 and tok != "~") else self.track_default_sounds[ti]
                else:
                    pat_s += "~"
            var line = self.track_names[ti] + ' $ s "' + pat_s + '"'
            if ti < len(self.track_suffixes) and self.track_suffixes[ti].byte_length() > 0:
                line += " " + self.track_suffixes[ti]
            new_code += line
        ad_state.cycles_code = new_code
        ad_state.cycles_code_dirty = True
        ad_state.code_cursor = new_code.byte_length()
        self.cached_code = String("")
        _ = self.sync_from_cycles_code(new_code)
        return True


def _ad_ui_fmt1(v: Float32) -> String:
    var scaled = Int(v * Float32(10.0) + (Float32(0.5) if v >= Float32(0.0) else Float32(-0.5)))
    var neg = scaled < 0
    var a = -scaled if neg else scaled
    return ("-" if neg else "") + String(a // 10) + "." + String(a % 10)


def _ad_ui_fmt2(v: Float32) -> String:
    var scaled = Int(v * Float32(100.0) + (Float32(0.5) if v >= Float32(0.0) else Float32(-0.5)))
    var neg = scaled < 0
    var a = -scaled if neg else scaled
    var frac = a % 100
    var fs = ("0" + String(frac)) if frac < 10 else String(frac)
    return ("-" if neg else "") + String(a // 100) + "." + fs


def _ad_ui_hit(mx: Float32, my: Float32, x: Float32, y: Float32, w: Float32, h: Float32) -> Bool:
    return mx >= x and mx <= x + w and my >= y and my <= y + h


def draw_studio_audio_deck_panel(
    mut ui: UiContext,
    mut state: AudioDeckPanelState,
    mut step_cache: AudioDeckStepGridCache,
    rect: RectF,
    theme: StudioTheme,
) -> AudioDeckAction:
    """Unified Studio AudioDeck renderer: Tab 0 (Cycles) renders directly from `AudioDeckStepGridCache`
    with variable step counts (`4/8/12/16`) and zero synthetic checkerboard; Tabs 1–2 delegate to
    `draw_audio_deck_panel`."""
    if state.active_tab != AUDIO_TAB_CYCLES:
        return draw_audio_deck_panel(ui, state, rect, theme)
    var act = AudioDeckAction(AUDIO_ACT_NONE)
    if rect.w < Float32(40.0) or rect.h < Float32(40.0):
        return act^

    _ = step_cache.sync_from_cycles_code(state.cycles_code)
    var font_slot = ui.font_slot
    var mx = ui.mouse_x
    var my = ui.mouse_y
    var click = ui.mouse_pressed_l and (not ui._blocked_by_modal())
    var down = ui.mouse_down_l and (not ui._blocked_by_modal())

    var pad = Float32(8.0)
    var x0 = rect.x + pad
    var y = rect.y + pad
    var w = max(Float32(120.0), rect.w - pad * Float32(2.0))

    # Top bar: Tabs + step-count selector chip + Beat Phase Ring + BS.1770 LUFS readout
    var hdr_h = Float32(24.0)
    var tab_names = [String("Cycles"), String("Mixer"), String("Foley/FOA")]
    var tx = x0
    for ti in range(3):
        var tw = Float32(62.0) if ti < 2 else Float32(74.0)
        var sel = state.active_tab == ti
        var hov = _ad_ui_hit(mx, my, tx, y, tw, hdr_h)
        ui.draw_list.add_rect_styled(
            tx, y, tw, hdr_h,
            theme.accent_soft if sel else (theme.l3_hover if hov else theme.l2_card),
            theme.accent_primary if sel else theme.border_subtle,
            Float32(4.0), Float32(1.0), Float32(1.0), UI_FLAG_BORDER | UI_FLAG_TOP_BEVEL,
        )
        ui.draw_list.add_text(
            font_slot, ui.font, tab_names[ti],
            tx + Float32(8.0), y + Float32(15.0), Float32(11.0),
            theme.accent_primary if sel else theme.text_primary,
        )
        if click and hov:
            state.active_tab = ti
        tx += tw + Float32(4.0)

    # Variable step-count chip (`4st`/`8st`/`12st`/`16st`)
    var step_chip_w = Float32(44.0)
    if tx + step_chip_w + Float32(26.0) <= x0 + w:
        var schov = _ad_ui_hit(mx, my, tx, y, step_chip_w, hdr_h)
        ui.draw_list.add_rect_styled(
            tx, y, step_chip_w, hdr_h,
            theme.l3_hover if schov else theme.l2_card,
            theme.border_strong if schov else theme.border_subtle,
            Float32(4.0), Float32(1.0), Float32(1.0), UI_FLAG_BORDER,
        )
        ui.draw_list.add_text(
            font_slot, ui.font, String(step_cache.num_steps) + "st",
            tx + Float32(8.0), y + Float32(15.0), Float32(10.0), theme.text_primary,
        )
        if click and schov:
            step_cache.cycle_num_steps()
            _ = step_cache.sync_from_cycles_code(state.cycles_code)

    var ring_cx = x0 + w - Float32(14.0)
    var ring_cy = y + hdr_h * Float32(0.5)
    ui.draw_list.add_progress_ring(
        ring_cx, ring_cy, Float32(9.0), Float32(2.2),
        state.beat_phase, theme.accent_primary, rgba8_with_alpha(theme.text_muted, 65),
    )
    var lufs_col = theme.status_danger if state.last_report.has_clipping() else theme.status_ok
    if w > Float32(340.0):
        var lufs_s = _ad_ui_fmt1(state.last_report.integrated_lufs) + " LUFS"
        ui.draw_list.add_text(font_slot, ui.font, lufs_s, x0 + w - Float32(102.0), y + Float32(15.0), Float32(10.5), lufs_col)

    y += hdr_h + Float32(8.0)

    # Live-editable Cycles Pattern input
    var inp_h = ui.theme.row_height + Float32(4.0)
    if len(ui.box_stack) > 0:
        var top_i = len(ui.box_stack) - 1
        var saved_cx = ui.box_stack[top_i].cursor_x
        var saved_cy = ui.box_stack[top_i].cursor_y
        ui.box_stack[top_i].cursor_x = x0
        ui.box_stack[top_i].cursor_y = y
        var edited = ui.text_input("audio_cycles_code", state.cycles_code, w, "(click to type Cycles pattern)")
        ui.box_stack[top_i].cursor_x = saved_cx
        ui.box_stack[top_i].cursor_y = saved_cy
        if edited:
            state.cycles_code_dirty = True
            state.code_cursor = state.cycles_code.byte_length()
    var wid_code = ui.widget_id("audio_cycles_code")
    state.code_editing = (not ui._blocked_by_modal()) and (ui.focused_id == wid_code)
    if state.code_editing and ui.key_enter_pressed:
        act.kind = AUDIO_ACT_EVAL_CYCLES
        act.cycles_code = state.cycles_code

    y += inp_h + Float32(3.0)
    var status_line = (
        ("MODIFIED (Enter to eval) · " if state.cycles_code_dirty else ("EDIT · " if state.code_editing else "OK · "))
        + "BPM " + _ad_ui_fmt1(state.bpm) + " · Tracks " + String(state.track_count)
        + " · " + String(step_cache.num_steps) + " steps · Eval #" + String(state.eval_count)
        if state.last_parse_ok
        else ("ERR: " + state.last_error)
    )
    ui.draw_list.add_text(
        font_slot, ui.font, status_line,
        x0 + Float32(4.0), y + Float32(10.0), Float32(9.5),
        theme.status_warn if state.cycles_code_dirty else (theme.text_secondary if state.last_parse_ok else theme.status_danger),
    )
    y += Float32(15.0)

    # Live per-stem onset grid (real `CyclesEventTrigger` onsets, variable step count, Mute/Solo toggles)
    var n_lanes = max(1, min(4, max(len(state.track_names), len(step_cache.track_names))))
    var any_track_solo = False
    for li in range(min(len(state.track_names), len(state.track_solo))):
        if state.track_solo[li]:
            any_track_solo = True
            break
    var lane_h = Float32(16.0)
    var n_steps = max(4, step_cache.num_steps)
    var cur_step = Int(max(Float32(0.0), min(Float32(0.999), state.beat_phase)) * Float32(n_steps))
    var lbl_w = Float32(28.0)
    var btn_w = Float32(16.0)
    var grid_x = x0 + lbl_w + btn_w * Float32(2.0) + Float32(10.0)
    var grid_w = max(Float32(48.0), w - (grid_x - x0))
    var step_gap = Float32(3.0)
    var step_w = max(Float32(4.0), (grid_w - Float32(6.0) - step_gap * Float32(n_steps - 1)) / Float32(n_steps))

    for li in range(n_lanes):
        var tname = (
            step_cache.track_names[li]
            if li < len(step_cache.track_names)
            else (state.track_names[li] if li < len(state.track_names) else ("d" + String(li + 1)))
        )
        var is_muted = state.track_muted[li] if li < len(state.track_muted) else False
        var is_solo = state.track_solo[li] if li < len(state.track_solo) else False
        var lane_audible = (not is_muted) and ((not any_track_solo) or is_solo)
        ui.draw_list.add_text(
            font_slot, ui.font, tname,
            x0 + Float32(2.0), y + Float32(12.0), Float32(9.0),
            theme.text_primary if lane_audible else theme.text_muted,
        )
        var mx_btn = x0 + lbl_w + Float32(2.0)
        var sx_btn = mx_btn + btn_w + Float32(3.0)
        var m_hov = _ad_ui_hit(mx, my, mx_btn, y + Float32(1.0), btn_w, lane_h - Float32(2.0))
        var s_hov = _ad_ui_hit(mx, my, sx_btn, y + Float32(1.0), btn_w, lane_h - Float32(2.0))
        ui.draw_list.add_rect_styled(
            mx_btn, y + Float32(1.0), btn_w, lane_h - Float32(2.0),
            theme.status_danger if is_muted else (theme.l3_hover if m_hov else theme.l2_card),
            theme.border_subtle, Float32(2.0), Float32(1.0), Float32(1.0), UI_FLAG_BORDER,
        )
        ui.draw_list.add_text(font_slot, ui.font, "M", mx_btn + Float32(4.0), y + Float32(12.0), Float32(8.5), theme.text_on_accent if is_muted else theme.text_secondary)
        ui.draw_list.add_rect_styled(
            sx_btn, y + Float32(1.0), btn_w, lane_h - Float32(2.0),
            theme.status_warn if is_solo else (theme.l3_hover if s_hov else theme.l2_card),
            theme.border_subtle, Float32(2.0), Float32(1.0), Float32(1.0), UI_FLAG_BORDER,
        )
        ui.draw_list.add_text(font_slot, ui.font, "S", sx_btn + Float32(4.0), y + Float32(12.0), Float32(8.5), theme.text_on_accent if is_solo else theme.text_secondary)
        if click and m_hov and li < len(state.track_muted):
            state.track_muted[li] = not state.track_muted[li]
            state.dirty_audio_sync = True
            act.kind = AUDIO_ACT_MIXER_CHANGED
        if click and s_hov and li < len(state.track_solo):
            state.track_solo[li] = not state.track_solo[li]
            state.dirty_audio_sync = True
            act.kind = AUDIO_ACT_MIXER_CHANGED

        ui.draw_list.add_rect(grid_x, y, grid_w, lane_h, theme.l0_canvas, Float32(3.0), Float32(1.0), theme.border_subtle)
        for si in range(n_steps):
            var sx = grid_x + Float32(3.0) + Float32(si) * (step_w + step_gap)
            var sy = y + Float32(3.0)
            var sh = lane_h - Float32(6.0)
            var has_onset = step_cache.is_step_active(li, si)
            var is_playhead = si == cur_step
            var hov = _ad_ui_hit(mx, my, sx, y, step_w, lane_h)
            if click and hov:
                if step_cache.toggle_step_and_rewrite(li, si, state):
                    has_onset = step_cache.is_step_active(li, si)
                    act.kind = AUDIO_ACT_EVAL_CYCLES
                    act.cycles_code = state.cycles_code
            var scol: UInt32
            if is_playhead and has_onset:
                scol = theme.accent_primary if lane_audible else theme.text_muted
            elif has_onset:
                scol = theme.accent_soft if lane_audible else theme.l3_raised
            elif is_playhead:
                scol = theme.l3_hover
            elif hov:
                scol = theme.l3_raised
            else:
                scol = theme.l2_card
            ui.draw_list.add_rect(sx, sy, step_w, sh, scol, Float32(2.0))
        y += lane_h + Float32(3.0)
    y += Float32(3.0)

    ref dl = ui.draw_list
    var presets = [
        String('d1 $ s "bd sn hh*4" # gain 0.85'),
        String('d1 $ s "bd ~ bd sn" # gain 0.80'),
        String('d1 $ s "pad*2" # n "0 3 7 10" # gain 0.55'),
    ]
    var preset_labels = [String("Groove"), String("Pulse"), String("Ambient")]
    var bx = x0
    for pi in range(3):
        var pw = Float32(58.0)
        var phov = _ad_ui_hit(mx, my, bx, y, pw, Float32(22.0))
        dl.add_rect_styled(
            bx, y, pw, Float32(22.0),
            theme.l3_hover if phov else theme.l2_card,
            theme.border_strong if phov else theme.border_subtle,
            Float32(4.0), Float32(1.0), Float32(1.0), UI_FLAG_BORDER,
        )
        dl.add_text(font_slot, ui.font, preset_labels[pi], bx + Float32(7.0), y + Float32(14.5), Float32(10.0), theme.text_primary)
        if click and phov:
            state.cycles_code = presets[pi]
            act.kind = AUDIO_ACT_EVAL_CYCLES
            act.cycles_code = presets[pi]
        bx += pw + Float32(4.0)

    var ev_w = Float32(86.0)
    var ev_hov = _ad_ui_hit(mx, my, bx, y, ev_w, Float32(22.0))
    dl.add_rect_styled(
        bx, y, ev_w, Float32(22.0),
        theme.accent_primary if ev_hov else theme.accent_soft,
        theme.accent_primary, Float32(4.0), Float32(1.0), Float32(1.0), UI_FLAG_BORDER,
    )
    dl.add_text(font_slot, ui.font, "Eval Cycles", bx + Float32(10.0), y + Float32(14.5), Float32(10.0), theme.text_on_accent if ev_hov else theme.accent_primary)
    if click and ev_hov:
        act.kind = AUDIO_ACT_EVAL_CYCLES
        act.cycles_code = state.cycles_code
    bx += ev_w + Float32(4.0)

    if bx + Float32(76.0) <= x0 + w:
        var an_w = Float32(76.0)
        var an_hov = _ad_ui_hit(mx, my, bx, y, an_w, Float32(22.0))
        dl.add_rect_styled(
            bx, y, an_w, Float32(22.0),
            theme.l3_hover if an_hov else theme.l2_card,
            theme.border_subtle, Float32(4.0), Float32(1.0), Float32(1.0), UI_FLAG_BORDER,
        )
        dl.add_text(font_slot, ui.font, "Analyze", bx + Float32(12.0), y + Float32(14.5), Float32(10.0), theme.text_primary)
        if click and an_hov:
            act.kind = AUDIO_ACT_INSPECT_SPECTRUM
    y += Float32(28.0)

    # Transport + BPM / Swing / Cutoff controls
    var play_w = Float32(48.0)
    var play_hov = _ad_ui_hit(mx, my, x0, y, play_w, Float32(18.0))
    dl.add_rect_styled(
        x0, y, play_w, Float32(18.0),
        theme.status_ok if state.is_playing else (theme.l3_hover if play_hov else theme.l2_card),
        theme.border_subtle, Float32(3.0), Float32(1.0), Float32(1.0), UI_FLAG_BORDER,
    )
    dl.add_text(
        font_slot, ui.font, "Pause" if state.is_playing else "Play",
        x0 + Float32(7.0), y + Float32(12.5), Float32(9.5),
        theme.text_on_accent if state.is_playing else theme.text_primary,
    )
    if click and play_hov:
        state.is_playing = not state.is_playing
        state.dirty_audio_sync = True
        act.kind = AUDIO_ACT_MIXER_CHANGED

    var ctrl_x = x0 + play_w + Float32(6.0)
    var ctrl_w = max(Float32(40.0), (w - play_w - Float32(18.0)) / Float32(3.0))
    var bpm_u = max(Float32(0.0), min(Float32(1.0), (state.bpm - Float32(60.0)) / Float32(140.0)))
    dl.add_rect(ctrl_x, y, ctrl_w, Float32(18.0), theme.l0_canvas, Float32(3.0), Float32(1.0), theme.border_subtle)
    dl.add_rect(ctrl_x + Float32(1.0), y + Float32(1.0), max(Float32(2.0), (ctrl_w - Float32(2.0)) * bpm_u), Float32(16.0), theme.accent_soft, Float32(2.0))
    dl.add_text(font_slot, ui.font, "BPM:" + _ad_ui_fmt1(state.bpm), ctrl_x + Float32(4.0), y + Float32(12.0), Float32(9.0), theme.text_primary)
    if down and _ad_ui_hit(mx, my, ctrl_x, y, ctrl_w, Float32(18.0)):
        var u = max(Float32(0.0), min(Float32(1.0), (mx - ctrl_x) / max(Float32(1.0), ctrl_w)))
        state.bpm = Float32(60.0) + u * Float32(140.0)
        state.dirty_audio_sync = True
        act.kind = AUDIO_ACT_MIXER_CHANGED

    var sw_x = ctrl_x + ctrl_w + Float32(6.0)
    var sw_u = max(Float32(0.0), min(Float32(1.0), state.swing * Float32(2.0)))
    dl.add_rect(sw_x, y, ctrl_w, Float32(18.0), theme.l0_canvas, Float32(3.0), Float32(1.0), theme.border_subtle)
    dl.add_rect(sw_x + Float32(1.0), y + Float32(1.0), max(Float32(2.0), (ctrl_w - Float32(2.0)) * sw_u), Float32(16.0), theme.accent_soft, Float32(2.0))
    dl.add_text(font_slot, ui.font, "Swg:" + _ad_ui_fmt2(state.swing), sw_x + Float32(4.0), y + Float32(12.0), Float32(9.0), theme.text_primary)
    if down and _ad_ui_hit(mx, my, sw_x, y, ctrl_w, Float32(18.0)):
        var u = max(Float32(0.0), min(Float32(1.0), (mx - sw_x) / max(Float32(1.0), ctrl_w)))
        state.swing = u * Float32(0.5)
        state.dirty_audio_sync = True
        act.kind = AUDIO_ACT_MIXER_CHANGED

    var ct_x = sw_x + ctrl_w + Float32(6.0)
    var ct_u = max(Float32(0.0), min(Float32(1.0), (state.cutoff_scale - Float32(0.1)) / Float32(1.9)))
    dl.add_rect(ct_x, y, ctrl_w, Float32(18.0), theme.l0_canvas, Float32(3.0), Float32(1.0), theme.border_subtle)
    dl.add_rect(ct_x + Float32(1.0), y + Float32(1.0), max(Float32(2.0), (ctrl_w - Float32(2.0)) * ct_u), Float32(16.0), theme.accent_soft, Float32(2.0))
    dl.add_text(font_slot, ui.font, "Cut:" + _ad_ui_fmt2(state.cutoff_scale), ct_x + Float32(4.0), y + Float32(12.0), Float32(9.0), theme.text_primary)
    if down and _ad_ui_hit(mx, my, ct_x, y, ctrl_w, Float32(18.0)):
        var u = max(Float32(0.0), min(Float32(1.0), (mx - ct_x) / max(Float32(1.0), ctrl_w)))
        state.cutoff_scale = Float32(0.1) + u * Float32(1.9)
        state.dirty_audio_sync = True
        act.kind = AUDIO_ACT_MIXER_CHANGED
    y += Float32(22.0)

    # 8-band FFT Spectrum Bars + BS.1770 LUFS Meter
    var spec_h = max(Float32(36.0), min(Float32(74.0), rect.bottom() - y - Float32(42.0)))
    dl.add_rect(x0, y, w, spec_h, theme.l0_canvas, Float32(4.0), Float32(1.0), theme.border_subtle)
    var bar_gap = Float32(4.0)
    var bar_w = max(Float32(8.0), (w - Float32(12.0) - bar_gap * Float32(AUDIO_SPECTRUM_BANDS - 1)) / Float32(AUDIO_SPECTRUM_BANDS))
    for bi in range(AUDIO_SPECTRUM_BANDS):
        var lv = max(Float32(0.04), min(Float32(1.0), state.last_report.band_energies[bi]))
        var bh = max(Float32(3.0), (spec_h - Float32(14.0)) * lv)
        var b_x = x0 + Float32(6.0) + Float32(bi) * (bar_w + bar_gap)
        var b_y = y + spec_h - Float32(6.0) - bh
        var b_col = theme.accent_primary if bi < 3 else (theme.status_ok if bi < 6 else theme.status_warn)
        dl.add_rect(b_x, b_y, bar_w, bh, b_col, Float32(2.0))
    y += spec_h + Float32(6.0)

    var meter_h = Float32(16.0)
    dl.add_rect(x0, y, w, meter_h, theme.l0_canvas, Float32(3.0), Float32(1.0), theme.border_subtle)
    var lufs_norm = max(Float32(0.0), min(Float32(1.0), (state.last_report.integrated_lufs + Float32(60.0)) / Float32(60.0)))
    dl.add_rect(x0 + Float32(1.0), y + Float32(1.0), max(Float32(2.0), (w - Float32(2.0)) * lufs_norm), meter_h - Float32(2.0), lufs_col, Float32(2.0))
    var tgt_x = x0 + w * (Float32(44.0) / Float32(60.0))
    dl.add_rect(tgt_x, y, Float32(2.0), meter_h, theme.text_primary)
    y += meter_h + Float32(4.0)
    var diag_txt = (
        "Mom: " + _ad_ui_fmt1(state.last_report.momentary_lufs)
        + " · Peak: " + _ad_ui_fmt1(state.last_report.true_peak_dbtp)
        + " dBTP · Centroid: " + _ad_ui_fmt1(state.last_report.spectral_centroid_hz)
        + " Hz · Clips: " + String(state.last_report.clipping_samples)
    )
    dl.add_text(font_slot, ui.font, diag_txt, x0, y + Float32(9.5), Float32(9.5), theme.text_secondary)
    return act^


def draw_live_audio_deck_step_grid(
    mut ui: UiContext,
    mut state: AudioDeckPanelState,
    mut step_cache: AudioDeckStepGridCache,
    rect: RectF,
    theme: StudioTheme,
) -> Bool:
    """Renders real `CyclesEventTrigger` onset steps in Tab 0 of `PANEL_AUDIO_DECK` with variable step counts
    and click-toggles steps back into `state.cycles_code`."""
    if state.active_tab != AUDIO_TAB_CYCLES or rect.w < Float32(40.0) or rect.h < Float32(40.0):
        return False
    _ = step_cache.sync_from_cycles_code(state.cycles_code)
    var pad = Float32(8.0)
    var x0 = rect.x + pad
    var w = max(Float32(120.0), rect.w - pad * Float32(2.0))
    var hdr_h = Float32(24.0)
    var inp_h = ui.theme.row_height + Float32(4.0)
    var y = rect.y + pad + hdr_h + Float32(8.0) + inp_h + Float32(3.0) + Float32(15.0)

    var n_lanes = max(1, min(4, len(state.track_names)))
    var any_track_solo = False
    for li in range(min(len(state.track_names), len(state.track_solo))):
        if state.track_solo[li]:
            any_track_solo = True
            break
    var lane_h = Float32(16.0)
    var n_steps = max(4, step_cache.num_steps)
    var cur_step = Int(max(Float32(0.0), min(Float32(0.999), state.beat_phase)) * Float32(n_steps))
    var lbl_w = Float32(28.0)
    var btn_w = Float32(16.0)
    var grid_x = x0 + lbl_w + btn_w * Float32(2.0) + Float32(10.0)
    var grid_w = max(Float32(48.0), w - (grid_x - x0))
    var step_gap = Float32(3.0)
    var step_w = max(Float32(4.0), (grid_w - Float32(6.0) - step_gap * Float32(n_steps - 1)) / Float32(n_steps))

    var mx = ui.mouse_x
    var my = ui.mouse_y
    var click = ui.mouse_pressed_l and (not ui._blocked_by_modal())
    var toggled = False

    for li in range(n_lanes):
        var is_muted = state.track_muted[li] if li < len(state.track_muted) else False
        var is_solo = state.track_solo[li] if li < len(state.track_solo) else False
        var lane_audible = (not is_muted) and ((not any_track_solo) or is_solo)
        ui.draw_list.add_rect(grid_x, y, grid_w, lane_h, theme.l0_canvas, Float32(3.0), Float32(1.0), theme.border_subtle)
        for si in range(n_steps):
            var sx = grid_x + Float32(3.0) + Float32(si) * (step_w + step_gap)
            var sy = y + Float32(3.0)
            var sh = lane_h - Float32(6.0)
            var has_onset = step_cache.is_step_active(li, si)
            var is_playhead = si == cur_step
            var hov = mx >= sx and mx <= sx + step_w and my >= y and my <= y + lane_h
            if click and hov:
                if step_cache.toggle_step_and_rewrite(li, si, state):
                    has_onset = step_cache.is_step_active(li, si)
                    toggled = True
            var scol: UInt32
            if is_playhead and has_onset:
                scol = theme.accent_primary if lane_audible else theme.text_muted
            elif has_onset:
                scol = theme.accent_soft if lane_audible else theme.l3_raised
            elif is_playhead:
                scol = theme.l3_hover
            elif hov:
                scol = theme.l3_raised
            else:
                scol = theme.l2_card
            ui.draw_list.add_rect(sx, sy, step_w, sh, scol, Float32(2.0))
        y += lane_h + Float32(3.0)
    return toggled


def _studio_hierarchy_row(
    mut studio: FlintStudioState,
    row: HierarchyRow,
    ent_name: String,
    row_w: Float32,
    display_order: List[Int],
) -> Tuple[Bool, Int]:
    """Renders an indented collapsible hierarchy row with disclosure toggle, Ctrl/Shift selection,
    and drag-and-drop reparenting source/target. Returns `(dropped_here, dropped_child_id)`."""
    ref ui = studio.ui_ctx
    var row_h = ui.theme.row_height
    var wid = ui.widget_id("hier_row_" + String(row.entity_id))

    if len(ui.scroll_stack) > 0:
        var top_i = len(ui.box_stack) - 1
        var cy = ui.box_stack[top_i].cursor_y
        var sc = ui.scroll_stack[len(ui.scroll_stack) - 1]
        if cy + row_h < sc.view_rect.y or cy > sc.view_rect.bottom():
            _ = ui._alloc_item_rect(wid, row_w, row_h)
            ui.culled_items_this_frame += 1
            return (False, -1)

    var r = ui._alloc_item_rect(wid, row_w, row_h)
    var indent = Float32(row.depth * 14)
    var is_pri = studio.selected_entity_id == row.entity_id
    var is_sel = studio.is_selected(row.entity_id)
    var ptr_blocked = ui._blocked_by_modal() or ui._is_pointer_blocked_by_popup(wid)

    var bg_col = UInt32(0)
    if is_pri:
        bg_col = ui.theme.accent
    elif is_sel:
        bg_col = pack_rgba8(48, 86, 138, 220)
    elif (not ptr_blocked) and r.contains(ui.mouse_x, ui.mouse_y):
        bg_col = ui.theme.bg_widget_hover

    if bg_col != 0:
        ui.draw_list.add_rect(r.x, r.y, r.w, r.h, bg_col, 3.0)

    var disc_x = r.x + indent + Float32(4.0)
    var disc_r = _RectF(disc_x, r.y, Float32(16.0), r.h)
    var hovered = (not ptr_blocked) and r.contains(ui.mouse_x, ui.mouse_y)
    if hovered:
        ui.hovered_id = wid
        ui.hovered_rect = ui._clip_hovered_rect(r)

    if row.has_children:
        var ax = disc_x + Float32(7.0)
        var ay = r.center_y()
        if row.expanded:
            ui.draw_list.add_line(ax - Float32(4.0), ay - Float32(2.0), ax, ay + Float32(3.0), 1.6, ui.theme.text_primary)
            ui.draw_list.add_line(ax, ay + Float32(3.0), ax + Float32(4.0), ay - Float32(2.0), 1.6, ui.theme.text_primary)
        else:
            ui.draw_list.add_line(ax - Float32(2.0), ay - Float32(4.0), ax + Float32(3.0), ay, 1.6, ui.theme.text_primary)
            ui.draw_list.add_line(ax + Float32(3.0), ay, ax - Float32(2.0), ay + Float32(4.0), 1.6, ui.theme.text_primary)

    if hovered and ui.mouse_pressed_l:
        if row.has_children and disc_r.contains(ui.mouse_x, ui.mouse_y):
            _ = studio.toggle_hierarchy_expanded(row.entity_id)
        else:
            studio.select_entity(
                row.entity_id,
                multi_select=ui.key_ctrl,
                range_select=ui.key_shift,
                visible_order=display_order,
            )

    var mark = "* " if is_pri else ("+ " if is_sel else "")
    var txt_col = pack_rgba8(14, 18, 24, 255) if is_pri else ui.theme.text_primary
    ui._draw_text(
        mark + ent_name,
        disc_x + Float32(16.0),
        r.y + Float32(3.0),
        ui.theme.font_size,
        txt_col,
    )

    _ = ui.begin_drag_source("STUDIO_ENTITY", row.entity_id, ent_name)
    var drop = ui.accept_drag_target("STUDIO_ENTITY")
    if drop[0] and drop[1] != row.entity_id:
        return (True, drop[1])
    return (False, -1)




comptime ASSET_DIALOG_IMPORT = 1
comptime ASSET_DIALOG_CREATE = 2


def _asset_spawn_controls(mut studio: FlintStudioState, first: Int, last: Int, button_w: Float32):
    var ids = [String("card_empty"), String("card_cube"), String("card_point_light"), String("card_spot_light"), String("card_camera"), String("card_audio_emitter")]
    var labels = [String("Empty"), String("Cube"), String("Point Light"), String("Spot Light"), String("Camera"), String("Audio Emitter")]
    var icons = [ICON_EMPTY, ICON_CUBE, ICON_LIGHT_POINT, ICON_LIGHT_SPOT, ICON_CAMERA, ICON_AUDIO]
    for i in range(first, last):
        var w = button_w if button_w > 0 else studio.ui_ctx._measure_text(labels[i], studio.studio_theme.font_body) + Float32(32)
        if studio.ui_ctx.icon_button(ids[i], icons[i], labels[i], w=w, h=24):
            _ = studio.spawn_card_entity(i)
            studio.asset_browser_state.dialog = 0


def _begin_insp_card_body(
    mut ui: UiContext,
    hdr_r: RectF,
    theme: StudioTheme,
    inset: Float32 = 6.0,
) -> Tuple[Int, Float32, Float32]:
    """Starts a joined lower `L2_card` body under a `collapsible_card` header without altering `id_stack`."""
    var top_i = len(ui.box_stack) - 1
    var orig_x = ui.box_stack[top_i].cursor_x
    var body_y = hdr_r.bottom() - Float32(1.0)
    ui.draw_list.add_rounded_rect_ex(
        hdr_r.x,
        body_y,
        hdr_r.w,
        Float32(4.0),
        theme.l2_card,
        Float32(0.0),
        Float32(0.0),
        RADIUS_MD,
        RADIUS_MD,
        Float32(1.0),
        theme.border_subtle,
        Float32(1.0),
        0,
    )
    var bg_idx = len(ui.draw_list.prims) - 1
    ui.box_stack[top_i].cursor_x = hdr_r.x + inset
    ui.box_stack[top_i].cursor_y = hdr_r.bottom() + Float32(5.0)
    return (bg_idx, orig_x, max(Float32(60.0), hdr_r.w - inset * Float32(2.0)))


def _end_insp_card_body(
    mut ui: UiContext,
    bg_idx: Int,
    orig_x: Float32,
    bottom_gap: Float32 = 6.0,
):
    """Patches the joined `L2_card` body height in-place and restores the parent cursor."""
    var top_i = len(ui.box_stack) - 1
    var end_y = ui.box_stack[top_i].cursor_y + Float32(4.0)
    if bg_idx >= 0 and bg_idx < len(ui.draw_list.prims):
        ui.draw_list.prims[bg_idx].y1 = max(ui.draw_list.prims[bg_idx].y0 + Float32(4.0), end_y)
    ui.box_stack[top_i].cursor_x = orig_x
    ui.box_stack[top_i].cursor_y = end_y + bottom_gap


def _draw_insp_header_badge(
    mut ui: UiContext,
    hdr_r: RectF,
    text: String,
    bg: UInt32,
    fg: UInt32,
):
    """Draws a compact right-aligned semantic pill inside a `collapsible_card` header bar."""
    var fsz = ui.studio_theme.font_caption
    var tw = ui._measure_text_styled(text, fsz, UI_FONT_BOLD)
    var pw = max(Float32(34.0), tw + Float32(12.0))
    var ph = Float32(18.0)
    if hdr_r.w < pw + Float32(72.0):
        return
    var px = hdr_r.right() - pw - Float32(6.0)
    var py = hdr_r.center_y() - ph * Float32(0.5)
    ui.draw_list.add_rect_styled(
        px, py, pw, ph,
        bg, rgba8_with_alpha(fg, 96),
        RADIUS_XS, Float32(1.0), Float32(1.0), UI_FLAG_BORDER,
    )
    ui.draw_text_in_rect(RectF(px, py, pw, ph), text, fsz, fg, UI_ALIGN_CENTER, UI_FONT_BOLD)


def _draw_insp_sub_disclosure(
    mut ui: UiContext,
    id: String,
    label_text: String,
    width: Float32,
    theme: StudioTheme,
    default_open: Bool = False,
) -> Bool:
    """Subtle in-card sub-disclosure (1px top hairline + smooth chevron + muted caption) compatible with `tree_pop()`."""
    var top_i = len(ui.box_stack) - 1
    var row_h = Float32(22.0)
    var wid = ui.widget_id(id)
    var st = ui._get_state(wid)
    if not st.tree_initialized:
        st.tree_open = default_open
        st.tree_initialized = True
        ui.state_map[wid] = st
    var r = ui._alloc_item_rect(wid, width, row_h)
    ui._register_focusable(wid, allow_auto_focus=False)
    ui.draw_list.add_line(r.x, r.y + Float32(0.5), r.right(), r.y + Float32(0.5), Float32(1.0), theme.border_subtle)
    var blocked = ui._blocked_by_modal()
    var ptr_blocked = blocked or ui._is_pointer_blocked_by_popup(wid)
    var hov = (not ptr_blocked) and r.contains(ui.mouse_x, ui.mouse_y)
    if hov:
        ui.hovered_id = wid
        ui.hovered_rect = ui._clip_hovered_rect(r)
        ui.draw_list.add_rect(r.x, r.y + Float32(2.0), r.w, r.h - Float32(2.0), theme.l3_raised, RADIUS_XS)
        if ui.mouse_pressed_l:
            ui._set_focused(wid)
            st.tree_open = not st.tree_open
            ui.state_map[wid] = st
    elif (not blocked) and ui.focused_id == wid and (ui.key_enter_pressed or ui.key_space_pressed or ui.pad_confirm):
        st.tree_open = not st.tree_open
        ui.state_map[wid] = st
    var exp_t = ui.animator.drive_expand(wid, st.tree_open)
    draw_studio_chevron(
        ui.draw_list,
        r.x + Float32(2.0),
        r.center_y() - Float32(5.0) + Float32(1.0),
        Float32(10.0),
        theme.text_primary if (st.tree_open or hov) else theme.text_muted,
        exp_t,
        Float32(1.35),
    )
    ui.draw_text_in_rect(
        RectF(r.x + Float32(16.0), r.y + Float32(1.0), max(Float32(16.0), r.w - Float32(18.0)), r.h - Float32(1.0)),
        label_text,
        theme.font_caption,
        theme.text_primary if (st.tree_open or hov) else theme.text_secondary,
        UI_ALIGN_LEFT,
        UI_FONT_BOLD if st.tree_open else UI_FONT_REGULAR,
        truncate=True,
    )
    if st.tree_open:
        ui.box_stack[top_i].cursor_x += Float32(16.0)
        ui.id_stack.append(wid)
    return st.tree_open


def _draw_insp_segmented_3(
    mut ui: UiContext,
    id: String,
    label_text: String,
    opt0: String,
    opt1: String,
    opt2: String,
    mut selected_idx: Int,
    theme: StudioTheme,
    row_w: Float32,
) -> Bool:
    """Obsidian v2 left-label 3-way segmented pill control."""
    var row_pair = ui.property_row_label(label_text, row_w)
    var ctrl = row_pair[1]
    ui.draw_list.add_recessed_well(
        ctrl.x, ctrl.y + Float32(1.0), ctrl.w, max(Float32(18.0), ctrl.h - Float32(2.0)),
        theme.l0_canvas, theme.border_subtle, RADIUS_SM, Float32(1.0),
    )
    var opts = [opt0, opt1, opt2]
    var gap = Float32(2.0)
    var seg_w = max(Float32(18.0), (ctrl.w - Float32(4.0) - gap * Float32(2.0)) / Float32(3.0))
    var changed = False
    var blocked = ui._blocked_by_modal()
    var ptr_blocked = blocked or ui._is_pointer_blocked_by_popup()
    for i in range(3):
        var sr = RectF(
            ctrl.x + Float32(2.0) + Float32(i) * (seg_w + gap),
            ctrl.y + Float32(3.0),
            seg_w,
            max(Float32(14.0), ctrl.h - Float32(6.0)),
        )
        var sid = ui.widget_id(id + "#seg_" + String(i))
        ui._register_focusable(sid, allow_auto_focus=False)
        var is_sel = selected_idx == i
        var hov = (not ptr_blocked) and sr.contains(ui.mouse_x, ui.mouse_y)
        if hov:
            ui.hovered_id = sid
            ui.hovered_rect = ui._clip_hovered_rect(sr)
            if ui.mouse_pressed_l and selected_idx != i:
                selected_idx = i
                changed = True
        if is_sel:
            ui.draw_list.add_rect_styled(
                sr.x, sr.y, sr.w, sr.h,
                theme.l3_raised, theme.border_control,
                RADIUS_XS, Float32(1.0), Float32(1.0), UI_FLAG_BORDER | UI_FLAG_TOP_BEVEL,
            )
        elif hov:
            ui.draw_list.add_rect(sr.x, sr.y, sr.w, sr.h, theme.l2_card, RADIUS_XS)
        ui.draw_text_in_rect(
            sr, opts[i], theme.font_caption,
            theme.accent_primary if is_sel else (theme.text_primary if hov else theme.text_secondary),
            UI_ALIGN_CENTER, UI_FONT_BOLD if is_sel else UI_FONT_REGULAR, pad_x=Float32(2.0), truncate=True,
        )
    return changed


def _ab_source_pill_button(
    mut ui: UiContext,
    id: String,
    icon_id: Int,
    label_text: String,
    active: Bool,
    w: Float32,
    h: Float32,
    theme: StudioTheme,
) -> Bool:
    var wid = ui.widget_id(id)
    var r = ui._alloc_item_rect(wid, w, h)
    var blocked = ui._blocked_by_modal()
    var ptr_blocked = blocked or ui._is_pointer_blocked_by_popup(wid)
    var hovered = (not ptr_blocked) and r.contains(ui.mouse_x, ui.mouse_y)
    if hovered:
        ui.hovered_id = wid
        ui.hovered_rect = ui._clip_hovered_rect(r)
        if ui.mouse_pressed_l:
            ui.active_id = wid
    var clicked = (not blocked) and hovered and ui.mouse_released_l and ui.active_id == wid
    var pressed = (not blocked) and ui.active_id == wid and ui.mouse_down_l
    var sp = ui.animator.drive_widget(wid, hovered, pressed, False)
    var h_t = sp[0]
    var acc = theme.accent_primary
    var bg = rgba8_scale_alpha(acc, Float32(0.22)) if active else (theme.l3_hover if hovered else theme.l3_raised)
    var brd = acc if active else (theme.border_strong if hovered else theme.border_control)
    ui.draw_list.add_rect_styled(r.x, r.y, r.w, r.h, bg, brd, RADIUS_SM, Float32(1.0), Float32(1.0), UI_FLAG_BORDER)
    var fg = acc if active else (theme.text_primary if (hovered or h_t > Float32(0.2)) else theme.text_secondary)
    var icon_sz = Float32(14.0)
    if label_text.byte_length() > 0:
        draw_studio_icon(ui.draw_list, icon_id, r.x + Float32(6.0), r.center_y() - icon_sz * Float32(0.5), icon_sz, fg, Float32(1.4))
        var tr = RectF(r.x + icon_sz + Float32(10.0), r.y, max(Float32(4.0), r.w - icon_sz - Float32(13.0)), r.h)
        ui.draw_text_in_rect(tr, label_text, theme.font_caption, fg, UI_ALIGN_LEFT, UI_FONT_BOLD if active else UI_FONT_REGULAR, truncate=True)
    else:
        draw_studio_icon(ui.draw_list, icon_id, r.center_x() - icon_sz * Float32(0.5), r.center_y() - icon_sz * Float32(0.5), icon_sz, fg, Float32(1.4))
    return clicked


def _draw_project_assets(mut studio: FlintStudioState, panel: RectF) -> Bool:
    if not studio.asset_browser_scanned and (studio.asset_browser_dir or studio.asset_browser_pack):
        _ = studio.scan_asset_browser()
    ref ui = studio.ui_ctx
    ref theme = studio.studio_theme
    var width = max(Float32(1), panel.w - 16)
    var total = len(studio.asset_browser_entries)
    var wide = width >= 800
    var open_creative = False
    var src_tab = studio.asset_browser_state.source_tab
    var toolbar = FlexStyle.row(gap=5, pad=0)
    toolbar.fixed_h = 28
    toolbar.min_h = 28
    toolbar.shrink = 0
    ui.begin_box("ab_toolbar", toolbar)
    var src_proj_w = Float32(72) if width >= 430 else Float32(27)
    var src_lib_w = Float32(96) if width >= 430 else Float32(27)
    var import_w = Float32(92) if width >= 295 else Float32(27)
    var create_w = Float32(79) if width >= 295 else Float32(27)
    var show_search_inline = (total > 0 or src_tab == 1) and width >= 390
    var search_w = min(Float32(180), width * Float32(0.26)) if show_search_inline else Float32(0)
    var reserved_w = (
        src_proj_w
        + 5
        + src_lib_w
        + 5
        + import_w
        + (Float32(0) if wide else create_w + 5)
        + 40
        + (search_w + 5 if search_w > 0 else Float32(0))
    )
    var context_w = max(Float32(0), width - reserved_w)
    if _ab_source_pill_button(ui, "ab_src_project", ICON_FOLDER, "Project" if src_proj_w > 30 else "", src_tab == 0, src_proj_w, 26, theme):
        studio.asset_browser_state.source_tab = 0
        src_tab = 0
    if _ab_source_pill_button(ui, "ab_src_library", ICON_SPARK, "CC0 Library" if src_lib_w > 30 else "", src_tab == 1, src_lib_w, 26, theme):
        studio.asset_browser_state.source_tab = 1
        src_tab = 1
    var context = ui._alloc_item_rect(ui.widget_id("ab_context"), context_w, 26)
    if context.w > 27:
        draw_studio_icon(
            ui.draw_list,
            ICON_SPARK if src_tab == 1 else ICON_FOLDER,
            context.x + 2,
            context.center_y() - 8,
            16,
            theme.accent_primary,
            1.5,
        )
    if context.w > 62:
        var name = String("CC0 Library") if src_tab == 1 else String("Project")
        if src_tab == 0 and total > 0:
            name += "  /  " + String(total) + (" asset" if total == 1 else " assets")
        ui._draw_text(ui._truncate_text_ellipsis(name, context.w - 26, theme.font_body), context.x + 25, context.center_y() - theme.font_body * 0.5, theme.font_body, theme.text_secondary)
    if search_w > 0:
        _ = ui.text_input("ab_search", studio.asset_browser_state.search_query, search_w, "Find CC0 assets" if src_tab == 1 else "Find assets")
    if not wide and ui.icon_button("ab_create", ICON_CUBE, "Create" if create_w > 30 else "", w=create_w, h=26):
        studio.asset_browser_state.dialog = ASSET_DIALOG_CREATE
    if ui.icon_button("ab_rescan", ICON_REFRESH, w=27, h=26):
        _ = studio.scan_asset_browser()
    if ui.icon_button("ab_import", ICON_PLUS, "Import" if import_w > 30 else "", active=True, w=import_w, h=26):
        studio.asset_browser_state.dialog = ASSET_DIALOG_IMPORT
    ui.end_box()

    var controls_h = Float32(34)
    if src_tab == 1:
        ui.begin_box("ab_hero_cats", toolbar)
        var cat = studio.asset_browser_state.hero_category
        var cat_all = cat == "" or cat == "all"
        var pill_w = min(Float32(92), max(Float32(52), (width - Float32(18)) * Float32(0.24)))
        if ui.icon_button("ab_hero_cat_all", ICON_GRID, "All", active=cat_all, w=pill_w, h=24):
            studio.asset_browser_state.hero_category = String("all")
        if ui.icon_button("ab_hero_cat_prop", ICON_CUBE, "Props", active=(cat == "prop"), w=pill_w, h=24):
            studio.asset_browser_state.hero_category = String("prop")
        if ui.icon_button("ab_hero_cat_foliage", ICON_FOLIAGE, "Foliage", active=(cat == "foliage"), w=pill_w, h=24):
            studio.asset_browser_state.hero_category = String("foliage")
        if ui.icon_button("ab_hero_cat_material", ICON_MATERIAL, "Materials", active=(cat == "material"), w=pill_w + Float32(10), h=24):
            studio.asset_browser_state.hero_category = String("material")
        ui.end_box()
        controls_h += 30
        if search_w == 0:
            _ = ui.text_input("ab_search_compact", studio.asset_browser_state.search_query, max(Float32(40), width - 4), "Find CC0 assets")
            controls_h += 32

        var items = search_hero_library(
            studio.asset_browser_state.hero_category,
            studio.asset_browser_state.search_query,
        )
        var scroll_h = max(Float32(24), panel.h - controls_h - 18)
        ui.begin_scroll_view("ab_entries_scroll", 0.0, scroll_h, frameless=True)
        var entry_w = max(Float32(24), width - 16)
        if len(items) == 0:
            ui.label("No CC0 assets match current filter.", theme.text_muted)
        for i in range(len(items)):
            ref entry = items[i]
            var clicked = ui.button("ab_hero_item_" + String(i), "", entry_w, 28)
            var r = ui.last_item_rect
            if r.h > 0 and r.bottom() >= ui.scroll_stack[len(ui.scroll_stack) - 1].view_rect.y and r.y <= ui.scroll_stack[len(ui.scroll_stack) - 1].view_rect.bottom():
                var accent = theme.accent_primary
                var icon_id = ICON_CUBE
                if entry.category == "foliage":
                    accent = rgba8(78, 192, 112, 255)
                    icon_id = ICON_FOLIAGE
                elif entry.category == "material":
                    accent = rgba8(224, 168, 72, 255)
                    icon_id = ICON_MATERIAL
                ui.draw_list.add_accent_bar(r.x + Float32(2.0), r.y + Float32(4.0), Float32(2.5), max(Float32(4.0), r.h - Float32(8.0)), accent, True)
                if entry.category == "material":
                    var sw_col = rgba8(
                        linear_to_srgb_u8(entry.preview_rgb.x),
                        linear_to_srgb_u8(entry.preview_rgb.y),
                        linear_to_srgb_u8(entry.preview_rgb.z),
                        255,
                    )
                    ui.draw_list.add_circle(r.x + Float32(17.0), r.center_y(), Float32(6.5), sw_col, Float32(1.0), theme.border_strong)
                else:
                    draw_studio_icon(ui.draw_list, icon_id, r.x + Float32(10.0), r.center_y() - Float32(7.0), Float32(14.0), accent, Float32(1.4))

                var badges_w = Float32(0.0)
                if r.w >= Float32(150.0):
                    var cc0_w = Float32(34.0)
                    var cc0_r = RectF(r.right() - cc0_w - Float32(6.0), r.center_y() - Float32(8.0), cc0_w, Float32(16.0))
                    var cc0_col = rgba8(78, 192, 112, 255)
                    ui.draw_list.add_rect_styled(cc0_r.x, cc0_r.y, cc0_r.w, cc0_r.h, theme.l0_canvas, rgba8_with_alpha(cc0_col, 95), RADIUS_XS, Float32(1.0), Float32(1.0), UI_FLAG_BORDER)
                    ui.draw_text_in_rect(cc0_r, "CC0", Float32(9.5), cc0_col, UI_ALIGN_CENTER, UI_FONT_MONO)
                    badges_w += cc0_w + Float32(10.0)
                if r.w >= Float32(250.0) and entry.subcategory.byte_length() > 0:
                    var sub_tw = ui._measure_text_styled(entry.subcategory, Float32(9.5), UI_FONT_MONO)
                    var sub_w = max(Float32(36.0), min(Float32(96.0), sub_tw + Float32(10.0)))
                    var sub_r = RectF(r.right() - badges_w - sub_w - Float32(6.0), r.center_y() - Float32(8.0), sub_w, Float32(16.0))
                    ui.draw_list.add_rect_styled(sub_r.x, sub_r.y, sub_r.w, sub_r.h, theme.l0_canvas, rgba8_with_alpha(accent, 90), RADIUS_XS, Float32(1.0), Float32(1.0), UI_FLAG_BORDER)
                    ui.draw_text_in_rect(sub_r, entry.subcategory, Float32(9.5), accent, UI_ALIGN_CENTER, UI_FONT_MONO, truncate=True)
                    badges_w += sub_w + Float32(8.0)

                ui.draw_text_in_rect(
                    RectF(r.x + Float32(30.0), r.y, max(Float32(16.0), r.w - Float32(36.0) - badges_w), r.h),
                    entry.name, theme.font_body, theme.text_primary, UI_ALIGN_LEFT, UI_FONT_REGULAR, truncate=True,
                )
            _ = ui.begin_drag_source("ASSET_ENTRY", i, entry.uri)
            if clicked:
                var target = studio.selected_entity_id if entry.category == "material" else -1
                _ = studio.activate_asset_entry(entry.uri, target_entity_id=target, drop_pos=Vec3(Float32(i % 6) * Float32(0.5), 0, 0), from_drop=False)
        ui.end_scroll_view()
        return False

    if wide:
        ui.begin_box("ab_spawn_cards", toolbar)
        _asset_spawn_controls(studio, 0, 6, 0)
        open_creative = ui.button("asset_creative_composer", "Creative Studio", 140, 24)
        ui.end_box()
        controls_h += 32
    elif total > 0 and search_w == 0:
        _ = ui.text_input("ab_search_compact", studio.asset_browser_state.search_query, max(Float32(40), width - 4), "Find assets")
        controls_h += 32

    var query = FlintStudioState._ascii_lower(String(studio.asset_browser_state.search_query.strip()))
    var match_count = 0
    for i in range(len(studio.asset_browser_entries)):
        if (not query) or FlintStudioState._ascii_lower(studio.asset_browser_entries[i]).find(query) >= 0:
            match_count += 1

    if match_count == 0:
        # Render empty deck directly on l1_shell (no phantom scrollbar / zero 2x HiDPI bottom clip)
        # while still registering `ab_entries_scroll` in `cached_rects` for layout contracts.
        var deck_h = max(Float32(24.0), panel.h - controls_h - Float32(10.0))
        var empty_rect = ui._alloc_item_rect(ui.widget_id("ab_entries_scroll"), width, deck_h)
        var deck_act = draw_asset_empty_deck(ui, empty_rect, theme, total > 0)
        if deck_act[0]:
            studio.asset_browser_state.dialog = ASSET_DIALOG_IMPORT
        elif deck_act[1] >= 0:
            _ = studio.spawn_card_entity(deck_act[1])
    else:
        var scroll_h = max(Float32(24), panel.h - controls_h - 18)
        ui.begin_scroll_view("ab_entries_scroll", 0.0, scroll_h, frameless=True)
        var entry_w = max(Float32(24), width - 16)
        for i in range(len(studio.asset_browser_entries)):
            var path = studio.asset_browser_entries[i]
            if query and FlintStudioState._ascii_lower(path).find(query) < 0:
                continue
            var clicked = ui.button("ab_item_" + String(i), "", entry_w, 26)
            var r = ui.last_item_rect
            if r.h > 0 and r.bottom() >= ui.scroll_stack[len(ui.scroll_stack) - 1].view_rect.y and r.y <= ui.scroll_stack[len(ui.scroll_stack) - 1].view_rect.bottom():
                var accent = asset_filter_accent(classify_asset_filter(path), theme)
                ui.draw_list.add_accent_bar(r.x + Float32(2.0), r.y + Float32(4.0), Float32(2.5), max(Float32(4.0), r.h - Float32(8.0)), accent, True)
                draw_studio_icon(ui.draw_list, icon_for_path(path, False), r.x + Float32(10.0), r.center_y() - Float32(7.0), Float32(14.0), accent, Float32(1.4))
                var dot_idx = path.rfind(".")
                var ext_w = Float32(0.0)
                if dot_idx >= 0 and dot_idx + 1 < path.byte_length() and r.w >= Float32(140.0):
                    var ext_s = String(path[byte=dot_idx + 1 :])
                    var e_tw = ui._measure_text_styled(ext_s, Float32(10.0), UI_FONT_MONO)
                    ext_w = max(Float32(28.0), e_tw + Float32(10.0))
                    var er = RectF(r.right() - ext_w - Float32(6.0), r.center_y() - Float32(8.0), ext_w, Float32(16.0))
                    ui.draw_list.add_rect_styled(er.x, er.y, er.w, er.h, theme.l0_canvas, rgba8_with_alpha(accent, 90), RADIUS_XS, Float32(1.0), Float32(1.0), UI_FLAG_BORDER)
                    ui.draw_text_in_rect(er, ext_s, Float32(10.0), accent, UI_ALIGN_CENTER, UI_FONT_MONO)
                    ext_w += Float32(10.0)
                ui.draw_text_in_rect(
                    RectF(r.x + Float32(30.0), r.y, max(Float32(16.0), r.w - Float32(36.0) - ext_w), r.h),
                    path, theme.font_body, theme.text_primary, UI_ALIGN_LEFT, UI_FONT_REGULAR, truncate=True, middle_ellipsis=True,
                )
            _ = ui.begin_drag_source("ASSET_ENTRY", i, path)
            if clicked:
                var low = FlintStudioState._ascii_lower(path)
                var target = studio.selected_entity_id if (low.endswith(".flmat") or low.endswith(".flrig") or low.endswith(".flanim")) else -1
                _ = studio.activate_asset_entry(path, target_entity_id=target, drop_pos=Vec3(Float32(i % 6) * Float32(0.5), 0, 0), from_drop=False)
        ui.end_scroll_view()
    return open_creative


def _draw_asset_dialog(mut studio: FlintStudioState):
    ref ui = studio.ui_ctx
    var is_import = studio.asset_browser_state.dialog == ASSET_DIALOG_IMPORT
    var needs_folder = not studio.project_root and not studio.asset_browser_dir
    var open = True
    var width = min(Float32(420), max(Float32(96), ui.screen_w - 20))
    var open_creative = False
    var height = Float32(268 if needs_folder else 210) if is_import else Float32(194)
    if ui.begin_modal("ab_dialog", "Import asset" if is_import else "Create scene object", width, height, open):
        if is_import:
            ui.label("Source file")
            _ = ui.text_input("ab_source", studio.import_src_input, width - 36, "File path")
            if needs_folder:
                ui.label("Project folder")
                _ = ui.text_input("ab_project", studio.asset_browser_state.import_folder, width - 36, "Existing project directory")
            ui.label("Destination in project")
            _ = ui.text_input("ab_destination", studio.import_dst_subdir, width - 36, "assets")
            ui.begin_box("ab_dialog_actions", FlexStyle.row(gap=6, pad=0))
            if ui.icon_button("ab_confirm", ICON_PLUS, "Import", active=True, w=84, h=25):
                var folder = String(studio.asset_browser_state.import_folder.strip())
                if needs_folder and not is_directory(folder, follow_symlinks=True):
                    studio.push_toast("Choose an existing project folder", 1, 3)
                else:
                    if needs_folder:
                        studio.asset_browser_dir = folder
                    var src = studio.import_src_input
                    var dst = studio.import_dst_subdir
                    var result = studio.import_asset_to_project(src, dst)
                    if result[0]:
                        studio.asset_browser_state.search_query = ""
                        studio.import_src_input = ""
                        open = False
                    elif needs_folder:
                        studio.asset_browser_dir = ""
            if ui.button("ab_cancel", "Cancel", 72, 25):
                open = False
            ui.end_box()
        else:
            for row in range(3):
                ui.begin_box("ab_create_row_" + String(row), FlexStyle.row(gap=6, pad=0))
                _asset_spawn_controls(studio, row * 2, row * 2 + 2, (width - 42) * Float32(0.5))
                ui.end_box()
            open_creative = ui.button("asset_creative_composer", "Creative Studio", width - 36, 24)
        ui.end_modal()
    if open_creative:
        open = False
        _ = studio.open_dock_panel("creative")
    if not open:
        studio.asset_browser_state.dialog = 0

def _emit_play_banner(mut studio: FlintStudioState, vp: RectF):
    """A strip across the top of the viewport while Play runs, so edits made now are never a surprise."""
    if studio.pie.mode == PIE_STOPPED:
        return
    var th = studio.studio_theme.copy()
    var paused = studio.pie.mode == PIE_PAUSED
    var col = th.play_paused if paused else th.play_mode
    var bh = Float32(22.0)
    studio.ui_ctx.draw_list.add_rect(vp.x, vp.y, vp.w, bh, col)
    var msg = String("PAUSED") if paused else String("PLAYING")
    msg += "  -  changes made during Play are discarded on Stop (Shift+F5)"
    studio.ui_ctx._draw_text(msg, vp.x + Float32(10.0), vp.y + Float32(4.0), Float32(13.0), th.text_on_accent)


def _emit_status_bar(mut studio: FlintStudioState, sw: Float32, sh: Float32):
    """Bottom status bar: scene + dirty state, mode, selection, tool, and the latest message
    (click it to open the console)."""
    var th = studio.studio_theme.copy()
    var y = sh - STUDIO_STATUS_BAR_H
    studio.ui_ctx.draw_list.add_rect(Float32(0.0), y, sw, STUDIO_STATUS_BAR_H, th.l1_shell, 0.0, 1.0, th.border_subtle)
    var fs = Float32(12.0)
    var ty = y + Float32(4.0)
    var left = scene_display_name(studio.scene_file_path)
    if studio.dirty:
        left += "  *unsaved"
    var mode = String("Editing")
    if studio.pie.mode == PIE_PLAYING:
        mode = "Playing"
    elif studio.pie.mode == PIE_PAUSED:
        mode = "Paused"
    var tool = String("Move")
    if studio.gizmo_mode == GIZMO_MODE_ROTATE:
        tool = "Rotate"
    elif studio.gizmo_mode == GIZMO_MODE_SCALE:
        tool = "Scale"
    elif studio.gizmo_mode == GIZMO_MODE_SELECT:
        tool = "Select"
    var mid = mode + "   |   " + String(studio.selected_count()) + " selected   |   " + tool
    mid += " (" + ("Local" if studio.gizmo_local_space else "World") + ")"
    if studio.snap_enabled:
        mid += "   |   Snap " + String(studio.grid_snap_m) + " m"
    var x = Float32(10.0)
    studio.ui_ctx._draw_text(left, x, ty, fs, th.text_primary if studio.dirty else th.text_secondary)
    x += studio.ui_ctx._measure_text(left, fs) + Float32(24.0)
    studio.ui_ctx._draw_text(mid, x, ty, fs, th.text_secondary)
    x += studio.ui_ctx._measure_text(mid, fs) + Float32(24.0)
    var coop_txt = (
        "Co-op :"
        + String(studio.coop_transport.local_port)
        + " ("
        + String(len(studio.coop_transport.peers))
        + " peers)"
        if studio.coop_transport.bound
        else String("Co-op Off")
    )
    var coop_col = th.status_ok if studio.coop_transport.bound else th.text_muted
    var coop_w = studio.ui_ctx._measure_text(coop_txt, fs)
    studio.ui_ctx._draw_text(coop_txt, x, ty, fs, coop_col)
    var blocked = studio.ui_ctx.modal_depth > 0 or studio.ui_ctx.had_modal_prev_frame or studio.confirm_modal_open
    if (
        not blocked
        and studio.ui_ctx.mouse_pressed_l
        and studio.ui_ctx.mouse_y >= y
        and studio.ui_ctx.mouse_x >= x - Float32(4.0)
        and studio.ui_ctx.mouse_x <= x + coop_w + Float32(6.0)
    ):
        if not studio.coop_transport.bound:
            if studio.start_coop_udp(0, loopback_only=True):
                studio.push_toast(
                    "Co-op UDP listening on :" + String(studio.coop_transport.local_port), 0, 2.2
                )
        else:
            studio.share_modal_open = True
    x += coop_w + Float32(20.0)
    var last = String("Console (F1 for shortcuts)")
    var last_col = th.text_muted
    if len(studio.console_log) > 0:
        last = studio.console_log[len(studio.console_log) - 1]
        if last.startswith("[error]"):
            last_col = th.status_danger
        elif last.startswith("[warn]"):
            last_col = th.status_warn
    var lw = studio.ui_ctx._measure_text(last, fs)
    var lx = max(x, sw - lw - Float32(12.0))
    studio.ui_ctx._draw_text(last, lx, ty, fs, last_col)
    if (
        not blocked
        and studio.ui_ctx.mouse_pressed_l
        and studio.ui_ctx.mouse_y >= y
        and studio.ui_ctx.mouse_x >= lx - Float32(6.0)
    ):
        studio.console_open = True


def _emit_studio_modals(mut studio: FlintStudioState):
    """File (Open / Save As), Share & Procedural Hub, Console, Keyboard shortcuts and first-run Welcome dialogs."""
    if studio.share_modal_open and not studio.confirm_modal_open:
        if studio.ui_ctx.begin_modal("share_hub_modal", "Share & Supertools Hub", Float32(520.0), Float32(348.0), studio.share_modal_open):
            studio.ui_ctx.label("Export playable <flint-stage> embeds, GIF turntables & procedural worlds:", studio.studio_theme.text_secondary)
            studio.ui_ctx.begin_box("share_hub_row1", FlexStyle.row(gap=8.0, pad=2.0))
            if studio.ui_ctx.button("share_gif_btn", "Capture Turntable GIF", 156.0, 26.0):
                _ = studio.execute_palette_command(PAL_CMD_CAPTURE_TURNTABLE_GIF)
            if studio.ui_ctx.button("share_web_btn", "Publish <flint-stage>", 156.0, 26.0):
                _ = studio.execute_palette_command(PAL_CMD_PUBLISH_WEB)
            if studio.ui_ctx.button("share_lut_btn", "Cycle Lookdev LUT", 156.0, 26.0):
                _ = studio.execute_palette_command(PAL_CMD_LOOKDEV_STYLIZED_PRESET)
            studio.ui_ctx.end_box()
            studio.ui_ctx.begin_box("share_hub_row2", FlexStyle.row(gap=8.0, pad=2.0))
            if studio.ui_ctx.button("share_sdf_btn", "Spawn SDF Sculpt", 156.0, 26.0):
                _ = studio.execute_palette_command(PAL_CMD_SPAWN_SDF_SCULPT)
            if studio.ui_ctx.button("share_biome_btn", "Run Biome Scatter", 156.0, 26.0):
                _ = studio.execute_palette_command(PAL_CMD_BIOME_SCATTER)
            if studio.ui_ctx.button("share_pbr_btn", "Fit Photo -> PBR", 156.0, 26.0):
                _ = studio.execute_palette_command(PAL_CMD_FIT_MATERIAL_PHOTO)
            studio.ui_ctx.end_box()
            studio.ui_ctx.begin_box("share_hub_coop_row", FlexStyle.row(gap=8.0, pad=2.0))
            if studio.ui_ctx.button("share_coop_host_btn", "Host Co-op UDP", 156.0, 26.0):
                if studio.start_coop_udp(7777, loopback_only=False):
                    studio.push_toast(
                        "Co-op UDP host bound on :" + String(studio.coop_transport.local_port), 0, 2.5
                    )
            if studio.ui_ctx.button("share_coop_undo_btn", "Local Peer Undo", 156.0, 26.0):
                if studio.selective_undo_local_peer():
                    studio.push_toast("Reverted newest local co-op edit", 0, 2.0)
            studio.ui_ctx.end_box()
            studio.ui_ctx.begin_box("share_hub_coop_peer_row", FlexStyle.row(gap=8.0, pad=2.0))
            var peer_buf = studio.coop_peer_input
            _ = studio.ui_ctx.text_input("share_coop_peer_addr", peer_buf, Float32(316.0), "peer host:port (e.g. 127.0.0.1:7777)")
            studio.coop_peer_input = peer_buf
            if studio.ui_ctx.button("share_coop_join_btn", "Connect Peer", 156.0, 26.0):
                var peer_args = List[String](capacity=2)
                peer_args.append("--coop-peer")
                peer_args.append(String(studio.coop_peer_input.strip()))
                if studio.configure_coop_from_args(peer_args):
                    studio.push_toast("Co-op peer " + studio.coop_peer_input + " connected", 0, 2.5)
                else:
                    studio.push_toast("Invalid peer address (use a.b.c.d:port): " + studio.coop_peer_input, 1, 2.8)
            studio.ui_ctx.end_box()
            var lut_info = "Stylized Post LUT: " + studio.stylized_lookdev.lut_preset + " (flags=" + String(Int(studio.stylized_lookdev.flags)) + ")"
            studio.ui_ctx.label(lut_info, studio.studio_theme.accent_primary)
            if studio.last_share_status.byte_length() > 0:
                studio.ui_ctx.label(studio.last_share_status, studio.studio_theme.text_primary)
            if studio.last_share_embed_html.byte_length() > 0:
                studio.ui_ctx.label(studio.last_share_embed_html, studio.studio_theme.text_muted)
            if studio.ui_ctx.button("share_close_btn", "Close", 96.0, 24.0):
                studio.share_modal_open = False
            studio.ui_ctx.end_modal()

    if studio.file_modal_open and not studio.confirm_modal_open:
        var title = String("Save Scene As") if studio.file_modal_save_as else String("Open Scene")
        if studio.ui_ctx.begin_modal("file_modal", title, Float32(520.0), Float32(330.0), studio.file_modal_open):
            studio.ui_ctx.label("Scene path (relative to the project, or absolute):", studio.studio_theme.text_secondary)
            var path_buf = studio.file_modal_path
            _ = studio.ui_ctx.text_input("file_modal_path", path_buf, Float32(488.0), "scenes/level.flscnb")
            studio.file_modal_path = path_buf
            if len(studio.recent_scenes) > 0:
                studio.ui_ctx.label("Recent:", studio.studio_theme.text_muted)
                var pick = -1
                for i in range(min(6, len(studio.recent_scenes))):
                    if studio.ui_ctx.button("recent_" + String(i), studio.recent_scenes[i], 488.0, 22.0):
                        pick = i
                if pick >= 0:
                    studio.file_modal_path = studio.recent_scenes[pick]
            studio.ui_ctx.begin_box("file_modal_btns", FlexStyle.row(gap=8.0, pad=2.0))
            var go = studio.ui_ctx.button("file_modal_ok", "Save" if studio.file_modal_save_as else "Open", 96.0, 26.0)
            if go or studio.ui_ctx.key_enter_pressed:
                _ = studio.submit_file_modal()
            if studio.ui_ctx.button("file_modal_cancel", "Cancel", 86.0, 26.0):
                studio.file_modal_open = False
            studio.ui_ctx.end_box()
            studio.ui_ctx.end_modal()

    if studio.console_open:
        if studio.ui_ctx.begin_modal("console_modal", "Console", Float32(640.0), Float32(380.0), studio.console_open):
            var n = len(studio.console_log)
            var row_h = studio.ui_ctx.theme.row_height
            studio.ui_ctx.begin_scroll_view("console_scroll", Float32(608.0), Float32(280.0), row_h * Float32(max(1, n)))
            if n == 0:
                studio.ui_ctx.label("No messages yet.", studio.studio_theme.text_muted)
            var i = n - 1
            while i >= 0:  # newest first
                var line = studio.console_log[i]
                var col = studio.studio_theme.text_primary
                if line.startswith("[error]"):
                    col = studio.studio_theme.status_danger
                elif line.startswith("[warn]"):
                    col = studio.studio_theme.status_warn
                studio.ui_ctx.label(line, col)
                i -= 1
            studio.ui_ctx.end_scroll_view()
            studio.ui_ctx.begin_box("console_btns", FlexStyle.row(gap=8.0, pad=2.0))
            if studio.ui_ctx.button("console_clear", "Clear", 86.0, 26.0):
                studio.console_log.clear()
            if studio.ui_ctx.button("console_close", "Close", 86.0, 26.0):
                studio.console_open = False
            studio.ui_ctx.end_box()
            studio.ui_ctx.end_modal()

    if studio.help_open or studio.welcome_open:
        var welcome = studio.welcome_open and not studio.help_open
        var open_flag = True
        var title = String("Welcome to Flint Studio") if welcome else String("Keyboard Shortcuts")
        if studio.ui_ctx.begin_modal("help_modal", title, Float32(560.0), Float32(500.0) if welcome else Float32(470.0), open_flag):
            var mc = studio.studio_theme.text_muted
            if welcome:
                if studio.ui_ctx.button("welcome_first_art", "Repaint a miniature car", 230, 26):
                    studio.launch_art_tool("first-art-edit")
                studio.ui_ctx.label("Build a scene, press F5 to play it, Shift+F5 to stop.")
                studio.ui_ctx.label("Ctrl+K opens the command palette: every command is there.", mc)
            var lines = List[String]()
            lines.append("Q / W / E / R      Select / Move / Rotate / Scale tool")
            lines.append("X                  Local / World gizmo space")
            lines.append("G                  Grid snap on/off")
            lines.append("F                  Frame selection")
            lines.append("Esc / right-click  Cancel a gizmo drag (Esc alone clears the selection)")
            lines.append("Click / drag       Select / marquee (Shift adds, Ctrl toggles)")
            lines.append("Arrows             Nudge selection over the viewport, else orbit; walk the Hierarchy")
            lines.append("Wheel / MMB drag   Dolly / pan     Alt+LMB orbit     RMB+WASDQE fly")
            lines.append("Ctrl+Z / Ctrl+Y    Undo / Redo")
            lines.append("Ctrl+D  Ctrl+C  Ctrl+V  Del   Duplicate  Copy  Paste  Delete")
            lines.append("Ctrl+A / F2        Select all / Rename")
            lines.append("Ctrl+S  Ctrl+Shift+S  Ctrl+O  Ctrl+N   Save / Save As / Open / New")
            lines.append("F5 / Shift+F6 / F7 / Shift+F5   Play / Pause / Step / Stop")
            lines.append("F6                 PIE Tweaks panel (during Play)")
            lines.append("Ctrl+B             Reload gameplay .so")
            lines.append("Ctrl+K             Command palette        F1  This list      F8  Source editor")
            for i in range(len(lines)):
                studio.ui_ctx.label(lines[i], mc if (welcome and i > 6) else studio.studio_theme.text_secondary)
            if studio.ui_ctx.button("help_close", "Got it" if welcome else "Close", 96.0, 26.0):
                open_flag = False
            studio.ui_ctx.end_modal()
        if not open_flag:
            if welcome:
                studio.dismiss_welcome()
            studio.help_open = False
            studio.welcome_open = False


def emit_studio_ui_draw_list(
    mut ui: UiDrawList,
    mut studio: FlintStudioState,
    font_slot: Int,
    font: SdfFont,
    screen_w: Int,
    screen_h: Int,
    gpu_ms: Float64 = 0.0,
    mounted_packs: Int = 0,
    mcp_clients: Int = 0,
    input: InputState = InputState(),
    dt: Float32 = 1.0 / 60.0,
):
    """Builds the `Flint Studio v5` visual editor UI using `DockSpace` + `UiContext`
    with multi-select, collapsible indented hierarchy tree + drag-and-drop reparenting,
    centroid multi-select gizmos, and single/bulk `FieldVisitor` Inspector."""
    studio._normalize_selection_from_primary()
    studio._prune_selection()
    WorkspacePresetManager.ensure_studio_deck_tabs(studio.dock)

    var ui_sc = studio.effective_ui_scale()
    var sw = Float32(max(320, screen_w)) / ui_sc
    var sh = Float32(max(240, screen_h)) / ui_sc
    studio._last_screen_w = sw
    studio._last_screen_h = sh

    if (not studio.ui_ctx.font.valid) and font.valid:
        studio.ui_ctx.font = font.copy()
    studio.ui_ctx.font_slot = font_slot
    studio.ui_ctx.dock_style_v2 = True
    studio.ui_ctx.set_studio_theme(studio.studio_theme)
    studio.ui_ctx.set_anim_mode(studio.anim_mode)
    studio.ui_ctx.theme.font_size = studio.studio_theme.font_body
    studio.ui_ctx.theme.row_height = Float32(24.0)

    var scaled_input = input.copy()
    if abs(ui_sc - Float32(1.0)) > Float32(1.0e-4):
        scaled_input.last_mouse_x = input.last_mouse_x / ui_sc
        scaled_input.last_mouse_y = input.last_mouse_y / ui_sc
        scaled_input.delta_x = input.delta_x / ui_sc
        scaled_input.delta_y = input.delta_y / ui_sc
    studio.ui_ctx.begin_frame(scaled_input, sw, sh, dt, studio.input_map)
    # The command palette is drawn last but is modal: panels drawn before it must not react to the
    # pointer under its scrim (it reads the mouse directly, so it is unaffected).
    var pie_tweaks_hit = (
        studio.pie.mode != PIE_STOPPED
        and studio.pie_tweaks.visible
        and (
            studio.pie_tweaks.dragging >= 0
            or studio.pie_tweaks.contains(Int(studio.ui_ctx.mouse_x), Int(studio.ui_ctx.mouse_y))
        )
    )
    studio.ui_ctx.pointer_blocked = studio.command_palette.is_open or pie_tweaks_hit
    if studio.ui_ctx.mouse_pressed_l or studio.ui_ctx.mouse_released_l:
        studio.ui_edit_seq += 1
        studio._edit_focus_id = UInt64(0)  # a click ends any typing interaction
    if studio.input_rebind_active:
        if input.key_pressed(UI_KEY_ESCAPE):
            studio.cancel_input_rebind()
        else:
            for k in range(512):
                if (k >= 340 and k <= 347) or k == UI_KEY_ESCAPE:
                    continue
                if input.key_pressed(k):
                    var mods = MOD_NONE
                    if input.key_down(341) or input.key_down(345):
                        mods |= MOD_CTRL
                    if input.key_down(340) or input.key_down(344):
                        mods |= MOD_SHIFT
                    if input.key_down(342) or input.key_down(346):
                        mods |= MOD_ALT
                    var tgt_ctx = studio.input_rebind_context
                    var tgt_act = studio.input_rebind_action
                    if studio.input_map.rebind_key(tgt_ctx, tgt_act, k, mods):
                        studio.push_toast("Rebound " + tgt_act + " -> " + _keycode_display_name(k), 0, 2.0)
                    studio.cancel_input_rebind()
                    break
    studio.ui_ctx.set_keyboard_capture(
        studio.input_rebind_active
        or studio.command_palette.is_open
        or studio.agent_panel.wants_keyboard()
        or studio.code_drawer.has_keyboard_focus
    )

    var palette_was_open = studio.command_palette.is_open
    var overlay_blocked = (
        studio.confirm_modal_open
        or studio.ui_ctx.modal_depth > 0
        or studio.ui_ctx.had_modal_prev_frame
        or studio.command_palette.is_open
        or pie_tweaks_hit
    )

    # 0. Slim 32px Unified Studio Header Bar (`0..STUDIO_HEADER_BAR_H`)
    var scene_title = studio.scene_file_path
    var last_sl = scene_title.rfind("/")
    if last_sl >= 0 and last_sl + 1 < scene_title.byte_length():
        var sub_title = String(scene_title[byte=last_sl + 1 :])
        scene_title = sub_title^
    var hdr_build_state = (
        2
        if studio.code_drawer.build_status == BUILD_STATUS_ERROR
        else (1 if studio.code_drawer.build_status == BUILD_STATUS_BUILDING else 0)
    )
    var show_win_ctrls = False
    var win_is_max = False
    # Window controls depend only on client-side decorations, not on the reduced-motion setting.
    var wc_opt = studio.app.resources.get_ptr[WindowStateResource]()
    if wc_opt and wc_opt.value()[unsafe_offset=0].initialized and len(wc_opt.value()[unsafe_offset=0].windows) > 0:
        show_win_ctrls = wc_opt.value()[unsafe_offset=0].windows[0].uses_client_decorations()
        win_is_max = wc_opt.value()[unsafe_offset=0].windows[0].maximized
    var hdr_act = studio.header_bar.draw(
        studio.ui_ctx.draw_list,
        font_slot,
        studio.ui_ctx.font,
        studio.studio_theme,
        studio.ui_ctx.animator,
        sw,
        scene_title,
        studio.dirty,
        studio.workspace_mgr.active_preset,
        studio._aggregate_agent_status(),
        studio.agent_bus.pending_approval_count(),
        hdr_build_state,
        studio.ui_ctx.mouse_x,
        studio.ui_ctx.mouse_y,
        studio.ui_ctx.mouse_down_l and (not overlay_blocked),
        studio.ui_ctx.mouse_pressed_l and (not overlay_blocked),
        Float32(0.0),
        show_window_controls=show_win_ctrls,
        window_maximized=win_is_max,
        pie_active=(studio.pie.mode == PIE_PLAYING),
    )
    if hdr_act.kind == HDR_ACT_WORKSPACE:
        _ = studio.apply_workspace_preset(hdr_act.int_val, sw, sh)
    elif hdr_act.kind == HDR_ACT_WORKSPACE_PICKER:
        studio.open_command_palette(PALETTE_ALL, "Workspace:")
    elif hdr_act.kind == HDR_ACT_COMMAND_PALETTE:
        studio.open_command_palette(PALETTE_ALL)
    elif hdr_act.kind == HDR_ACT_AGENT_TOGGLE:
        _ = studio.execute_palette_command(PAL_CMD_AGENT_TOGGLE_PANEL)
    elif hdr_act.kind == HDR_ACT_THEME_CYCLE:
        studio.set_studio_theme((studio.studio_theme_idx + 1) % 4)
    elif hdr_act.kind == HDR_ACT_SAVE:
        _ = studio.execute_palette_command(PAL_CMD_SAVE_SCENE)
    elif hdr_act.kind == HDR_ACT_SHARE:
        _ = studio.execute_palette_command(PAL_CMD_SHARE_HUB)
    elif hdr_act.kind == HDR_ACT_BUILD:
        _ = studio.execute_palette_command(PAL_CMD_BUILD_HOT_RELOAD)
    elif hdr_act.kind == HDR_ACT_MENU:
        studio.menu.bar.group = 0 if studio.menu.bar.group < 0 else -1
    elif hdr_act.kind == HDR_ACT_WIN_MINIMIZE:
        var wm_opt = studio.app.resources.get_ptr_mut[WindowStateResource]()
        if wm_opt and len(wm_opt.value()[unsafe_offset=0].windows) > 0:
            wm_opt.value()[unsafe_offset=0].windows[0].minimize()
    elif hdr_act.kind == HDR_ACT_WIN_MAXIMIZE:
        var wm_opt = studio.app.resources.get_ptr_mut[WindowStateResource]()
        if wm_opt and len(wm_opt.value()[unsafe_offset=0].windows) > 0:
            wm_opt.value()[unsafe_offset=0].windows[0].toggle_maximize()
    elif hdr_act.kind == HDR_ACT_WIN_DRAG_MOVE:
        var wm_opt = studio.app.resources.get_ptr_mut[WindowStateResource]()
        if wm_opt and len(wm_opt.value()[unsafe_offset=0].windows) > 0:
            wm_opt.value()[unsafe_offset=0].windows[0].start_interactive_move()
    elif hdr_act.kind == HDR_ACT_WIN_CLOSE:
        _ = studio.request_quit()

    # 1. Obsidian v2 DockSpace below Header Bar
    var dock_rect = RectF(
        Float32(0.0),
        STUDIO_HEADER_BAR_H,
        sw,
        max(Float32(64.0), sh - STUDIO_HEADER_BAR_H - STUDIO_STATUS_BAR_H),
    )
    studio.ui_ctx.update_dock_space(studio.dock, dock_rect)

    var vp_info = studio.dock.find_panel("SceneViewport")
    var vp = (
        vp_info[3]
        if vp_info[0] >= 0
        else RectF(Float32(240.0), STUDIO_HEADER_BAR_H + Float32(12.0), sw - Float32(520.0), sh - Float32(190.0))
    )
    # The scene renders over the whole window; `vp` is only the clip/input hole (see `viewport_transform`).
    var vxf = ViewportTransform.from_logical(vp, sw, sh, ui_sc)

    # 2. 3D Viewport Active Selection Gizmo + Visual Agent Theatre HUD + Floating ViewportHud
    var show_edit_gizmo = (studio.pie.mode != PIE_PLAYING) or studio.pie_camera_ejected
    var giz_piv = studio.selection_gizmo_pivot()
    if studio.active_gizmo_handle == GIZMO_AXIS_NONE and not studio.gz_dragging:
        studio.viewport_ctrl.gizmo.drag_delta_text = String("")
    studio.viewport_ctrl.gizmo.hovered_handle = GIZMO_AXIS_NONE
    if show_edit_gizmo and giz_piv[0] and studio.gizmo_mode != GIZMO_MODE_SELECT:
        # Hover highlight: the same physical-pixel pick `gizmo_try_begin` uses for the press.
        if (
            (not overlay_blocked)
            and (not studio.gz_dragging)
            and vp.contains(studio.ui_ctx.mouse_x, studio.ui_ctx.mouse_y)
            and not studio.viewport_hud.contains_point(studio.ui_ctx.mouse_x, studio.ui_ctx.mouse_y)
        ):
            studio.viewport_ctrl.gizmo.hovered_handle = studio.gizmo_pick(studio.ui_ctx.mouse_x * ui_sc, studio.ui_ctx.mouse_y * ui_sc)
        # `ui` is in physical pixels (only `ui_ctx.draw_list` is scaled later), so emit the gizmo
        # in physical space with a scaled target size; `main.mojo` picks with the same numbers.
        var gvx = vp.x * ui_sc
        var gvy = vp.y * ui_sc
        var gvw = vp.w * ui_sc
        var gvh = vp.h * ui_sc
        ui.push_clip(Int(gvx), Int(gvy), Int(gvx + gvw), Int(gvy + gvh))
        emit_gizmo_draw_list(
            ui,
            giz_piv[1],
            studio.gizmo_mode,
            studio.active_gizmo_handle,
            Float32(0.0),
            Float32(0.0),
            vxf.proj_phys_w(),
            vxf.proj_phys_h(),
            studio.cam_pos,
            studio.cam_fwd,
            studio.cam_right,
            studio.cam_up,
            studio.fov_y_deg,
            target_px=GIZMO_TARGET_PX * ui_sc,
            gizmo_rot=studio.selection_gizmo_rotation(),
            hovered_handle=studio.viewport_ctrl.gizmo.hovered_handle,
            axis_x_color=studio.studio_theme.axis_x,
            axis_y_color=studio.studio_theme.axis_y,
            axis_z_color=studio.studio_theme.axis_z,
            active_color=studio.studio_theme.play_paused,
            drag_angle_rad=studio.viewport_ctrl.gizmo.angle if studio.gz_dragging else Float32(0.0),
            px_scale=ui_sc,
            is_ortho=studio.cam_ortho,
            ortho_half_height=studio.cam_ortho_half_height,
        )
        ui.pop_clip()

    # Marquee selection rectangle (physical pixels, clipped to the scene panel).
    if studio.marquee_active:
        var mq_x = min(studio.marquee_x0, studio.marquee_x1)
        var mq_y = min(studio.marquee_y0, studio.marquee_y1)
        var mq_w = abs(studio.marquee_x1 - studio.marquee_x0)
        var mq_h = abs(studio.marquee_y1 - studio.marquee_y0)
        var pclip = studio.viewport_xf.panel_phys()
        ui.push_clip(Int(pclip.x), Int(pclip.y), Int(pclip.x + pclip.w), Int(pclip.y + pclip.h))
        ui.add_rect(mq_x, mq_y, mq_w, mq_h, UInt32(0x22428BF5), Float32(0.0), Float32(1.5), UInt32(0xCC428BF5))
        ui.pop_clip()

    # Visual Agent Theatre 2D Viewport Overlays (presence pills, Bezier flow beams, PRIM_ARC reticles, inline [✓]/[✗])
    studio._last_theatre_hits.clear()
    if studio.agent_bus.has_active_visuals() and vp.w > Float32(40.0) and vp.h > Float32(40.0):
        var vp_mat = (
            vxf.hud_view_proj_ortho(studio.cam_pos, studio.cam_fwd, studio.cam_right, studio.cam_up, studio.cam_ortho_half_height, studio.near_z, Float32(1000.0))
            if studio.cam_ortho
            else vxf.hud_view_proj(studio.cam_pos, studio.cam_fwd, studio.cam_right, studio.cam_up, studio.fov_y_deg, studio.near_z, Float32(1000.0))
        )
        _ = emit_agent_viewport_hud_overlays_with_font(
            studio.agent_bus,
            studio.ui_ctx.draw_list,
            font_slot,
            studio.ui_ctx.font,
            vp_mat,
            vp.x,
            vp.y,
            vp.w,
            vp.h,
            studio.ui_time_sec,
            studio._last_theatre_hits,
            studio.studio_theme,
            studio.ui_ctx.mouse_x,
            studio.ui_ctx.mouse_y,
        )
        if studio.ui_ctx.mouse_pressed_l and (not overlay_blocked):
            for hi in range(len(studio._last_theatre_hits)):
                var hit = studio._last_theatre_hits[hi]
                if hit.contains(studio.ui_ctx.mouse_x, studio.ui_ctx.mouse_y):
                    if hit.kind == HIT_KIND_APPROVE:
                        var a = AgentPanelAction(PANEL_ACT_APPROVE)
                        a.agent_id = hit.agent_id
                        a.approval_id = hit.approval_id
                        studio.apply_agent_panel_action(a)
                    elif hit.kind == HIT_KIND_REJECT:
                        var a = AgentPanelAction(PANEL_ACT_REJECT)
                        a.agent_id = hit.agent_id
                        a.approval_id = hit.approval_id
                        studio.apply_agent_panel_action(a)
                    elif hit.kind == HIT_KIND_CALLOUT_FOCUS and hit.entity_id >= 0:
                        var a = AgentPanelAction(PANEL_ACT_FOCUS_ENTITY)
                        a.entity_id = hit.entity_id
                        studio.apply_agent_panel_action(a)
                    elif hit.kind == HIT_KIND_PRESENCE:
                        studio.agent_bus.selected_agent_id = hit.agent_id
                        _ = WorkspacePresetManager.ensure_panel_visible(studio.dock, PANEL_AGENTS)
                    break

    # Causal EDLT v2 Co-Op Remote Collaborator HUD Pills (zero overhead when no remote peers are connected)
    if len(studio.coop_bridge.remote_peers) > 0 and vp.w > Float32(40.0) and vp.h > Float32(40.0):
        var coop_vp_mat = vxf.hud_view_proj(
            studio.cam_pos, studio.cam_fwd, studio.cam_right, studio.cam_up, studio.fov_y_deg, studio.near_z, Float32(1000.0)
        )
        _ = emit_coop_peer_hud_overlays(
            studio.coop_bridge.remote_peers,
            studio.ui_ctx.draw_list,
            coop_vp_mat,
            vp.x,
            vp.y,
            vp.w,
            vp.h,
            studio.ui_time_sec,
            studio.studio_theme,
        )

    # RGBMocap 3D Viewport Overlay (SOMA skeleton, camera frustum & ground contact rings — ONLY when MoCap tab is active!)
    var mocap_tab_info = studio.dock.find_panel(PANEL_MOCAP)
    var mocap_tab_active = mocap_tab_info[0] >= 0 and mocap_tab_info[2]
    if mocap_tab_active and vp.w > Float32(40.0) and vp.h > Float32(40.0):
        studio.ensure_mocap_initialized()
        if studio.anim_mode != UI_ANIM_INSTANT:
            studio.mocap.step_playback(dt)
        var mc_fov_rad = studio.fov_y_deg * (PI / Float32(180.0))
        var mc_view = make_rh_look_at(studio.cam_pos, studio.cam_pos + studio.cam_fwd, Vec3(0.0, 1.0, 0.0))
        var mc_proj = make_rh_reverse_z_perspective(
            mc_fov_rad, vp.w / max(Float32(1.0), vp.h), studio.near_z, Float32(1000.0)
        )
        var mc_vp_mat = mc_proj.multiply(mc_view)
        emit_mocap_viewport_overlay(
            studio.ui_ctx.draw_list,
            studio.ui_ctx.font,
            font_slot,
            studio.mocap,
            vp,
            mc_vp_mat,
            studio.studio_theme,
        )

    # Rig panel: reload after agent edits / undo, viewport picking + gizmo drags + overlay
    rig_panel_sync(studio)
    var rig_tab_info = studio.dock.find_panel(PANEL_RIG)
    if studio.rig.loaded:
        if rig_tab_info[0] >= 0 and rig_tab_info[2]:
            handle_rig_viewport_input(studio, vp)
        emit_rig_viewport_overlay(studio, vp)
        var rig_piv = rig_gizmo_pivot(studio)
        if rig_piv[0] and rig_tab_info[0] >= 0 and rig_tab_info[2]:
            studio.ui_ctx.draw_list.push_clip(Int(vp.x), Int(vp.y), Int(vp.right()), Int(vp.bottom()))
            emit_gizmo_draw_list(
                studio.ui_ctx.draw_list,
                rig_piv[1],
                studio.rig.gizmo_mode,
                studio.rig.drag_axis if studio.rig.dragging else GIZMO_AXIS_NONE,
                vp.x,
                vp.y,
                vp.w,
                vp.h,
                studio.cam_pos,
                studio.cam_fwd,
                studio.cam_right,
                studio.cam_up,
                studio.fov_y_deg,
                is_ortho=studio.cam_ortho,
                ortho_half_height=studio.cam_ortho_half_height,
            )
            studio.ui_ctx.draw_list.pop_clip()

    # Ensure Studio 2.0 live ECS resources (`ProfilerPanelState`, `TimelinePanelState`, `BrushToolState`)
    # NOTE: Do NOT mask empty GPU passes with fake seeded telemetry!
    if not studio.app.resources.has[ProfilerPanelState]():
        studio.app.insert_resource(ProfilerPanelState())
    if not studio.app.resources.has[TimelinePanelState]():
        var ts = TimelinePanelState()
        ts.seed_default_sequence_if_empty()
        studio.app.insert_resource(ts^)
    if not studio.app.resources.has[BrushToolState]():
        studio.app.insert_resource(BrushToolState())
    if not studio.app.resources.has[AudioDeckPanelState]():
        studio.app.insert_resource(AudioDeckPanelState())
    if not studio.app.resources.has[AudioDeckStepGridCache]():
        studio.app.insert_resource(AudioDeckStepGridCache())
    if not studio.app.resources.has[GraphInspectorState]():
        studio.app.insert_resource(GraphInspectorState())
    if not studio.app.resources.has[FlookDrawerState]():
        var fds = FlookDrawerState()
        fds.profile = studio.flook_profile.copy()
        studio.app.insert_resource(fds^)
    if not studio.app.resources.has[FlintGymPanelState]():
        studio.app.insert_resource(FlintGymPanelState())

    # Live `.flook` Before/After Split-Wipe Curtain directly over the 3D Viewport
    var flook_ov_opt = studio.app.resources.get_ptr_mut[FlookDrawerState]()
    if flook_ov_opt and vp.w > Float32(60.0) and vp.h > Float32(60.0):
        _ = draw_flook_viewport_wipe_overlay(
            studio.ui_ctx.draw_list,
            font_slot,
            studio.ui_ctx.font,
            studio.studio_theme,
            vp,
            flook_ov_opt.value()[unsafe_offset=0],
            studio.ui_ctx.mouse_x,
            studio.ui_ctx.mouse_y,
            studio.ui_ctx.mouse_pressed_l and (not overlay_blocked),
            studio.ui_ctx.mouse_down_l and (not overlay_blocked),
        )

    # Feed REAL live Vulkan GPU pass timings, RenderGraph aliasing & CPU timing into ProfilerPanelState
    var live_passes = List[AaaGpuPassTiming]()
    var live_alias = RgAliasingMetrics(0, 0, 0, Float32(0.0), 0, 0)
    var has_live_rg = False
    if studio._has_live_gpu_timings:
        live_passes = studio._live_gpu_pass_timings.copy()
        live_alias = studio._live_rg_aliasing
    var ren_prof_opt = studio.app.resources.get_ptr[ScalableRenderer]()
    if ren_prof_opt and ren_prof_opt.value()[unsafe_offset=0].uses_vulkan():
        ref gpu_r = ren_prof_opt.value()[unsafe_offset=0].gpu_slot[0]
        if len(live_passes) == 0:
            live_passes = gpu_r.get_gpu_pass_timings()
        if live_alias.transient_resource_count == 0 and live_alias.unaliased_bytes == 0:
            live_alias = gpu_r.get_render_graph_aliasing_metrics()
        has_live_rg = True
    var prof_opt = studio.app.resources.get_ptr_mut[ProfilerPanelState]()
    if prof_opt:
        ref prof = prof_opt.value()[unsafe_offset=0]
        var cpu_ms_live = studio.last_frame_cpu_ms if studio.last_frame_cpu_ms > Float32(0.0) else Float32(dt * Float32(1000.0))
        var gpu_sum = Float32(0.0)
        for pi in range(len(live_passes)):
            gpu_sum += Float32(live_passes[pi].gpu_ms)
        var gpu_ms_live = gpu_sum if gpu_sum > Float32(0.0) else Float32(gpu_ms)
        prof.push_frame(cpu_ms_live, gpu_ms_live, live_passes, live_alias)
        if has_live_rg and ren_prof_opt:
            ref rg = ren_prof_opt.value()[unsafe_offset=0].gpu_slot[0].render_graph
            prof.sync_render_graph_snapshot(rg.resources, rg.passes, rg.barriers, live_alias)
        if cpu_ms_live > Float32(0.0) or len(studio.app.profiler.display) > 0 or len(studio.app.profiler.gpu_spans) > 0:
            # Stream real multi-lane `ProfileTimeline` worker/system/GPU spans into `ProfilerPanelState`!
            var znames = List[String]()
            var zevs = List[DisplayEvent]()
            var max_lane = 0
            ref tl = studio.app.profiler
            if len(tl.display) > 0:
                for zi in range(len(tl.zone_text)):
                    znames.append(tl.zone_text[zi])
                for ci in range(len(tl.custom_zone_names)):
                    znames.append(tl.custom_zone_names[ci])
                for ei in range(len(tl.display)):
                    ref ev = tl.display[ei]
                    if ev.lane > max_lane:
                        max_lane = ev.lane
                    zevs.append(ev.copy())
            else:
                var stage_labels = List[String](capacity=7)
                stage_labels.append("Stage.First")
                stage_labels.append("Stage.PreUpdate")
                stage_labels.append("Stage.FixedUpdate")
                stage_labels.append("Stage.Update")
                stage_labels.append("Stage.PostUpdate")
                stage_labels.append("Stage.Last")
                stage_labels.append("Studio.UiEmit")
                var cursor_ms = Float32(0.0)
                var stage_ids: Array[Int, 6] = [1, 2, 3, 4, 5, 6]
                for si in range(6):
                    var dur = max(Float32(0.0), studio.app.last_stage_ms[stage_ids[si]])
                    if dur > Float32(0.0005):
                        var zid = len(znames)
                        znames.append(stage_labels[si])
                        zevs.append(DisplayEvent(zid, 0, 0, cursor_ms, cursor_ms + dur))
                        cursor_ms += dur
                var rem_ms = max(Float32(0.0), cpu_ms_live - cursor_ms)
                if rem_ms > Float32(0.0005) or len(zevs) == 0:
                    var ui_zid = len(znames)
                    znames.append("Studio.UiEmit")
                    zevs.append(DisplayEvent(ui_zid, 0, 0, cursor_ms, max(cursor_ms + Float32(0.01), cpu_ms_live)))
            var gpu_lane = max(1, max_lane + 1)
            if len(tl.gpu_spans) > 0:
                for gi in range(len(tl.gpu_spans)):
                    ref gev = tl.gpu_spans[gi]
                    var g_zid = gev.zone
                    if g_zid < 0 or g_zid >= len(znames):
                        g_zid = len(znames)
                        znames.append("GPU.Span" + String(gi))
                    zevs.append(DisplayEvent(g_zid, gpu_lane, gev.depth, gev.start_ms, gev.end_ms))
            elif len(live_passes) > 0:
                var gpu_cur = Float32(0.0)
                for pi in range(len(live_passes)):
                    var p_dur = max(Float32(0.001), Float32(live_passes[pi].gpu_ms))
                    var g_zid = len(znames)
                    znames.append("GPU." + live_passes[pi].pass_name)
                    zevs.append(DisplayEvent(g_zid, gpu_lane, 0, gpu_cur, gpu_cur + p_dur))
                    gpu_cur += p_dur
            prof.set_cpu_flamegraph(zevs, znames)

    var brush_active = False
    var brush_mode_cur = 0
    var brush_stroke_finished = False
    var brush_opt = studio.app.resources.get_ptr_mut[BrushToolState]()
    if brush_opt:
        ref bstate = brush_opt.value()[unsafe_offset=0]
        brush_active = bstate.active
        brush_mode_cur = bstate.mode
        if bstate.active and vp.w > Float32(40.0) and vp.h > Float32(40.0):
            if vp.contains(studio.ui_ctx.mouse_x, studio.ui_ctx.mouse_y) and (not overlay_blocked):
                var bray = vxf.ray_logical(
                    studio.ui_ctx.mouse_x,
                    studio.ui_ctx.mouse_y,
                    studio.cam_pos,
                    studio.cam_fwd,
                    studio.cam_right,
                    studio.cam_up,
                    studio.fov_y_deg,
                )
                var bhit = studio.raycast_scene(bray.origin, bray.dir, Float32(250.0))
                if bhit.hit:
                    bstate.hover_valid = True
                    bstate.hover_pos = bhit.point
                    bstate.hover_normal = bhit.normal
                elif abs(bray.dir.y) > Float32(1.0e-4):
                    var t_g = (studio.ground_plane_y - bray.origin.y) / bray.dir.y
                    if t_g > Float32(0.0) and t_g < Float32(250.0):
                        bstate.hover_valid = True
                        bstate.hover_pos = bray.origin + bray.dir * t_g
                        bstate.hover_normal = Vec3(0.0, 1.0, 0.0)
                if bstate.hover_valid and studio.ui_ctx.mouse_pressed_l:
                    _ = bstate.begin_stroke(bstate.hover_pos, bstate.hover_normal)
                elif bstate.hover_valid and bstate.stroking and studio.ui_ctx.mouse_down_l:
                    _ = bstate.apply_stamp(bstate.hover_pos, bstate.hover_normal)
                elif bstate.stroking and (not studio.ui_ctx.mouse_down_l):
                    var epos = List[Vec3]()
                    var eids = List[UInt64]()
                    for ei in range(len(studio.entities)):
                        if studio.entities[ei].alive:
                            epos.append(studio.entities[ei].translation)
                            eids.append(studio.editor_id_of(ei))
                    bstate.end_stroke(epos, eids)
                    brush_stroke_finished = True
            draw_brush_viewport_overlay(
                studio.ui_ctx.draw_list,
                font_slot,
                studio.ui_ctx.font,
                studio.studio_theme,
                vp,
                bstate,
                studio.cam_pos,
                studio.cam_fwd,
                studio.cam_right,
                studio.cam_up,
                studio.fov_y_deg,
            )
    if brush_stroke_finished:
        _ = studio.flush_brush_strokes_to_scene()

    var qg_status = -1
    var critic_opt = studio.app.resources.get_ptr[AgentCritic]()
    if critic_opt and critic_opt.value()[unsafe_offset=0].total_evaluations > 0:
        qg_status = critic_opt.value()[unsafe_offset=0].last_verdict.worst_status()

    # Floating 4-Cluster Translucent Viewport HUD + 3D OrientationGizmo + GPU Sparkline
    if studio.anim_mode == UI_ANIM_INSTANT and studio.viewport_hud.ring_count == 0:
        var base_ms = Float32(gpu_ms) if gpu_ms > 0.1 else Float32(4.2)
        studio.viewport_hud.seed_baseline_sparkline(base_ms)
    studio.viewport_hud.push_gpu_ms(Float32(gpu_ms))
    var vhud_pie = (
        VHUD_PIE_PLAYING
        if studio.pie.mode == PIE_PLAYING
        else (VHUD_PIE_PAUSED if studio.pie.mode == PIE_PAUSED else VHUD_PIE_STOPPED)
    )
    var vhud_tool = (
        VHUD_TOOL_BRUSH
        if brush_active
        else (
            VHUD_TOOL_ROTATE
            if studio.gizmo_mode == GIZMO_MODE_ROTATE
            else (
                VHUD_TOOL_SCALE
                if studio.gizmo_mode == GIZMO_MODE_SCALE
                else (VHUD_TOOL_SELECT if studio.gizmo_mode == GIZMO_MODE_SELECT else VHUD_TOOL_MOVE)
            )
        )
    )
    var vhud_act = studio.viewport_hud.draw(
        studio.ui_ctx.draw_list,
        font_slot,
        studio.ui_ctx.font,
        studio.studio_theme,
        studio.ui_ctx.animator,
        vp,
        vhud_tool,
        studio.gizmo_local_space,
        studio.snap_enabled,
        studio.grid_snap_m,
        vhud_pie,
        studio.pie_camera_ejected,
        studio.camera_rig.mode == CAM_MODE_FREE_FLY,
        studio.cam_ortho,
        studio.show_navmesh_overlay,
        studio.show_collider_overlay,
        studio.show_grid_overlay,
        studio.cam_right,
        studio.cam_up,
        studio.cam_fwd,
        studio.selected_count(),
        studio.viewport_ctrl.gizmo.drag_delta_text if studio.active_gizmo_handle != GIZMO_AXIS_NONE else String(""),
        studio.ui_ctx.mouse_x,
        studio.ui_ctx.mouse_y,
        studio.ui_ctx.mouse_down_l and (not overlay_blocked),
        studio.ui_ctx.mouse_pressed_l and (not overlay_blocked),
        play_workspace=(studio.workspace_mgr.active_preset == WORKSPACE_PLAY),
        pie_tweaks_open=(studio.pie.mode != PIE_STOPPED and studio.pie_tweaks.visible),
        brush_mode=brush_mode_cur,
        quality_gate_status=qg_status,
    )
    if vhud_act.kind == VHUD_ACT_TOOL_SELECT:
        if brush_opt:
            brush_opt.value()[unsafe_offset=0].active = False
        _ = studio.execute_palette_command(PAL_CMD_TOOL_SELECT)
    elif vhud_act.kind == VHUD_ACT_TOOL_MOVE:
        if brush_opt:
            brush_opt.value()[unsafe_offset=0].active = False
        studio.gizmo_mode = GIZMO_MODE_TRANSLATE
    elif vhud_act.kind == VHUD_ACT_TOOL_ROTATE:
        if brush_opt:
            brush_opt.value()[unsafe_offset=0].active = False
        studio.gizmo_mode = GIZMO_MODE_ROTATE
    elif vhud_act.kind == VHUD_ACT_TOOL_SCALE:
        if brush_opt:
            brush_opt.value()[unsafe_offset=0].active = False
        studio.gizmo_mode = GIZMO_MODE_SCALE
    elif vhud_act.kind == VHUD_ACT_TOOL_BRUSH:
        if brush_opt:
            brush_opt.value()[unsafe_offset=0].active = not brush_opt.value()[unsafe_offset=0].active
    elif vhud_act.kind == VHUD_ACT_BRUSH_MODE:
        if brush_opt:
            brush_opt.value()[unsafe_offset=0].set_mode(vhud_act.brush_mode)
    elif vhud_act.kind == VHUD_ACT_OPEN_PROFILER:
        studio.viewport_hud.perf_expanded = False
        _ = WorkspacePresetManager.ensure_panel_visible(studio.dock, PANEL_PROFILER)
    elif vhud_act.kind == VHUD_ACT_TOGGLE_SPACE:
        studio.toggle_gizmo_space()
    elif vhud_act.kind == VHUD_ACT_TOGGLE_SNAP:
        studio.snap_enabled = not studio.snap_enabled
    elif vhud_act.kind == VHUD_ACT_PIE_PLAY:
        _ = studio.pie_play()
    elif vhud_act.kind == VHUD_ACT_PIE_PAUSE:
        _ = studio.pie_pause()
    elif vhud_act.kind == VHUD_ACT_PIE_STEP:
        _ = studio.pie_step(1, Float32(1.0 / 60.0))
    elif vhud_act.kind == VHUD_ACT_PIE_STOP:
        try:
            _ = studio.pie_stop()
        except:
            studio._abort_pie_session()
    elif vhud_act.kind == VHUD_ACT_PIE_EJECT:
        _ = studio.execute_palette_command(PAL_CMD_PIE_EJECT_CAMERA)
    elif vhud_act.kind == VHUD_ACT_PIE_TWEAKS:
        studio.pie_tweaks.visible = not studio.pie_tweaks.visible
        studio.pie_tweaks.dragging = -1
        studio.pie_tweaks.hot_row = -1
        studio.pie_tweaks.hot_button = -1
    elif vhud_act.kind == VHUD_ACT_CAM_MODE:
        studio.camera_rig.mode = (
            CAM_MODE_ORBIT_FOLLOW if studio.camera_rig.mode == CAM_MODE_FREE_FLY else CAM_MODE_FREE_FLY
        )
    elif vhud_act.kind == VHUD_ACT_TOGGLE_NAVMESH:
        _ = studio.execute_palette_command(PAL_CMD_TOGGLE_NAVMESH_OVERLAY)
    elif vhud_act.kind == VHUD_ACT_TOGGLE_COLLIDERS:
        studio.show_collider_overlay = not studio.show_collider_overlay
    elif vhud_act.kind == VHUD_ACT_TOGGLE_GRID:
        studio.show_grid_overlay = not studio.show_grid_overlay
    elif vhud_act.kind == VHUD_ACT_TOGGLE_PERF:
        studio.viewport_hud.perf_expanded = not studio.viewport_hud.perf_expanded
    elif vhud_act.kind == VHUD_ACT_SNAP_VIEW:
        studio._snap_camera_direction(vhud_act.snap_dir)
    elif vhud_act.kind == VHUD_ACT_TOGGLE_ORTHO:
        studio.toggle_ortho_camera()

    # Harvest per-pane picks and composite pre-rendered offscreen viewport panes via `add_image`
    # (multi-pane rendering happens strictly pre-UI in `render_viewport_panes_pre_ui`, NEVER mid-UI-emit!).
    _ = studio.harvest_routed_pane_picks()
    _ = studio.viewport_ctrl.composite_bound_panes(studio.ui_ctx.draw_list)
    var q_border = studio.ui_ctx.studio_theme.border_control
    var q_text = studio.ui_ctx.studio_theme.text_primary
    var q_accent = studio.ui_ctx.studio_theme.accent_primary
    if studio.viewport_ctrl.quad_view.enabled and vp.w >= Float32(160.0) and vp.h >= Float32(120.0):
        var sx = vp.x + vp.w * studio.viewport_ctrl.quad_view.split_x
        var sy = vp.y + vp.h * studio.viewport_ctrl.quad_view.split_y
        studio.ui_ctx.draw_list.add_line(sx, vp.y, sx, vp.bottom(), Float32(1.5), q_border)
        studio.ui_ctx.draw_list.add_line(vp.x, sy, vp.right(), sy, Float32(1.5), q_border)
        for pi in range(4):
            ref pane = studio.viewport_ctrl.quad_view.panes[pi]
            if pane.active:
                var lx = pane.rect.x + Float32(8.0)
                var ly = pane.rect.y + Float32(6.0)
                studio.ui_ctx.draw_list.add_rect(lx - Float32(3.0), ly - Float32(1.0), Float32(92.0), Float32(16.0), rgba8(12, 16, 22, 185), Float32(3.0))
                studio.ui_ctx._draw_text(pane.label, lx, ly + Float32(1.0), Float32(10.0), q_text)
    if studio.viewport_ctrl.quad_view.pip_enabled and studio.viewport_ctrl.quad_view.pip_pane.active:
        ref pip = studio.viewport_ctrl.quad_view.pip_pane
        studio.ui_ctx.draw_list.add_rect_styled(
            pip.rect.x, pip.rect.y, pip.rect.w, pip.rect.h,
            rgba8(12, 16, 22, 160), q_accent, Float32(6.0), Float32(1.5), Float32(1.0), UI_FLAG_BORDER,
        )
        studio.ui_ctx._draw_text(pip.label, pip.rect.x + Float32(8.0), pip.rect.y + Float32(6.0), Float32(10.0), q_text)

    # Optional Gameplay HUD overlay (`WORKSPACE_PLAY` / `--gallery 06_play_hud`) inside SceneViewport
    if studio.gallery_play_hud_active and vp.w >= Float32(180.0) and vp.h >= Float32(130.0):
        _ = game_hud(studio.ui_ctx, 84, 100, 1250, vp.x, vp.y, vp.w, vp.h, show_controls_hint=True)

    var vp_drop = studio.ui_ctx.accept_drag_target_rect("ASSET_ENTRY", vp)
    if vp_drop[0]:
        var drop_pos = studio._compute_viewport_drop_pos(studio.ui_ctx.mouse_x, studio.ui_ctx.mouse_y, vp)
        var d_low = FlintStudioState._ascii_lower(vp_drop[2])
        var tgt_eid = -1
        if d_low.endswith(".flmat") or d_low.endswith(".flrig") or d_low.endswith(".flanim") or d_low.startswith("cc0://material/"):
            if vp.w > Float32(1.0) and vp.h > Float32(1.0) and vp.contains(studio.ui_ctx.mouse_x, studio.ui_ctx.mouse_y):
                var ray = vxf.ray_logical(
                    studio.ui_ctx.mouse_x, studio.ui_ctx.mouse_y,
                    studio.cam_pos, studio.cam_fwd, studio.cam_right, studio.cam_up, studio.fov_y_deg,
                )
                var hit = studio.raycast_scene(ray.origin, ray.dir, Float32(250.0))
                if hit.hit and studio.is_alive_id(hit.entity_id):
                    tgt_eid = hit.entity_id
            if tgt_eid < 0:
                tgt_eid = studio.selected_entity_id
        _ = studio.activate_asset_entry(vp_drop[2], target_entity_id=tgt_eid, drop_pos=drop_pos, from_drop=True)

    # 3. Left Scene Hierarchy Outliner (`DockSpace` -> `"Hierarchy"`, Obsidian v2 Outliner + Agent Badges)
    if studio.ui_ctx.begin_dock_panel(studio.dock, "Hierarchy"):
        var h_info = studio.dock.find_panel("Hierarchy")
        # Search covers collapsed branches, and range-select (Shift+click) walks the filtered rows the
        # user sees, not the whole tree.
        var rows = studio.outliner_rows()
        var disp_order = List[Int](capacity=len(rows))
        for ri in range(len(rows)):
            disp_order.append(rows[ri].entity_id)
        # Build row views only for the rows on screen, with an O(1) selection lookup.
        var win = outliner_row_window(h_info[3], len(rows), studio.outliner_state, studio.ui_ctx.mouse_wheel)
        var sel_lookup = Dict[Int, Bool]()
        for si in range(len(studio.selected_entity_ids)):
            sel_lookup[studio.selected_entity_ids[si]] = True
        var sel_fallback = studio.selected_entity_id if len(studio.selected_entity_ids) == 0 else -1
        var out_rows = List[OutlinerRowView](capacity=win[1] - win[0])
        for ri in range(win[0], win[1]):
            var row = rows[ri]
            var eid = row.entity_id
            var ename = studio.entities[eid].name if eid < len(studio.entities) else ("Entity_" + String(eid))
            var v_row = OutlinerRowView(eid, ename)
            v_row.parent_id = studio.parent_of(eid)
            v_row.depth = row.depth
            v_row.kind = studio._classify_entity_kind(eid)
            v_row.has_children = row.has_children
            if row.has_children:
                var ch_cnt = 0
                for ci_k in range(len(studio.entities)):
                    if studio.entities[ci_k].alive and studio.entities[ci_k].parent_id == eid:
                        ch_cnt += 1
                v_row.child_count = ch_cnt
            v_row.is_expanded = row.expanded
            v_row.is_selected = eid >= 0 and (eid in sel_lookup or eid == sel_fallback)
            v_row.is_primary = studio.selected_entity_id == eid
            v_row.visible = studio.entities[eid].visible if eid < len(studio.entities) else True
            v_row.locked = studio.is_entity_locked(eid)
            out_rows.append(v_row^)

        var sel_has_parent = False
        if studio.selected_entity_id >= 0 and studio.parent_of(studio.selected_entity_id) >= 0:
            sel_has_parent = True
        else:
            for si in range(len(studio.selected_entity_ids)):
                if studio.parent_of(studio.selected_entity_ids[si]) >= 0:
                    sel_has_parent = True
                    break

        var out_act = draw_outliner_panel_v2(
            studio.ui_ctx,
            h_info[3],
            studio.studio_theme,
            out_rows,
            studio.scene.name,
            studio.live_entity_count(),
            studio.selected_count(),
            sel_has_parent,
            studio.agent_bus,
            studio.outliner_state,
            row_base=win[0],
            total_rows=len(rows),
        )
        if out_act.unparent_selected:
            _ = studio.reparent_selected_to(-1, preserve_world_transform=True, record_undo=True)
        if out_act.parent_to_primary and studio.selected_count() >= 2 and studio.selected_entity_id >= 0:
            _ = studio.reparent_selected_to(studio.selected_entity_id, preserve_world_transform=True, record_undo=True)
        if out_act.toggle_expand_entity_id >= 0:
            _ = studio.toggle_hierarchy_expanded(out_act.toggle_expand_entity_id)
        if out_act.toggle_visible_entity_id >= 0 and studio.is_alive_id(out_act.toggle_visible_entity_id):
            var vid = out_act.toggle_visible_entity_id
            var vc = studio.entities[vid].copy()
            vc.visible = not vc.visible  # editor visibility only: it no longer disables gameplay logic
            _ = studio.commit_node_edit(vid, vc^, "Toggle Visibility")
        if out_act.toggle_lock_entity_id >= 0:
            var lid = out_act.toggle_lock_entity_id
            _ = studio.set_entity_locked(lid, not studio.is_entity_locked(lid))
        if out_act.select_entity_id >= 0:
            studio.select_entity(
                out_act.select_entity_id,
                multi_select=out_act.select_additive,
                range_select=out_act.select_range,
                visible_order=disp_order,
            )
        if out_act.focus_entity_id >= 0 and studio.is_alive_id(out_act.focus_entity_id):
            studio.select_entity(out_act.focus_entity_id)
            studio.frame_selection()
        if out_act.quick_spawn_clicked:
            studio.open_command_palette(PALETTE_SPAWN)
        if out_act.reparent_child_id >= 0 and out_act.reparent_target_id >= -1:
            if studio.is_selected(out_act.reparent_child_id) and studio.selected_count() > 1:
                _ = studio.reparent_selected_to(out_act.reparent_target_id, preserve_world_transform=True, record_undo=True)
            else:
                _ = studio.reparent_entity(out_act.reparent_child_id, out_act.reparent_target_id, preserve_world_transform=True, record_undo=True)

        studio.ui_ctx.end_dock_panel()

    if studio.ui_ctx.begin_dock_panel(studio.dock, "Outliner"):
        var st_info = studio.dock.find_panel("Outliner")
        draw_studio_stats_panel(
            studio.ui_ctx,
            st_info[3],
            studio.studio_theme,
            studio.live_entity_count(),
            studio.selected_count(),
            studio.state_hash(),
            len(studio.ui_ctx.draw_list.prims),
            studio.ui_ctx.culled_items_this_frame,
        )
        studio.ui_ctx.end_dock_panel()

    # 4. Right Inspector (`DockSpace` -> `"Inspector"`, single or bulk multi-select)
    if studio.ui_ctx.begin_dock_panel(studio.dock, "Inspector"):
        var i_info = studio.dock.find_panel("Inspector")
        var panel_w = max(Float32(80.0), i_info[3].w - Float32(16.0))
        var insp_h = max(Float32(100.0), i_info[3].h - Float32(10.0))
        studio.ui_ctx.begin_scroll_view("insp_scroll", 0.0, insp_h, frameless=True)
        ref inspector_box = studio.ui_ctx.box_stack[len(studio.ui_ctx.box_stack) - 1]
        var field_w = max(Float32(60.0), inspector_box.rect.w - inspector_box.pad_r)
        var sel_cnt = studio.selected_count()
        if sel_cnt > 1 and studio.selected_entity_id >= 0 and studio.is_alive_id(studio.selected_entity_id):
            var pri_id = studio.selected_entity_id
            var pri_view = studio.entities[pri_id].copy()
            var ms_top_i = len(studio.ui_ctx.box_stack) - 1
            var ms_orig_x = studio.ui_ctx.box_stack[ms_top_i].cursor_x
            var ms_hdr_y = studio.ui_ctx.box_stack[ms_top_i].cursor_y
            studio.ui_ctx.draw_list.add_card_surface(
                ms_orig_x, ms_hdr_y, field_w, Float32(4.0),
                studio.studio_theme.l2_card, studio.studio_theme.border_subtle,
                RADIUS_MD, Float32(1.0), True, False,
            )
            var ms_bg_idx = len(studio.ui_ctx.draw_list.prims) - 1
            studio.ui_ctx.box_stack[ms_top_i].cursor_x = ms_orig_x + Float32(8.0)
            studio.ui_ctx.box_stack[ms_top_i].cursor_y = ms_hdr_y + Float32(6.0)
            var ms_inner_w = max(Float32(60.0), field_w - Float32(16.0))
            var ms_r = studio.ui_ctx._alloc_item_rect(studio.ui_ctx.widget_id("bulk_hdr"), ms_inner_w, Float32(22.0))
            studio.ui_ctx.draw_text_in_rect(ms_r, String(sel_cnt) + " Entities Selected", studio.studio_theme.font_title, studio.studio_theme.text_primary, UI_ALIGN_LEFT, UI_FONT_BOLD, truncate=True)
            studio.ui_ctx.label(studio.ui_ctx._truncate_text_ellipsis("Primary  ·  " + pri_view.name, ms_inner_w, studio.studio_theme.font_caption), studio.studio_theme.text_secondary)
            _end_insp_card_body(studio.ui_ctx, ms_bg_idx, ms_orig_x, Float32(6.0))

            var bulk_delta = Vec3()
            if studio.ui_ctx.collapsible_card("bulk_card_tr", "Bulk Transform & Material", ICON_MOVE, True, field_w)[0]:
                var b_hdr = studio.ui_ctx.last_item_rect
                var b_card = _begin_insp_card_body(studio.ui_ctx, b_hdr, studio.studio_theme)
                var bw = b_card[2]
                if studio.ui_ctx.drag_float3_v2("bulk_delta", "Move Delta", bulk_delta, speed=0.05, w=bw, align_property_column=True):
                    studio.begin_edit_interaction()
                    _ = studio.bulk_translate_selected(bulk_delta, coalesce_key=_ui_coalesce_key(studio.ui_edit_seq, "bulk_delta"))

                var b_col = pri_view.base_color
                if studio.ui_ctx.color_edit3("bulk_col", "Albedo", b_col, min_val=0.0, max_val=1.0, w=bw, leading_label=True):
                    studio.begin_edit_interaction()
                    var f_col = InspectedField("base_color", FIELD_COLOR_RGB)
                    f_col.v3_val = b_col
                    _ = studio.bulk_patch_field("base_color", f_col, coalesce_key=_ui_coalesce_key(studio.ui_edit_seq, "bulk_col"))

                var b_rgh = pri_view.roughness
                if studio.ui_ctx.slider_float_v2("bulk_rgh", "Roughness", b_rgh, Float32(0.04), Float32(1.0), w=bw):
                    studio.begin_edit_interaction()
                    var f_rgh = InspectedField("roughness", FIELD_F32)
                    f_rgh.f_val = b_rgh
                    _ = studio.bulk_patch_field("roughness", f_rgh, coalesce_key=_ui_coalesce_key(studio.ui_edit_seq, "bulk_rgh"))

                var b_met = pri_view.metallic
                if studio.ui_ctx.slider_float_v2("bulk_met", "Metallic", b_met, Float32(0.0), Float32(1.0), w=bw):
                    studio.begin_edit_interaction()
                    var f_met = InspectedField("metallic", FIELD_F32)
                    f_met.f_val = b_met
                    _ = studio.bulk_patch_field("metallic", f_met, coalesce_key=_ui_coalesce_key(studio.ui_edit_seq, "bulk_met"))

                var b_vis = pri_view.visible
                if studio.ui_ctx.toggle_switch("bulk_vis", "Visible", b_vis, w=bw):
                    var f_vis = InspectedField("visible", FIELD_BOOL)
                    f_vis.b_val = b_vis
                    _ = studio.bulk_patch_field("visible", f_vis)
                _end_insp_card_body(studio.ui_ctx, b_card[0], b_card[1], Float32(6.0))

            if sel_cnt == 2:
                studio.ui_ctx.label("Primary selection is the gate hinge.", studio.studio_theme.text_secondary)
                if studio.ui_ctx.button_v2("bulk_plate_gate", "Export plate and gate sketch", BTN_SECONDARY, -1, field_w, 24.0):
                    _ = studio.export_selected_plate_gate()

            studio.ui_ctx.begin_box("bulk_rep_row", FlexStyle.row(gap=6.0, pad=0.0))
            var act_w = max(Float32(64.0), (field_w - Float32(6.0)) * Float32(0.5))
            if studio.ui_ctx.button_v2("bulk_parent_pri", "Parent to primary", BTN_SECONDARY, -1, act_w, 24.0):
                _ = studio.reparent_selected_to(pri_id, preserve_world_transform=True, record_undo=True)
            if studio.ui_ctx.button_v2("bulk_unparent", "Unparent", BTN_SECONDARY, -1, act_w, 24.0):
                _ = studio.reparent_selected_to(-1, preserve_world_transform=True, record_undo=True)
            studio.ui_ctx.end_box()

            studio.ui_ctx.begin_box("bulk_actions_row", FlexStyle.row(gap=6.0, pad=0.0))
            if studio.ui_ctx.button_v2("btn_dup_sel", "Duplicate", BTN_SECONDARY, -1, act_w, 24.0):
                _ = studio.duplicate_selected(record_undo=True)
            if studio.ui_ctx.button_v2("btn_del_sel", "Delete", BTN_DANGER, -1, act_w, 24.0):
                _ = studio.despawn_selected(record_undo=True)
            studio.ui_ctx.end_box()
        elif studio.selected_entity_id >= 0 and studio.is_alive_id(studio.selected_entity_id):
            var eid = studio.selected_entity_id
            var cur = studio.entities[eid].copy()
            var changed = False
            var shd_lbl = (
                "Cel" if cur.shading_mode == SHADING_NPR_CEL
                else ("VFX" if cur.shading_mode == SHADING_STYLIZED_VFX else "PBR")
            )
            var parent_label = String("Scene root")
            if cur.parent_id >= 0 and cur.parent_id < len(studio.entities) and studio.entities[cur.parent_id].alive:
                parent_label = "Parent  " + studio.entities[cur.parent_id].name

            # Unified L2_card Entity Header Card (preserves exact insp_name & insp_header_actions->insp_frame_entity IDs)
            var hdr_top_i = len(studio.ui_ctx.box_stack) - 1
            var hdr_orig_x = studio.ui_ctx.box_stack[hdr_top_i].cursor_x
            var hdr_y0 = studio.ui_ctx.box_stack[hdr_top_i].cursor_y
            studio.ui_ctx.draw_list.add_card_surface(
                hdr_orig_x, hdr_y0, field_w, Float32(4.0),
                studio.studio_theme.l2_card, studio.studio_theme.border_subtle,
                RADIUS_MD, Float32(1.0), True, False,
            )
            var hdr_bg_idx = len(studio.ui_ctx.draw_list.prims) - 1
            studio.ui_ctx.box_stack[hdr_top_i].cursor_x = hdr_orig_x + Float32(6.0)
            studio.ui_ctx.box_stack[hdr_top_i].cursor_y = hdr_y0 + Float32(4.0)
            var hdr_inner_w = max(Float32(60.0), field_w - Float32(12.0))
            draw_inspector_identity(studio.ui_ctx, studio._classify_entity_kind(eid), eid, parent_label, hdr_inner_w)
            var body_font = studio.ui_ctx.theme.font_size
            studio.ui_ctx.theme.font_size = studio.studio_theme.font_title
            if studio.rename_focus_requested:
                studio.rename_focus_requested = False
                studio.ui_ctx.focused_id = studio.ui_ctx.widget_id("insp_name")
            if studio.ui_ctx.text_input("insp_name", cur.name, hdr_inner_w, "Entity name"):
                changed = True
            studio.ui_ctx.theme.font_size = body_font
            var header_actions = FlexStyle.row(gap=4.0, pad=0.0)
            var stack_actions = hdr_inner_w < 140
            if stack_actions:
                header_actions = FlexStyle.col(gap=3.0, pad=0.0)
            header_actions.fixed_h = 52 if stack_actions else 26
            header_actions.shrink = 0
            studio.ui_ctx.begin_box("insp_header_actions", header_actions)
            var frame_w = hdr_inner_w if stack_actions else min(Float32(76), hdr_inner_w * 0.34)
            var toggle_w = hdr_inner_w if stack_actions else hdr_inner_w - frame_w - 4
            if studio.ui_ctx.toggle_switch("ent_enabled", "Enabled", cur.enabled, w=toggle_w, fit_label=True):
                changed = True  # Enabled and Visible are independent switches
            if studio.ui_ctx.button_v2("insp_frame_entity", "Frame", BTN_SECONDARY, ICON_FOCUS_CAM, frame_w, 24.0):
                studio.frame_selection()
            studio.ui_ctx.end_box()
            if cur.parent_id >= 0:
                if studio.ui_ctx.button_v2("insp_unparent", "Unparent to root", BTN_GHOST, -1, min(hdr_inner_w, Float32(148)), 22.0):
                    _ = studio.reparent_entity(eid, -1, preserve_world_transform=True, record_undo=True)
                    cur = studio.entities[eid].copy()
            _end_insp_card_body(studio.ui_ctx, hdr_bg_idx, hdr_orig_x, Float32(6.0))

            var model_marker = studio.app.world.get_ptr[StudioModelSource](studio.resolve_entity(eid))
            if model_marker and model_marker.value()[].key:
                var picked_id = studio.editor_id_of(eid)
                studio.model_inspector.draw(studio.ui_ctx, picked_id, field_w)

            if (
                cur.shading_mode != SHADING_PBR
                or cur.anim_step_hz > Float32(0.0)
                or studio.stepped_clock.hitstop_remaining_sec > Float32(0.0)
            ):
                var eff_hz = cur.anim_step_hz if cur.anim_step_hz > Float32(0.0) else studio.stepped_clock.step_hz
                studio.ui_ctx.label(
                    "SteppedClock: "
                    + _fmt_f32_2dp(studio.stepped_clock.stepped_time_sec)
                    + "s @ "
                    + _fmt_f32_2dp(eff_hz)
                    + " Hz | Hitstop "
                    + _fmt_f32_2dp(studio.stepped_clock.hitstop_remaining_sec)
                    + "s",
                    studio.studio_theme.accent_primary,
                )

            # ---- Transform Card ----
            var trs_reserve = Float32(26.0) if field_w >= Float32(148.0) else Float32(8.0)
            var trs_open = studio.ui_ctx.collapsible_card("insp_trs", "Transform", ICON_MOVE, True, field_w, right_reserve=trs_reserve)[0]
            var trs_hdr = studio.ui_ctx.last_item_rect
            var trs_at_id = (
                abs(cur.translation.x) < Float32(1.0e-4) and abs(cur.translation.y) < Float32(1.0e-4) and abs(cur.translation.z) < Float32(1.0e-4)
                and abs(cur.scale.x - Float32(1.0)) < Float32(1.0e-4) and abs(cur.scale.y - Float32(1.0)) < Float32(1.0e-4) and abs(cur.scale.z - Float32(1.0)) < Float32(1.0e-4)
                and abs(abs(cur.rotation.w) - Float32(1.0)) < Float32(1.0e-4)
            )
            if trs_hdr.w >= Float32(148.0):
                var rst_r = RectF(trs_hdr.right() - Float32(26.0), trs_hdr.center_y() - Float32(10.0), Float32(20.0), Float32(20.0))
                var rst_wid = studio.ui_ctx.widget_id("insp_trs_reset")
                var rst_hov = (not studio.ui_ctx._blocked_by_modal()) and (not studio.ui_ctx._is_pointer_blocked_by_popup(rst_wid)) and rst_r.contains(studio.ui_ctx.mouse_x, studio.ui_ctx.mouse_y)
                if rst_hov:
                    studio.ui_ctx.hovered_id = rst_wid
                    studio.ui_ctx.hovered_rect = studio.ui_ctx._clip_hovered_rect(rst_r)
                    studio.ui_ctx.draw_list.add_rect(rst_r.x, rst_r.y, rst_r.w, rst_r.h, studio.studio_theme.l3_raised, RADIUS_XS)
                    studio.ui_ctx.queue_tooltip_rect(rst_wid, rst_r, "Reset Transform")
                    if studio.ui_ctx.mouse_pressed_l:
                        cur.translation = Vec3(0.0, 0.0, 0.0)
                        cur.rotation = Quat(0.0, 0.0, 0.0, 1.0)
                        cur.scale = Vec3(1.0, 1.0, 1.0)
                        changed = True
                draw_studio_icon(
                    studio.ui_ctx.draw_list,
                    ICON_REVERT,
                    rst_r.center_x() - Float32(6.0),
                    rst_r.center_y() - Float32(6.0),
                    Float32(12.0),
                    studio.studio_theme.accent_primary if rst_hov else (rgba8_scale_alpha(studio.studio_theme.text_muted, Float32(0.45)) if trs_at_id else studio.studio_theme.text_secondary),
                    Float32(1.35),
                )
            if trs_open:
                var tr_card = _begin_insp_card_body(studio.ui_ctx, trs_hdr, studio.studio_theme)
                var cw = tr_card[2]
                if studio.ui_ctx.drag_float3_v2("tr_pos", "Position", cur.translation, speed=0.04, w=cw, align_property_column=True):
                    changed = True
                var rot_deg = _quat_to_euler_deg(cur.rotation)
                if studio.ui_ctx.drag_float3_v2("tr_rot", "Rotation", rot_deg, speed=0.5, min_val=-360.0, max_val=360.0, w=cw, align_property_column=True):
                    cur.rotation = _euler_deg_to_quat(rot_deg)
                    changed = True
                if studio.ui_ctx.drag_float3_v2("tr_scl", "Scale", cur.scale, speed=0.02, min_val=0.05, max_val=50.0, w=cw, align_property_column=True):
                    changed = True
                _end_insp_card_body(studio.ui_ctx, tr_card[0], tr_card[1], Float32(6.0))
            else:
                studio.ui_ctx.box_stack[len(studio.ui_ctx.box_stack) - 1].cursor_y += Float32(4.0)

            # ---- Material Card (shortened header + PBR/Cel/VFX pill + segmented mode + Shadows + indented sub-disclosure) ----
            var pbr_reserve = Float32(46.0) if field_w >= Float32(148.0) else Float32(8.0)
            var pbr_open = studio.ui_ctx.collapsible_card("insp_pbr", "Material", ICON_MATERIAL, True, field_w, right_reserve=pbr_reserve)[0]
            var pbr_hdr = studio.ui_ctx.last_item_rect
            var shd_pill_fg = (
                studio.studio_theme.agent_active if cur.shading_mode == SHADING_STYLIZED_VFX
                else (studio.studio_theme.play_mode if cur.shading_mode == SHADING_NPR_CEL else studio.studio_theme.accent_primary)
            )
            if pbr_hdr.w >= Float32(148.0):
                _draw_insp_header_badge(studio.ui_ctx, pbr_hdr, shd_lbl, rgba8_scale_alpha(shd_pill_fg, Float32(0.18)), shd_pill_fg)
            if pbr_open:
                var mat_card = _begin_insp_card_body(studio.ui_ctx, pbr_hdr, studio.studio_theme)
                var cw = mat_card[2]
                var sh_mode_val = cur.shading_mode
                if _draw_insp_segmented_3(studio.ui_ctx, "mat_shd_seg", "Shading", "PBR", "Cel", "VFX", sh_mode_val, studio.studio_theme, cw):
                    cur.shading_mode = sh_mode_val
                    changed = True
                if studio.ui_ctx.color_edit3("mat_col", "Albedo", cur.base_color, min_val=0.0, max_val=1.0, w=cw, leading_label=True):
                    changed = True
                if studio.ui_ctx.color_edit3("mat_emissive", "Emissive", cur.emissive, min_val=0.0, max_val=20.0, w=cw, leading_label=True):
                    changed = True
                if studio.ui_ctx.slider_float_v2("mat_rgh", "Roughness", cur.roughness, Float32(0.04), Float32(1.0), w=cw):
                    changed = True
                if studio.ui_ctx.slider_float_v2("mat_met", "Metallic", cur.metallic, Float32(0.0), Float32(1.0), w=cw):
                    changed = True
                if studio.ui_ctx.slider_float_v2("mat_opacity", "Opacity", cur.opacity, Float32(0.0), Float32(1.0), w=cw):
                    changed = True
                var cast_sh_e = studio.resolve_entity(eid)
                if cast_sh_e.valid():
                    var mr_sh_ptr = studio.app.world.get_ptr[MeshRendererComponent](cast_sh_e)
                    if mr_sh_ptr:
                        var cast_sh = mr_sh_ptr.value()[unsafe_offset=0].cast_shadows
                        if studio.ui_ctx.toggle_switch("mat_cast_shadows", "Shadows", cast_sh, w=cw):
                            var before_sh = studio._capture_world_blob()
                            var mr_sh_m = studio.app.world.get_ptr_mut[MeshRendererComponent](cast_sh_e)
                            if mr_sh_m:
                                mr_sh_m.value()[unsafe_offset=0].cast_shadows = cast_sh
                            _ = studio.commit_ecs_edit(eid, "Toggle Cast Shadows", before_sh^)
                # Visible is independent of Enabled (a hidden entity still simulates).
                if studio.ui_ctx.toggle_switch("ent_vis", "Visible", cur.visible, w=cw):
                    changed = True
                if _draw_insp_sub_disclosure(studio.ui_ctx, "insp_surface_detail", "Advanced surface", cw, studio.studio_theme, default_open=False):
                    var sub_w = max(Float32(60.0), cw - Float32(16.0))
                    if studio.ui_ctx.slider_float_v2("mat_alpha_cut", "Alpha Cutoff", cur.alpha_cutoff, Float32(0.0), Float32(1.0), w=sub_w):
                        changed = True
                    if studio.ui_ctx.slider_float_v2("mat_clearcoat", "Clearcoat", cur.clearcoat, Float32(0.0), Float32(1.0), w=sub_w):
                        changed = True
                    if studio.ui_ctx.slider_float_v2("mat_cc_rough", "Coat rough", cur.clearcoat_roughness, Float32(0.04), Float32(1.0), w=sub_w):
                        changed = True
                    if studio.ui_ctx.slider_float_v2("mat_sheen", "Sheen", cur.sheen, Float32(0.0), Float32(1.0), w=sub_w):
                        changed = True
                    if studio.ui_ctx.slider_float_v2("mat_sss", "Subsurface", cur.subsurface, Float32(0.0), Float32(1.0), w=sub_w):
                        changed = True
                    studio.ui_ctx.tree_pop()
                if studio.ui_ctx.button("mat_fit_photo_pbr", "Fit Photo -> PBR (DiffMat)", cw, 22.0):
                    _ = studio.execute_palette_command(PAL_CMD_FIT_MATERIAL_PHOTO)
                if studio.ui_ctx.button("mat_cycle_lookdev", "Lookdev Post: " + studio.stylized_lookdev.lut_preset, cw, 22.0):
                    _ = studio.execute_palette_command(PAL_CMD_LOOKDEV_STYLIZED_PRESET)
                _end_insp_card_body(studio.ui_ctx, mat_card[0], mat_card[1], Float32(6.0))
            else:
                studio.ui_ctx.box_stack[len(studio.ui_ctx.box_stack) - 1].cursor_y += Float32(4.0)

            # ---- Physics & Collider Card ----
            var col_open = studio.ui_ctx.collapsible_card("insp_col", "Physics & collider", ICON_COLLIDER, True, field_w)[0]
            var col_hdr = studio.ui_ctx.last_item_rect
            if col_open:
                var phy_card = _begin_insp_card_body(studio.ui_ctx, col_hdr, studio.studio_theme)
                var cw = phy_card[2]
                if studio.ui_ctx.slider_float_v2("phy_mass", "Mass", cur.mass, Float32(0.0), Float32(100.0), w=cw):
                    changed = True
                var col_kinds = List[String]()
                col_kinds.append("None")
                col_kinds.append("Sphere")
                col_kinds.append("Box")
                col_kinds.append("Capsule")
                col_kinds.append("Static Mesh")
                var ck_idx = max(0, min(4, cur.collider_kind))
                if studio.ui_ctx.combo_box("col_kind", "Kind", ck_idx, col_kinds, w=cw, leading_label=True):
                    cur.collider_kind = ck_idx
                    changed = True
                if cur.collider_kind == COLLIDER_SPHERE:
                    if studio.ui_ctx.drag_float("col_radius", "Radius", cur.collider_half_extents.x, speed=0.02, min_val=0.01, max_val=500.0, w=cw, leading_label=True, unit="m"):
                        cur.collider_half_extents.y = cur.collider_half_extents.x
                        cur.collider_half_extents.z = cur.collider_half_extents.x
                        changed = True
                elif cur.collider_kind == COLLIDER_CAPSULE:
                    if studio.ui_ctx.drag_float("col_radius", "Radius", cur.collider_half_extents.x, speed=0.02, min_val=0.01, max_val=500.0, w=cw, leading_label=True, unit="m"):
                        cur.collider_half_extents.z = cur.collider_half_extents.x
                        changed = True
                    if studio.ui_ctx.drag_float("col_half_h", "Half Height", cur.collider_half_extents.y, speed=0.02, min_val=0.01, max_val=500.0, w=cw, leading_label=True, unit="m"):
                        changed = True
                elif cur.collider_kind != COLLIDER_NONE:
                    if studio.ui_ctx.drag_float3_v2("col_he", "Half extents", cur.collider_half_extents, speed=0.02, min_val=0.01, max_val=500.0, w=cw, align_property_column=True):
                        changed = True
                if cur.collider_kind != COLLIDER_NONE:
                    if studio.ui_ctx.toggle_switch("col_trigger", "Trigger", cur.is_trigger, w=cw):
                        changed = True
                    if studio.ui_ctx.drag_float("col_friction", "Friction", cur.friction, speed=0.01, min_val=0.0, max_val=2.0, w=cw, leading_label=True):
                        changed = True
                    if studio.ui_ctx.drag_float("col_rest", "Restitution", cur.restitution, speed=0.01, min_val=0.0, max_val=1.0, w=cw, leading_label=True):
                        changed = True
                _end_insp_card_body(studio.ui_ctx, phy_card[0], phy_card[1], Float32(6.0))
            else:
                studio.ui_ctx.box_stack[len(studio.ui_ctx.box_stack) - 1].cursor_y += Float32(4.0)

            # ---- Stylization & Timing Card (pushes exact npr_node_id onto id_stack to preserve #22 shd_vfx hash!) ----
            var npr_open = cur.shading_mode != SHADING_PBR or cur.anim_step_hz > Float32(0.0)
            var npr_node_id = "insp_npr_on" if npr_open else "insp_npr_off"
            var npr_wid = studio.ui_ctx.widget_id(npr_node_id)
            if studio.ui_ctx.collapsible_card(npr_node_id, "Stylization & timing", ICON_SPARK, npr_open, field_w)[0]:
                var npr_hdr = studio.ui_ctx.last_item_rect
                var npr_card = _begin_insp_card_body(studio.ui_ctx, npr_hdr, studio.studio_theme)
                studio.ui_ctx.id_stack.append(npr_wid)
                var npr_w = npr_card[2]
                studio.ui_ctx.begin_box("npr_mode_row", FlexStyle.row(gap=4.0, pad=0.0))
                var btn_pbr_w = max(Float32(44.0), (npr_w - Float32(8.0)) * Float32(0.26))
                var btn_cel_w = max(Float32(54.0), (npr_w - Float32(8.0)) * Float32(0.32))
                var btn_vfx_w = max(Float32(64.0), npr_w - btn_pbr_w - btn_cel_w - Float32(8.0))
                if studio.ui_ctx.button_v2("shd_pbr", "PBR", BTN_PRIMARY if cur.shading_mode == SHADING_PBR else BTN_SECONDARY, -1, btn_pbr_w, 22.0):
                    cur.shading_mode = SHADING_PBR
                    changed = True
                if studio.ui_ctx.button_v2("shd_cel", "NPR Cel", BTN_PRIMARY if cur.shading_mode == SHADING_NPR_CEL else BTN_SECONDARY, -1, btn_cel_w, 22.0):
                    cur.shading_mode = SHADING_NPR_CEL
                    changed = True
                if studio.ui_ctx.button_v2("shd_vfx", "Stylized VFX", BTN_PRIMARY if cur.shading_mode == SHADING_STYLIZED_VFX else BTN_SECONDARY, -1, btn_vfx_w, 22.0):
                    cur.shading_mode = SHADING_STYLIZED_VFX
                    changed = True
                studio.ui_ctx.end_box()
                if cur.shading_mode == SHADING_NPR_CEL:
                    if studio.ui_ctx.slider_float_v2("cel_out_w", "Outline px", cur.cel_outline_width_px, Float32(0.0), Float32(8.0), w=npr_w):
                        changed = True
                    if studio.ui_ctx.slider_float_v2("cel_halo", "Hair Halo", cur.cel_hair_halo, Float32(0.0), Float32(1.5), w=npr_w):
                        changed = True
                    if studio.ui_ctx.color_edit3("cel_shd", "SSS Tint", cur.cel_shadow_tint, min_val=0.0, max_val=1.5, w=npr_w, leading_label=True):
                        changed = True
                elif cur.shading_mode == SHADING_STYLIZED_VFX:
                    if studio.ui_ctx.slider_float_v2("vfx_ero", "Erosion", cur.vfx_erosion, Float32(0.0), Float32(1.0), w=npr_w):
                        changed = True
                    if studio.ui_ctx.slider_float_v2("vfx_scr", "Scroll", cur.vfx_scroll_speed, Float32(0.0), Float32(12.0), w=npr_w):
                        changed = True
                if studio.ui_ctx.slider_float_v2("anm_hz", "Step Hz", cur.anim_step_hz, Float32(0.0), Float32(30.0), w=npr_w):
                    changed = True
                if studio.ui_ctx.slider_float_v2("anm_smr", "Smear X", cur.smear_stretch, Float32(0.55), Float32(3.2), w=npr_w):
                    changed = True
                _ = studio.ui_ctx.id_stack.pop()
                _end_insp_card_body(studio.ui_ctx, npr_card[0], npr_card[1], Float32(6.0))
            else:
                studio.ui_ctx.box_stack[len(studio.ui_ctx.box_stack) - 1].cursor_y += Float32(4.0)

            if changed:
                studio.begin_edit_interaction()
                _ = studio.commit_node_edit(eid, cur^, "Inspector UI Edit", coalesce_key=_ui_coalesce_key(studio.ui_edit_seq, "insp_main"))
                cur = studio.entities[eid].copy()

            # M1 Content Inspector Sections (`Mesh/Material/.flmat`, `Animator`, `Rig/Skeleton/BoneSocket`, `Audio`, `Prefab`)
            var sel_e = studio.resolve_entity(eid)
            if sel_e.valid():
                var insp_w = max(Float32(160.0), panel_w - Float32(28.0))
                if cur.has_mesh_renderer or (not cur.override_material_ref.is_empty()):
                    var show_asset_open = (
                        (not cur.mesh_ref.is_empty())
                        or (not cur.material_ref.is_empty())
                        or (not cur.override_material_ref.is_empty())
                    )
                    var mr_wid = studio.ui_ctx.widget_id("insp_asset_mr")
                    if studio.ui_ctx.collapsible_card("insp_asset_mr", "Mesh assets", ICON_CUBE, show_asset_open, field_w)[0]:
                        var mr_hdr = studio.ui_ctx.last_item_rect
                        var mr_card = _begin_insp_card_body(studio.ui_ctx, mr_hdr, studio.studio_theme)
                        studio.ui_ctx.id_stack.append(mr_wid)
                        var mref_txt = cur.mesh_ref.rel_path if not cur.mesh_ref.is_empty() else String("(none)")
                        studio.ui_ctx.label("MeshRef: " + mref_txt + " (id=" + String(cur.mesh_id) + ")", studio.studio_theme.text_muted)
                        var mdrop = studio.ui_ctx.accept_drag_target("ASSET_ENTRY")
                        if mdrop[0] and FlintStudioState._ascii_lower(mdrop[2]).endswith(".glb"):
                            var rel_glb = studio._project_rel_for_entry(mdrop[2])
                            var before_blob = studio._capture_world_blob()
                            var mr_m = studio.app.world.get_ptr_mut[MeshRendererComponent](sel_e)
                            if mr_m:
                                mr_m.value()[].mesh_ref = studio._authored_asset_ref(rel_glb, ASSET_KIND_MESH)
                                mr_m.value()[].mesh_id = -1
                            _ = studio.commit_ecs_edit(eid, "Assign MeshRef", before_blob^)
                            cur = studio.entities[eid].copy()

                        var act_mat_ref = cur.override_material_ref.copy() if not cur.override_material_ref.is_empty() else cur.material_ref.copy()
                        var mat_txt = act_mat_ref.rel_path if not act_mat_ref.is_empty() else String("(none)")
                        studio.ui_ctx.label("MaterialRef: " + mat_txt, studio.studio_theme.text_muted)
                        var mat_drop = studio.ui_ctx.accept_drag_target("ASSET_ENTRY")
                        if mat_drop[0]:
                            var md_low = FlintStudioState._ascii_lower(mat_drop[2])
                            if md_low.endswith(".flmat"):
                                _ = studio._assign_flmat_to_entity(eid, studio._project_rel_for_entry(mat_drop[2]))
                                cur = studio.entities[eid].copy()
                            elif md_low.startswith("cc0://material/"):
                                _ = studio.activate_asset_entry(mat_drop[2], target_entity_id=eid, from_drop=True)
                                cur = studio.entities[eid].copy()

                        if not act_mat_ref.is_empty():
                            var mat_disk = studio._resolve_asset_disk_path(act_mat_ref.rel_path)
                            if studio.flmat_pending_path.byte_length() > 0 and (
                                studio.flmat_pending_path != mat_disk or studio.flmat_pending_eid != eid
                            ):
                                _ = studio.commit_pending_flmat_edit()  # selection moved on mid-edit
                            var flm_loaded = False
                            var flm = FlmatAsset()
                            if studio.flmat_pending_path == mat_disk:
                                flm = studio.flmat_pending.copy()
                                flm_loaded = True
                                studio.flmat_pending_touch_sec = studio.ui_time_sec
                            else:
                                try:
                                    flm = load_flmat_file(mat_disk)
                                    flm_loaded = True
                                except:
                                    pass
                            if flm_loaded:
                                var flm_dirty = False
                                var flm_text_dirty = False
                                var sh_items = List[String]()
                                sh_items.append("PBR")
                                sh_items.append("NPR Cel")
                                sh_items.append("Stylized VFX")
                                var sh_idx = max(0, min(2, flm.shading_mode))
                                if studio.ui_ctx.combo_box("flmat_shading", ".flmat Shading", sh_idx, sh_items, w=mr_card[2], leading_label=True):
                                    flm.shading_mode = sh_idx
                                    flm_dirty = True

                                var alb_s = flm.albedo_tex.rel_path
                                if studio.ui_ctx.text_input("flmat_alb_tex", alb_s, mr_card[2], "albedo_tex (.png/.jpg)"):
                                    flm.albedo_tex = studio._authored_asset_ref(alb_s, ASSET_KIND_TEXTURE) if alb_s.byte_length() > 0 else AssetRef()
                                    flm_text_dirty = True
                                var d_alb = studio.ui_ctx.accept_drag_target("ASSET_ENTRY")
                                if d_alb[0]:
                                    var dl = FlintStudioState._ascii_lower(d_alb[2])
                                    if dl.endswith(".png") or dl.endswith(".jpg") or dl.endswith(".jpeg"):
                                        flm.albedo_tex = studio._authored_asset_ref(studio._project_rel_for_entry(d_alb[2]), ASSET_KIND_TEXTURE)
                                        flm_dirty = True

                                var nrm_s = flm.normal_tex.rel_path
                                if studio.ui_ctx.text_input("flmat_nrm_tex", nrm_s, mr_card[2], "normal_tex (.png/.jpg)"):
                                    flm.normal_tex = studio._authored_asset_ref(nrm_s, ASSET_KIND_TEXTURE) if nrm_s.byte_length() > 0 else AssetRef()
                                    flm_text_dirty = True
                                var d_nrm = studio.ui_ctx.accept_drag_target("ASSET_ENTRY")
                                if d_nrm[0]:
                                    var dl = FlintStudioState._ascii_lower(d_nrm[2])
                                    if dl.endswith(".png") or dl.endswith(".jpg") or dl.endswith(".jpeg"):
                                        flm.normal_tex = studio._authored_asset_ref(studio._project_rel_for_entry(d_nrm[2]), ASSET_KIND_TEXTURE)
                                        flm_dirty = True

                                var orm_s = flm.orm_tex.rel_path
                                if studio.ui_ctx.text_input("flmat_orm_tex", orm_s, mr_card[2], "orm_tex (.png/.jpg)"):
                                    flm.orm_tex = studio._authored_asset_ref(orm_s, ASSET_KIND_TEXTURE) if orm_s.byte_length() > 0 else AssetRef()
                                    flm_text_dirty = True
                                var d_orm = studio.ui_ctx.accept_drag_target("ASSET_ENTRY")
                                if d_orm[0]:
                                    var dl = FlintStudioState._ascii_lower(d_orm[2])
                                    if dl.endswith(".png") or dl.endswith(".jpg") or dl.endswith(".jpeg"):
                                        flm.orm_tex = studio._authored_asset_ref(studio._project_rel_for_entry(d_orm[2]), ASSET_KIND_TEXTURE)
                                        flm_dirty = True

                                var emi_s = flm.emissive_tex.rel_path
                                if studio.ui_ctx.text_input("flmat_emi_tex", emi_s, mr_card[2], "emissive_tex (.png/.jpg)"):
                                    flm.emissive_tex = studio._authored_asset_ref(emi_s, ASSET_KIND_TEXTURE) if emi_s.byte_length() > 0 else AssetRef()
                                    flm_text_dirty = True
                                var d_emi = studio.ui_ctx.accept_drag_target("ASSET_ENTRY")
                                if d_emi[0]:
                                    var dl = FlintStudioState._ascii_lower(d_emi[2])
                                    if dl.endswith(".png") or dl.endswith(".jpg") or dl.endswith(".jpeg"):
                                        flm.emissive_tex = studio._authored_asset_ref(studio._project_rel_for_entry(d_emi[2]), ASSET_KIND_TEXTURE)
                                        flm_dirty = True

                                var tex_field_focused = False
                                var tex_field_ids = List[String]()
                                tex_field_ids.append("flmat_alb_tex")
                                tex_field_ids.append("flmat_nrm_tex")
                                tex_field_ids.append("flmat_orm_tex")
                                tex_field_ids.append("flmat_emi_tex")
                                for fi in range(len(tex_field_ids)):
                                    if studio.ui_ctx.focused_id == studio.ui_ctx.widget_id(tex_field_ids[fi]):
                                        tex_field_focused = True
                                if flm_text_dirty or (flm_dirty and studio.flmat_pending_path == mat_disk):
                                    if studio.flmat_pending_path != mat_disk:
                                        studio.flmat_pending_stamp = file_stamp(mat_disk)
                                    studio.flmat_pending = flm.copy()
                                    studio.flmat_pending_path = mat_disk
                                    studio.flmat_pending_eid = eid
                                    studio.flmat_pending_editor_id = studio.editor_id_of(eid)
                                    studio.flmat_pending_ref = act_mat_ref.rel_path
                                    studio.flmat_pending_touch_sec = studio.ui_time_sec
                                if flm_dirty or (studio.flmat_pending_path == mat_disk and not tex_field_focused):
                                    if studio.flmat_pending_path == mat_disk:
                                        _ = studio.commit_pending_flmat_edit()
                                    else:
                                        _ = studio.commit_flmat_asset_edit(mat_disk, act_mat_ref.rel_path, eid, flm)
                        _ = studio.ui_ctx.id_stack.pop()
                        _end_insp_card_body(studio.ui_ctx, mr_card[0], mr_card[1], Float32(6.0))
                    else:
                        studio.ui_ctx.box_stack[len(studio.ui_ctx.box_stack) - 1].cursor_y += Float32(4.0)

                if cur.has_animator or cur.has_skeleton:
                    if studio.ui_ctx.tree_node("insp_animator", "Animation", default_open=True):
                        _ = studio.ui_ctx.checkbox("insp_vp_anim_prev", "Viewport Idle Preview", studio.viewport_anim_preview)
                        if cur.has_animator:
                            var ac_opt = studio.app.world.get_ptr[AnimatorComponent](sel_e)
                            if ac_opt:
                                ref ac = ac_opt.value()[unsafe_offset=0]
                                var a_play = ac.playing
                                var a_loop = ac.loop
                                var a_spd = ac.speed
                                var a_cidx = ac.clip_index
                                var a_gref = ac.graph_ref.rel_path
                                var anim_dirty = False
                                var anim_spd_dirty = False

                                if studio.ui_ctx.checkbox("insp_anim_play", "Playing", a_play):
                                    anim_dirty = True
                                if studio.ui_ctx.checkbox("insp_anim_loop", "Loop", a_loop):
                                    anim_dirty = True
                                if studio.ui_ctx.slider_float("insp_anim_spd", "Speed", a_spd, Float32(0.0), Float32(3.0), w=insp_w):
                                    anim_dirty = True
                                    anim_spd_dirty = True

                                var clip_names = List[String]()
                                var ac_cache = studio.app.resources.get_ptr[AnimAssetCache]()
                                if ac_cache and cur.skeleton_model_id != 0:
                                    var midx = ac_cache.value()[unsafe_offset=0].find_model(cur.skeleton_model_id)
                                    if midx >= 0:
                                        ref mdl = ac_cache.value()[unsafe_offset=0].models[midx]
                                        for ci in range(len(mdl.animations)):
                                            var cn = mdl.animations[ci].name
                                            clip_names.append(cn if cn.byte_length() > 0 else ("Clip_" + String(ci)))
                                if len(clip_names) > 0:
                                    var sel_c = max(0, min(len(clip_names) - 1, a_cidx if a_cidx >= 0 else 0))
                                    if studio.ui_ctx.combo_box("insp_anim_clip", "Clip", sel_c, clip_names, w=insp_w):
                                        a_cidx = sel_c
                                        anim_dirty = True

                                studio.ui_ctx.label("GraphRef: " + (a_gref if a_gref.byte_length() > 0 else String("(none)")), studio.ui_ctx.theme.text_muted)
                                var gdrop = studio.ui_ctx.accept_drag_target("ASSET_ENTRY")
                                if gdrop[0] and FlintStudioState._ascii_lower(gdrop[2]).endswith(".flanim"):
                                    a_gref = studio._project_rel_for_entry(gdrop[2])
                                    anim_dirty = True

                                if anim_dirty:
                                    if anim_spd_dirty and not studio.ui_ctx.mouse_down_l:
                                        studio.ui_edit_seq += 1
                                    var anim_ckey = (
                                        _ui_coalesce_key(studio.ui_edit_seq, "insp_anim_spd")
                                        if anim_spd_dirty
                                        else UInt64(0)
                                    )
                                    var before_blob = studio._capture_world_blob()
                                    var ac_m = studio.app.world.get_ptr_mut[AnimatorComponent](sel_e)
                                    if ac_m:
                                        ac_m.value()[].playing = a_play
                                        ac_m.value()[].loop = a_loop
                                        ac_m.value()[].speed = a_spd
                                        if a_cidx != ac_m.value()[].clip_index:
                                            ac_m.value()[].clip_index = a_cidx
                                            if a_cidx >= 0 and a_cidx < len(clip_names):
                                                ac_m.value()[].clip_name = clip_names[a_cidx]
                                            ac_m.value()[].time = Float32(0.0)
                                            studio.preview_anim_time = Float32(0.0)
                                        if a_gref != ac_m.value()[].graph_ref.rel_path:
                                            ac_m.value()[].graph_ref = studio._authored_asset_ref(a_gref, ASSET_KIND_RAW)
                                            ac_m.value()[].graph_id = 0
                                            ac_m.value()[].bound = False
                                    _ = studio.commit_ecs_edit(eid, "Edit Animator", before_blob^, coalesce_key=anim_ckey)
                        else:
                            if studio.ui_ctx.button("insp_add_animator", "Add AnimatorComponent", insp_w, 22.0):
                                var before_blob = studio._capture_world_blob()
                                _ = studio.app.world.insert[AnimatorComponent](sel_e, AnimatorComponent())
                                _ = studio.commit_ecs_edit(eid, "Add Animator", before_blob^)
                        studio.ui_ctx.tree_pop()

                if cur.has_rig or cur.has_skeleton or cur.has_bone_socket:
                    if studio.ui_ctx.tree_node("insp_rig_skel", "Rig & sockets", default_open=True):
                        if cur.has_rig or cur.has_skeleton:
                            var r_txt = cur.rig_ref.rel_path if not cur.rig_ref.is_empty() else String("(none)")
                            studio.ui_ctx.label(
                                "Rig: " + r_txt + " (joints=" + String(cur.rig_joint_count if cur.has_rig else cur.skeleton_node_count) + ")",
                                studio.ui_ctx.theme.text_muted,
                            )
                            var rdrop = studio.ui_ctx.accept_drag_target("ASSET_ENTRY")
                            if rdrop[0] and FlintStudioState._ascii_lower(rdrop[2]).endswith(".flrig"):
                                _ = studio.activate_asset_entry(rdrop[2], target_entity_id=eid, from_drop=True)
                        if cur.has_skeleton:
                            var sk_p = studio.app.world.get_ptr[SkeletonComponent](sel_e)
                            if sk_p:
                                var nb = sk_p.value()[].skeleton.node_count
                                studio.ui_ctx.label("Skeleton Nodes: " + String(nb) + " | ModelID: " + String(sk_p.value()[].model_id))
                        if cur.has_bone_socket:
                            var bs_p = studio.app.world.get_ptr[BoneSocketComponent](sel_e)
                            if bs_p:
                                ref bs = bs_p.value()[unsafe_offset=0]
                                var s_name = bs.attachment.name
                                var s_bnode = bs.attachment.bone_node
                                var s_lpos = bs.attachment.local_pos
                                var s_lscl = bs.attachment.local_scale
                                var s_sk_ent = bs.skeleton_entity
                                var bs_dirty = False
                                var bs_pos_dirty = False
                                var bs_scl_dirty = False

                                var sk_ids = List[Int]()
                                var sk_labels = List[String]()
                                var sel_sk_idx = 0
                                for si in range(len(studio.entities)):
                                    if studio.entities[si].alive and studio.entities[si].has_skeleton:
                                        if s_sk_ent.valid() and Int(s_sk_ent.index) == si:
                                            sel_sk_idx = len(sk_ids)
                                        sk_ids.append(si)
                                        sk_labels.append("#" + String(si) + " " + studio.entities[si].name)
                                if len(sk_labels) > 0:
                                    if studio.ui_ctx.combo_box("insp_bs_skel", "Target Skel", sel_sk_idx, sk_labels, w=insp_w):
                                        s_sk_ent = studio.resolve_entity(sk_ids[sel_sk_idx])
                                        bs_dirty = True

                                var bone_names = List[String]()
                                if s_sk_ent.valid() and studio.app.world.is_alive(s_sk_ent):
                                    var tgt_sk = studio.app.world.get_ptr[SkeletonComponent](s_sk_ent)
                                    var ac_c = studio.app.resources.get_ptr[AnimAssetCache]()
                                    if tgt_sk and ac_c and tgt_sk.value()[].model_id != 0:
                                        var mi = ac_c.value()[unsafe_offset=0].find_model(tgt_sk.value()[].model_id)
                                        if mi >= 0:
                                            ref mdl = ac_c.value()[unsafe_offset=0].models[mi]
                                            for bi in range(len(mdl.nodes)):
                                                var bn = mdl.nodes[bi].name
                                                bone_names.append(bn if bn.byte_length() > 0 else ("Bone_" + String(bi)))
                                    if len(bone_names) == 0 and tgt_sk:
                                        for bi in range(tgt_sk.value()[].skeleton.node_count):
                                            bone_names.append("Bone_" + String(bi))
                                if len(bone_names) > 0:
                                    var sel_b = max(0, min(len(bone_names) - 1, s_bnode if s_bnode >= 0 else 0))
                                    if studio.ui_ctx.combo_box("insp_bs_bone", "Bone", sel_b, bone_names, w=insp_w):
                                        s_bnode = sel_b
                                        bs_dirty = True

                                if studio.ui_ctx.text_input("insp_bs_name", s_name, insp_w, "Socket Name"):
                                    bs_dirty = True
                                if studio.ui_ctx.drag_float3("insp_bs_pos", "Socket Pos", s_lpos, speed=0.02, w=insp_w):
                                    bs_dirty = True
                                    bs_pos_dirty = True
                                if studio.ui_ctx.drag_float3("insp_bs_scl", "Socket Scale", s_lscl, speed=0.02, min_val=0.01, max_val=50.0, w=insp_w):
                                    bs_dirty = True
                                    bs_scl_dirty = True

                                if bs_dirty:
                                    if (bs_pos_dirty or bs_scl_dirty) and not studio.ui_ctx.mouse_down_l:
                                        studio.ui_edit_seq += 1
                                    var bs_ckey = (
                                        _ui_coalesce_key(studio.ui_edit_seq, "insp_bs_pos")
                                        if bs_pos_dirty
                                        else (_ui_coalesce_key(studio.ui_edit_seq, "insp_bs_scl") if bs_scl_dirty else UInt64(0))
                                    )
                                    var before_blob = studio._capture_world_blob()
                                    var bs_m = studio.app.world.get_ptr_mut[BoneSocketComponent](sel_e)
                                    if bs_m:
                                        bs_m.value()[].skeleton_entity = s_sk_ent
                                        bs_m.value()[].skeleton_slot = -1
                                        bs_m.value()[].attachment.name = s_name
                                        bs_m.value()[].attachment.bone_node = s_bnode
                                        bs_m.value()[].attachment.local_pos = s_lpos
                                        bs_m.value()[].attachment.local_scale = s_lscl
                                    _ = studio.commit_ecs_edit(eid, "Edit BoneSocket", before_blob^, coalesce_key=bs_ckey)
                        else:
                            if studio.ui_ctx.button("insp_add_bs", "Attach BoneSocketComponent", insp_w, 22.0):
                                var before_blob = studio._capture_world_blob()
                                _ = studio.app.world.insert[BoneSocketComponent](sel_e, BoneSocketComponent())
                                _ = studio.commit_ecs_edit(eid, "Attach BoneSocket", before_blob^)
                        studio.ui_ctx.tree_pop()

                if cur.has_audio:
                    if studio.ui_ctx.tree_node("insp_audio", "Audio emitter", default_open=True):
                        var au_p = studio.app.world.get_ptr[AudioEmitterComponent](sel_e)
                        if au_p:
                            ref au = au_p.value()[unsafe_offset=0]
                            var au_ref_s = au.audio_ref.rel_path if not au.audio_ref.is_empty() else au.asset_path
                            studio.ui_ctx.label("AudioRef: " + (au_ref_s if au_ref_s.byte_length() > 0 else String("(none)")), studio.ui_ctx.theme.text_muted)
                            var adrop = studio.ui_ctx.accept_drag_target("ASSET_ENTRY")
                            if adrop[0]:
                                var alow = FlintStudioState._ascii_lower(adrop[2])
                                if alow.endswith(".wav") or alow.endswith(".qoa"):
                                    _ = studio.activate_asset_entry(adrop[2], target_entity_id=eid, from_drop=True)
                            var au_vol = au.volume
                            var au_pch = au.pitch
                            var au_loop = au.looping
                            var au_spat = au.spatial
                            var au_play = au.playing
                            var au_dirty = False
                            var au_vol_dirty = False
                            var au_pch_dirty = False
                            if studio.ui_ctx.slider_float("insp_au_vol", "Volume", au_vol, Float32(0.0), Float32(2.0), w=insp_w):
                                au_dirty = True
                                au_vol_dirty = True
                            if studio.ui_ctx.slider_float("insp_au_pch", "Pitch", au_pch, Float32(0.1), Float32(3.0), w=insp_w):
                                au_dirty = True
                                au_pch_dirty = True
                            if studio.ui_ctx.checkbox("insp_au_loop", "Loop", au_loop):
                                au_dirty = True
                            if studio.ui_ctx.checkbox("insp_au_spat", "Spatial 3D", au_spat):
                                au_dirty = True
                            if studio.ui_ctx.checkbox("insp_au_play", "Playing", au_play):
                                au_dirty = True
                            if au_dirty:
                                if (au_vol_dirty or au_pch_dirty) and not studio.ui_ctx.mouse_down_l:
                                    studio.ui_edit_seq += 1
                                var au_ckey = (
                                    _ui_coalesce_key(studio.ui_edit_seq, "insp_au_vol")
                                    if au_vol_dirty
                                    else (_ui_coalesce_key(studio.ui_edit_seq, "insp_au_pch") if au_pch_dirty else UInt64(0))
                                )
                                var before_blob = studio._capture_world_blob()
                                var au_m = studio.app.world.get_ptr_mut[AudioEmitterComponent](sel_e)
                                if au_m:
                                    au_m.value()[].volume = au_vol
                                    au_m.value()[].pitch = au_pch
                                    au_m.value()[].looping = au_loop
                                    au_m.value()[].spatial = au_spat
                                    au_m.value()[].playing = au_play
                                    if au_play and not au_m.value()[].handle.is_valid():
                                        au_m.value()[].auto_play_pending = True
                                _ = studio.commit_ecs_edit(eid, "Edit AudioEmitter", before_blob^, coalesce_key=au_ckey)
                        studio.ui_ctx.tree_pop()

                if cur.has_prefab:
                    if studio.ui_ctx.tree_node("insp_prefab", "Prefab instance", default_open=True):
                        var pf_p = studio.app.world.get_ptr[PrefabInstanceComponent](sel_e)
                        if pf_p:
                            ref pf = pf_p.value()[unsafe_offset=0]
                            studio.ui_ctx.label("Prefab: " + pf.prefab_name)
                            studio.ui_ctx.label("Ref: " + pf.prefab_ref.rel_path, studio.ui_ctx.theme.text_muted)
                            studio.ui_ctx.label("Slot: " + String(pf.node_slot) + " | Overrides: " + String(len(pf.overrides)), studio.ui_ctx.theme.text_muted)
                        studio.ui_ctx.tree_pop()

                var insp_panel_info = studio.dock.find_panel("Inspector")
                if insp_panel_info[0] >= 0:
                    var insp_drop = studio.ui_ctx.accept_drag_target_rect("ASSET_ENTRY", insp_panel_info[3])
                    if insp_drop[0]:
                        var ilow = FlintStudioState._ascii_lower(insp_drop[2])
                        if (
                            ilow.startswith("cc0://")
                            or ilow.endswith(".flmodel")
                            or ilow.endswith(".flrig")
                            or ilow.endswith(".flmat")
                            or ilow.endswith(".flanim")
                            or ilow.endswith(".wav")
                            or ilow.endswith(".qoa")
                            or ilow.endswith(".png")
                            or ilow.endswith(".jpg")
                            or ilow.endswith(".jpeg")
                        ):
                            var insp_tgt = eid if (not ilow.startswith("cc0://") or ilow.startswith("cc0://material/")) else -1
                            _ = studio.activate_asset_entry(insp_drop[2], target_entity_id=insp_tgt, from_drop=True)
                        elif ilow.endswith(".glb"):
                            var rel_glb = studio._project_rel_for_entry(insp_drop[2])
                            var before_blob = studio._capture_world_blob()
                            var mr_m = studio.app.world.get_ptr_mut[MeshRendererComponent](sel_e)
                            if mr_m:
                                mr_m.value()[].mesh_ref = studio._authored_asset_ref(rel_glb, ASSET_KIND_MESH)
                                mr_m.value()[].mesh_id = -1
                            else:
                                _ = studio.app.world.insert[MeshRendererComponent](
                                    sel_e,
                                    MeshRendererComponent(-1, -1, True, True, studio._authored_asset_ref(rel_glb, ASSET_KIND_MESH), AssetRef()),
                                )
                            _ = studio.commit_ecs_edit(eid, "Assign MeshRef", before_blob^)

                # M2 Generic Reflection Inspector (Add Component, POD Schemas, Built-ins & UnknownComponents)
                var ref_wid = studio.ui_ctx.widget_id("insp_reflect_add")
                if studio.ui_ctx.collapsible_card("insp_reflect_add", "Components", ICON_PLUS, True, field_w)[0]:
                    var ref_hdr = studio.ui_ctx.last_item_rect
                    var ref_card = _begin_insp_card_body(studio.ui_ctx, ref_hdr, studio.studio_theme)
                    studio.ui_ctx.id_stack.append(ref_wid)
                    var addable_names = List[String]()
                    var sorted_cidx = studio.registry.sorted_entry_indices()
                    for si in range(len(sorted_cidx)):
                        var cidx = sorted_cidx[si]
                        var cname = studio.registry.entries[cidx].schema_name
                        if _is_internal_structural_component(cname):
                            continue
                        if not studio.registry.has_on_entity(cidx, studio.app.world, sel_e):
                            addable_names.append(cname)
                    if len(addable_names) > 0:
                        studio._insp_add_comp_idx = max(0, min(len(addable_names) - 1, studio._insp_add_comp_idx))
                        _ = studio.ui_ctx.combo_box("insp_add_comp_combo", "Add", studio._insp_add_comp_idx, addable_names, w=ref_card[2], leading_label=True)
                        if studio.ui_ctx.button_v2("insp_add_comp_btn", "Add Component", BTN_SECONDARY, ICON_PLUS, ref_card[2], 24.0):
                            var add_nm = addable_names[studio._insp_add_comp_idx]
                            if studio.add_component_by_name(eid, add_nm, record_undo=True):
                                if eid < len(studio.entities):
                                    cur = studio.entities[eid].copy()
                                sel_e = studio.resolve_entity(eid)
                    else:
                        studio.ui_ctx.label("All registered components attached", studio.ui_ctx.theme.text_muted)

                    # Reflected POD Components (`entry.is_pod == True`)
                    var sorted_pod = studio.registry.sorted_entry_indices()
                    for si in range(len(sorted_pod)):
                        var cidx = sorted_pod[si]
                        if not studio.registry.entries[cidx].is_pod:
                            continue
                        if not studio.registry.has_on_entity(cidx, studio.app.world, sel_e):
                            continue
                        var sidx = studio.registry.entries[cidx].pod_schema_idx
                        if sidx < 0 or sidx >= len(studio.registry.pod_schemas):
                            continue
                        var schema = studio.registry.pod_schemas[sidx].copy()
                        var tid = studio.app.world.find_component_by_hash(schema.component_hash)
                        if tid < 0:
                            continue
                        if studio.ui_ctx.tree_node("insp_pod_" + schema.name, schema.name, default_open=True):
                            if studio.ui_ctx.button("insp_pod_rem_" + schema.name, "Remove " + schema.name, insp_w, 20.0):
                                if studio.remove_component_by_name(eid, schema.name, record_undo=True):
                                    if eid < len(studio.entities):
                                        cur = studio.entities[eid].copy()
                                    sel_e = studio.resolve_entity(eid)
                                studio.ui_ctx.tree_pop()
                                continue
                            var ptr = studio.app.world.get_raw_ptr(sel_e, tid)
                            if ptr == 0 or len(schema.fields) == 0:
                                studio.ui_ctx.label("POD (" + String(schema.byte_size) + " B)", studio.ui_ctx.theme.text_muted)
                            else:
                                for fi in range(len(schema.fields)):
                                    var f = schema.fields[fi].copy()
                                    if f.offset < 0 or f.offset + f.size > schema.byte_size:
                                        continue
                                    var fid = "insp_pod_" + schema.name + "_" + f.name + "_" + String(fi)
                                    if f.kind == POD_FIELD_BOOL and f.size >= 1:
                                        var bv = (_studio_pod_read_u8(ptr, f.offset) != 0) if f.size < 4 else (_studio_pod_read_u32(ptr, f.offset) != 0)
                                        if studio.ui_ctx.checkbox(fid, f.name, bv):
                                            var before_blob = studio._capture_world_blob()
                                            var mptr = studio.app.world.get_raw_ptr_mut(sel_e, tid)
                                            if mptr != 0:
                                                if f.size < 4:
                                                    _studio_pod_write_u8(mptr, f.offset, UInt8(1) if bv else UInt8(0))
                                                else:
                                                    _studio_pod_write_u32(mptr, f.offset, UInt32(1) if bv else UInt32(0))
                                            _ = studio.commit_ecs_edit(eid, "Edit " + schema.name + "." + f.name, before_blob^)
                                            ptr = studio.app.world.get_raw_ptr(sel_e, tid)
                                    elif f.kind == POD_FIELD_INT and (f.size == 4 or f.size == 8):
                                        var iv = Int64(_studio_pod_read_i32(ptr, f.offset)) if f.size == 4 else _studio_pod_read_i64(ptr, f.offset)
                                        var int_changed = False
                                        var next_iv = iv
                                        studio.ui_ctx.label(f.name, studio.ui_ctx.theme.text_muted)
                                        studio.ui_ctx.begin_box(fid + "_row", FlexStyle.row(gap=4.0, pad=0.0))
                                        var txt_id = fid + "_txt"
                                        var txt_wid = studio.ui_ctx.widget_id(txt_id)
                                        if studio._int_edit_wid == txt_wid and (studio.ui_ctx.focused_id != txt_wid or studio._int_edit_entity_id != eid):
                                            studio._int_edit_wid = UInt64(0)
                                            studio._int_edit_entity_id = -1
                                            studio._int_edit_buf = ""
                                        var int_s = (
                                            studio._int_edit_buf
                                            if (studio._int_edit_wid == txt_wid and studio._int_edit_entity_id == eid and studio.ui_ctx.focused_id == txt_wid)
                                            else String(iv)
                                        )
                                        if studio.ui_ctx.button(fid + "_dec", "-", 24.0, 22.0):
                                            next_iv = iv - Int64(1)
                                            int_changed = True
                                            studio._int_edit_wid = UInt64(0)
                                            studio._int_edit_entity_id = -1
                                            studio._int_edit_buf = ""
                                        var txt_w = max(Float32(64.0), insp_w - Float32(60.0))
                                        if studio.ui_ctx.text_input(txt_id, int_s, txt_w, f.name):
                                            var parsed_i = _parse_signed_int64(int_s)
                                            if parsed_i[0]:
                                                next_iv = parsed_i[1]
                                                int_changed = True
                                                studio._int_edit_wid = txt_wid
                                                studio._int_edit_entity_id = eid
                                                studio._int_edit_buf = int_s
                                            else:
                                                var trimmed = String(int_s.strip())
                                                if trimmed == "" or trimmed == "-" or trimmed == "+":
                                                    studio._int_edit_wid = txt_wid
                                                    studio._int_edit_entity_id = eid
                                                    studio._int_edit_buf = int_s
                                        if studio.ui_ctx.button(fid + "_inc", "+", 24.0, 22.0):
                                            next_iv = iv + Int64(1)
                                            int_changed = True
                                            studio._int_edit_wid = UInt64(0)
                                            studio._int_edit_entity_id = -1
                                            studio._int_edit_buf = ""
                                        studio.ui_ctx.end_box()
                                        if int_changed:
                                            if f.max_val > f.min_val:
                                                next_iv = max(Int64(f.min_val), min(Int64(f.max_val), next_iv))
                                            if f.size == 4:
                                                next_iv = max(Int64(-2147483648), min(Int64(2147483647), next_iv))
                                            var before_blob = studio._capture_world_blob()
                                            var mptr = studio.app.world.get_raw_ptr_mut(sel_e, tid)
                                            if mptr != 0:
                                                if f.size == 4:
                                                    _studio_pod_write_i32(mptr, f.offset, Int32(next_iv))
                                                else:
                                                    _studio_pod_write_i64(mptr, f.offset, next_iv)
                                            _ = studio.commit_ecs_edit(eid, "Edit " + schema.name + "." + f.name, before_blob^)
                                            ptr = studio.app.world.get_raw_ptr(sel_e, tid)
                                    elif f.kind == POD_FIELD_F32 and f.size >= 4:
                                        var fv = _studio_pod_read_f32(ptr, f.offset)
                                        var lo_f = f.min_val if f.max_val > f.min_val else Float32(-1.0e6)
                                        var hi_f = f.max_val if f.max_val > f.min_val else Float32(1.0e6)
                                        var sp_f = f.step if f.step > Float32(0.0) else Float32(0.05)
                                        if studio.ui_ctx.drag_float(fid, f.name, fv, speed=sp_f, min_val=lo_f, max_val=hi_f, w=insp_w):
                                            studio.begin_edit_interaction()
                                            var before_blob = studio._capture_world_blob()
                                            var mptr = studio.app.world.get_raw_ptr_mut(sel_e, tid)
                                            if mptr != 0:
                                                _studio_pod_write_f32(mptr, f.offset, fv)
                                            _ = studio.commit_ecs_edit(eid, "Edit " + schema.name + "." + f.name, before_blob^, coalesce_key=_ui_coalesce_key(studio.ui_edit_seq, fid))
                                            ptr = studio.app.world.get_raw_ptr(sel_e, tid)
                                    elif f.kind == POD_FIELD_VEC3 and f.size >= 12:
                                        var vv = Vec3(
                                            _studio_pod_read_f32(ptr, f.offset),
                                            _studio_pod_read_f32(ptr, f.offset + 4),
                                            _studio_pod_read_f32(ptr, f.offset + 8),
                                        )
                                        var lo_v = f.min_val if f.max_val > f.min_val else Float32(-1.0e6)
                                        var hi_v = f.max_val if f.max_val > f.min_val else Float32(1.0e6)
                                        var sp_v = f.step if f.step > Float32(0.0) else Float32(0.05)
                                        if studio.ui_ctx.drag_float3(fid, f.name, vv, speed=sp_v, min_val=lo_v, max_val=hi_v, w=insp_w):
                                            studio.begin_edit_interaction()
                                            var before_blob = studio._capture_world_blob()
                                            var mptr = studio.app.world.get_raw_ptr_mut(sel_e, tid)
                                            if mptr != 0:
                                                _studio_pod_write_f32(mptr, f.offset, vv.x)
                                                _studio_pod_write_f32(mptr, f.offset + 4, vv.y)
                                                _studio_pod_write_f32(mptr, f.offset + 8, vv.z)
                                            _ = studio.commit_ecs_edit(eid, "Edit " + schema.name + "." + f.name, before_blob^, coalesce_key=_ui_coalesce_key(studio.ui_edit_seq, fid))
                                            ptr = studio.app.world.get_raw_ptr(sel_e, tid)
                                    elif f.kind == POD_FIELD_COLOR_RGB and f.size >= 12:
                                        var cv = Vec3(
                                            _studio_pod_read_f32(ptr, f.offset),
                                            _studio_pod_read_f32(ptr, f.offset + 4),
                                            _studio_pod_read_f32(ptr, f.offset + 8),
                                        )
                                        var lo_c = f.min_val if f.max_val > f.min_val else Float32(0.0)
                                        var hi_c = f.max_val if f.max_val > f.min_val else Float32(1.0)
                                        if studio.ui_ctx.color_edit3(fid, f.name, cv, min_val=lo_c, max_val=hi_c, w=insp_w):
                                            studio.begin_edit_interaction()
                                            var before_blob = studio._capture_world_blob()
                                            var mptr = studio.app.world.get_raw_ptr_mut(sel_e, tid)
                                            if mptr != 0:
                                                _studio_pod_write_f32(mptr, f.offset, cv.x)
                                                _studio_pod_write_f32(mptr, f.offset + 4, cv.y)
                                                _studio_pod_write_f32(mptr, f.offset + 8, cv.z)
                                            _ = studio.commit_ecs_edit(eid, "Edit " + schema.name + "." + f.name, before_blob^, coalesce_key=_ui_coalesce_key(studio.ui_edit_seq, fid))
                                            ptr = studio.app.world.get_raw_ptr(sel_e, tid)
                                    elif f.kind == POD_FIELD_QUAT and f.size >= 16:
                                        var qv = Quat(
                                            _studio_pod_read_f32(ptr, f.offset),
                                            _studio_pod_read_f32(ptr, f.offset + 4),
                                            _studio_pod_read_f32(ptr, f.offset + 8),
                                            _studio_pod_read_f32(ptr, f.offset + 12),
                                        )
                                        var edeg = _quat_to_euler_deg(qv)
                                        if studio.ui_ctx.drag_float3(fid, f.name, edeg, speed=0.5, min_val=-360.0, max_val=360.0, w=insp_w):
                                            studio.begin_edit_interaction()
                                            var nq = _euler_deg_to_quat(edeg)
                                            var before_blob = studio._capture_world_blob()
                                            var mptr = studio.app.world.get_raw_ptr_mut(sel_e, tid)
                                            if mptr != 0:
                                                _studio_pod_write_f32(mptr, f.offset, nq.x)
                                                _studio_pod_write_f32(mptr, f.offset + 4, nq.y)
                                                _studio_pod_write_f32(mptr, f.offset + 8, nq.z)
                                                _studio_pod_write_f32(mptr, f.offset + 12, nq.w)
                                            _ = studio.commit_ecs_edit(eid, "Edit " + schema.name + "." + f.name, before_blob^, coalesce_key=_ui_coalesce_key(studio.ui_edit_seq, fid))
                                            ptr = studio.app.world.get_raw_ptr(sel_e, tid)
                                    elif f.kind == POD_FIELD_STRING:
                                        studio.ui_ctx.label(f.name + ": (string)", studio.ui_ctx.theme.text_muted)
                            studio.ui_ctx.tree_pop()

                    # Reflected Built-in & AI Components
                    var sorted_bi = studio.registry.sorted_entry_indices()
                    for si in range(len(sorted_bi)):
                        var cidx = sorted_bi[si]
                        if studio.registry.entries[cidx].is_pod:
                            continue
                        var cname = studio.registry.entries[cidx].schema_name
                        if _is_internal_structural_component(cname):
                            continue
                        if not studio.registry.has_on_entity(cidx, studio.app.world, sel_e):
                            continue
                        var is_refl_open = (
                            cname == "BehaviorTreeComponent"
                            or cname == "PointLightComponent"
                            or cname == "SpotLightComponent"
                            or cname == "CameraComponent"
                            or cname == "EnvironmentComponent"
                        )
                        if studio.ui_ctx.tree_node("insp_comp_" + cname, cname, default_open=is_refl_open):
                            if cname != "LocalTransform":
                                if studio.ui_ctx.button("insp_comp_rem_" + cname, "Remove " + cname, insp_w, 20.0):
                                    if studio.remove_component_by_name(eid, cname, record_undo=True):
                                        if eid < len(studio.entities):
                                            cur = studio.entities[eid].copy()
                                        sel_e = studio.resolve_entity(eid)
                                    studio.ui_ctx.tree_pop()
                                    continue

                            if cname == "BehaviorTreeComponent":
                                var bt_p = studio.app.world.get_ptr[BehaviorTreeComponent](sel_e)
                                if bt_p:
                                    ref bt = bt_p.value()[unsafe_offset=0]
                                    var bt_en = bt.enabled
                                    var bt_iv = bt.tick_interval_sec
                                    var bt_ref_s = bt.tree_ref.rel_path
                                    var bt_bb_vals = List[Float32](capacity=len(bt.blackboard.floats))
                                    var bt_bb_names = List[String](capacity=len(bt.blackboard.names))
                                    for bbi in range(len(bt.blackboard.names)):
                                        bt_bb_names.append(bt.blackboard.names[bbi])
                                        bt_bb_vals.append(bt.blackboard.floats[bbi] if bbi < len(bt.blackboard.floats) else Float32(0.0))
                                    var bt_nodes_n = len(bt.tree.nodes)
                                    var bt_scorers_n = len(bt.tree.utility_scorers)
                                    var bt_dirty = False
                                    var bt_tree_loaded = False
                                    var bt_new_tree = bt.tree.copy()

                                    studio.ui_ctx.label(
                                        "Nodes: " + String(bt_nodes_n) + " | BB: " + String(len(bt_bb_names)) + " | Scorers: " + String(bt_scorers_n),
                                        studio.ui_ctx.theme.text_muted,
                                    )
                                    if studio.ui_ctx.checkbox("insp_bt_en", "Enabled", bt_en):
                                        bt_dirty = True
                                    if studio.ui_ctx.drag_float("insp_bt_iv", "Tick Interval s", bt_iv, speed=0.01, min_val=0.0, max_val=60.0, w=insp_w):
                                        bt_dirty = True
                                    if studio.ui_ctx.text_input("insp_bt_ref", bt_ref_s, insp_w, "BehaviorTree JSON path"):
                                        bt_dirty = True
                                    var bt_drop = studio.ui_ctx.accept_drag_target("ASSET_ENTRY")
                                    if bt_drop[0] and FlintStudioState._ascii_lower(bt_drop[2]).endswith(".json"):
                                        var rel_bt = studio._project_rel_for_entry(bt_drop[2])
                                        var disk_bt = studio._resolve_asset_disk_path(rel_bt)
                                        var raw_bt = read_bytes(disk_bt)
                                        if len(raw_bt) > 0 and bt_new_tree.load_json(String(unsafe_from_utf8=raw_bt)):
                                            bt_ref_s = rel_bt
                                            bt_tree_loaded = True
                                            bt_dirty = True
                                    var bb_dirty_idx = -1
                                    for bbi in range(len(bt_bb_names)):
                                        var bv = bt_bb_vals[bbi]
                                        if studio.ui_ctx.drag_float("insp_bt_bb_" + String(bbi), bt_bb_names[bbi], bv, speed=0.05, w=insp_w):
                                            bt_bb_vals[bbi] = bv
                                            bb_dirty_idx = bbi
                                            bt_dirty = True
                                    if bt_dirty:
                                        studio.begin_edit_interaction()
                                        var before_blob = studio._capture_world_blob()
                                        var bt_m = studio.app.world.get_ptr_mut[BehaviorTreeComponent](sel_e)
                                        if bt_m:
                                            bt_m.value()[].enabled = bt_en
                                            bt_m.value()[].tick_interval_sec = bt_iv
                                            bt_m.value()[].tree_ref = studio._authored_asset_ref(bt_ref_s, ASSET_KIND_RAW) if bt_ref_s.byte_length() > 0 else AssetRef()
                                            if bt_tree_loaded:
                                                bt_m.value()[].tree = bt_new_tree.copy()
                                                bt_m.value()[].state = BtExecutionState()
                                            if bb_dirty_idx >= 0 and bb_dirty_idx < len(bt_m.value()[].blackboard.floats):
                                                bt_m.value()[].blackboard.floats[bb_dirty_idx] = bt_bb_vals[bb_dirty_idx]
                                        _ = studio.commit_ecs_edit(eid, "Edit BehaviorTree", before_blob^, coalesce_key=_ui_coalesce_key(studio.ui_edit_seq, "insp_comp_BehaviorTree"))
                            elif cname == "PointLightComponent":
                                var pl_p = studio.app.world.get_ptr[PointLightComponent](sel_e)
                                if pl_p:
                                    ref pl = pl_p.value()[unsafe_offset=0]
                                    var pl_rad = pl.radiance
                                    var pl_rng = pl.radius
                                    var pl_en = pl.enabled
                                    var pl_dirty = False
                                    if studio.ui_ctx.checkbox("insp_pl_en", "Enabled", pl_en):
                                        pl_dirty = True
                                    if studio.ui_ctx.drag_float3("insp_pl_rad", "Radiance", pl_rad, speed=0.1, min_val=0.0, max_val=500.0, w=insp_w):
                                        pl_dirty = True
                                    if studio.ui_ctx.drag_float("insp_pl_rng", "Radius", pl_rng, speed=0.1, min_val=0.1, max_val=500.0, w=insp_w):
                                        pl_dirty = True
                                    if pl_dirty:
                                        studio.begin_edit_interaction()
                                        var before_blob = studio._capture_world_blob()
                                        var pl_m = studio.app.world.get_ptr_mut[PointLightComponent](sel_e)
                                        if pl_m:
                                            pl_m.value()[unsafe_offset=0].enabled = pl_en
                                            pl_m.value()[unsafe_offset=0].radiance = pl_rad
                                            pl_m.value()[unsafe_offset=0].radius = pl_rng
                                        _ = studio.commit_ecs_edit(eid, "Edit PointLight", before_blob^, coalesce_key=_ui_coalesce_key(studio.ui_edit_seq, "insp_comp_PointLight"))
                            elif cname == "SpotLightComponent":
                                var sl_p = studio.app.world.get_ptr[SpotLightComponent](sel_e)
                                if sl_p:
                                    ref sl = sl_p.value()[unsafe_offset=0]
                                    var sl_rad = sl.radiance
                                    var sl_rng = sl.range
                                    var sl_in = sl.inner_deg
                                    var sl_out = sl.outer_deg
                                    var sl_dir = sl.direction
                                    var sl_en = sl.enabled
                                    var sl_dirty = False
                                    if studio.ui_ctx.checkbox("insp_sl_en", "Enabled", sl_en):
                                        sl_dirty = True
                                    if studio.ui_ctx.drag_float3("insp_sl_rad", "Radiance", sl_rad, speed=0.1, min_val=0.0, max_val=500.0, w=insp_w):
                                        sl_dirty = True
                                    if studio.ui_ctx.drag_float("insp_sl_rng", "Range", sl_rng, speed=0.1, min_val=0.1, max_val=500.0, w=insp_w):
                                        sl_dirty = True
                                    if studio.ui_ctx.drag_float("insp_sl_in", "Inner Deg", sl_in, speed=0.25, min_val=1.0, max_val=89.0, w=insp_w):
                                        sl_dirty = True
                                    if studio.ui_ctx.drag_float("insp_sl_out", "Outer Deg", sl_out, speed=0.25, min_val=1.0, max_val=89.0, w=insp_w):
                                        sl_dirty = True
                                    if studio.ui_ctx.drag_float3("insp_sl_dir", "Direction", sl_dir, speed=0.02, min_val=-1.0, max_val=1.0, w=insp_w):
                                        sl_dirty = True
                                    if sl_dirty:
                                        studio.begin_edit_interaction()
                                        var before_blob = studio._capture_world_blob()
                                        var sl_m = studio.app.world.get_ptr_mut[SpotLightComponent](sel_e)
                                        if sl_m:
                                            sl_m.value()[unsafe_offset=0].enabled = sl_en
                                            sl_m.value()[unsafe_offset=0].radiance = sl_rad
                                            sl_m.value()[unsafe_offset=0].range = sl_rng
                                            sl_m.value()[unsafe_offset=0].inner_deg = sl_in
                                            sl_m.value()[unsafe_offset=0].outer_deg = max(sl_in, sl_out)
                                            sl_m.value()[unsafe_offset=0].direction = sl_dir
                                        _ = studio.commit_ecs_edit(eid, "Edit SpotLight", before_blob^, coalesce_key=_ui_coalesce_key(studio.ui_edit_seq, "insp_comp_SpotLight"))
                            elif cname == "CameraComponent":
                                var cm_p = studio.app.world.get_ptr[CameraComponent](sel_e)
                                if cm_p:
                                    ref cm = cm_p.value()[unsafe_offset=0]
                                    var cm_act = cm.active
                                    var cm_fov = cm.fov_y_deg
                                    var cm_near = cm.near_z
                                    var cm_far = cm.far_z
                                    var cm_exp = cm.exposure
                                    var cm_dirty = False
                                    if studio.ui_ctx.checkbox("insp_cm_act", "Active", cm_act):
                                        cm_dirty = True
                                    if studio.ui_ctx.drag_float("insp_cm_fov", "FOV Deg", cm_fov, speed=0.25, min_val=15.0, max_val=140.0, w=insp_w):
                                        cm_dirty = True
                                    if studio.ui_ctx.drag_float("insp_cm_near", "Near Z", cm_near, speed=0.01, min_val=0.01, max_val=100.0, w=insp_w):
                                        cm_dirty = True
                                    if studio.ui_ctx.drag_float("insp_cm_far", "Far Z", cm_far, speed=1.0, min_val=1.0, max_val=10000.0, w=insp_w):
                                        cm_dirty = True
                                    if studio.ui_ctx.drag_float("insp_cm_exp", "Exposure", cm_exp, speed=0.02, min_val=0.05, max_val=20.0, w=insp_w):
                                        cm_dirty = True
                                    if cm_dirty:
                                        studio.begin_edit_interaction()
                                        var before_blob = studio._capture_world_blob()
                                        var cm_m = studio.app.world.get_ptr_mut[CameraComponent](sel_e)
                                        if cm_m:
                                            cm_m.value()[unsafe_offset=0].active = cm_act
                                            cm_m.value()[unsafe_offset=0].fov_y_deg = cm_fov
                                            cm_m.value()[unsafe_offset=0].near_z = cm_near
                                            cm_m.value()[unsafe_offset=0].far_z = max(cm_near + Float32(0.1), cm_far)
                                            cm_m.value()[unsafe_offset=0].exposure = cm_exp
                                        _ = studio.commit_ecs_edit(eid, "Edit Camera", before_blob^, coalesce_key=_ui_coalesce_key(studio.ui_edit_seq, "insp_comp_Camera"))
                            elif cname == "EnvironmentComponent":
                                var ev_p = studio.app.world.get_ptr[EnvironmentComponent](sel_e)
                                if ev_p:
                                    ref ev = ev_p.value()[unsafe_offset=0]
                                    var ev_en = ev.enabled
                                    var ev_dir = ev.sun_dir
                                    var ev_rad = ev.sun_radiance
                                    var ev_exp = ev.exposure
                                    var ev_ibl = ev.ibl_intensity
                                    var ev_turb = ev.turbidity
                                    var ev_dirty = False
                                    if studio.ui_ctx.checkbox("insp_env_en", "Enabled", ev_en):
                                        ev_dirty = True
                                    if studio.ui_ctx.drag_float3("insp_env_dir", "Sun Dir", ev_dir, speed=0.02, min_val=-1.0, max_val=1.0, w=insp_w):
                                        ev_dirty = True
                                    if studio.ui_ctx.drag_float3("insp_env_rad", "Sun Rad", ev_rad, speed=0.1, min_val=0.0, max_val=100.0, w=insp_w):
                                        ev_dirty = True
                                    if studio.ui_ctx.drag_float("insp_env_exp", "Exposure", ev_exp, speed=0.02, min_val=0.05, max_val=20.0, w=insp_w):
                                        ev_dirty = True
                                    if studio.ui_ctx.drag_float("insp_env_ibl", "IBL", ev_ibl, speed=0.02, min_val=0.0, max_val=20.0, w=insp_w):
                                        ev_dirty = True
                                    if studio.ui_ctx.drag_float("insp_env_turb", "Turbidity", ev_turb, speed=0.05, min_val=1.0, max_val=20.0, w=insp_w):
                                        ev_dirty = True
                                    if ev_dirty:
                                        studio.begin_edit_interaction()
                                        var before_blob = studio._capture_world_blob()
                                        var ev_m = studio.app.world.get_ptr_mut[EnvironmentComponent](sel_e)
                                        if ev_m:
                                            ev_m.value()[unsafe_offset=0].enabled = ev_en
                                            ev_m.value()[unsafe_offset=0].sun_dir = ev_dir
                                            ev_m.value()[unsafe_offset=0].sun_radiance = ev_rad
                                            ev_m.value()[unsafe_offset=0].exposure = ev_exp
                                            ev_m.value()[unsafe_offset=0].ibl_intensity = ev_ibl
                                            ev_m.value()[unsafe_offset=0].turbidity = ev_turb
                                        _ = studio.commit_ecs_edit(eid, "Edit Environment", before_blob^, coalesce_key=_ui_coalesce_key(studio.ui_edit_seq, "insp_comp_Environment"))
                            else:
                                var comp_json = String()
                                _ = studio.registry.write_entity_json(cidx, studio.app.world, sel_e, comp_json)
                                var summary = comp_json
                                if summary.byte_length() > 80:
                                    summary = String(summary[byte=0:77]) + "..."
                                studio.ui_ctx.label(summary, studio.ui_ctx.theme.text_muted)
                            studio.ui_ctx.tree_pop()

                    var unk_p = studio.app.world.get_ptr[UnknownComponentsComponent](sel_e)
                    if unk_p and (
                        len(unk_p.value()[unsafe_offset=0].json_names) > 0
                        or len(unk_p.value()[unsafe_offset=0].bin_fourccs) > 0
                    ):
                        ref unk = unk_p.value()[unsafe_offset=0]
                        if studio.ui_ctx.tree_node("insp_unk", "Unrecognized components", default_open=True):
                            studio.ui_ctx.label(
                                "Preserved: " + String(len(unk.json_names)) + " JSON, " + String(len(unk.bin_fourccs)) + " Bin",
                                studio.ui_ctx.theme.text_muted,
                            )
                            for ui_i in range(len(unk.json_names)):
                                studio.ui_ctx.label("JSON: " + unk.json_names[ui_i], studio.ui_ctx.theme.text_muted)
                            for bi_i in range(len(unk.bin_fourccs)):
                                var blen = len(unk.bin_payloads[bi_i]) if bi_i < len(unk.bin_payloads) else 0
                                studio.ui_ctx.label(
                                    "Bin FourCC " + String(unk.bin_fourccs[bi_i]) + " (" + String(blen) + " B)",
                                    studio.ui_ctx.theme.text_muted,
                                )
                            studio.ui_ctx.tree_pop()

                    _ = studio.ui_ctx.id_stack.pop()
                    _end_insp_card_body(studio.ui_ctx, ref_card[0], ref_card[1], Float32(6.0))
                else:
                    studio.ui_ctx.box_stack[len(studio.ui_ctx.box_stack) - 1].cursor_y += Float32(4.0)

            studio.ui_ctx.begin_box("ent_actions_row", FlexStyle.row(gap=6.0, pad=0.0))
            var act_w = max(Float32(64.0), (field_w - Float32(6.0)) * Float32(0.5))
            if studio.ui_ctx.button_v2("btn_dup_ent", "Duplicate", BTN_SECONDARY, -1, act_w, 24.0):
                _ = studio.duplicate_entity(eid, record_undo=True)
            if studio.ui_ctx.button_v2("btn_del_ent", "Delete", BTN_DANGER, -1, act_w, 24.0):
                _ = studio.despawn_entity(eid, record_undo=True)
            studio.ui_ctx.end_box()
        else:
            var emp_top_i = len(studio.ui_ctx.box_stack) - 1
            var emp_x = studio.ui_ctx.box_stack[emp_top_i].cursor_x
            var emp_y = studio.ui_ctx.box_stack[emp_top_i].cursor_y + Float32(8.0)
            var emp_h = Float32(142.0)
            studio.ui_ctx.draw_list.add_card_surface(
                emp_x, emp_y, field_w, emp_h,
                studio.studio_theme.l2_card, studio.studio_theme.border_subtle,
                RADIUS_MD, Float32(1.0), True, False,
            )
            var badge_sz = Float32(34.0)
            var bx = emp_x + (field_w - badge_sz) * Float32(0.5)
            var by = emp_y + Float32(16.0)
            studio.ui_ctx.draw_list.add_rect_styled(
                bx, by, badge_sz, badge_sz,
                studio.studio_theme.accent_soft,
                rgba8_with_alpha(studio.studio_theme.accent_primary, 100),
                RADIUS_MD, Float32(1.0), Float32(1.0), UI_FLAG_BORDER | UI_FLAG_TOP_BEVEL,
            )
            draw_studio_icon(studio.ui_ctx.draw_list, ICON_CUBE, bx + Float32(8.0), by + Float32(8.0), Float32(18.0), studio.studio_theme.accent_primary, Float32(1.5))
            studio.ui_ctx.draw_text_in_rect(
                RectF(emp_x + Float32(8.0), by + badge_sz + Float32(8.0), max(Float32(20.0), field_w - Float32(16.0)), Float32(18.0)),
                "No Entity Selected", studio.studio_theme.font_title, studio.studio_theme.text_primary, UI_ALIGN_CENTER, UI_FONT_BOLD, truncate=True,
            )
            studio.ui_ctx.draw_text_in_rect(
                RectF(emp_x + Float32(8.0), by + badge_sz + Float32(26.0), max(Float32(20.0), field_w - Float32(16.0)), Float32(16.0)),
                "Pick in Viewport or press Ctrl+K", studio.studio_theme.font_caption, studio.studio_theme.text_muted, UI_ALIGN_CENTER, UI_FONT_REGULAR, truncate=True,
            )
            var cta_w = min(Float32(142.0), max(Float32(72.0), field_w - Float32(28.0)))
            studio.ui_ctx.box_stack[emp_top_i].cursor_x = emp_x + (field_w - cta_w) * Float32(0.5)
            studio.ui_ctx.box_stack[emp_top_i].cursor_y = emp_y + emp_h - Float32(36.0)
            if studio.ui_ctx.button_v2("insp_create_entity", "Create entity", BTN_PRIMARY, ICON_PLUS, cta_w, 26.0):
                studio.open_command_palette(PALETTE_SPAWN)
            studio.ui_ctx.box_stack[emp_top_i].cursor_x = emp_x
            studio.ui_ctx.box_stack[emp_top_i].cursor_y = emp_y + emp_h + Float32(8.0)
        studio.ui_ctx.end_scroll_view()
        studio.ui_ctx.end_dock_panel()

    if studio.ui_ctx.begin_dock_panel(studio.dock, "Agents"):
        var ag_info = studio.dock.find_panel("Agents")
        var ag_r = ag_info[3]
        var dir_summary = String("")
        var dir_labels = List[String]()
        var dir_statuses = List[Int]()
        var dir_active = -1
        var dir_halted = False
        var has_s2_state = False
        var d_ui_opt = studio.app.resources.get_ptr[DirectorGraph]()
        if d_ui_opt:
            ref dg = d_ui_opt.value()[unsafe_offset=0]
            dir_summary = dg.workflow_name
            dir_active = dg.active_running_stage()
            dir_halted = dg.halted
            for si in range(len(dg.nodes)):
                dir_labels.append(dg.nodes[si].name)
                dir_statuses.append(dg.nodes[si].status)
            has_s2_state = True
        var c_gate = -1
        var c_health = Float32(1.0)
        var c_flip = Float32(0.0)
        var c_evals = 0
        var c_rem = String("")
        var c_ui_opt = studio.app.resources.get_ptr[AgentCritic]()
        if c_ui_opt:
            ref cr = c_ui_opt.value()[unsafe_offset=0]
            c_evals = cr.total_evaluations
            if c_evals > 0:
                c_gate = cr.last_verdict.worst_status()
                c_health = Float32(cr.last_verdict.health_score)
                c_flip = Float32(cr.last_verdict.flip_mean)
                if len(cr.last_verdict.remediation) > 0:
                    c_rem = cr.last_verdict.remediation[0]
            has_s2_state = True
        var m_dec = 0
        var m_mat = 0
        var m_reg = 0
        var m_latest = String("")
        var m_ui_opt = studio.app.resources.get_ptr[AgentMemoryStore]()
        if m_ui_opt:
            ref ms = m_ui_opt.value()[unsafe_offset=0]
            m_dec = len(ms.decisions)
            m_mat = len(ms.materials)
            m_reg = len(ms.regressions)
            if m_dec > 0:
                m_latest = ms.decisions[m_dec - 1].key + "=" + ms.decisions[m_dec - 1].value
            has_s2_state = True

        var ag_acts = studio.agent_panel.render_and_update(
            studio.ui_ctx.draw_list,
            studio.agent_bus,
            studio.studio_theme,
            font_slot,
            studio.ui_ctx.font,
            ag_r.x,
            ag_r.y,
            ag_r.w,
            ag_r.h,
            scaled_input,
            dt,
            studio.ui_time_sec,
            bold_font_slot=studio.ui_ctx.font_bold_slot,
            bold_font=studio.ui_ctx.font_bold,
            mono_font_slot=studio.ui_ctx.font_mono_slot,
            mono_font=studio.ui_ctx.font_mono,
            queued_prompts=studio.agent_runtime.followup_texts,
            untrusted_command=studio.agent_runtime.pending_untrusted_command,
            untrusted_label=studio.agent_runtime.pending_untrusted_label,
            show_studio2_strip=(studio.anim_mode != UI_ANIM_INSTANT or has_s2_state),
            director_summary=dir_summary,
            director_stage_labels=dir_labels,
            director_stage_statuses=dir_statuses,
            director_active_stage=dir_active,
            director_halted=dir_halted,
            critic_gate_status=c_gate,
            critic_health_score=c_health,
            critic_flip_mean=c_flip,
            critic_evals=c_evals,
            critic_remediation=c_rem,
            memory_decisions_count=m_dec,
            memory_materials_count=m_mat,
            memory_regressions_count=m_reg,
            memory_latest_rule=m_latest,
        )
        if studio.agent_panel.hovered_entity_id >= 0 and studio.is_alive_id(studio.agent_panel.hovered_entity_id):
            var hid = studio.agent_panel.hovered_entity_id
            studio.agent_bus.set_hovered_entity(
                hid,
                studio.entities[hid].translation,
                studio.entities[hid].collider_half_extents,
            )
        else:
            studio.agent_bus.clear_hovered_entity()
        for ai in range(len(ag_acts)):
            if ag_acts[ai].kind == PANEL_ACT_TOGGLE_AB_WIPE:
                var fk_t = studio.app.resources.get_ptr_mut[FlookDrawerState]()
                if fk_t:
                    ref fk_s = fk_t.value()[unsafe_offset=0]
                    fk_s.wipe_enabled = not fk_s.wipe_enabled
                    studio.push_toast(
                        "Lookdev A/B Wipe Curtain enabled" if fk_s.wipe_enabled else "Lookdev A/B Wipe Curtain disabled",
                        0,
                        1.8,
                    )
                _ = WorkspacePresetManager.ensure_panel_visible(studio.dock, PANEL_FLOOK_DRAWER)
            else:
                studio.apply_agent_panel_action(ag_acts[ai])
        studio.ui_ctx.end_dock_panel()

    if studio.ui_ctx.begin_dock_panel(studio.dock, PANEL_RIG):
        draw_rig_panel(studio, rig_tab_info[3], dt)
        studio.ui_ctx.end_dock_panel()

    if studio.ui_ctx.begin_dock_panel(studio.dock, PANEL_MOCAP):
        studio.ensure_mocap_initialized()
        var mc_info = studio.dock.find_panel(PANEL_MOCAP)
        var mc_res = draw_mocap_panel(
            studio.ui_ctx,
            studio.mocap,
            mc_info[3],
            studio.studio_theme,
        )
        if mc_res.run_capture_clicked:
            studio._trigger_mocap_capture()
        if mc_res.load_demo_clicked:
            studio.mocap.load_demo_take()
            studio.push_toast("Loaded 90f SOMA-77 RGBMocap demo take", 0, 2.5)
        if mc_res.apply_to_scene_clicked:
            _ = studio._apply_mocap_to_selected_entity()
        if mc_res.export_bvh_clicked:
            _ = studio._export_mocap_take(False)
        if mc_res.export_glb_clicked:
            _ = studio._export_mocap_take(True)
        studio.ui_ctx.end_dock_panel()

    _ = studio.poll_code_build()
    _ = studio.code_drawer.poll_disk_changes()
    if studio.project_root.byte_length() > 0:
        _ = studio.code_drawer.ensure_lsp_started(studio.project_root)
    if studio.ui_ctx.begin_dock_panel(studio.dock, "CodeDrawer"):
        var cd_info = studio.dock.find_panel("CodeDrawer")
        var cd_r = cd_info[3]
        var term_h = Float32(0.0)
        if studio.source_editor.docked_mode and cd_r.h >= Float32(180.0):
            term_h = max(Float32(96.0), cd_r.h * Float32(0.36))
        var code_h = max(Float32(64.0), cd_r.h - term_h)
        # Explicit click-to-focus between CodeDrawer and docked PTY terminal (never steals focus from other panels)
        if scaled_input.mouse_pressed(0) and not studio.ui_ctx._blocked_by_modal():
            var tmx = scaled_input.last_mouse_x
            var tmy = scaled_input.last_mouse_y
            var in_term = (
                term_h > Float32(0.0)
                and tmx >= cd_r.x
                and tmx <= cd_r.x + cd_r.w
                and tmy >= cd_r.y + code_h
                and tmy <= cd_r.y + cd_r.h
            )
            if in_term:
                studio.source_editor.terminal_focused = True
                studio.code_drawer.has_keyboard_focus = False
            else:
                studio.source_editor.terminal_focused = False
        if studio.ui_ctx.clipboard_text.byte_length() > 0:
            studio.code_drawer.clipboard_text = studio.ui_ctx.clipboard_text
        var cd_act = studio.code_drawer.draw_and_handle(
            studio.ui_ctx.draw_list,
            font_slot,
            studio.ui_ctx.font,
            studio.studio_theme,
            cd_r.x,
            cd_r.y,
            cd_r.w,
            code_h,
            scaled_input,
            studio.ui_time_sec,
            mono_font_slot=studio.ui_ctx.font_mono_slot,
            mono_font=studio.ui_ctx.font_mono,
        )
        if studio.code_drawer.has_keyboard_focus:
            studio.source_editor.terminal_focused = False
        if studio.code_drawer.clipboard_dirty:
            studio.ui_ctx.clipboard_out = studio.code_drawer.clipboard_text
            studio.ui_ctx.clipboard_out_dirty = True
            studio.code_drawer.clipboard_dirty = False
        if term_h > Float32(0.0):
            var ty = cd_r.y + code_h
            var tcols = ide_terminal_cols(cd_r.w)
            var trows = max(4, Int((term_h - Float32(26.0)) / Float32(16.0)))
            var t_focused = studio.source_editor.terminal_focused
            _ = studio.source_editor.tick_docked(scaled_input, tcols, trows, t_focused)
            if studio.ui_ctx.font_mono.valid:
                studio.source_editor.draw_docked_ui(
                    studio.ui_ctx.draw_list, studio.ui_ctx.font_mono_slot, studio.ui_ctx.font_mono, cd_r.x, ty, cd_r.w, term_h, t_focused
                )
            else:
                studio.source_editor.draw_docked_ui(
                    studio.ui_ctx.draw_list, font_slot, studio.ui_ctx.font, cd_r.x, ty, cd_r.w, term_h, t_focused
                )
        else:
            studio.source_editor.terminal_focused = False
        if cd_act.kind == CODE_ACT_CLOSE_TAB:
            studio.code_drawer.close_tab(cd_act.tab_index)
        elif cd_act.kind == CODE_ACT_BUILD_HOT_RELOAD:
            _ = studio.execute_palette_command(PAL_CMD_BUILD_HOT_RELOAD)
        elif cd_act.kind == CODE_ACT_OPEN_EXTERNAL_IDE:
            if studio.source_editor.docked_mode:
                studio.source_editor.docked_mode = False
            else:
                _ = studio.source_editor.start_docked_shell(80, 18)
        elif cd_act.kind == CODE_ACT_ACCEPT_ALL_DIFF or cd_act.kind == CODE_ACT_REJECT_ALL_DIFF:
            var acc = cd_act.kind == CODE_ACT_ACCEPT_ALL_DIFF
            for pi in range(len(studio.agent_bus.pending_approvals)):
                if studio.agent_bus.pending_approvals[pi].file_path == cd_act.path:
                    var a = AgentPanelAction(PANEL_ACT_APPROVE if acc else PANEL_ACT_REJECT)
                    a.approval_id = studio.agent_bus.pending_approvals[pi].approval_id
                    studio.apply_agent_panel_action(a)
                    break
            studio.push_toast(
                ("Accepted diff: " if acc else "Rejected diff: ") + cd_act.path,
                0,
                2.2,
            )
        elif cd_act.kind == CODE_ACT_ACCEPT_HUNK or cd_act.kind == CODE_ACT_REJECT_HUNK:
            # The drawer already recorded the hunk decision. Once no hunk is pending, the proposal is
            # settled: write exactly the accepted hunks (`materialized_text`) through the approval, or
            # reject it when every hunk was rejected.
            var hti = studio.code_drawer.find_tab(cd_act.path)
            if hti >= 0 and studio.code_drawer.tabs[hti].diff_doc.pending_count() == 0:
                var merged = studio.code_drawer.tabs[hti].diff_doc.materialized_text()
                for pi in range(len(studio.agent_bus.pending_approvals)):
                    if (
                        not studio.agent_bus.pending_approvals[pi].resolved
                        and studio.agent_bus.pending_approvals[pi].source == APPROVAL_SRC_ACP_WRITE
                        and studio.agent_bus.pending_approvals[pi].file_path == cd_act.path
                    ):
                        var keep = merged != studio.agent_bus.pending_approvals[pi].old_text
                        if keep:
                            studio.agent_bus.pending_approvals[pi].new_text = merged
                        var ha = AgentPanelAction(PANEL_ACT_APPROVE if keep else PANEL_ACT_REJECT)
                        ha.approval_id = studio.agent_bus.pending_approvals[pi].approval_id
                        studio.apply_agent_panel_action(ha)
                        studio.push_toast(
                            ("Applied accepted hunks: " if keep else "Rejected all hunks: ") + cd_act.path,
                            0,
                            2.2,
                        )
                        break
        elif cd_act.kind == CODE_ACT_JUMP_DIAGNOSTIC and cd_act.path.byte_length() > 0:
            _ = studio.open_code_location(cd_act.path, cd_act.line)
        elif cd_act.kind == CODE_ACT_SAVE_TAB or cd_act.kind == CODE_ACT_RELOAD_FROM_DISK:
            if cd_act.message.byte_length() > 0:
                studio.push_toast(cd_act.message, 2, 3.0)
            elif cd_act.kind == CODE_ACT_SAVE_TAB:
                studio.push_toast("Saved " + cd_act.path, 0, 1.6)
        elif cd_act.kind == CODE_ACT_ASK_AGENT_FIX:
            _ = studio.apply_workspace_preset(WORKSPACE_AGENT_STUDIO, sw, sh)
            var a_fix = AgentPanelAction(PANEL_ACT_RUN_PROMPT)
            a_fix.role = ROLE_GAMEPLAY_CODER
            a_fix.text = "Fix diagnostic in " + cd_act.path + ":" + String(cd_act.line) + " — " + cd_act.message
            studio.apply_agent_panel_action(a_fix)
        studio.ui_ctx.end_dock_panel()

    if studio.ui_ctx.begin_dock_panel(studio.dock, PANEL_PROFILER):
        var prof_info = studio.dock.find_panel(PANEL_PROFILER)
        var p_ptr = studio.app.resources.get_ptr_mut[ProfilerPanelState]()
        if p_ptr:
            var p_act = draw_profiler_panel(
                studio.ui_ctx,
                p_ptr.value()[unsafe_offset=0],
                prof_info[3],
                studio.studio_theme,
            )
            if p_act.kind == PROF_ACT_SEND_TO_AGENT:
                _ = studio.apply_workspace_preset(WORKSPACE_AGENT_STUDIO, sw, sh)
                var a_prof = AgentPanelAction(PANEL_ACT_RUN_PROMPT)
                a_prof.role = ROLE_GAMEPLAY_CODER
                a_prof.text = "Optimize GPU frame bottleneck: " + p_act.bottleneck_summary
                studio.apply_agent_panel_action(a_prof)
            elif p_act.kind == PROF_ACT_CAPTURE_BASELINE:
                studio.push_toast("Captured Profiler GPU/CPU frame baseline", 0, 1.8)
        studio.ui_ctx.end_dock_panel()

    if studio.ui_ctx.begin_dock_panel(studio.dock, PANEL_TIMELINE):
        studio.ui_ctx.begin_box("tl_art_actions", FlexStyle.row(gap=6, pad=0))
        if studio.ui_ctx.button("tl_art_review", "Review this shot", 122, 24):
            studio.launch_art_tool("review")
        if studio.ui_ctx.button("tl_contact_check", "Check contact", 112, 24):
            studio.launch_art_tool("contact")
        var bind_combat_clicked = studio.ui_ctx.button("tl_bind_combat", "Bind Combat", 96, 24)
        var bind_motion_clicked = studio.ui_ctx.button("tl_bind_motion", "Bind Motion", 96, 24)
        var tl_undo_clicked = studio.ui_ctx.button("tl_undo", "Undo", 52, 24)
        var tl_redo_clicked = studio.ui_ctx.button("tl_redo", "Redo", 52, 24)
        studio.ui_ctx.end_box()
        var tl_rect = studio.dock.find_panel(PANEL_TIMELINE)[3]
        # The timeline paints and hit-tests its own absolute canvas below the toolbar.
        tl_rect.y += 36
        tl_rect.h = max(Float32(0), tl_rect.h - 36)
        var tl_ptr = studio.app.resources.get_ptr_mut[TimelinePanelState]()
        var do_pie_forward = False
        var do_pie_rewind = False
        var pie_target_frame = 0
        var pie_fps = 60
        var synth_req = False
        var tl_toast = String("")
        var tl_do_undo = tl_undo_clicked
        var tl_do_redo = tl_redo_clicked
        var tl_tx_ready = False
        var tl_tx_before = String("")
        var tl_tx_after = String("")
        var tl_tx_label = String("")
        if tl_ptr:
            ref tstate = tl_ptr.value()[unsafe_offset=0]
            # Auto-bind project combat/motion `.json` presets once (or on explicit button click)
            if bind_combat_clicked or (not tstate.bound_combat_preset and studio.project_root.byte_length() > 0):
                for ei in range(len(studio.asset_browser_entries)):
                    var ent_p = studio.asset_browser_entries[ei]
                    if ent_p.endswith(".json") and (ent_p.find("combat") >= 0 or ent_p.find("timing") >= 0):
                        var full_p = ent_p if ent_p.startswith("/") else (studio.project_root + "/" + ent_p)
                        try:
                            var ct = CombatTiming(full_p)
                            tstate.bind_combat_timing(ct, source_path=full_p)
                            if bind_combat_clicked:
                                tl_toast = "Bound CombatTiming preset: " + ent_p
                            break
                        except:
                            pass
                if bind_combat_clicked and tl_toast.byte_length() == 0:
                    tstate.bound_combat_preset = True
                    tl_toast = "CombatTiming sub-lane synced (" + String(tstate.combat_impact_frame) + "/" + String(tstate.combat_close_frame) + "/" + String(tstate.combat_chain_frame) + ")"
            if bind_motion_clicked or (not tstate.bound_motion_preset and studio.project_root.byte_length() > 0):
                for ei in range(len(studio.asset_browser_entries)):
                    var ent_p = studio.asset_browser_entries[ei]
                    if ent_p.endswith(".json") and (ent_p.find("motion") >= 0 or ent_p.find("move") >= 0 or ent_p.find("climb") >= 0):
                        var full_p = ent_p if ent_p.startswith("/") else (studio.project_root + "/" + ent_p)
                        try:
                            var mseq = MotionSequence(full_p)
                            tstate.bind_motion_sequence(mseq, source_path=full_p)
                            if bind_motion_clicked:
                                tl_toast = "Bound MotionSequence preset: " + ent_p
                            break
                        except:
                            pass
                if bind_motion_clicked and tl_toast.byte_length() == 0:
                    tstate.bound_motion_preset = True
                    tl_toast = "MotionCues sub-lane synced (" + String(len(tstate.motion_cue_frames)) + " cues)"
            var tl_act = draw_timeline_panel(
                studio.ui_ctx,
                tstate,
                tl_rect,
                studio.studio_theme,
            )
            if tl_act.mutated:
                studio.mark_dirty(True)
                tstate.dirty_json_save = True
            # Flush CombatTiming / MotionSequence JSON saves and `TX_TIMELINE_EDIT` undo once on mouse-up!
            _ = tstate.flush_pending_json_saves_if_idle(studio.ui_ctx.mouse_down_l)
            if tstate.has_pending_tx:
                var pending_tx = tstate.take_pending_timeline_tx_if_idle(studio.ui_ctx.mouse_down_l)
                if pending_tx[0]:
                    tl_tx_ready = True
                    tl_tx_before = pending_tx[1]
                    tl_tx_after = pending_tx[2]
                    tl_tx_label = pending_tx[3]
            if tl_act.scrubbed or (tstate.playing and studio.anim_mode != UI_ANIM_INSTANT):
                var ev = (
                    tstate.scrub_to(tl_act.scrub_time_sec)
                    if tl_act.scrubbed
                    else tstate.step_playback(dt)
                )
                if ev.has_camera:
                    studio.cam_pos = ev.cam_eye
                    studio.cam_target = ev.cam_target
                    studio.fov_y_deg = ev.cam_fov_deg
                    studio.update_camera(Float32(0.0))
                for ei in range(len(ev.entity_ids)):
                    var eid = ev.entity_ids[ei]
                    if eid >= 0 and eid < len(studio.entities) and studio.entities[eid].alive:
                        var rot_out = ev.entity_rotations[ei] if ei < len(ev.entity_rotations) else studio.entities[eid].rotation
                        _ = studio.set_entity_transform(
                            eid,
                            ev.entity_positions[ei],
                            rot_out,
                            ev.entity_scales[ei],
                            coalesce_key=UInt64(0x544C5343525542),
                        )
                # Apply evaluated float curves (`Exposure` -> art_env.exposure, `tweak.<name>` -> TweakPanel)
                for ci in range(min(len(ev.curve_names), len(ev.curve_values))):
                    var cname = ev.curve_names[ci]
                    var cval = ev.curve_values[ci]
                    if cname == "Exposure Pulse" or cname == "exposure" or cname == "studio.exposure":
                        studio.art_env.exposure = max(Float32(0.1), min(Float32(6.0), cval))
                        studio.art_env.has_override = True
                    elif cname.startswith("tweak."):
                        var tkey = String(cname[byte=6:])
                        _ = studio.pie_tweaks.set(tkey, cval)
                # Apply active MotionBricks neural transition pose onto its target entity
                if ev.active_neural_entity_id >= 0 and studio.is_alive_id(ev.active_neural_entity_id):
                    var ne_id = ev.active_neural_entity_id
                    var cur_scl = studio.entities[ne_id].scale
                    _ = studio.set_entity_transform(
                        ne_id,
                        ev.active_neural_root_pos,
                        ev.active_neural_root_rot,
                        cur_scl,
                        coalesce_key=UInt64(0x544C4D42504F5345),
                    )
                if tl_act.scrubbed and tstate.pie_sync and studio.pie.mode == PIE_PAUSED:
                    pie_target_frame = ev.frame_index
                    pie_fps = max(1, tstate.fps)
                    if tstate.scrubbed_backward():
                        do_pie_rewind = True
                    else:
                        do_pie_forward = True
            if tl_act.synthesize_requested:
                synth_req = True
        if tl_tx_ready:
            _ = studio.record_timeline_edit_tx(tl_tx_before, tl_tx_after, tl_tx_label)
        if tl_do_undo:
            if studio.undo():
                tl_toast = "Undid timeline edit"
        elif tl_do_redo:
            if studio.redo():
                tl_toast = "Redid timeline edit"
        if do_pie_rewind:
            _ = studio.rewind_pie_to_timeline_frame(pie_target_frame)
        elif do_pie_forward:
            var pre_snap = studio._capture_world_blob()
            var tl_snap = studio.app.resources.get_ptr_mut[TimelinePanelState]()
            if tl_snap:
                tl_snap.value()[unsafe_offset=0].record_pie_snapshot(max(0, pie_target_frame - 1), pre_snap)
            _ = studio.pie_step(1, Float32(1.0) / Float32(pie_fps))
            var post_snap = studio._capture_world_blob()
            var tl_snap2 = studio.app.resources.get_ptr_mut[TimelinePanelState]()
            if tl_snap2:
                tl_snap2.value()[unsafe_offset=0].record_pie_snapshot(pie_target_frame, post_snap)
        if synth_req:
            var synth_ok = False
            var mb_opt = studio.app.resources.get_ptr_mut[MotionBricksBridgeResource]()
            var tl_s = studio.app.resources.get_ptr_mut[TimelinePanelState]()
            if tl_s:
                ref ts_mut = tl_s.value()[unsafe_offset=0]
                for ti in range(len(ts_mut.tracks)):
                    if len(ts_mut.tracks[ti].clips) > 0:
                        if mb_opt:
                            synth_ok = ts_mut.synthesize_motionbricks_clip_with_worker(
                                ti, 0, mb_opt.value()[unsafe_offset=0].worker
                            )
                        else:
                            synth_ok = ts_mut.synthesize_motionbricks_clip(ti, 0)
                        break
            if synth_ok:
                studio.push_toast("Synthesized MotionBricks neural transition clip", 0, 2.2)
        if tl_toast.byte_length() > 0:
            studio.push_toast(tl_toast, 0, 1.8)
        studio.ui_ctx.end_dock_panel()

    if studio.ui_ctx.begin_dock_panel(studio.dock, PANEL_AUDIO_DECK):
        var ad_info = studio.dock.find_panel(PANEL_AUDIO_DECK)
        var ad_ptr = studio.app.resources.get_ptr_mut[AudioDeckPanelState]()
        var sg_ptr = studio.app.resources.get_ptr_mut[AudioDeckStepGridCache]()
        var ad_toast = String("")
        var ad_foley_mat = -1
        if ad_ptr:
            ref ad_state = ad_ptr.value()[unsafe_offset=0]
            var ad_act: AudioDeckAction
            if sg_ptr:
                ad_act = draw_studio_audio_deck_panel(
                    studio.ui_ctx,
                    ad_state,
                    sg_ptr.value()[unsafe_offset=0],
                    ad_info[3],
                    studio.studio_theme,
                )
            else:
                ad_act = draw_audio_deck_panel(
                    studio.ui_ctx,
                    ad_state,
                    ad_info[3],
                    studio.studio_theme,
                )
            if ad_act.kind == AUDIO_ACT_EVAL_CYCLES:
                var ev_res = ad_state.eval_and_analyze_cycles(ad_act.cycles_code)
                if sg_ptr:
                    _ = sg_ptr.value()[unsafe_offset=0].sync_from_cycles_code(ad_state.cycles_code)
                if ev_res[0]:
                    ad_toast = "Cycles hot-swapped (" + String(ad_state.track_count) + " track)"
                else:
                    ad_toast = "Cycles syntax error: " + ev_res[1]
            elif ad_act.kind == AUDIO_ACT_INSPECT_SPECTRUM:
                _ = ad_state.inspect_mix_spectrum_lufs()
                ad_toast = "Analyzed Audio Deck spectrum & BS.1770 LUFS"
            elif ad_act.kind == AUDIO_ACT_AUDITION_FOLEY:
                ad_foley_mat = ad_act.foley_material_id
                ad_toast = "Auditioned Modal Foley: " + ad_state.last_foley_material
            elif ad_act.kind == AUDIO_ACT_MIXER_CHANGED:
                ad_state.dirty_audio_sync = True
            var srv_opt = studio.app.resources.get_ptr_mut[AudioServer]()
            if srv_opt:
                ad_state.sync_to_audio_server(srv_opt.value()[unsafe_offset=0])
                if ad_foley_mat >= 0:
                    _ = srv_opt.value()[unsafe_offset=0].trigger_foley_impact(ad_foley_mat, Float32(1.0), Float32(3.5))
        if ad_toast.byte_length() > 0:
            studio.push_toast(ad_toast, 0, 2.0)
        studio.ui_ctx.end_dock_panel()

    if studio.ui_ctx.begin_dock_panel(studio.dock, PANEL_FLOOK_DRAWER):
        var fk_info = studio.dock.find_panel(PANEL_FLOOK_DRAWER)
        var fk_ptr = studio.app.resources.get_ptr_mut[FlookDrawerState]()
        var fk_apply = False
        var fk_toast = String("")
        if fk_ptr:
            ref fk_state = fk_ptr.value()[unsafe_offset=0]
            var fk_act = draw_flook_drawer(
                studio.ui_ctx,
                fk_state,
                fk_info[3],
                studio.studio_theme,
            )
            if fk_act.kind == FLOOK_ACT_APPLY_PROFILE:
                fk_apply = True
                fk_toast = "Applied .flook preset: " + fk_state.profile.name
            elif fk_act.kind == FLOOK_ACT_SAVE_FILE:
                var save_p = fk_act.file_path
                if studio.project_root.byte_length() > 0 and not save_p.startswith("/"):
                    save_p = studio.project_root + "/" + save_p
                _ = make_dirs(studio.project_root + "/build")
                _ = fk_state.save_to_file(save_p)
                fk_toast = fk_state.last_io_message
            elif fk_act.kind == FLOOK_ACT_LOAD_FILE:
                var load_p = fk_act.file_path
                if studio.project_root.byte_length() > 0 and not load_p.startswith("/"):
                    load_p = studio.project_root + "/" + load_p
                if fk_state.load_from_file(load_p):
                    fk_apply = True
                fk_toast = fk_state.last_io_message
            if fk_apply:
                studio.flook_profile = fk_state.profile.copy()
                studio.stylized_lookdev = fk_state.profile.config.copy()
                studio.art_env.mood_name = fk_state.profile.name
                studio.art_env.has_override = True
                var rpost_opt = studio.app.resources.get_ptr_mut[ScalableRenderer]()
                if rpost_opt:
                    rpost_opt.value()[unsafe_offset=0].set_stylized_lookdev(studio.stylized_lookdev)
                studio.broadcast_art_env_coop()
        if fk_toast.byte_length() > 0:
            studio.push_toast(fk_toast, 0, 2.0)
        studio.ui_ctx.end_dock_panel()

    if studio.ui_ctx.begin_dock_panel(studio.dock, PANEL_GRAPH_INSPECTOR):
        var gi_info = studio.dock.find_panel(PANEL_GRAPH_INSPECTOR)
        var gi_ptr = studio.app.resources.get_ptr_mut[GraphInspectorState]()
        var eject_path = String("")
        var eject_src = String("")
        var tweaked_param_raw = String("")
        var tweaked_param_name = String("")
        var tweaked_param_val = Float32(0.0)
        var tweaked_owner_node = -1
        var tweaked_mode = -1
        var reeval_toast = String("")
        var pending_wr_apply = False
        var pending_wr_eval = WorldRecipeOutput()
        if gi_ptr:
            ref gi_state = gi_ptr.value()[unsafe_offset=0]
            # Auto-populate & live-sync Shader IR whenever selected entity changes (`selected_entity_id != bound_entity_id`)
            if gi_state.mode == GRAPH_MODE_SHADER_IR and (
                not gi_state.has_cached_shader_ir
                or len(gi_state.nodes) == 0
                or studio.selected_entity_id != gi_state.bound_entity_id
            ):
                _ = sync_graph_inspector_entity_shader_ir(studio, gi_state)
            elif gi_state.mode == GRAPH_MODE_BEHAVIOR_TREE and studio.selected_entity_id >= 0 and studio.is_alive_id(studio.selected_entity_id):
                var sel_ent = studio.resolve_entity(studio.selected_entity_id)
                if sel_ent.valid():
                    var bt_opt = studio.app.world.get_ptr[BehaviorTreeComponent](sel_ent)
                    if bt_opt:
                        ref btc = bt_opt.value()[unsafe_offset=0]
                        gi_state.sync_behavior_tree_live(
                            btc.tree,
                            btc.state,
                            btc.blackboard,
                            studio.entities[studio.selected_entity_id].name,
                            studio.selected_entity_id,
                        )
            elif gi_state.mode == GRAPH_MODE_WORLD_RECIPE and (not gi_state.has_cached_world_recipe or len(gi_state.nodes) == 0):
                var wr_def = WorldRecipeGraph()
                var t_id = wr_def.add_node("Terrain", RECIPE_OP_TERRAIN, 1337)
                _ = wr_def.set_param(t_id, "amplitude_m", Float32(10.0), Float32(1.0), Float32(40.0))
                var w_in = List[Int](capacity=1)
                w_in.append(t_id)
                _ = wr_def.add_ecology_node("Ecology", "temperate", 4, 192, 1338, w_in)
                _ = wr_def.add_node("Settlement", RECIPE_OP_WFC_SETTLEMENT, 1339, w_in)
                _ = wr_def.evaluate()
                gi_state.load_world_recipe(wr_def)
            var gi_act = draw_graph_inspector_panel(
                studio.ui_ctx,
                gi_state,
                gi_info[3],
                studio.studio_theme,
            )
            if gi_act.kind == GRAPH_ACT_EJECT_MOJO:
                eject_path = gi_act.ejected_path
                eject_src = gi_act.ejected_source
            elif gi_act.kind == GRAPH_ACT_PARAM_TWEAKED and gi_act.param_index >= 0 and gi_act.param_index < len(gi_state.params):
                tweaked_param_raw = gi_state.params[gi_act.param_index].name
                tweaked_param_name = "graph." + tweaked_param_raw
                tweaked_param_val = gi_act.param_value
                tweaked_owner_node = gi_state.params[gi_act.param_index].owner_node_id
                tweaked_mode = gi_state.mode
            elif gi_act.kind == GRAPH_ACT_REEVAL_RECIPE and gi_state.has_cached_world_recipe:
                pending_wr_eval = gi_state.cached_world_recipe.evaluate()
                var wr_copy = gi_state.cached_world_recipe.copy()
                gi_state.load_world_recipe(wr_copy)
                pending_wr_apply = True
        if pending_wr_apply:
            var app_res = apply_world_recipe_eval_to_studio(studio, pending_wr_eval)
            reeval_toast = (
                "Applied WorldRecipe ("
                + String(app_res[0] + app_res[1])
                + " tris, "
                + String(app_res[2])
                + " plants)"
            )
        if tweaked_param_name.byte_length() > 0:
            _ = studio.pie_tweaks.number(tweaked_param_name, tweaked_param_val, Float32(-1000.0), Float32(1000.0))
            if tweaked_mode == GRAPH_MODE_SHADER_IR and studio.selected_entity_id >= 0 and studio.is_alive_id(studio.selected_entity_id):
                var sel_ent = studio.resolve_entity(studio.selected_entity_id)
                if sel_ent.valid():
                    var mat_m = studio.app.world.get_ptr_mut[MaterialOverrideComponent](sel_ent)
                    var low_p = FlintStudioState._ascii_lower(tweaked_param_raw)
                    if mat_m:
                        ref mc = mat_m.value()[unsafe_offset=0]
                        mc.enabled = True
                        if low_p.find("rough") >= 0:
                            mc.roughness = max(Float32(0.04), min(Float32(1.0), tweaked_param_val))
                        elif low_p.find("metal") >= 0:
                            mc.metallic = max(Float32(0.0), min(Float32(1.0), tweaked_param_val))
                        elif low_p.find("clearcoat") >= 0:
                            mc.clearcoat = max(Float32(0.0), min(Float32(1.0), tweaked_param_val))
                        elif low_p.find("opac") >= 0:
                            mc.opacity = max(Float32(0.0), min(Float32(1.0), tweaked_param_val))
                        elif low_p.find("color") >= 0 or low_p.find("tint") >= 0:
                            var c = max(Float32(0.0), min(Float32(1.0), tweaked_param_val))
                            mc.base_color = Vec3(c, c, c)
                        studio.mark_dirty(True)
            elif tweaked_mode == GRAPH_MODE_BEHAVIOR_TREE and tweaked_owner_node >= 0 and studio.selected_entity_id >= 0 and studio.is_alive_id(studio.selected_entity_id):
                var sel_ent = studio.resolve_entity(studio.selected_entity_id)
                if sel_ent.valid():
                    var bt_m = studio.app.world.get_ptr_mut[BehaviorTreeComponent](sel_ent)
                    if bt_m and tweaked_owner_node < len(bt_m.value()[unsafe_offset=0].tree.nodes):
                        bt_m.value()[unsafe_offset=0].tree.nodes[tweaked_owner_node].param_f32 = tweaked_param_val
                        studio.mark_dirty(True)
            elif tweaked_mode == GRAPH_MODE_WORLD_RECIPE:
                studio.mark_dirty(True)
        if reeval_toast.byte_length() > 0:
            studio.mark_dirty(True)
            studio.push_toast(reeval_toast, 0, 2.2)
        if eject_path.byte_length() > 0 and eject_src.byte_length() > 0:
            var abs_ej = eject_path
            if studio.project_root.byte_length() > 0 and not abs_ej.startswith("/"):
                _ = make_dirs(studio.project_root + "/build")
                abs_ej = studio.project_root + "/" + abs_ej
            var ej_bytes = List[UInt8](capacity=eject_src.byte_length())
            for b in eject_src.as_bytes():
                ej_bytes.append(b)
            _ = write_bytes(abs_ej, ej_bytes)
            _ = studio.open_code_location(abs_ej, 1)
            studio.push_toast("Ejected Mojo source -> " + eject_path, 0, 2.2)
        studio.ui_ctx.end_dock_panel()

    if studio.ui_ctx.begin_dock_panel(studio.dock, PANEL_FLINTGYM):
        var fg_info = studio.dock.find_panel(PANEL_FLINTGYM)
        var fg_ptr = studio.app.resources.get_ptr_mut[FlintGymPanelState]()
        var fg_toast = String("")
        var bind_policy_flag = False
        var policy_snap = NeuralPolicyComponent()
        if fg_ptr:
            ref fg_state = fg_ptr.value()[unsafe_offset=0]
            var fg_act = draw_flintgym_panel(
                studio.ui_ctx,
                fg_state,
                fg_info[3],
                studio.studio_theme,
            )
            if fg_act.kind == GYM_ACT_STEP_ONCE or (fg_state.running and studio.anim_mode != UI_ANIM_INSTANT):
                _ = fg_state.step_training_iterations(1)
            if fg_act.kind == GYM_ACT_EXPORT_POLICY:
                var exp_p = fg_act.export_path
                if studio.project_root.byte_length() > 0 and not exp_p.startswith("/"):
                    _ = make_dirs(studio.project_root + "/build")
                    exp_p = studio.project_root + "/" + exp_p
                try:
                    var nb = fg_state.export_policy_safetensors(exp_p)
                    fg_toast = "Exported FlintGym policy (" + String(nb) + " B .safetensors)"
                except e:
                    fg_toast = "Policy export failed: " + String(e)
            elif fg_act.kind == GYM_ACT_BIND_ENTITY:
                if not fg_state.policy_ready:
                    _ = fg_state.step_training_iterations(1)
                policy_snap = fg_state.policy.copy()
                bind_policy_flag = True
        if bind_policy_flag and studio.selected_entity_id >= 0 and studio.is_alive_id(studio.selected_entity_id):
            var sel_e = studio.resolve_entity(studio.selected_entity_id)
            if sel_e.valid():
                _ = studio.app.world.insert[NeuralPolicyComponent](sel_e, policy_snap^)
                fg_toast = "Bound NeuralPolicyComponent -> " + studio.entities[studio.selected_entity_id].name
        elif bind_policy_flag:
            fg_toast = "Select an entity to bind FlintGym policy"
        if fg_toast.byte_length() > 0:
            studio.push_toast(fg_toast, 0, 2.2)
        studio.ui_ctx.end_dock_panel()

    if studio.ui_ctx.begin_dock_panel(studio.dock, "CameraRig"):
        studio.ui_ctx.label("Viewport CameraRig")
        if studio.ui_ctx.slider_float_v2("cam_fov", "FOV", studio.camera_rig.fov_deg, Float32(30.0), Float32(95.0), w=210.0):
            studio.fov_y_deg = studio.camera_rig.fov_deg
        if studio.ui_ctx.slider_float_v2("cam_arm", "Arm m", studio.camera_rig.spring_arm.target_length, Float32(1.5), Float32(28.0), w=210.0):
            studio.update_camera(Float32(0.0))
        studio.ui_ctx.end_dock_panel()

    if studio.ui_ctx.begin_dock_panel(studio.dock, "AssetBrowser"):
        var asset_rect = studio.dock.find_panel("AssetBrowser")[3]
        var open_creative = _draw_project_assets(studio, asset_rect)
        studio.ui_ctx.end_dock_panel()
        if open_creative:
            _ = studio.open_dock_panel("creative")
    if studio.ui_ctx.begin_dock_panel(studio.dock, "Creative"):
        if studio.creative.preview_tex_dirty and len(studio.creative.preview) == THUMB_W * THUMB_H:
            var cr_ren_opt = studio.app.resources.get_ptr_mut[ScalableRenderer]()
            if cr_ren_opt and cr_ren_opt.value()[unsafe_offset=0].uses_vulkan():
                var rgba = studio.creative.preview_rgba8_bytes()
                var cur_slot = studio.creative.preview_tex_slot
                var updated = False
                if cur_slot >= 0:
                    updated = cr_ren_opt.value()[unsafe_offset=0].gpu_slot[0].update_rgba8_region(
                        cur_slot, 0, 0, THUMB_W, THUMB_H, rgba
                    )
                if updated:
                    studio.creative.bind_preview_texture_slot(cur_slot)
                else:
                    var fresh_slot = cr_ren_opt.value()[unsafe_offset=0].upload_rgba8_texture(rgba, THUMB_W, THUMB_H)
                    if fresh_slot >= 0:
                        studio.creative.bind_preview_texture_slot(fresh_slot)
        studio.creative.draw(studio.ui_ctx, max(Float32(120), studio.dock.find_panel("Creative")[3].w - 20))
        studio.ui_ctx.end_dock_panel()

    if studio.ui_ctx.begin_dock_panel(studio.dock, "MCP v2"):
        studio.ui_ctx.label("MCP v2 Active Clients: " + String(mcp_clients))
        studio.ui_ctx.label("Sandbox: strict workspace_root + SO_PEERCRED + 0600 socket", studio.ui_ctx.theme.text_muted)
        studio.ui_ctx.end_dock_panel()

    if studio.ui_ctx.begin_dock_panel(studio.dock, "InputMap"):
        var im_info = studio.dock.find_panel("InputMap")
        var im_w = max(Float32(200.0), im_info[3].w - Float32(16.0))
        var im_h = max(Float32(60.0), im_info[3].h - Float32(16.0))
        if studio.input_rebind_active:
            studio.ui_ctx.label(
                "Press key for " + studio.input_rebind_context + "." + studio.input_rebind_action + " (Esc cancels)",
                studio.studio_theme.accent_primary,
            )
        else:
            studio.ui_ctx.label(
                "Input Map  ·  " + String(len(studio.input_map.contexts)) + " contexts  ·  " + String(len(studio.input_map.actions)) + " actions",
                studio.studio_theme.text_secondary,
            )
        var im_bar = FlexStyle.row(gap=6.0, pad=0.0)
        im_bar.fixed_h = Float32(26.0)
        im_bar.min_h = Float32(26.0)
        im_bar.shrink = Float32(0.0)
        studio.ui_ctx.begin_box("imap_actions_bar", im_bar)
        if studio.ui_ctx.button_v2("imap_save_btn", "Save JSON", BTN_PRIMARY, -1, 88.0, 24.0):
            _ = studio.save_input_map_file()
        if studio.ui_ctx.button_v2("imap_load_btn", "Load JSON", BTN_SECONDARY, -1, 88.0, 24.0):
            _ = studio.load_input_map_file()
        if studio.input_rebind_active:
            if studio.ui_ctx.button_v2("imap_cancel_btn", "Cancel", BTN_GHOST, -1, 70.0, 24.0):
                studio.cancel_input_rebind()
        studio.ui_ctx.end_box()

        var im_scroll_h = max(Float32(30.0), im_h - Float32(56.0))
        studio.ui_ctx.begin_scroll_view("imap_scroll", 0.0, im_scroll_h, frameless=True)
        var im_field_w = max(Float32(160.0), im_w - Float32(14.0))
        for ci in range(len(studio.input_map.contexts)):
            var ctx_name = studio.input_map.contexts[ci].name
            var ctx_pri = studio.input_map.contexts[ci].priority
            var n_b = len(studio.input_map.contexts[ci].bindings)
            var ctx_wid = studio.ui_ctx.widget_id("imap_ctx_" + String(ci))
            if studio.ui_ctx.collapsible_card("imap_ctx_" + String(ci), ctx_name, ICON_GRID, True, im_field_w)[0]:
                var ctx_hdr = studio.ui_ctx.last_item_rect
                _draw_insp_header_badge(studio.ui_ctx, ctx_hdr, "P" + String(ctx_pri), studio.studio_theme.l3_raised, studio.studio_theme.text_secondary)
                var im_card = _begin_insp_card_body(studio.ui_ctx, ctx_hdr, studio.studio_theme)
                studio.ui_ctx.id_stack.append(ctx_wid)
                var row_w = im_card[2]
                for bi in range(n_b):
                    var b = studio.input_map.contexts[ci].bindings[bi]
                    var key_str = _studio_format_input_binding(b)
                    var is_rebinding = (
                        studio.input_rebind_active
                        and studio.input_rebind_context == ctx_name
                        and studio.input_rebind_action == b.action_name
                        and b.source_kind == BIND_KEY
                    )
                    var rr = studio.ui_ctx._alloc_item_rect(studio.ui_ctx.widget_id("imap_row_" + String(ci) + "_" + String(bi)), row_w, Float32(24.0))
                    var reb_w = Float32(72.0) if b.source_kind == BIND_KEY else Float32(0.0)
                    var kbd_w = max(Float32(28.0), studio.ui_ctx._measure_text_styled(key_str, studio.studio_theme.font_caption, UI_FONT_MONO) + Float32(14.0))
                    var act_avail = max(Float32(48.0), row_w - reb_w - kbd_w - Float32(16.0))
                    studio.ui_ctx.draw_text_in_rect(
                        RectF(rr.x + Float32(2.0), rr.y, act_avail, rr.h),
                        b.action_name, studio.studio_theme.font_body,
                        studio.studio_theme.accent_primary if is_rebinding else studio.studio_theme.text_primary,
                        UI_ALIGN_LEFT, UI_FONT_BOLD if is_rebinding else UI_FONT_REGULAR, truncate=True,
                    )
                    var kbd_x = rr.right() - reb_w - kbd_w - (Float32(6.0) if reb_w > Float32(0.0) else Float32(2.0))
                    _ = studio.ui_ctx.kbd_pill(key_str, kbd_x, rr.center_y() - Float32(9.0), Float32(18.0))
                    if b.source_kind == BIND_KEY:
                        var br = RectF(rr.right() - reb_w, rr.center_y() - Float32(10.0), reb_w, Float32(20.0))
                        var bwid = studio.ui_ctx.widget_id("imap_reb_" + String(ci) + "_" + String(bi))
                        var bhov = (not studio.ui_ctx._blocked_by_modal()) and br.contains(studio.ui_ctx.mouse_x, studio.ui_ctx.mouse_y)
                        if bhov:
                            studio.ui_ctx.hovered_id = bwid
                            studio.ui_ctx.hovered_rect = studio.ui_ctx._clip_hovered_rect(br)
                            if studio.ui_ctx.mouse_pressed_l:
                                _ = studio.begin_input_rebind(ctx_name, b.action_name)
                        studio.ui_ctx.draw_list.add_rect_styled(
                            br.x, br.y, br.w, br.h,
                            studio.studio_theme.accent_soft if is_rebinding else (studio.studio_theme.l3_hover if bhov else studio.studio_theme.l3_raised),
                            studio.studio_theme.accent_primary if is_rebinding else (studio.studio_theme.border_strong if bhov else studio.studio_theme.border_control),
                            RADIUS_XS, Float32(1.0), Float32(1.0), UI_FLAG_BORDER | UI_FLAG_TOP_BEVEL,
                        )
                        studio.ui_ctx.draw_text_in_rect(
                            br,
                            "Listening..." if is_rebinding else "Rebind",
                            studio.studio_theme.font_caption,
                            studio.studio_theme.accent_primary if is_rebinding else studio.studio_theme.text_primary,
                            UI_ALIGN_CENTER, UI_FONT_REGULAR, truncate=True,
                        )
                _ = studio.ui_ctx.id_stack.pop()
                _end_insp_card_body(studio.ui_ctx, im_card[0], im_card[1], Float32(6.0))
        studio.ui_ctx.end_scroll_view()
        studio.ui_ctx.end_dock_panel()

    # Draw SceneMenu dropdown when opened via FLINT brand menu button (or legacy Toolbar)
    var toolbar = studio.dock.find_panel("Toolbar")
    if (toolbar[0] >= 0 and toolbar[2]) or studio.menu.bar.group >= 0:
        studio.menu.sync_toggle_states(
            studio.snap_enabled,
            studio.show_navmesh_overlay,
            studio.show_collider_overlay,
            studio.pie_tweaks.visible,
        )
        _ = studio.place_menu_bar(sw, sh)
        ref bar = studio.menu.bar
        bar.draw_themed(
            studio.ui_ctx.draw_list,
            studio.ui_ctx.font,
            font_slot,
            studio.studio_theme,
            studio.ui_ctx.font_mono_slot,
        )

    # Frosted-glass Toast Stack + Background Job Progress Pills (anchored top-right / bottom-right inside vp)
    var toast_hud_top = max(studio.viewport_hud.reserved_top_px, Float32(96.0) if studio.viewport_hud.perf_expanded else Float32(48.0))
    var toast_act = draw_toast_stack(
        studio.toast_mgr,
        studio.ui_ctx.draw_list,
        font_slot,
        studio.ui_ctx.font,
        studio.studio_theme,
        studio.ui_ctx.animator,
        vp,
        studio.ui_ctx.mouse_x,
        studio.ui_ctx.mouse_y,
        studio.ui_ctx.mouse_pressed_l and (not overlay_blocked),
        top_offset=Float32(48.0),
        hud_reserved_top=toast_hud_top,
    )
    if toast_act.action_entity_id >= 0 and studio.is_alive_id(toast_act.action_entity_id):
        studio.select_entity(toast_act.action_entity_id)
        studio.frame_selection()

    var job_act = draw_job_progress_pills(
        studio.job_tracker,
        studio.ui_ctx.draw_list,
        font_slot,
        studio.ui_ctx.font,
        studio.studio_theme,
        studio.ui_ctx.animator,
        vp,
        studio.ui_ctx.mouse_x,
        studio.ui_ctx.mouse_y,
        studio.ui_ctx.mouse_pressed_l and (not overlay_blocked),
        bottom_offset=Float32(122.0),
    )
    if job_act.cancel_job_id != 0:
        _ = studio.job_tracker.request_cancel(job_act.cancel_job_id)

    # Non-focus-stealing Key-Chord Hint Overlay (bottom-left inside vp)
    draw_key_chord_hud(
        studio.key_chord_hud,
        studio.ui_ctx.draw_list,
        font_slot,
        studio.ui_ctx.font,
        studio.studio_theme,
        studio.ui_ctx.animator,
        vp,
        studio.ui_ctx.font_mono_slot,
        studio.ui_ctx.font_mono,
    )

    if studio.pie.mode != PIE_STOPPED and studio.pie_tweaks.visible:
        var tw_top = Int(ceil(vp.y + max(Float32(28.0), studio.viewport_hud.reserved_top_px)))
        studio.pie_tweaks.set_bounds(Int(ceil(vp.x)), tw_top, Int(vp.right()), Int(vp.bottom()))
        if studio.ui_ctx.font_mono_slot >= 0 and studio.ui_ctx.font_mono.valid:
            studio.pie_tweaks.render(
                studio.ui_ctx.draw_list,
                Int(sw),
                Int(sh),
                studio.ui_ctx.font_mono_slot,
                studio.ui_ctx.font_mono,
            )
        else:
            studio.pie_tweaks.render(
                studio.ui_ctx.draw_list,
                Int(sw),
                Int(sh),
                font_slot,
                studio.ui_ctx.font,
            )

    # Topmost Frosted-Glass Command Palette (`Ctrl+K` / `Shift+A`)
    var pal_res = draw_command_palette(
        studio.command_palette,
        studio.ui_ctx.draw_list,
        font_slot,
        studio.ui_ctx.font,
        studio.studio_theme,
        studio.ui_ctx.animator,
        sw,
        sh,
        studio.ui_ctx.mouse_x,
        studio.ui_ctx.mouse_y,
        palette_was_open and studio.ui_ctx.mouse_down_l and not studio.confirm_modal_open,
        palette_was_open and studio.ui_ctx.mouse_pressed_l and not studio.confirm_modal_open,
        studio.ui_ctx.key_shift,
        studio.ui_ctx.mouse_wheel if palette_was_open and not studio.confirm_modal_open else Float32(0),
        studio.ui_ctx.mouse_delta_x != 0 or studio.ui_ctx.mouse_delta_y != 0,
        studio.ui_ctx.font_mono_slot,
        studio.ui_ctx.font_mono,
    )
    if pal_res.executed:
        _ = studio.execute_palette_action(pal_res)

    if studio.asset_browser_state.dialog != 0 and not studio.confirm_modal_open:
        _draw_asset_dialog(studio)
    _emit_play_banner(studio, vp)
    _emit_status_bar(studio, sw, sh)
    _emit_studio_modals(studio)

    # Unsaved changes confirmation modal (`Ctrl+Q`, window close, or `File -> New scene`)
    if studio.confirm_modal_open:
        if studio.ui_ctx.begin_modal("unsaved_confirm_modal", "Unsaved Changes", Float32(390.0), Float32(138.0), studio.confirm_modal_open):
            studio.ui_ctx.label("The current scene has unsaved changes.", studio.studio_theme.text_secondary)
            studio.ui_ctx.begin_box("unsaved_modal_btns", FlexStyle.row(gap=8.0, pad=2.0))
            if studio.ui_ctx.button_v2("modal_save_cont", "Save & Continue", BTN_PRIMARY, -1, 128.0, 26.0):
                if studio.pie.mode != PIE_STOPPED:
                    try:
                        _ = studio.pie_stop()
                    except:
                        studio._abort_pie_session()
                var saved_ok = studio.save_scene_file()
                if saved_ok:
                    var act = studio.confirm_modal_action
                    studio.confirm_modal_open = False
                    studio.confirm_modal_action = 0
                    if act == 1:
                        studio.quit_requested = True
                    elif act == 2:
                        _ = studio.new_scene(force=True)
                    elif act == 3:
                        var pend_path = studio.pending_load_path
                        _ = studio.request_load_scene(pend_path, force=True)
            if studio.ui_ctx.button_v2("modal_discard", "Discard", BTN_DANGER, -1, 96.0, 26.0):
                var act = studio.confirm_modal_action
                studio.confirm_modal_open = False
                studio.confirm_modal_action = 0
                if act == 1:
                    studio.discard_autosave()  # Discard means discard: no recovery offer next launch
                    studio.quit_requested = True
                elif act == 2:
                    _ = studio.new_scene(force=True)
                elif act == 3:
                    var pend_path = studio.pending_load_path
                    _ = studio.request_load_scene(pend_path, force=True)
            if studio.ui_ctx.button_v2("modal_cancel", "Cancel", BTN_GHOST, -1, 86.0, 26.0):
                studio.confirm_modal_open = False
                studio.confirm_modal_action = 0
            studio.ui_ctx.end_box()
            studio.ui_ctx.end_modal()
        if not studio.confirm_modal_open:
            studio.confirm_modal_action = 0

    studio.ui_ctx.end_frame()
    studio.publish_text_input_request(ui_sc)
    studio.publish_window_cursor_and_ime(ui_sc)

    for i in range(len(studio.ui_ctx.draw_list.prims)):
        if (studio.ui_ctx.draw_list.prims[i].header & 0xF) == PRIM_GLYPH and studio.ui_ctx.draw_list.prims[i].param0 < Float32(0.5):
            studio.ui_ctx.draw_list.prims[i].param0 = max(Float32(1.5), studio.ui_ctx.draw_list.prims[i].param0 * Float32(255.0))
    if abs(ui_sc - Float32(1.0)) > Float32(1.0e-4):
        studio.ui_ctx.draw_list.scale_all(ui_sc)
    for i in range(len(studio.ui_ctx.draw_list.prims)):
        ui.prims.append(studio.ui_ctx.draw_list.prims[i])
