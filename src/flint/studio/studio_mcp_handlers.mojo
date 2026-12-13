"""Flint Studio MCP v2 Server & Domain Tool Dispatch Handlers (`studio_mcp_handlers.mojo`).

Studio-side MCP v2 implementation layered *above* `flint.devtools.mcp_transport`:
  - `McpServerV2` implementing `McpTransportHandler` for zero-copy dispatch from `FlintMcpUnixListener`.
  - Clean 4-domain tool dispatch split across all 38 tools:
    1. `_dispatch_ecs_scene_tool` (ECS query/spawn/patch/despawn, transform, save/load, batch_apply)
    2. `_dispatch_art_procedural_tool` (viewport capture, GPU inspect, NPR cel, post-FX, atmosphere,
       mood, materials, lights, camera, procedural meshes & forge assets)
    3. `_dispatch_assets_cook_tool` (asset import/list/cook, prefab spawn, project package)
    4. `_dispatch_code_pie_runtime_tool` (physics step/raycast/triggers, nav bake/query, anim, audio,
       PIE control, undo/redo, async gameplay build & diagnostics)
  - Software viewport preview fallback (`_render_studio_software_preview`) and Studio enum mappers.
"""
from std.collections import Dict, Optional
from std.ffi import external_call
from std.math import abs, cos, isfinite, max, min, sin, sqrt, tan
from flint.anim.flanim_ecs import load_flanim_bytes
from flint.anim.flrig import load_flrig_bytes
from flint.anim.mocap_types import MbQuat, MbVec3, MbXform
from flint.anim.neural_motion import (
    NEURAL_CONTEXT_FRAMES,
    NEURAL_SAMPLE_RATE,
    NeuralInbetweenComponent,
    NeuralMotionClip,
)
from flint.anim.plugin import AnimAssetCache, AnimatorComponent, SkeletonComponent
from flint.assets.asset_ref import AssetRef, normalize_asset_rel_path
from flint.assets.checkpoint import pack_checkpoint_lz4
from flint.assets.cooker_v2 import DEFAULT_COOK_CACHE_DIR, CookWorkspaceReport, cook_workspace
from flint.assets.flmat import FlmatAsset, load_flmat_bytes
from flint.assets.flpk_v3 import ASSET_KIND_AUDIO, ASSET_KIND_MESH, ASSET_KIND_RAW, ASSET_KIND_TEXTURE
from flint.assets.geometry_kit import KitOptions, process_model
from flint.assets.glb_native import load_native_glb, parse_native_glb
from flint.assets.glb_writer import encode_native_glb, write_native_glb
from flint.devtools.mcp_anim import AnimToolState, anim_tools_list_json, dispatch_anim_tool, is_anim_tool
from flint.devtools.mcp_gen import GenToolState, dispatch_gen_tool, gen_tools_list_json, is_gen_tool
from flint.ml.siglip.model import SiglipModel
from flint.ml.siglip.search import AssetIndex, ASSET_GLB
from flint.assets.image import decode_png, encode_png, write_png
from flint.assets.jpeg import decode_image_auto
from flint.studio.creative_jobs import _receipt, _reserve, _live_args, run_creative_worker
from flint.studio.creative_panel import CreativeWorkflow, creative_workflows
from flint.studio.creative_render import save_creative_text
from flint.studio.model_inspector import model_inspector_json
from flint.assets.json import JsonDocument, parse_json
from flint.assets.json_write import json_quote, json_text
from flint.assets.mesh_builder import MeshBuilder
from flint.assets.model import NativeMesh, NativeModel
from flint.assets.server import AssetServer
from flint.assets.virtual_mesh_dag import build_virtual_mesh_dag, validate_virtual_mesh_dag
from flint.assets.virtual_mesh_pack import pack_flvm
from flint.assets.sfm_io import (
    SfmScene,
    export_colmap_cameras_txt,
    export_colmap_images_txt,
    export_colmap_points3d_txt,
    export_tum_trajectory,
    interpolate_keyframe_trajectory,
    opencv_to_flint_pose,
    parse_colmap_cameras_bin,
    parse_colmap_cameras_txt,
    parse_colmap_images_bin,
    parse_colmap_images_txt,
    parse_colmap_points3d_bin,
    parse_colmap_points3d_txt,
    parse_tum_trajectory,
)
from flint.procedural.loop_bundle import (
    LoopRefineConfig,
    build_synthetic_orbit_sfm_bench,
    coarse_pose_graph_average,
    compute_reprojection_rmse,
    refine_sfm_adaptive,
)
from flint.procedural.floorplan import (
    export_floorplan_report_html,
    export_floorplan_svg,
    floorplan_preset_by_name,
    floorplan_to_3d_mesh,
    validate_floorplan,
    verify_floorplan_dxf_readback,
)
from flint.audio.qoa import decode_qoa
from flint.audio.server import BUS_SFX, AudioServer
from flint.core.build_info import build_stamp
from flint.core.detmath import det_asin, det_atan2, det_cos, det_sin
from flint.core.jobs import JobPool, default_worker_count
from flint.core.math import Quat, Vec3
from flint.core.memory import W_CPU_LIVE, W_VRAM_LIVE, mem_total
from flint.core.replay import ReplayBlob, encode_checks, encode_header, write_input
from flint.core.serial import BlobWriter
from flint.devtools.job_runner import JOB_KIND_COOK, JOB_KIND_TASK, JOB_SUCCEEDED, JobRunner
from flint.devtools.mcp_auth import (
    McpAuthResult,
    McpSessionAuth,
    verify_mcp_envelope,
)
from flint.devtools.mcp_transport import (
    JSONRPC_INTERNAL_ERROR,
    JSONRPC_INVALID_PARAMS,
    JSONRPC_INVALID_REQUEST,
    JSONRPC_METHOD_NOT_FOUND,
    JSONRPC_PARSE_ERROR,
    MAX_MCP_INLINE_IMAGE_BYTES,
    MAX_MCP_MESSAGE_BYTES,
    MAX_MCP_TOOL_EVENTS,
    MCP_APPROVED_REPLAY_TTL_SEC,
    MCP_ASYNC_BUILD_TIMEOUT_SEC,
    MCP_COOK_REPORT_PREFIX,
    MCP_COOK_WORKER_FLAG,
    MCP_ERR_NOT_INITIALIZED,
    MCP_ERR_UNAUTHORIZED,
    MCP_GATE_ALL,
    MCP_GATE_AUTO,
    MCP_GATE_MUTATING,
    MCP_MAX_CAPTURE_DIM,
    MCP_MAX_FINISHED_BUILDS,
    MCP_MAX_IMPORT_BYTES,
    MCP_MAX_PENDING_BUILDS,
    MCP_ONCE_GRANT_TTL_SEC,
    MCP_PENDING_COOK,
    MCP_PENDING_GAMEPLAY_BUILD,
    MCP_PENDING_PACKAGE,
    MCP_PROTOCOL_LATEST,
    MCP_PROTOCOL_VERSION,
    McpClientSession,
    McpToolEvent,
    McpTransportHandler,
    _EAGAIN,
    _EINTR,
    _S_IFDIR,
    _S_IFMT,
    _abs_path_has_hidden_segment,
    _canonical_args_json,
    _capture_writes_outside_scratch,
    _compact_rx,
    _const_time_str_eq,
    _cook_report_json,
    _extract_affected_entities,
    _extract_cook_report_fields,
    _first_str_arg,
    _fmt_json_f64,
    _fmt_quat_json,
    _fmt_vec3_json,
    _has_forbidden_path_bytes,
    _has_valid_scene_ext_and_stem,
    _is_forbidden_abs_src,
    _is_supported_asset_ext,
    _json_raw_id,
    _jsonrpc_err,
    _jsonrpc_ok,
    _lstat_mode_uid,
    _mcp_prompts_list_json,
    _mcp_resources_list_json,
    _mcp_tool_result,
    _mcp_tool_result_with_images,
    _mcp_tools_list_json,
    _normalize_abs_lexical,
    _parse_finite_f32_arg,
    _parse_quat4_arg,
    _parse_quat_arg,
    _parse_strict_json_int,
    _parse_vec3_arg,
    _realpath_existing,
    _resolve_packaged_flpk_name,
    _resolve_workspace_root,
    _sanitize_workspace_path,
    _sanitize_workspace_rel_and_abs,
    _split_and_reject_dotdot,
    _strip_trailing_slashes,
    base64_encode_list,
    encode_mcp_frame,
    mcp_call_fingerprint,
    mcp_consume_once_grant,
    mcp_extract_auth_token,
    mcp_grant_token,
    mcp_sanitize_gate,
    mcp_tool_allowed_in_batch,
    mcp_tool_is_mutating,
    mcp_version_has_structured_content,
    negotiate_mcp_protocol_version,
    parse_mcp_frame_at,
    parse_next_mcp_frame,
    sanitize_output_path,
    send_all_bounded,
    send_span_bounded,
)
from flint.devtools.problems import (
    DIAG_ERROR,
    DIAG_INFO,
    DIAG_SRC_BUILD,
    DIAG_SRC_TEST,
    DIAG_WARNING,
    Diagnostic,
    ProblemFilter,
    ProblemStore,
    severity_label,
    source_label,
)
from flint.devtools.safe_fs import (
    SAFE_FS_MISSING,
    SAFE_FS_NOT_REGULAR,
    SAFE_FS_OK,
    SAFE_FS_TOO_LARGE,
    ConfinedPath,
    read_agent_file,
    resolve_confined_path,
    write_confined_durable_bytes,
)
from flint.devtools.tweaks import (
    TWEAK_ACTION,
    TWEAK_CHOICE,
    TWEAK_INTEGER,
    TWEAK_NUMBER,
    TWEAK_TOGGLE,
    TweakPanel,
)
from flint.ecs.world import Entity
from flint.input.input_map import (
    ACTION_AXIS1D,
    ACTION_AXIS2D,
    ACTION_BOOL,
    BIND_KEY,
    InputMap,
)
from flint.input.plugin import InputStateResource
from flint.ml.diff_material import MaterialFitConfig, fit_material_from_rgb
from flint.ml.neural_motion_bridge import (
    MotionBricksBridgeResource,
    MotionBricksWorker,
    make_default_soma_skeleton,
)
from flint.ai import BehaviorTreeComponent
from flint.audio.ambisonics import FoaBus
from flint.audio.biome_soundscape import BiomeSoundscapeGenerator, BiomeWeatherState
from flint.audio.convolution import StereoPartitionedConvolver, synthesize_procedural_room_ir
from flint.audio.foley import ModalFoleyBank
from flint.ml.flintgym import (
    GYM_ACT_DIM,
    GYM_DEFAULT_HIDDEN,
    GYM_OBS_DIM,
    BatchedRigidWorld,
    NeuralPolicyComponent,
)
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
from flint.gameplay.combat import CombatStateComponent, HitboxComponent, HurtboxComponent
from flint.gameplay.dialogue_quest import QuestLogComponent
from flint.gameplay.inventory_save import InventoryComponent
from flint.physics.destruction import fracture_box_voronoi
from flint.procedural.grammar_wfc import WfcGrid3D, WfcTileSet, build_wfc_settlement_mesh
from flint.procedural.terrain_graph import HydraulicErosionConfig, TerrainField, ThermalErosionConfig
from flint.procedural.world_recipe import (
    RECIPE_OP_BIOME_SCATTER,
    RECIPE_OP_SPLINE_CARVE,
    RECIPE_OP_TERRAIN,
    RECIPE_OP_WFC_SETTLEMENT,
    WorldRecipeGraph,
)
from flint.nav.plugin import NavPluginStateResource
from flint.physics.plugin import CharacterControllerComponent, ColliderComponent, PhysicsSyncStateResource
from flint.physics.world import TRIGGER_ENTER, TRIGGER_EXIT, TRIGGER_STAY, PhysicsWorld
from flint.platform.amdgpu import GpuBuffer
from flint.platform.audio import decode_wav
from flint.platform.vulkan import (
    ACCESS_HOST_READ,
    ACCESS_SHADER_READ,
    ACCESS_TRANSFER_READ,
    ACCESS_TRANSFER_WRITE,
    LAYOUT_SHADER_READ_ONLY,
    LAYOUT_TRANSFER_SRC,
    PIPELINE_COMPUTE,
    PIPELINE_HOST,
    PIPELINE_TRANSFER,
    get32,
)
from flint.platform.os import (
    env_now,
    env_value,
    file_size,
    get_time,
    is_directory,
    is_symlink,
    last_errno,
    list_directory,
    make_dirs,
    parent_directory,
    read_bytes,
    real_path,
    run_process_redirected,
    write_bytes,
    write_file_durable,
)
from flint.procedural.biome_scatter import BiomeExclusionZone, BiomeLayerRule, BiomeScatterGraph
from flint.procedural.layout_solver import (
    ARRANGE_ALONG_PATH,
    ARRANGE_GRID_ON,
    ARRANGE_NONE,
    ARRANGE_RING_AROUND,
    ARRANGE_SCATTER_ON,
    CONSTRAINT_DISTANCE_RANGE,
    CONSTRAINT_DROP_TO_SURFACE,
    CONSTRAINT_FACE_TARGET,
    CONSTRAINT_FLUSH_AGAINST,
    CONSTRAINT_KEEP_WALKABLE_CORRIDOR,
    CONSTRAINT_LINE_OF_SIGHT,
    CONSTRAINT_NO_OVERLAP,
    CONSTRAINT_ON_TOP_OF,
    LayoutArrangement,
    LayoutConstraint,
    LayoutEntityProxy,
    face_from_string,
    solve_layout,
)
from flint.procedural.model_assembly import ModelAssembly, ModelPartCache, evaluate_assembly_cached, evaluate_model_source, is_model_assembly
from flint.procedural.model_edit import read_model_declaration
from flint.procedural.model_recipe import parse_model_recipe
from flint.anim.char_refine import (
    align_feet_flat,
    align_skeleton_bind_pose,
    clean_dressed_character_weights,
    solve_fist_grip_socket,
    validate_character_model,
)
from flint.assets.glb_native import load_native_glb
from flint.vfx.asset_bank import VfxAssetBank
from flint.vfx.effect_tree import EffectTree
from flint.vfx.executor import evaluate_vfx_checklist, execute_effect_tree
from flint.vfx.recombine import recombine_effect_trees, vfx_preset_by_name
from flint.procedural.micro_materials import synthesize_micro_material
from flint.procedural.sdf_qa import (
    build_sculpt_study_graph,
    run_geometry_check_suite,
    run_sdf_stability_qa,
)
from flint.studio.explainer import ExplainerDeck, explainer_preset_by_name, route_explainer_topic
from flint.studio.explainer_html import export_explainer_html
from flint.studio.explainer_qa import run_explainer_qa
from flint.studio.exploded_view import (
    brep_to_exploded_assembly,
    exploded_assembly_to_deck,
    flscn_scene_to_explainer_deck,
    scene_or_glb_to_explainer_deck,
)
from flint.procedural.brep import BRepSolid, cad_preset_by_name
from flint.procedural.brep_query import brep_measure, brep_validate
from flint.procedural.step_export import (
    STEP_UNIT_M,
    STEP_UNIT_MM,
    STEP_UP_Y,
    STEP_UP_Z,
    StepExportConfig,
    export_brep_step,
)
from flint.anim.rig_pipe import eval_rig_pipe, render_rig_contact_sheet_png
from flint.ai.arena import ArenaReport, run_arena_benchmark
from flint.ai.game_verify import GameVerifyReport, verify_agent_env
from flint.ai.learning_envs import BigOWarehouseEnv, HarmonyChordBandEnv, PidRocketLanderEnv
from flint.procedural.brep import brep_to_mesh
from flint.procedural.mesh_quality import (
    analyze_mesh_quality,
    check_3d_printability_bvh,
    repair_mesh_topology,
    repair_mesh_watertight,
)
from flint.studio.expert_prompts import (
    get_expert_prompt,
    list_expert_prompts,
    lookup_scale_reference,
)
from flint.procedural.pbr_atlas import (
    export_pbr_bundle,
    recommend_pbr_for_object,
    search_pbr_atlas,
    synthesize_atlas_material,
    verify_pbr_set,
)
from flint.procedural.pbr_blend import blend_pbr_materials, parse_blend_mode
from flint.procedural.pbr_weather import apply_pbr_weathering, pbr_weather_preset
from flint.procedural.mesh_benchmark import FRAME_YUP, FRAME_ZUP, score_mesh_pair
from flint.procedural.dxf import DxfDocument, dxf_preset_by_name, dxf_to_brep_solids, parse_dxf
from flint.procedural.dxf_diff import diff_dxf_documents
from flint.studio.dxf_html import export_dxf_diff_html, export_dxf_viewer_html
from flint.studio.video_render import VideoRenderConfig, render_programmatic_video
from flint.studio.render_reel import ReelConfig, render_product_reel
from flint.studio.model_source import StudioModelSource
from flint.studio.motion_revision import revise_motion_asset
from flint.studio.revision_artifacts import publish_revision_artifact, revision_digest
from flint.render.model_review import render_model_contact_sheet, render_model_material_preview
from flint.procedural.sdf import SdfDcConfig, SdfGraph, contour_sdf
from flint.procedural.shapes import (
    box as proc_box,
    capsule as proc_capsule,
    cone as proc_cone,
    cylinder as proc_cylinder,
    disc as proc_disc,
    grid as proc_grid,
    icosahedron as proc_icosahedron,
    merge as proc_merge,
    sphere as proc_sphere,
    torus as proc_torus,
    torus_knot as proc_torus_knot,
)
from flint.procedural.textures import (
    TexCanvas,
    bake_pbr_maps,
    mat_clay,
    mat_clearcoat,
    mat_emissive,
    mat_glass,
    mat_iridescent,
    mat_pbr,
    mat_subsurface,
    mat_toon,
)
from flint.procedural.weathering import WeatheringConfig, bake_weathering_masks
from flint.render.aaa_npr_vfx import AaaImpactFrameParams, AaaShockwaveRing
from flint.render.aaa_post_tsr import CubeLut3D, make_lut3d_preset, parse_cube_lut_3d
from flint.render.aaa_renderer import FlintAaaVulkanRenderer
from flint.render.flip import flip_error_map, flip_heat_image, flip_mean
from flint.render.material_graph import MaterialAsset
from flint.render.octa_impostor import (
    bake_octa_impostor_atlas,
    export_impostor_atlas_pngs,
    raymarch_octa_impostor,
)
from flint.assets.city_gis import (
    CityDataset,
    build_yokohama_bay_demo_city,
    parse_citygml_buildings,
    parse_geojson_buildings,
)
from flint.camera.spline_sequencer import build_waterfront_flyover_path
from flint.procedural.urban_twilight import build_ferris_wheel_mesh, extrude_city_buildings_mesh
from flint.render.sunset_clouds import render_twilight_city_flyover
from flint.render.plugin import (
    EnvironmentComponent,
    MaterialOverrideComponent,
    MeshRendererComponent,
    PointLightComponent,
    SpotLightComponent,
)
from flint.render.render_world import ScalableRenderer
from flint.render.shader_dsl import SHADER_PARAM_KIND_FLOAT, ShaderDsl, select_f
from flint.render.simd_canvas import Camera3D, SimdCanvas, pack_argb
from flint.render.sketch_effects import (
    FlookLookdevProfile,
    STYLIZED_FX_CREASE_INK,
    STYLIZED_FX_CROSS_HATCH,
    STYLIZED_FX_HALFTONE,
    STYLIZED_FX_KUWAHARA,
    STYLIZED_FX_LUT3D,
    StylizedLookdevConfig,
)
from flint.render.stage_material import STAGE_MAT_CEL, STAGE_MAT_GLASS, STAGE_MAT_PBR, StageMaterial
from flint.render.surface_shader import (
    SURFACE_SHADING_PBR_MULTILOBE,
    SURFACE_SHADING_PBR_STANDARD,
    SURFACE_SHADING_UNLIT,
    SurfaceShader,
    SurfaceShaderInputs,
    SurfaceShaderOutputs,
)
from flint.scene.scene import Prefab, PrefabInstanceComponent, load_flprefab_bytes
from flint.scene.transform_hierarchy import GlobalTransform, LocalTransform, PrevGlobalTransform
from flint.sketch.stage_capture import TurntableConfig, compute_turntable_eye, write_animated_gif
from flint.studio.agent_bus import (
    APPROVAL_SRC_MCP_TOOL,
    GHOST_TRANSFORM,
    ROLE_SCENE_BUILDER,
    AgentGhostPreview,
    PendingApproval,
    agent_role_accent_rgba8,
)
from flint.studio.agent_critic import (
    AgentCritic,
    CriticMetrics,
    CriticVerdict,
    compute_hero_thirds_offset,
    compute_image_exposure_ratios,
    resample_argb_bilinear,
)
from flint.studio.agent_director import (
    ARTIFACT_SCENE_DIGEST,
    DirectorArtifact,
    DirectorGraph,
)
from flint.studio.agent_memory import (
    AgentMemoryStore,
    SceneEntitySnap,
    SceneSnapshotDigest,
)
from flint.studio.brush_tool import BrushToolState, brush_mode_from_name
from flint.studio.profiler_panel import ProfilerPanelState
from flint.studio.timeline_panel import TimelinePanelState
from flint.studio.picking import (
    VISBUF_INST_HIGH_MASK,
    VISBUF_MESHLET_MASK,
    VisBufferGpuPicker,
    decode_visbuffer_pick,
    encode_visbuffer_words,
)
from flint.studio.studio_app import (
    COLLIDER_BOX,
    COLLIDER_CAPSULE,
    COLLIDER_NONE,
    COLLIDER_SPHERE,
    COLLIDER_STATIC_MESH,
    PIE_PAUSED,
    PIE_PLAYING,
    PIE_STOPPED,
    SHADING_NPR_CEL,
    SHADING_PBR,
    SHADING_STYLIZED_VFX,
    TX_BATCH_EDIT,
    TX_PATCH_ENTITY,
    compute_studio_semantic_health,
    TX_SPAWN_ENTITY,
    EditorTransaction,
    FlintStudioState,
    StudioArtEnvState,
    StudioCachedProcMaterial,
    StudioEntityMetaComponent,
    StudioStyleComponent,
    _copy_proc_mat_dict,
    _resolve_flint_launcher_path,
    bake_procedural_to_glb,
    generate_procedural_forge_model,
)

from flint.procedural.foliage import PLANT_LOD_IMPOSTOR
from flint.studio.mcp_art import (
    _blit_pixels_into_canvas,
    _clamp_color_u8,
    _entity_world_aabb,
    _mcp_eval_shader_pbr,
    _render_studio_software_preview,
    _scene_world_bounds,
    dispatch_mcp_art_tool,
)
from flint.studio.mcp_assets import dispatch_mcp_assets_tool
from flint.studio.mcp_ecs import _resolve_entity_ref, dispatch_mcp_ecs_tool

def _tweak_kind_name(kind: Int) -> String:
    if kind == TWEAK_NUMBER:
        return "number"
    if kind == TWEAK_INTEGER:
        return "integer"
    if kind == TWEAK_TOGGLE:
        return "toggle"
    if kind == TWEAK_CHOICE:
        return "choice"
    if kind == TWEAK_ACTION:
        return "action"
    return "unknown"


def _append_tweaks_from_panel(
    panel: TweakPanel,
    source_tag: String,
    group_filter: String,
    mut seen_names: List[String],
    mut items_json: String,
    mut count: Int,
):
    for i in range(len(panel.tweaks)):
        ref t = panel.tweaks[i]
        if t.name in seen_names:
            continue
        var grp = t.group()
        if group_filter.byte_length() > 0 and grp != group_filter:
            continue
        seen_names.append(t.name)
        if count > 0:
            items_json += ","
        var opts_json = String("[")
        for oi in range(len(t.options)):
            if oi > 0:
                opts_json += ","
            opts_json += json_quote(t.options[oi])
        opts_json += "]"
        items_json += (
            '{"name":' + json_quote(t.name)
            + ',"group":' + json_quote(grp)
            + ',"kind":' + json_quote(_tweak_kind_name(t.kind))
            + ',"value":' + _fmt_json_f64(Float64(t.value))
            + ',"shown_value":' + json_quote(t.shown_value())
            + ',"default":' + _fmt_json_f64(Float64(t.default))
            + ',"min":' + _fmt_json_f64(Float64(t.min_value))
            + ',"max":' + _fmt_json_f64(Float64(t.max_value))
            + ',"step":' + _fmt_json_f64(Float64(t.step))
            + ',"options":' + opts_json
            + ',"dirty":' + ("true" if t.dirty else "false")
            + ',"source":' + json_quote(source_tag) + "}"
        )
        count += 1


def _extract_markdown_section(md: String, section_query: String) -> String:
    """Returns a section-indexed table of contents + requested section (or full doc when `section_query` is empty)."""
    var q = String(section_query.strip()).lower()
    var lines = md.split("\n")
    var toc = String("# Flint Art Recipes — Section Index\n")
    var section_body = String("")
    var in_match = False
    for i in range(len(lines)):
        var ln = String(lines[i])
        if ln.startswith("## "):
            var heading = String(ln[byte=3:ln.byte_length()])
            toc += "- " + heading + "\n"
            if q.byte_length() > 0:
                in_match = heading.lower().find(q) >= 0
        if in_match:
            section_body += ln + "\n"
    if q.byte_length() > 0 and section_body.byte_length() > 0:
        return toc + "\n" + section_body
    if md.byte_length() > 24000:
        return toc + "\n" + String(md[byte=0:24000]) + "\n... (use flint://docs/art_recipes#<section> to read a specific section)\n"
    return toc + "\n" + md



struct McpServerV2(Movable, McpTransportHandler):
    var initialized: Bool
    var requests_handled: Int
    var tool_calls_handled: Int
    var client_name: String
    var workspace_root: String
    var auth_token: String
    var session_authenticated: Bool
    var session_auth: McpSessionAuth
    var hmac_auth_enabled: Bool
    var director_session_id: String
    var director_stage_id: Int
    var director_role: UInt8
    var hmac_verified_count: UInt64
    var hmac_rejected_count: UInt64
    var last_auth_error: String
    var last_verified_seq: UInt64
    var _active_signed_envelope: String
    var trigger_event_cursor: Int
    var diagnostics_store: ProblemStore
    var tool_events: List[McpToolEvent]
    var next_event_seq: UInt64
    var gate_mode: Int
    var once_allow_tools: List[String]
    var session_allow_tools: List[String]
    var model_part_cache: ModelPartCache
    var proc_mesh_cache_keys: List[String]
    var proc_mesh_cache_mesh_ids: List[Int]
    var proc_mesh_cache_mat_ids: List[Int]
    var build_jobs: JobRunner
    """Async `code.build_hot_reload` jobs; finished by `code.build_status` on the UI thread."""
    var pending_build_ids: List[Int]
    var pending_build_rel_so: List[String]
    var pending_build_abs_so: List[String]
    var pending_build_deadline: List[Float64]
    var pending_build_owner: List[Int]
    var pending_build_kind: List[Int]
    """`MCP_PENDING_*` of each pending job (gameplay build, package, cook)."""
    var pending_build_extra: List[String]
    """Kind-specific JSON fields echoed in the finished result (profile, loose_assets, ...)."""
    var finished_build_results: Dict[Int, String]
    var finished_build_failed: Dict[Int, Bool]
    var finished_build_owner: Dict[Int, Int]
    var finished_build_order: List[Int]
    """Oldest-first ids of remembered results; only the last `MCP_MAX_FINISHED_BUILDS` are kept."""
    var client_peer_pids: Dict[Int, Int]
    """`SO_PEERCRED` pid of each socket connection (used to recognise Studio's own ACP agent)."""
    var dropped_client_keys: List[Int]
    """Connections closed since the host last called `take_dropped_clients`."""
    var approved_replay_keys: List[String]
    var approved_replay_results: List[String]
    var approved_replay_at: List[Float64]
    """Results of calls Studio re-ran after the user approved them, so the agent's identical retry
    gets the result instead of running the call a second time."""
    var _gate_bypass: Bool
    var _replay_step_id: UInt64
    var _last_outcome_json: String
    var _last_outcome_failed: Bool
    var client_sessions: List[McpClientSession]
    """Stored state of every client except the active one, whose state lives in the fields above."""
    var active_client_key: Int
    var _has_new_peer_pid: Bool
    var default_gate_mode: Int
    """Gate a newly connected socket client starts with. `MCP_GATE_MUTATING` unless the host chose
    otherwise with `set_gate_mode`: an agent Studio has not mapped never runs mutating tools unasked."""
    var turn_allow: Bool
    var protocol_version: String
    var require_initialize: Bool
    """Reject everything but `initialize`/`ping` until `initialize`. Always on for socket clients;
    `serve_stdio_loop` turns it on for its client. The in-process key-0 API stays lenient."""
    var cook_helper_exe: String
    """Executable that understands `MCP_COOK_WORKER_FLAG` (Studio sets its own `/proc/self/exe`). With it,
    socket-client cooks (including `force_recook`) always run in a child process, so the editor's frame
    loop never blocks even when `<engine>/build/flint-pack` was never built. Empty: only flint-pack."""
    var import_allow_dirs: List[String]
    """Directories outside the workspace that `asset.import` may read from (`allow_import_dir`,
    `FLINT_MCP_IMPORT_DIRS`). Everything else outside the workspace is refused."""
    var suppress_stdio_on_gpu_init: Bool
    """True in `--mcp-stdio` so lazy headless Vulkan initialization silences fd 1/2."""
    var _last_inline_images_b64: List[String]
    var _last_inline_images_mime: List[String]
    """Transient inline MCP `image` content blocks populated by visual/playtest tools during a single call."""
    var siglip: Optional[SiglipModel]
    var siglip_dir: String
    var anim: AnimToolState
    var gen: GenToolState

    def __init__(out self, workspace_root: String = ".", auth_token: String = ""):
        self.initialized = False
        self.requests_handled = 0
        self.tool_calls_handled = 0
        self.client_name = String("unknown-mcp-client")
        self.workspace_root = workspace_root if workspace_root.byte_length() > 0 else String(".")
        self.auth_token = auth_token
        self.session_authenticated = auth_token.byte_length() == 0
        self.session_auth = McpSessionAuth(UInt64(1))
        self.hmac_auth_enabled = False
        self.director_session_id = String("")
        self.director_stage_id = -1
        self.director_role = 0
        self.hmac_verified_count = 0
        self.hmac_rejected_count = 0
        self.last_auth_error = String("")
        self.last_verified_seq = 0
        self._active_signed_envelope = String("")
        self.trigger_event_cursor = 0
        self.diagnostics_store = ProblemStore()
        self.tool_events = List[McpToolEvent]()
        self.next_event_seq = 1
        self.gate_mode = MCP_GATE_AUTO
        self.once_allow_tools = List[String]()
        self.session_allow_tools = List[String]()
        self.model_part_cache = ModelPartCache()
        self.proc_mesh_cache_keys = List[String]()
        self.proc_mesh_cache_mesh_ids = List[Int]()
        self.proc_mesh_cache_mat_ids = List[Int]()
        self.build_jobs = JobRunner()
        self.pending_build_ids = List[Int]()
        self.pending_build_rel_so = List[String]()
        self.pending_build_abs_so = List[String]()
        self.pending_build_deadline = List[Float64]()
        self.pending_build_owner = List[Int]()
        self.pending_build_kind = List[Int]()
        self.pending_build_extra = List[String]()
        self.finished_build_results = Dict[Int, String]()
        self.finished_build_failed = Dict[Int, Bool]()
        self.finished_build_owner = Dict[Int, Int]()
        self.finished_build_order = List[Int]()
        self.client_peer_pids = Dict[Int, Int]()
        self.dropped_client_keys = List[Int]()
        self.approved_replay_keys = List[String]()
        self.approved_replay_results = List[String]()
        self.approved_replay_at = List[Float64]()
        self._gate_bypass = False
        self._replay_step_id = 0
        self._last_outcome_json = String()
        self._last_outcome_failed = False
        self.client_sessions = List[McpClientSession]()
        self.active_client_key = 0
        self.default_gate_mode = MCP_GATE_MUTATING
        self.turn_allow = False
        self.protocol_version = String(MCP_PROTOCOL_VERSION)
        self.require_initialize = False
        self.cook_helper_exe = String()
        self.import_allow_dirs = List[String]()
        self.suppress_stdio_on_gpu_init = False
        self._last_inline_images_b64 = List[String]()
        self._last_inline_images_mime = List[String]()
        self.siglip = None
        self.siglip_dir = String()
        self.anim = AnimToolState()
        self.gen = GenToolState()
        self._has_new_peer_pid = False
        var env_dirs = env_value("FLINT_MCP_IMPORT_DIRS")
        if env_dirs.byte_length() > 0:
            for part in env_dirs.split(":"):
                self.allow_import_dir(String(part))

    def poll_jobs(mut self, mut studio: FlintStudioState):
        """UI thread, every frame: commits finished async `anim.*` / `gen.*` work (undoable file
        writes, viewport refresh) and auto-syncs `SO_PEERCRED` director auth & dirty asset index."""
        if (
            studio.agent_runtime.has_pending_mcp_auth_binding
            or self._has_new_peer_pid
            or (studio.creative_asset_index_dirty and self.siglip)
        ):
            _ = self.sync_director_auth_sessions(studio)
            self._has_new_peer_pid = False
        self.anim.poll(studio)
        self.gen.poll(studio)

    def shutdown_jobs(mut self):
        """Cancels `gen.*` jobs after their current stage and waits for every worker thread."""
        self.gen.shutdown()
        self.anim.shutdown()

    def _attach_inline_png(mut self, png_bytes: List[UInt8]) -> Bool:
        """Encodes `png_bytes` as base64 and attaches an inline MCP `image/png` block if within cap."""
        if len(png_bytes) == 0 or len(png_bytes) > MAX_MCP_INLINE_IMAGE_BYTES:
            return False
        var total_b64 = 0
        for i in range(len(self._last_inline_images_b64)):
            total_b64 += self._last_inline_images_b64[i].byte_length()
        var est_b64 = ((len(png_bytes) + 2) // 3) * 4
        if total_b64 + est_b64 > (MAX_MCP_MESSAGE_BYTES - 262144):
            return False
        var b64 = base64_encode_list(png_bytes)
        if b64.byte_length() == 0:
            return False
        self._last_inline_images_b64.append(b64^)
        self._last_inline_images_mime.append(String("image/png"))
        return True

    def allow_import_dir(mut self, dir_path: String):
        """Lets `asset.import` read source files below `dir_path` (absolute; symlinks never followed)."""
        var d = String(dir_path.strip())
        if d.byte_length() == 0 or not d.startswith("/"):
            return
        while d.byte_length() > 1 and d.endswith("/"):
            var d_trim = String(d[byte = 0 : d.byte_length() - 1])
            d = d_trim^
        if d not in self.import_allow_dirs:
            self.import_allow_dirs.append(d)

    def set_client_turn_allowance(mut self, key: Int, on: Bool):
        """Host-driven "approve for turn": while set, `key`'s gated calls pass without a prompt."""
        if key == self.active_client_key:
            self.turn_allow = on
            return
        var si = self._find_stored(key)
        if si >= 0:
            self.client_sessions[si].turn_allow = on

    # ---- Per-client sessions ----
    @staticmethod
    def _sanitize_gate(mode: Int) -> Int:
        if mode == MCP_GATE_MUTATING or mode == MCP_GATE_ALL:
            return mode
        return MCP_GATE_AUTO

    def _find_stored(self, key: Int) -> Int:
        for i in range(len(self.client_sessions)):
            if self.client_sessions[i].client_key == key:
                return i
        return -1

    def select_client(mut self, key: Int):
        """Makes `key` the active client: its name, init flag, gate mode, per-client HMAC auth,
        bound Director session identity, and approvals are swapped into the server fields, so
        approvals or auth state for one agent never leak into another client."""
        if key == self.active_client_key:
            return
        var cur = McpClientSession(self.active_client_key, self.gate_mode)
        cur.client_name = self.client_name
        cur.initialized = self.initialized
        cur.trigger_event_cursor = self.trigger_event_cursor
        cur.turn_allow = self.turn_allow
        cur.protocol_version = self.protocol_version
        cur.session_auth = self.session_auth.copy()
        cur.hmac_auth_enabled = self.hmac_auth_enabled
        cur.session_authenticated = self.session_authenticated
        cur.director_session_id = self.director_session_id
        cur.director_stage_id = self.director_stage_id
        cur.director_role = self.director_role
        swap(cur.once_allow_tools, self.once_allow_tools)
        swap(cur.session_allow_tools, self.session_allow_tools)
        var si = self._find_stored(key)
        var nxt = self.client_sessions.pop(si) if si >= 0 else McpClientSession(key, self.default_gate_mode)
        if si < 0:
            nxt.session_authenticated = self.auth_token.byte_length() == 0
        self.client_sessions.append(cur^)
        self.active_client_key = key
        self.client_name = nxt.client_name
        self.initialized = nxt.initialized
        self.gate_mode = nxt.gate_mode
        self.trigger_event_cursor = nxt.trigger_event_cursor
        self.turn_allow = nxt.turn_allow
        self.protocol_version = nxt.protocol_version
        self.session_auth = nxt.session_auth.copy()
        self.hmac_auth_enabled = nxt.hmac_auth_enabled
        self.session_authenticated = nxt.session_authenticated
        self.director_session_id = nxt.director_session_id
        self.director_stage_id = nxt.director_stage_id
        self.director_role = nxt.director_role
        self._active_signed_envelope = String("")
        swap(self.once_allow_tools, nxt.once_allow_tools)
        swap(self.session_allow_tools, nxt.session_allow_tools)

    def forget_client(mut self, key: Int):
        """Drops a disconnected client's session; a later connection never inherits its approvals."""
        if key == 0:
            return
        if key == self.active_client_key:
            self.select_client(0)
        var si = self._find_stored(key)
        if si >= 0:
            _ = self.client_sessions.pop(si)
        try:
            if key in self.client_peer_pids:
                _ = self.client_peer_pids.pop(key)
        except:
            pass
        # Its approved-call results and in-flight builds die with it.
        var prefix = String(key) + "\x1f"
        var ri = len(self.approved_replay_keys) - 1
        while ri >= 0:
            if self.approved_replay_keys[ri].startswith(prefix):
                _ = self.approved_replay_keys.pop(ri)
                _ = self.approved_replay_results.pop(ri)
                _ = self.approved_replay_at.pop(ri)
            ri -= 1
        var bi = len(self.pending_build_ids) - 1
        while bi >= 0:
            if self.pending_build_owner[bi] == key:
                _ = self.build_jobs.cancel(self.pending_build_ids[bi])
                self._pop_pending(bi)
            bi -= 1
        self.dropped_client_keys.append(key)

    def take_dropped_clients(mut self) -> List[Int]:
        """Connection keys closed since the last call, so the host can release their agent sessions."""
        var out = List[Int]()
        swap(out, self.dropped_client_keys)
        return out^

    def set_client_peer_pid(mut self, key: Int, pid: Int):
        var prev = self.client_peer_pids.get(key, -1)
        self.client_peer_pids[key] = pid
        if pid > 0 and prev != pid:
            self._has_new_peer_pid = True

    def peer_pid_of(self, key: Int) -> Int:
        return self.client_peer_pids.get(key, -1)

    def _remember_build_result(mut self, bid: Int, failed: Bool, res: String):
        self.finished_build_results[bid] = res
        self.finished_build_failed[bid] = failed
        self.finished_build_owner[bid] = self.active_client_key
        self.finished_build_order.append(bid)
        while len(self.finished_build_order) > MCP_MAX_FINISHED_BUILDS:
            var old = self.finished_build_order.pop(0)
            try:
                if old in self.finished_build_results:
                    _ = self.finished_build_results.pop(old)
                if old in self.finished_build_failed:
                    _ = self.finished_build_failed.pop(old)
                if old in self.finished_build_owner:
                    _ = self.finished_build_owner.pop(old)
            except:
                pass

    def _pop_pending(mut self, k: Int):
        _ = self.pending_build_ids.pop(k)
        _ = self.pending_build_rel_so.pop(k)
        _ = self.pending_build_abs_so.pop(k)
        _ = self.pending_build_deadline.pop(k)
        _ = self.pending_build_owner.pop(k)
        _ = self.pending_build_kind.pop(k)
        _ = self.pending_build_extra.pop(k)

    def _start_async_job(
        mut self,
        kind: Int,
        job_kind: Int,
        title: String,
        argv: List[String],
        cwd: String,
        rel_path: String,
        abs_path: String,
        extra_json: String,
    ) -> Tuple[Bool, String]:
        """Starts `argv` in the background for the active socket client; `code.build_status` finishes it."""
        if len(self.pending_build_ids) >= MCP_MAX_PENDING_BUILDS:
            return (True, '{"ok":false,"error":"too many jobs in flight; poll code.build_status first"}')
        var jid = self.build_jobs.start_argv_job(job_kind, title, argv, cwd)
        if jid < 0:
            return (True, '{"ok":false,"error":' + json_quote("failed to start " + title) + "}")
        self.pending_build_ids.append(jid)
        self.pending_build_rel_so.append(rel_path)
        self.pending_build_abs_so.append(abs_path)
        self.pending_build_deadline.append(get_time() + MCP_ASYNC_BUILD_TIMEOUT_SEC)
        self.pending_build_owner.append(self.active_client_key)
        self.pending_build_kind.append(kind)
        self.pending_build_extra.append(extra_json)
        return (
            False,
            '{"ok":true,"pending":true,"build_id":' + String(jid) + ',"job":' + json_quote(title)
            + ',"poll":"code.build_status"}',
        )

    def _package_result_json(self, studio: FlintStudioState, abs_out: String, rel_out: String, extra: String) -> String:
        var manifest_path = abs_out + "/MANIFEST.txt"
        var run_sh_path = abs_out + "/run.sh"
        var pack_name = _resolve_packaged_flpk_name(manifest_path)
        var flpk_path = (abs_out + "/" + pack_name) if pack_name.byte_length() > 0 else String("")
        var has_flpk = flpk_path.byte_length() > 0 and file_size(flpk_path) > 0
        return (
            '{"ok":true,"output_dir":' + json_quote(rel_out)
            + ',"abs_output_dir":' + json_quote(abs_out)
            + ',"run_sh":' + json_quote(run_sh_path)
            + ',"has_assets_flpk":' + ("true" if has_flpk else "false")
            + ',"assets_flpk":' + json_quote(flpk_path if has_flpk else String(""))
            + ',"manifest":' + json_quote(manifest_path if file_size(manifest_path) > 0 else String(""))
            + extra
            + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}"
        )

    def tick_builds(mut self):
        """Called once per editor frame: drains build pipes (a chatty compiler can never stall on a
        full pipe while nobody polls), cancels builds past their deadline, and keeps reaping
        cancelled jobs (their process groups get SIGKILL after the grace period)."""
        if len(self.pending_build_ids) == 0:
            if self.build_jobs.reaping_count() > 0:
                _ = self.build_jobs.poll_all()
            return
        _ = self.build_jobs.poll_all()
        var now = get_time()
        for k in range(len(self.pending_build_ids)):
            if now > self.pending_build_deadline[k]:
                var bj = self.build_jobs.find_index(self.pending_build_ids[k])
                if bj >= 0 and self.build_jobs.jobs[bj].is_running():
                    _ = self.build_jobs.cancel(self.pending_build_ids[k])

    @staticmethod
    def call_fingerprint(client_key: Int, tool_name: String, args_json: String) -> String:
        """Identity of one exact call by one client: approvals are bound to it, never to the tool name."""
        return String(client_key) + "\x1f" + tool_name + "\x1f" + _canonical_args_json(args_json)

    def _take_replayed_result(mut self, fp: String) -> Tuple[Bool, String]:
        var now = get_time()
        var i = len(self.approved_replay_keys) - 1
        while i >= 0:
            if now - self.approved_replay_at[i] > MCP_APPROVED_REPLAY_TTL_SEC:
                _ = self.approved_replay_keys.pop(i)
                _ = self.approved_replay_results.pop(i)
                _ = self.approved_replay_at.pop(i)
            i -= 1
        for k in range(len(self.approved_replay_keys)):
            if self.approved_replay_keys[k] == fp:
                var res = self.approved_replay_results[k]
                _ = self.approved_replay_keys.pop(k)
                _ = self.approved_replay_results.pop(k)
                _ = self.approved_replay_at.pop(k)
                return (True, res^)
        return (False, String(""))

    def replay_approved_call(
        mut self,
        client_key: Int,
        tool_name: String,
        args_json: String,
        step_id: UInt64,
        target_editor_id: UInt64,
        mut studio: FlintStudioState,
        mut assets: AssetServer,
        mut pool: JobPool,
    ) -> String:
        return self._replay_approved(client_key, tool_name, args_json, step_id, target_editor_id, studio, assets, pool, False, 0)

    def replay_approved_call_with_renderer(
        mut self,
        client_key: Int,
        tool_name: String,
        args_json: String,
        step_id: UInt64,
        target_editor_id: UInt64,
        mut studio: FlintStudioState,
        mut assets: AssetServer,
        mut pool: JobPool,
        mut ren: FlintAaaVulkanRenderer,
    ) -> String:
        return self._replay_approved(
            client_key, tool_name, args_json, step_id, target_editor_id, studio, assets, pool, True, Int(Pointer(to=ren))
        )

    def _replay_approved(
        mut self,
        client_key: Int,
        tool_name: String,
        args_json: String,
        step_id: UInt64,
        target_editor_id: UInt64,
        mut studio: FlintStudioState,
        mut assets: AssetServer,
        mut pool: JobPool,
        has_renderer: Bool,
        ren_ptr: Int,
    ) -> String:
        """Runs a call the user approved in the Agents panel exactly as the agent sent it, attributed to
        that agent, and remembers the result so the agent's identical retry does not run it twice.
        `target_editor_id` re-targets the call at the entity the user saw, even if its slot moved."""
        var prev_key = self.active_client_key
        var prev_auth = self.session_authenticated
        self.select_client(client_key)
        self.session_authenticated = True
        var call_args = String(args_json.strip())
        if call_args.byte_length() < 2 or not call_args.startswith("{"):
            call_args = String("{}")
        if target_editor_id != 0:
            var ab = call_args.as_bytes()
            var body = String(unsafe_from_utf8=ab[1 : len(ab) - 1])
            var sep = "," if body.strip().byte_length() > 0 else ""
            call_args = '{"editor_id":' + String(target_editor_id) + sep + body + "}"
        var req = (
            '{"jsonrpc":"2.0","id":0,"method":"tools/call","params":{"name":'
            + json_quote(tool_name) + ',"arguments":' + call_args + "}}"
        )
        var raw = List[UInt8](capacity=req.byte_length())
        for b in req.as_bytes():
            raw.append(b)
        self._gate_bypass = True
        self._replay_step_id = step_id
        self._last_outcome_json = String("")
        var resp = self._handle_request_bytes(raw, studio, assets, pool, has_renderer, ren_ptr)
        self._gate_bypass = False
        self._replay_step_id = 0
        if self._last_outcome_json.byte_length() > 0:
            self.approved_replay_keys.append(Self.call_fingerprint(client_key, tool_name, args_json))
            self.approved_replay_results.append(self._last_outcome_json)
            self.approved_replay_at.append(get_time())
        self.select_client(prev_key)
        self.session_authenticated = prev_auth
        return resp^

    def client_keys(self) -> List[Int]:
        var out = List[Int]()
        out.append(self.active_client_key)
        for i in range(len(self.client_sessions)):
            out.append(self.client_sessions[i].client_key)
        return out^

    def client_name_of(self, key: Int) -> String:
        if key == self.active_client_key:
            return self.client_name
        var si = self._find_stored(key)
        return self.client_sessions[si].client_name if si >= 0 else String("")

    def _structured(self) -> Bool:
        """Whether the active client negotiated `structuredContent` / `outputSchema` (>= 2025-06-18)."""
        return mcp_version_has_structured_content(self.protocol_version)

    def client_initialized(self, key: Int) -> Bool:
        if key == self.active_client_key:
            return self.initialized
        var si = self._find_stored(key)
        return self.client_sessions[si].initialized if si >= 0 else False

    def set_client_gate_mode(mut self, key: Int, mode: Int):
        var m = Self._sanitize_gate(mode)
        if key == self.active_client_key:
            self.gate_mode = m
            return
        var si = self._find_stored(key)
        if si >= 0:
            self.client_sessions[si].gate_mode = m

    def allow_tool_once_for_client(mut self, key: Int, tool_name: String, args_json: String = ""):
        """One-shot grant for `key`. With `args_json` it only lets that exact call through; it always
        expires after `MCP_ONCE_GRANT_TTL_SEC`, so a forgotten grant cannot wave a later call through."""
        if tool_name.byte_length() == 0:
            return
        var grant = Self._grant_token(tool_name, args_json, get_time())
        if key == self.active_client_key:
            self.once_allow_tools.append(grant)
            return
        var si = self._find_stored(key)
        if si >= 0:
            self.client_sessions[si].once_allow_tools.append(grant)

    @staticmethod
    def _grant_token(tool_name: String, args_json: String, now: Float64) -> String:
        return mcp_grant_token(tool_name, args_json, now)

    def set_gate_mode(mut self, mode: Int):
        """Sets the gate for every client (and for clients that connect later)."""
        var m = Self._sanitize_gate(mode)
        self.default_gate_mode = m
        self.gate_mode = m
        for i in range(len(self.client_sessions)):
            self.client_sessions[i].gate_mode = m

    def allow_tool_once(mut self, tool_name: String, args_json: String = ""):
        if tool_name.byte_length() > 0:
            self.once_allow_tools.append(Self._grant_token(tool_name, args_json, get_time()))

    def allow_tool_session(mut self, tool_name: String):
        if tool_name.byte_length() > 0 and tool_name not in self.session_allow_tools:
            self.session_allow_tools.append(tool_name)

    def clear_session_allows(mut self):
        self.once_allow_tools.clear()
        self.session_allow_tools.clear()

    def _consume_gate_allowance(mut self, tool_name: String, is_mutating: Bool, args_json: String = "") -> Bool:
        if self._gate_bypass:
            return True
        if self.gate_mode == MCP_GATE_AUTO:
            return True
        if self.gate_mode == MCP_GATE_MUTATING and not is_mutating:
            return True
        if self.turn_allow:
            return True
        if tool_name in self.session_allow_tools:
            return True
        return mcp_consume_once_grant(self.once_allow_tools, tool_name, args_json, get_time())

    def _record_tool_event(mut self, var ev: McpToolEvent):
        ev.client_key = self.active_client_key
        ev.client_name = self.client_name
        ev.mcp_client_key = self.active_client_key
        ev.mcp_client_name = self.client_name
        if len(self.tool_events) >= MAX_MCP_TOOL_EVENTS:
            _ = self.tool_events.pop(0)
        self.tool_events.append(ev^)

    def peek_tool_event_count(self) -> Int:
        return len(self.tool_events)

    def take_tool_events(mut self) -> List[McpToolEvent]:
        var out = List[McpToolEvent]()
        swap(out, self.tool_events)
        return out^

    @staticmethod
    def _extract_auth_token(doc: JsonDocument) -> String:
        return mcp_extract_auth_token(doc)

    def _finish_gameplay_build(
        mut self,
        mut studio: FlintStudioState,
        compiled: Bool,
        build_ok: Bool,
        build_output: String,
        build_diags: List[Diagnostic],
        rel_so: String,
        abs_so: String,
    ) -> Tuple[Bool, String]:
        """Diagnostics JSON + hot-reload once a gameplay build is done (sync or async)."""
        var err_cnt = 0
        var warn_cnt = 0
        var diags_json = String("[")
        for di in range(len(build_diags)):
            ref d = build_diags[di]
            if d.severity == DIAG_ERROR:
                err_cnt += 1
            elif d.severity == DIAG_WARNING:
                warn_cnt += 1
            if di > 0:
                diags_json += ","
            diags_json += (
                '{"severity":'
                + json_quote(severity_label(d.severity))
                + ',"path":'
                + json_quote(d.path)
                + ',"line":'
                + String(d.line)
                + ',"col":'
                + String(d.col)
                + ',"message":'
                + json_quote(d.message)
                + "}"
            )
        diags_json += "]"

        if not build_ok:
            return (
                True,
                '{"ok":false,"compiled":false,"reloaded":false,"so_path":'
                + json_quote(rel_so)
                + ',"error_count":'
                + String(err_cnt)
                + ',"warning_count":'
                + String(warn_cnt)
                + ',"diagnostics":'
                + diags_json
                + ',"output":'
                + json_quote(build_output)
                + "}",
            )

        if (
            studio.project_root.byte_length() == 0
            and self.workspace_root.byte_length() > 0
            and not studio.hot_reload_host.trust_policy.requires_sig_check()
        ):
            studio.configure_hot_reload_trust_policy(self.workspace_root)
        var reloaded = studio.load_gameplay_plugin(abs_so)
        if not reloaded:
            return (
                True,
                '{"ok":false,"compiled":'
                + ("true" if compiled else "false")
                + ',"reloaded":false,"so_path":'
                + json_quote(rel_so)
                + ',"error":'
                + json_quote(studio.hot_reload_host.last_error)
                + ',"error_count":'
                + String(err_cnt)
                + ',"warning_count":'
                + String(warn_cnt)
                + ',"diagnostics":'
                + diags_json
                + "}",
            )

        return (
            False,
            '{"ok":true,"compiled":'
            + ("true" if compiled else "false")
            + ',"reloaded":true,"so_path":'
            + json_quote(rel_so)
            + ',"reload_generation":'
            + String(studio.hot_reload_host.reload_generation)
            + ',"reload_ms":'
            + _fmt_json_f64(studio.hot_reload_host.last_reload_ms)
            + ',"error_count":'
            + String(err_cnt)
            + ',"warning_count":'
            + String(warn_cnt)
            + ',"diagnostics":'
            + diags_json
            + ',"state_hash":'
            + json_quote(String(studio.state_hash()))
            + "}",
        )

    @staticmethod
    def _first_arg_node(
        doc: JsonDocument,
        args_node: Int,
        k0: String,
        k1: String = "",
        k2: String = "",
        k3: String = "",
        k4: String = "",
    ) -> Int:
        if args_node < 0 or args_node >= len(doc.nodes) or doc.nodes[args_node].kind != 5:
            return -1
        var n0 = doc.object_get(args_node, k0)
        if n0 >= 0:
            return n0
        if k1.byte_length() > 0:
            var n1 = doc.object_get(args_node, k1)
            if n1 >= 0:
                return n1
        if k2.byte_length() > 0:
            var n2 = doc.object_get(args_node, k2)
            if n2 >= 0:
                return n2
        if k3.byte_length() > 0:
            var n3 = doc.object_get(args_node, k3)
            if n3 >= 0:
                return n3
        if k4.byte_length() > 0:
            var n4 = doc.object_get(args_node, k4)
            if n4 >= 0:
                return n4
        return -1

    @staticmethod
    def _first_str_arg5(
        doc: JsonDocument,
        args_node: Int,
        k0: String,
        k1: String = "",
        k2: String = "",
        k3: String = "",
        k4: String = "",
    ) -> String:
        if args_node < 0 or args_node >= len(doc.nodes) or doc.nodes[args_node].kind != 5:
            return String()
        var ks = [k0, k1, k2, k3, k4]
        for i in range(5):
            if ks[i].byte_length() == 0:
                continue
            var nd = doc.object_get(args_node, ks[i])
            if nd >= 0 and doc.nodes[nd].kind == 3:
                var s = doc.text(nd, "")
                if s.byte_length() > 0:
                    return s
        return String()

    @staticmethod
    def _parse_size_or_vec3(doc: JsonDocument, node: Int, fallback: Vec3) -> Tuple[Bool, Vec3]:
        if node < 0 or node >= len(doc.nodes):
            return (True, fallback)
        if doc.nodes[node].kind == 2:
            var s = Float32(doc.nodes[node].number)
            if not isfinite(s) or s <= Float32(0.0):
                return (False, fallback)
            return (True, Vec3(s, s, s))
        var vr = _parse_vec3_arg(doc, node, fallback)
        if not vr[0]:
            return (False, fallback)
        if vr[1].x <= Float32(0.0) or vr[1].y <= Float32(0.0) or vr[1].z <= Float32(0.0):
            return (False, fallback)
        return vr

    @staticmethod
    def _color_vec3_to_argb(c: Vec3) -> UInt32:
        var r = _clamp_color_u8(c.x)
        var g = _clamp_color_u8(c.y)
        var b = _clamp_color_u8(c.z)
        return pack_argb(r, g, b, 255)

    @staticmethod
    def _record_art_tx(
        mut studio: FlintStudioState,
        primary_id: Int,
        var affected: List[Int],
        var before_blob: List[UInt8],
        prev_ids: List[Int],
        prev_primary: Int,
        prev_anchor: Int,
        prev_cam_pos: Vec3,
        prev_cam_target: Vec3,
        prev_fov: Float32,
        var prev_env: StudioArtEnvState,
        label: String,
    ):
        studio._ensure_editor_ids()
        if studio._suppress_undo_record or studio.pie.mode != PIE_STOPPED:
            return
        var after_blob = studio._capture_world_blob()
        if len(before_blob) == 0 or len(after_blob) == 0:
            return
        var tx = EditorTransaction(TX_BATCH_EDIT, primary_id, label)
        tx.affected_ids = affected^
        tx.before_world_blob = before_blob^
        tx.after_world_blob = after_blob^
        tx.prev_selected_id = prev_primary
        tx.next_selected_id = studio.selected_entity_id
        tx.prev_selected_ids = prev_ids.copy()
        tx.next_selected_ids = studio.selected_entity_ids.copy()
        tx.prev_anchor_id = prev_anchor
        tx.next_anchor_id = studio.selection_anchor_id
        tx.changes_art_view = True
        tx.prev_cam_pos = prev_cam_pos
        tx.prev_cam_target = prev_cam_target
        tx.prev_fov_y_deg = prev_fov
        tx.next_cam_pos = studio.cam_pos
        tx.next_cam_target = studio.cam_target
        tx.next_fov_y_deg = studio.fov_y_deg
        tx.prev_art_env = prev_env^
        tx.next_art_env = studio.art_env.copy()
        studio._push_undo(tx^)
        studio.redo_stack.clear()
        studio.mark_dirty(True)

    def _dispatch_tool_call(
        mut self,
        tool_name: String,
        doc: JsonDocument,
        args_node: Int,
        mut studio: FlintStudioState,
        mut assets: AssetServer,
        mut pool: JobPool,
        has_renderer: Bool,
        ren_ptr: Int,
    ) -> Tuple[Bool, String]:
        self.tool_calls_handled += 1
        return self._dispatch_tool_call_inner(
            tool_name, doc, args_node, studio, assets, pool, has_renderer, ren_ptr, record_undo=True
        )


    # ---- `McpSessionAuth` HMAC-SHA256 Anti-Replay Configuration ----

    def configure_hmac_auth(mut self, var auth: McpSessionAuth):
        """Enables mandatory FIPS 198-1 HMAC-SHA256 envelope & monotonic anti-replay verification."""
        self.session_auth = auth^
        self.hmac_auth_enabled = True
        self.session_authenticated = False
        self.last_auth_error = String("")

    def configure_hmac_secret(mut self, seed_entropy: UInt64 = 0, reject_replays: Bool = True):
        """Generates a fresh per-session ephemeral HMAC-SHA256 secret and enforces signed envelopes."""
        self.configure_hmac_auth(McpSessionAuth(seed_entropy, reject_replays))

    def configure_client_hmac_auth(mut self, client_key: Int, var auth: McpSessionAuth):
        """Configures isolated per-client HMAC-SHA256 auth on `client_key` without overwriting other clients."""
        if client_key == self.active_client_key:
            self.configure_hmac_auth(auth^)
            return
        var si = self._find_stored(client_key)
        if si < 0:
            var sess = McpClientSession(client_key, self.default_gate_mode)
            sess.session_auth = auth^
            sess.hmac_auth_enabled = True
            sess.session_authenticated = False
            self.client_sessions.append(sess^)
        else:
            self.client_sessions[si].session_auth = auth^
            self.client_sessions[si].hmac_auth_enabled = True
            self.client_sessions[si].session_authenticated = False

    def bind_client_director_session(
        mut self,
        client_key: Int,
        session_id: String,
        stage_id: Int,
        role: UInt8,
    ):
        """Binds a `DirectorGraph` `AgentSessionIdentity` to `client_key` for per-session tool authorization."""
        if client_key == self.active_client_key:
            self.director_session_id = session_id
            self.director_stage_id = stage_id
            self.director_role = role
            return
        var si = self._find_stored(client_key)
        if si < 0:
            var sess = McpClientSession(client_key, self.default_gate_mode)
            sess.director_session_id = session_id
            sess.director_stage_id = stage_id
            sess.director_role = role
            self.client_sessions.append(sess^)
        else:
            self.client_sessions[si].director_session_id = session_id
            self.client_sessions[si].director_stage_id = stage_id
            self.client_sessions[si].director_role = role

    def sync_director_auth_sessions(mut self, mut studio: FlintStudioState) -> Int:
        """Binds pooled authenticated `DirectorGraph` stage sessions in `studio.agent_runtime.acp_pool`
        onto real `McpServerV2` clients matched via `SO_PEERCRED` peer PID (and active stdio client),
        with zero synthetic `slot_key` bindings."""
        var count = 0
        var n_pool = len(studio.agent_runtime.acp_pool)
        var active_idx = studio.agent_runtime.active_pool_idx
        if active_idx < 0 or active_idx >= n_pool:
            active_idx = n_pool - 1
        if active_idx >= 0 and studio.agent_runtime.acp_pool[active_idx].session_id.byte_length() > 0:
            var sid = studio.agent_runtime.acp_pool[active_idx].session_id
            var st_id = studio.agent_runtime.acp_pool[active_idx].stage_id
            var role = studio.agent_runtime.acp_pool[active_idx].role
            self.configure_client_hmac_auth(
                self.active_client_key, studio.agent_runtime.acp_pool[active_idx].auth.clone_peer()
            )
            self.bind_client_director_session(self.active_client_key, sid, st_id, role)
            count += 1

        # Match live Unix socket clients via SO_PEERCRED `peer_pid` against spawned `acp_pool[idx]`
        # workers and `DirectorGraph` session identities.
        var matched_keys = List[Int]()
        var matched_slots = List[Int]()
        var matched_sids = List[String]()
        var matched_stages = List[Int]()
        var matched_roles = List[UInt8]()
        var d_opt = studio.app.resources.get_ptr[DirectorGraph]()
        for item in self.client_peer_pids.items():
            var ck = item.key
            var pid = item.value
            if pid <= 0:
                continue
            var slot_idx = studio.match_pool_slot_for_peer_pid(pid)
            if slot_idx >= 0 and slot_idx < len(studio.agent_runtime.acp_pool):
                matched_keys.append(ck)
                matched_slots.append(slot_idx)
                matched_sids.append(studio.agent_runtime.acp_pool[slot_idx].session_id)
                matched_stages.append(studio.agent_runtime.acp_pool[slot_idx].stage_id)
                matched_roles.append(studio.agent_runtime.acp_pool[slot_idx].role)
            elif d_opt:
                var di = d_opt.value()[unsafe_offset=0].find_session_by_pid(pid)
                if di >= 0:
                    ref d_id = d_opt.value()[unsafe_offset=0].sessions[di]
                    matched_keys.append(ck)
                    matched_slots.append(-1)
                    matched_sids.append(d_id.session_id)
                    matched_stages.append(d_id.stage_id)
                    matched_roles.append(d_id.role)
        for mi in range(len(matched_keys)):
            var ck = matched_keys[mi]
            var sidx = matched_slots[mi]
            if sidx >= 0 and sidx < len(studio.agent_runtime.acp_pool):
                self.configure_client_hmac_auth(ck, studio.agent_runtime.acp_pool[sidx].auth.clone_peer())
            self.bind_client_director_session(ck, matched_sids[mi], matched_stages[mi], matched_roles[mi])
            count += 1

        # Also flush any pending creative AssetIndex refresh triggered by `place_creative_result`
        # and persist to disk BEFORE clearing `creative_asset_index_dirty`.
        if studio.creative_asset_index_dirty and self.siglip:
            var runs_dir = (
                (studio.project_root + "/.flint/gen")
                if studio.project_root.byte_length() > 0
                else (self.workspace_root + "/.flint/gen")
            )
            try:
                _ = make_dirs(runs_dir)
                var cache = runs_dir + "/.siglip_" + self.siglip.value().name + ".flsg"
                var index = AssetIndex.open(cache, self.siglip.value())
                _ = index.update(self.siglip.value(), runs_dir)
                if index.save(cache):
                    studio.creative_asset_index_dirty = False
            except:
                pass

        studio.agent_runtime.has_pending_mcp_auth_binding = False
        self._has_new_peer_pid = False
        return count

    def disable_hmac_auth(mut self):
        """Disables HMAC envelope requirement (falls back to optional static `auth_token` dev mode)."""
        self.hmac_auth_enabled = False
        self.session_authenticated = self.auth_token.byte_length() == 0
        self.last_auth_error = String("")

    def peer_session_auth(self) -> McpSessionAuth:
        """Returns a peer `McpSessionAuth` sharing this server's ephemeral secret for client signing."""
        return self.session_auth.clone_peer()

    def is_hmac_authenticated(self) -> Bool:
        """True when HMAC-SHA256 envelope enforcement is active and the latest frame verified cleanly."""
        return (
            self.hmac_auth_enabled
            and self.hmac_verified_count > 0
            and self.last_auth_error.byte_length() == 0
        )

    # ---- `McpTransportHandler` Conformance ----

    def mcp_default_authed(self) -> Bool:
        return self.auth_token.byte_length() == 0 and (not self.hmac_auth_enabled)

    def mcp_set_client_peer_pid(mut self, key: Int, pid: Int):
        self.set_client_peer_pid(key, pid)

    def mcp_get_session_authenticated(self) -> Bool:
        return self.session_authenticated

    def mcp_set_session_authenticated(mut self, val: Bool):
        self.session_authenticated = val

    def mcp_select_client(mut self, key: Int):
        self.select_client(key)

    def mcp_forget_client(mut self, key: Int):
        self.forget_client(key)

    def mcp_handle_raw_frame(
        mut self,
        payload: List[UInt8],
        studio_ptr: Int,
        assets_ptr: Int,
        pool_ptr: Int,
        has_renderer: Bool,
        ren_ptr: Int,
    ) -> String:
        ref studio = Pointer[FlintStudioState, MutAnyOrigin](unsafe_from_address=studio_ptr)[unsafe_offset=0]
        ref assets = Pointer[AssetServer, MutAnyOrigin](unsafe_from_address=assets_ptr)[unsafe_offset=0]
        ref pool = Pointer[JobPool, MutAnyOrigin](unsafe_from_address=pool_ptr)[unsafe_offset=0]
        if studio.agent_runtime.has_pending_mcp_auth_binding or self._has_new_peer_pid:
            _ = self.sync_director_auth_sessions(studio)
            self._has_new_peer_pid = False
        return self._handle_request_bytes(payload, studio, assets, pool, has_renderer, ren_ptr)

    # ---- Modularized 4-Domain Studio MCP Tool Dispatch ----

    def submit_creative(mut self, mut studio: FlintStudioState, mut assets: AssetServer, mut pool: JobPool,
                        lane: CreativeWorkflow, title: String, options: String, background: Bool) raises -> String:
        var root = real_path(self.workspace_root)[1]
        var doc = model_inspector_json(options)
        if not doc.valid or doc.root < 0 or doc.nodes[doc.root].kind != 5:
            raise Error("Workflow options must be a JSON object")
        var id = _reserve(root)
        var relative = "creative/runs/"+id
        var dir = root+"/"+relative
        var name = title if title else lane.title
        save_creative_text(dir+"/request.json",'{"workflow":'+json_quote(lane.key)+',"title":'+json_quote(name)+',"options":'+json_text(doc,doc.root)+'}')
        _receipt(dir,"running",name,"")
        try:
            if not lane.tool:
                if background:
                    var exe = real_path("/proc/self/exe")
                    var args = List[String]()
                    args.append(exe[1])
                    args.append("--creative-worker")
                    args.append(root.copy())
                    args.append(id.copy())
                    if not studio.creative.process.start_argv(args,root,dir+"/worker.log"):
                        raise Error("Could not start native worker")
                    studio.creative.active_id = id.copy()
                else:
                    _ = run_creative_worker(root,id)
                return id
            var target = String("")
            var key = String("")
            if lane.key == "image" or lane.key == "multiview" or lane.key == "turntable":
                key = "output_path"
                target = "orbit.gif" if lane.key == "turntable" else "preview.png"
            elif lane.key == "mesh":
                key = "output_glb_path"
                target = "model.glb"
            elif lane.key == "scene-film":
                key = "output"
                target = "sequence"
            var input = model_inspector_json(_live_args(doc,key,relative+"/"+target))
            var result = self._dispatch_tool_call(lane.tool,input,input.root,studio,assets,pool,False,0)
            if result[0]:
                _receipt(dir,"failed",name,result[1])
            else:
                if lane.key == "blockout":
                    var base = studio.scene.save_flscnb_bytes(studio.app.world,studio.registry)
                    var snapshot = studio._compose_flscnb_with_art_meta(base)
                    if not snapshot[0] or not write_file_durable(dir+"/layout.flscnb",snapshot[1]):
                        raise Error("Could not save layout snapshot")
                    target = "layout.flscnb"
                if target and file_size(dir+"/"+target) < 0:
                    raise Error("The requested output is missing")
                _receipt(dir,"complete",name,target,result[1])
        except error:
            _receipt(dir,"failed",name,String(error))
        return id


    def _semantic_search(mut self, doc: JsonDocument, args_node: Int) -> Tuple[Bool, String]:
        var query = doc.text(doc.object_get(args_node, "query"), "")
        if query.byte_length() == 0:
            return (True, '{"ok":false,"error":"query is required"}')
        var k = max(1, min(100, doc.integer(doc.object_get(args_node, "k"), 8)))
        var do_update = doc.boolean(doc.object_get(args_node, "update_index"), True)
        var use_gpu = doc.boolean(doc.object_get(args_node, "use_gpu"), False)
        var raw_assets = doc.text(doc.object_get(args_node, "assets_dir"), ".")
        var raw_model = doc.text(doc.object_get(args_node, "model_dir"), "")
        var raw_cache = doc.text(doc.object_get(args_node, "cache_path"), "")
        var assets_dir: String
        var model_dir: String
        try:
            assets_dir = _sanitize_workspace_path(self.workspace_root, raw_assets, allow_root_dir=True)
            if raw_model.byte_length() > 0:
                model_dir = _sanitize_workspace_path(self.workspace_root, raw_model, allow_root_dir=False)
            else:
                model_dir = env_value("FLINT_SIGLIP_DIR")
        except e:
            return (True, '{"ok":false,"error":' + json_quote("sandbox rejected path: " + String(e)) + "}")
        if model_dir.byte_length() == 0:
            return (True, '{"ok":false,"error":"no model: pass model_dir inside workspace_root or set FLINT_SIGLIP_DIR"}')
        try:
            if not self.siglip or self.siglip_dir != model_dir:
                self.siglip = None
                self.siglip = SiglipModel.load(model_dir, use_gpu)
                self.siglip_dir = model_dir
            var cache: String
            if raw_cache.byte_length() > 0:
                cache = sanitize_output_path(self.workspace_root, raw_cache)
            else:
                cache = assets_dir + "/.siglip_" + self.siglip.value().name + ".flsg"
            var index = AssetIndex.open(cache, self.siglip.value())
            var rep_json = String("null")
            if do_update:
                var rep = index.update(self.siglip.value(), assets_dir)
                _ = index.save(cache)
                rep_json = (
                    '{"scanned":' + String(rep.scanned) + ',"embedded":' + String(rep.embedded)
                    + ',"cached":' + String(rep.reused) + ',"removed":' + String(rep.removed)
                    + ',"failed":' + String(rep.failed) + ',"seconds":' + String(rep.seconds) + "}"
                )
            var hits = index.search(self.siglip.value(), query, k)
            var arr = String("[")
            for i in range(len(hits)):
                if i > 0:
                    arr += ","
                arr += (
                    '{"path":' + json_quote(hits[i].path) + ',"kind":' + ('"glb"' if hits[i].kind == ASSET_GLB else '"png"')
                    + ',"probability":' + String(Float64(hits[i].prob)) + ',"logit":' + String(Float64(hits[i].logit)) + "}"
                )
            arr += "]"
            return (
                False,
                '{"ok":true,"model":' + json_quote(self.siglip.value().name) + ',"query":' + json_quote(query)
                + ',"assets":' + String(index.count()) + ',"index":' + rep_json + ',"results":' + arr + "}",
            )
        except e:
            return (True, '{"ok":false,"error":' + json_quote(String(e)) + "}")

    def _dispatch_tool_call_inner(
        mut self,
        tool_name: String,
        doc: JsonDocument,
        args_node: Int,
        mut studio: FlintStudioState,
        mut assets: AssetServer,
        mut pool: JobPool,
        has_renderer: Bool,
        ren_ptr: Int,
        record_undo: Bool = True,
    ) -> Tuple[Bool, String]:
        if is_anim_tool(tool_name):
            return dispatch_anim_tool(self.anim, self.workspace_root, tool_name, doc, args_node, studio)
        if is_gen_tool(tool_name):
            return dispatch_gen_tool(self.gen, self.workspace_root, tool_name, doc, args_node, studio)
        if tool_name == "assets.process_mesh":
            var raw_in = doc.text(doc.object_get(args_node, "input_glb_path"), "")
            var raw_out = doc.text(doc.object_get(args_node, "output_glb_path"), "")
            var kit = KitOptions(doc.text(doc.object_get(args_node, "op"), "stats"))
            kit.ratio = Float32(max(0.01, min(1.0, doc.number(doc.object_get(args_node, "ratio"), 0.5))))
            kit.target_vertices = max(0, doc.integer(doc.object_get(args_node, "target_vertices"), 0))
            kit.resolution = max(64, min(8192, doc.integer(doc.object_get(args_node, "resolution"), 1024)))
            kit.padding = max(0, min(16, doc.integer(doc.object_get(args_node, "padding"), 2)))
            var in_glb: String
            var out_mesh_glb = String("")
            try:
                in_glb = sanitize_output_path(self.workspace_root, raw_in)
                if raw_out.byte_length() > 0:
                    out_mesh_glb = sanitize_output_path(self.workspace_root, raw_out)
            except e:
                return (True, '{"ok":false,"error":' + json_quote("sandbox rejected path: " + String(e)) + "}")
            var kit_model = load_native_glb(in_glb)
            if len(kit_model.meshes) == 0:
                return (True, '{"ok":false,"error":' + json_quote("no meshes in " + in_glb) + "}")
            var kit_report: String
            try:
                kit_report = process_model(kit_model, kit)
            except e:
                return (True, '{"ok":false,"error":' + json_quote(String(e)) + "}")
            if out_mesh_glb.byte_length() > 0:
                var odir = parent_directory(out_mesh_glb)
                if odir.byte_length() > 0 and odir != ".":
                    _ = make_dirs(odir)
                if not write_native_glb(out_mesh_glb, kit_model):
                    return (True, '{"ok":false,"error":"failed to write output_glb_path"}')
            return (False, '{"ok":true,"output_glb_path":' + json_quote(out_mesh_glb) + ',"report":' + kit_report + "}")
        if tool_name == "assets.semantic_search":
            return self._semantic_search(doc, args_node)
        if tool_name == "creative.workflows":
            var rows = List[String]()
            for lane in creative_workflows():
                rows.append('{"workflow":'+json_quote(lane.key)+',"name":'+json_quote(lane.title)+',"defaults":'+lane.options+'}')
            return (False,'{"workflows":['+String(",").join(rows)+']}')
        if tool_name == "creative.run":
            var key = doc.text(doc.object_get(args_node,"workflow"))
            for lane in creative_workflows():
                if lane.key == key:
                    var opts = doc.object_get(args_node,"options")
                    try:
                        var id = self.submit_creative(studio,assets,pool,lane,doc.text(doc.object_get(args_node,"title")),json_text(doc,opts) if opts >= 0 else lane.options, False)
                        var receipt = parse_json(read_bytes(self.workspace_root+"/creative/runs/"+id+"/run.json"))
                        return (receipt.text(receipt.object_get(receipt.root,"state")) != "complete",'{"id":'+json_quote(id)+',"run":'+json_text(receipt,receipt.root)+'}')
                    except e:
                        return (True,'{"error":'+json_quote(String(e))+'}')
            return (True,'{"error":"Unknown creative workflow"}')
        if tool_name == "creative.place":
            var id = doc.text(doc.object_get(args_node, "id"))
            var step = doc.text(doc.object_get(args_node, "step"))
            try:
                studio.creative.refresh(self.workspace_root)
                if id not in studio.creative.runs:
                    raise Error("Unknown saved run")
                studio.creative.inspect(self.workspace_root, id)
                if step:
                    if step not in studio.creative.step_ids:
                        raise Error("Unknown production step")
                    for i in range(len(studio.creative.step_ids)):
                        if studio.creative.step_ids[i] == step:
                            studio.creative.step = i
                            studio.creative.inspect_step()
                            break
                var artifact = studio.creative.artifact
                if not artifact:
                    raise Error("This run has no completed artifact")
                var run_rel = "creative/runs/" + id + "/" + artifact
                _ = sanitize_output_path(self.workspace_root, run_rel)
                var eid = studio.place_creative_result(doc.integer(doc.object_get(args_node,"entity_id"),-1))
                var indexed = False
                if self.siglip and artifact.endswith(".glb"):
                    try:
                        var runs_dir = sanitize_output_path(self.workspace_root, "creative/runs")
                        var cache = runs_dir + "/.siglip_" + self.siglip.value().name + ".flsg"
                        var index = AssetIndex.open(cache, self.siglip.value())
                        _ = index.update(self.siglip.value(), runs_dir)
                        indexed = index.save(cache)
                    except:
                        indexed = False
                return (
                    False,
                    '{"ok":true,"entity_id":'
                    + String(eid)
                    + ',"asset_indexed":'
                    + ("true" if indexed else "false")
                    + "}",
                )
            except error:
                return (True, '{"ok":false,"error":'+json_quote(String(error))+'}')
        if tool_name == "creative.history":
            try:
                var dir = sanitize_output_path(self.workspace_root,"creative/runs")
                var rows = List[String]()
                for id in list_directory(dir):
                    var path = sanitize_output_path(self.workspace_root,"creative/runs/"+id+"/run.json")
                    if file_size(path) > 0:
                        var receipt = parse_json(read_bytes(path))
                        if receipt.valid:
                            rows.append('{"id":'+json_quote(id)+',"title":'+json_quote(receipt.text(receipt.object_get(receipt.root,"title")))+',"state":'+json_quote(receipt.text(receipt.object_get(receipt.root,"state")))+'}')
                return (False,'{"runs":['+String(",").join(rows)+']}')
            except e:
                return (True,'{"error":'+json_quote(String(e))+'}')
        if (
            tool_name == "ecs.query_entities"
            or tool_name == "ecs.inspect_components"
            or tool_name == "ecs.spawn_entity"
            or tool_name == "ecs.patch_components"
            or tool_name == "ecs.despawn_entity"
            or tool_name == "scene.save"
            or tool_name == "scene.load"
            or tool_name == "scene.set_entity_enabled"
            or tool_name == "entity.set_transform"
            or tool_name == "scene.batch_apply"
            or tool_name == "scene.inspect_semantic"
            or tool_name == "scene.solve_layout"
        ):
            return self._dispatch_ecs_scene_tool(
                tool_name, doc, args_node, studio, assets, pool, has_renderer, ren_ptr, record_undo
            )
        if (
            tool_name == "render.capture_viewport"
            or tool_name == "render.capture_multiview"
            or tool_name == "render.capture_turntable_gif"
            or tool_name == "render.inspect_gpu_frame"
            or tool_name == "render.configure_npr_cel"
            or tool_name == "render.trigger_post_fx"
            or tool_name == "render.set_atmosphere"
            or tool_name == "render.set_stylized_post"
            or tool_name == "render.unrender_fit"
            or tool_name == "render.certify_asset"
            or tool_name == "shader.compile_and_hotswap"
            or tool_name == "scene.set_mood"
            or tool_name == "material.assign"
            or tool_name == "material.create_procedural"
            or tool_name == "light.spawn"
            or tool_name == "camera.set_view"
            or tool_name == "procedural.generate_asset"
            or tool_name == "procedural.create_mesh"
            or tool_name == "procedural.eval_sdf"
            or tool_name == "procedural.biome_scatter"
            or tool_name == "studio.fit_material_from_image"
            or tool_name == "studio.publish_web"
            or tool_name == "studio.preview_neural_transition"
        ):
            return self._dispatch_art_procedural_tool(
                tool_name, doc, args_node, studio, assets, pool, has_renderer, ren_ptr, record_undo
            )
        if (
            tool_name == "assets.list_and_cook"
            or tool_name == "asset.revise_motion"
            or tool_name == "character.refine_and_qa"
            or tool_name == "vfx.compile_and_eval"
            or tool_name == "procedural.study_bake_and_qa"
            or tool_name == "studio.build_explainer_and_qa"
            or tool_name == "cad.build_and_export_step"
            or tool_name == "cad.import_step"
            or tool_name == "cad.assembly_step"
            or tool_name == "cad.cad_to_dxf_ortho"
            or tool_name == "anim.rig_pipe_eval"
            or tool_name == "ai.verify_and_arena_env"
            or tool_name == "mesh.analyze_and_repair"
            or tool_name == "studio.expert_prompt"
            or tool_name == "pbr.synth_weather_blend"
            or tool_name == "pbr.atlas_search"
            or tool_name == "mesh.benchmark_compare"
            or tool_name == "cad.dxf_diff_and_html"
            or tool_name == "cad.dxf_to_brep"
            or tool_name == "studio.render_programmatic_video"
            or tool_name == "studio.render_product_reel"
            or tool_name == "scene.import_sfm_poses"
            or tool_name == "assets.build_virtual_mesh"
            or tool_name == "asset.import"
            or tool_name == "asset.list"
            or tool_name == "prefab.spawn"
            or tool_name == "project.package"
        ):
            return self._dispatch_assets_cook_tool(
                tool_name, doc, args_node, studio, assets, pool, record_undo
            )
        if (
            tool_name == "physics.step_deterministic"
            or tool_name == "physics.raycast_query"
            or tool_name == "physics.trigger_events"
            or tool_name == "nav.bake"
            or tool_name == "nav.query_path"
            or tool_name == "anim.set_state"
            or tool_name == "audio.play"
            or tool_name == "tweaks.list"
            or tool_name == "tweaks.set"
            or tool_name == "studio.pie_control"
            or tool_name == "pie.inject_input"
            or tool_name == "pie.run_playtest"
            or tool_name == "studio.undo_redo"
            or tool_name == "code.build_hot_reload"
            or tool_name == "code.build_status"
            or tool_name == "code.diagnostics"
        ):
            return self._dispatch_code_pie_runtime_tool(
                tool_name, doc, args_node, studio, assets, pool, has_renderer, ren_ptr, record_undo
            )
        if (
            tool_name == "memory.read"
            or tool_name == "memory.write"
            or tool_name == "scene.diff_since"
            or tool_name == "director.plan"
            or tool_name == "director.step"
            or tool_name == "director.render_sequence"
            or tool_name == "director.scrub_and_capture"
            or tool_name == "studio.gate_define"
            or tool_name == "studio.ratchet_verify"
            or tool_name == "profiler.capture_frame_breakdown"
            or tool_name == "brush.configure_and_stroke"
            or tool_name == "brush.get_ai_region"
            or tool_name == "brush.csg_import_map"
            or tool_name == "brush.csg_audit"
            or tool_name == "brush.csg_export_recipe"
            or tool_name == "studio.generate_kimodo_motion"
            or tool_name == "ide.open"
            or tool_name == "world.build_recipe"
            or tool_name == "world.erode_terrain"
            or tool_name == "world.generate_wfc"
            or tool_name == "gameplay.configure_entity"
            or tool_name == "physics.make_destructible"
            or tool_name == "audio.configure_spatial"
            or tool_name == "audio.eval_cycles_pattern"
            or tool_name == "audio.inspect_spectrum_lufs"
            or tool_name == "studio.inspect_graph"
            or tool_name == "flook.set_wipe"
            or tool_name == "gym.control"
        ):
            return self._dispatch_studio2_tool(
                tool_name, doc, args_node, studio, has_renderer, ren_ptr
            )
        return (True, '{"ok":false,"error":' + json_quote("unknown tool: " + tool_name) + "}")

    def _dispatch_ecs_scene_tool(
        mut self,
        tool_name: String,
        doc: JsonDocument,
        args_node: Int,
        mut studio: FlintStudioState,
        mut assets: AssetServer,
        mut pool: JobPool,
        has_renderer: Bool,
        ren_ptr: Int,
        record_undo: Bool = True,
    ) -> Tuple[Bool, String]:
        var ecs_r = dispatch_mcp_ecs_tool(
            tool_name, doc, args_node, self.workspace_root, self.active_client_key, self.client_name, studio, record_undo
        )
        if ecs_r[0]:
            return (ecs_r[1], ecs_r[2])

        # 37. scene.batch_apply (single EditorTransaction, atomic rollback on failure, single approval gate)
        if tool_name == "scene.batch_apply":
            if studio.pie.mode != PIE_STOPPED:
                return (True, '{"ok":false,"error":"scene.batch_apply requires PIE to be stopped (PIE is active)"}')
            var ops_node = Self._first_arg_node(doc, args_node, "ops", "operations", "actions", "commands", "steps")
            if ops_node < 0 or doc.nodes[ops_node].kind != 4:
                return (True, '{"ok":false,"error":"ops (or operations) array is required"}')
            var n_ops = doc.array_size(ops_node)
            if n_ops <= 0 or n_ops > 512:
                return (True, '{"ok":false,"error":"ops array must contain 1..512 operations"}')
            var batch_label = Self._first_str_arg5(doc, args_node, "label")
            if batch_label.byte_length() == 0:
                batch_label = "Batch Apply (" + String(n_ops) + " ops)"

            var before_blob = studio._capture_world_blob()
            if len(before_blob) == 0:
                return (True, '{"ok":false,"error":"failed to snapshot world state for batch transaction"}')
            var prev_ids = studio.selected_entity_ids.copy()
            var prev_primary = studio.selected_entity_id
            var prev_anchor = studio.selection_anchor_id
            var prev_cam_pos = studio.cam_pos
            var prev_cam_target = studio.cam_target
            var prev_fov = studio.fov_y_deg
            var prev_env = studio.art_env.copy()
            var prev_proc_mats = _copy_proc_mat_dict(studio.proc_materials)

            var created_eids = List[Int]()
            var affected_eids = List[Int]()
            studio._suppress_undo_record = True
            var failed_idx = -1
            var failed_tool = String("")
            var failed_err = String("")

            for oi in range(n_ops):
                var op_node = doc.at(ops_node, oi)
                if op_node < 0 or doc.nodes[op_node].kind != 5:
                    failed_idx = oi
                    failed_err = "batch operation entry must be a JSON object"
                    break
                var op_tool = Self._first_str_arg5(doc, op_node, "tool", "name")
                if op_tool.byte_length() == 0:
                    failed_idx = oi
                    failed_err = "batch operation missing tool name"
                    break
                failed_tool = op_tool
                if not mcp_tool_allowed_in_batch(op_tool):
                    failed_idx = oi
                    failed_err = "tool not in scene.batch_apply allowlist: " + op_tool
                    break
                var op_args_node = Self._first_arg_node(doc, op_node, "arguments", "args", "params")
                if op_args_node >= 0 and doc.nodes[op_args_node].kind != 5:
                    failed_idx = oi
                    failed_err = "batch operation arguments must be a JSON object"
                    break
                var sub_res = self._dispatch_tool_call_inner(
                    op_tool,
                    doc,
                    op_args_node,
                    studio,
                    assets,
                    pool,
                    has_renderer,
                    ren_ptr,
                    record_undo=False,
                )
                if sub_res[0]:
                    failed_idx = oi
                    failed_err = sub_res[1]
                    var sb_bytes = List[UInt8](capacity=sub_res[1].byte_length())
                    for b in sub_res[1].as_bytes():
                        sb_bytes.append(b)
                    var edoc = parse_json(sb_bytes)
                    if edoc.valid and edoc.root >= 0:
                        var emsg = edoc.text(edoc.object_get(edoc.root, "error"), "")
                        if emsg.byte_length() > 0:
                            failed_err = emsg
                    break
                if sub_res[1].byte_length() > 0:
                    var rb = List[UInt8](capacity=sub_res[1].byte_length())
                    for b in sub_res[1].as_bytes():
                        rb.append(b)
                    var rdoc = parse_json(rb)
                    if rdoc.valid and rdoc.root >= 0 and rdoc.nodes[rdoc.root].kind == 5:
                        var eid_n = rdoc.object_get(rdoc.root, "entity_id")
                        if eid_n >= 0 and rdoc.nodes[eid_n].kind == 2:
                            var ce = rdoc.integer(eid_n, -1)
                            if ce >= 0:
                                created_eids.append(ce)
                                affected_eids.append(ce)
                        var seid_n = rdoc.object_get(rdoc.root, "spawned_entity_id")
                        if seid_n >= 0 and rdoc.nodes[seid_n].kind == 2:
                            var se = rdoc.integer(seid_n, -1)
                            if se >= 0:
                                created_eids.append(se)
                                affected_eids.append(se)

            if failed_idx >= 0:
                _ = studio._restore_world_blob(before_blob)
                studio._restore_selection(prev_ids, prev_primary, prev_anchor)
                studio.fov_y_deg = prev_fov
                studio.look_at(prev_cam_pos, prev_cam_target)
                studio.art_env = prev_env^
                studio.apply_art_env_to_renderer()
                studio._sync_art_camera_to_render_plugin()
                studio.proc_materials = prev_proc_mats^
                studio._sync_compat_view()
                studio.invalidate_capture_cache()
                studio._suppress_undo_record = False
                return (
                    True,
                    '{"ok":false,"error":' + json_quote(failed_err)
                    + ',"failed_index":' + String(failed_idx)
                    + ',"failed_tool":' + json_quote(failed_tool)
                    + ',"rolled_back":true'
                    + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}",
                )

            studio._suppress_undo_record = False

            var primary_id = affected_eids[0] if len(affected_eids) > 0 else -1
            Self._record_art_tx(
                studio,
                primary_id,
                affected_eids^,
                before_blob^,
                prev_ids,
                prev_primary,
                prev_anchor,
                prev_cam_pos,
                prev_cam_target,
                prev_fov,
                prev_env^,
                batch_label,
            )
            studio.invalidate_capture_cache()

            var eids_json = String("[")
            for ei in range(len(created_eids)):
                if ei > 0:
                    eids_json += ","
                eids_json += String(created_eids[ei])
            eids_json += "]"
            return (
                False,
                '{"ok":true,"applied":' + String(n_ops)
                + ',"entity_ids":' + eids_json
                + ',"undo_depth":' + String(len(studio.undo_stack))
                + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}",
            )


        return (True, '{"ok":false,"error":' + json_quote("unknown tool: " + tool_name) + "}")

    def _dispatch_art_procedural_tool(
        mut self,
        tool_name: String,
        doc: JsonDocument,
        args_node: Int,
        mut studio: FlintStudioState,
        mut assets: AssetServer,
        mut pool: JobPool,
        has_renderer: Bool,
        ren_ptr: Int,
        record_undo: Bool = True,
    ) -> Tuple[Bool, String]:
        var art_png = List[UInt8]()
        var art_r = dispatch_mcp_art_tool(
            tool_name,
            doc,
            args_node,
            self.workspace_root,
            self.suppress_stdio_on_gpu_init,
            art_png,
            self.proc_mesh_cache_keys,
            self.proc_mesh_cache_mat_ids,
            self.proc_mesh_cache_mesh_ids,
            studio,
            assets,
            has_renderer,
            ren_ptr,
            record_undo,
        )
        if len(art_png) > 0:
            _ = self._attach_inline_png(art_png)
        if art_r[0]:
            return (art_r[1], art_r[2])
        if tool_name == "studio.publish_web":
            return self._tool_studio_publish_web(doc, args_node, studio)
        if tool_name == "procedural.eval_sdf":
            return self._tool_procedural_eval_sdf(doc, args_node, studio, record_undo)
        if tool_name == "procedural.biome_scatter":
            return self._tool_procedural_biome_scatter(doc, args_node, studio, record_undo)
        if tool_name == "studio.fit_material_from_image":
            return self._tool_studio_fit_material_from_image(doc, args_node, studio, record_undo)
        if tool_name == "studio.preview_neural_transition":
            return self._tool_studio_preview_neural_transition(doc, args_node, studio)
        return (True, '{"ok":false,"error":' + json_quote("unknown tool: " + tool_name) + "}")

    def _dispatch_assets_cook_tool(
        mut self,
        tool_name: String,
        doc: JsonDocument,
        args_node: Int,
        mut studio: FlintStudioState,
        mut assets: AssetServer,
        mut pool: JobPool,
        record_undo: Bool = True,
    ) -> Tuple[Bool, String]:
        var asset_r = dispatch_mcp_assets_tool(tool_name, doc, args_node, self.workspace_root, studio)
        if asset_r[0]:
            return (asset_r[1], asset_r[2])
        # 7. assets.list_and_cook (strictly sandboxed inside `workspace_root`)
        if tool_name == "assets.list_and_cook":
            var raw_src_dir = doc.text(doc.object_get(args_node, "source_dir"), "")
            var raw_out_flpk = doc.text(doc.object_get(args_node, "output_flpk"), "")
            var raw_c_dir = doc.text(doc.object_get(args_node, "cache_dir"), DEFAULT_COOK_CACHE_DIR)
            var force_c = doc.boolean(doc.object_get(args_node, "force_recook"), False)

            var cook_json = String("null")
            if raw_out_flpk.byte_length() > 0 or raw_src_dir.byte_length() > 0:
                if raw_src_dir.byte_length() == 0 or raw_out_flpk.byte_length() == 0:
                    return (True, '{"ok":false,"error":"both source_dir and output_flpk are required when cooking"}')
                var src_dir: String
                var out_flpk: String
                var c_dir: String
                try:
                    src_dir = _sanitize_workspace_path(self.workspace_root, raw_src_dir, allow_root_dir=True)
                    out_flpk = sanitize_output_path(self.workspace_root, raw_out_flpk)
                    c_dir = _sanitize_workspace_path(self.workspace_root, raw_c_dir, allow_root_dir=False)
                except e:
                    return (True, '{"ok":false,"error":' + json_quote("sandbox rejected cook path: " + String(e)) + "}")

                if self.active_client_key != 0:
                    # Socket clients cook in a child process so the editor's frame loop never stalls for a
                    # whole cook; `code.build_status` mounts the archive when it is done. Studio's own
                    # executable (`cook_helper_exe`, always present and built from the same cooker) is
                    # preferred; `<engine>/build/flint-pack --cook` is the fallback (it has no force flag).
                    var cargv = List[String]()
                    if self.cook_helper_exe.byte_length() > 0 and file_size(self.cook_helper_exe) > 0:
                        cargv.append(self.cook_helper_exe)
                        cargv.append(String(MCP_COOK_WORKER_FLAG))
                        cargv.append(src_dir)
                        cargv.append(out_flpk)
                        cargv.append(c_dir)
                        cargv.append("1" if force_c else "0")
                    elif not force_c:
                        var launcher_c = _resolve_flint_launcher_path()
                        var pack_bin = String("")
                        if launcher_c.byte_length() > 0:
                            pack_bin = parent_directory(parent_directory(launcher_c)) + "/build/flint-pack"
                        if pack_bin.byte_length() > 0 and file_size(pack_bin) > 0:
                            cargv.append(pack_bin)
                            cargv.append("--cook")
                            cargv.append(src_dir)
                            cargv.append(out_flpk)
                            cargv.append("--cache-dir")
                            cargv.append(c_dir)
                    if len(cargv) > 0:
                        var ws_cwd = self.workspace_root
                        return self._start_async_job(
                            MCP_PENDING_COOK, JOB_KIND_COOK, "assets.cook", cargv, ws_cwd,
                            raw_out_flpk, out_flpk, String(""),
                        )
                # In-process / stdio callers (no frame loop to protect) cook inline and get the report now.
                var rep = cook_workspace(src_dir, out_flpk, pool, cache_dir=c_dir, force_recook=force_c)
                if rep.ok:
                    _ = assets.mount_flpk(out_flpk)
                cook_json = _cook_report_json(rep)

            return (
                False,
                '{"ok":true,"mounted_archives":' + String(len(assets.mounts))
                + ',"live_meshes":' + String(assets.meshes.live_count)
                + ',"live_textures":' + String(assets.textures.live_count)
                + ',"resident_bytes":' + String(assets.total_resident_bytes())
                + ',"hot_reloads":' + String(assets.hot_reloads_applied)
                + ',"cook_report":' + cook_json + "}",
            )


        # 19. asset.import
        if tool_name == "asset.import":
            var raw_src = _first_str_arg(doc, args_node, "source_path", "src_path", "path")
            var raw_dst = _first_str_arg(doc, args_node, "dest_path", "rel_path", "target_path")
            if raw_src.byte_length() == 0:
                return (True, '{"ok":false,"error":"source_path or path is required"}')
            if _has_forbidden_path_bytes(raw_src):
                return (True, '{"ok":false,"error":"forbidden byte in source path"}')
            try:
                _ = _split_and_reject_dotdot(raw_src)
            except e:
                return (True, '{"ok":false,"error":' + json_quote("sandbox rejected source_path: " + String(e)) + "}")

            if raw_dst.byte_length() == 0:
                if raw_src.startswith("/"):
                    return (True, '{"ok":false,"error":"dest_path is required when importing from absolute source_path"}')
                raw_dst = raw_src

            var abs_dst: String
            var rel_dst: String
            try:
                var san_dst = _sanitize_workspace_rel_and_abs(self.workspace_root, raw_dst, allow_root_dir=False)
                abs_dst = san_dst[0]
                rel_dst = san_dst[1]
            except e:
                return (True, '{"ok":false,"error":' + json_quote("sandbox rejected dest_path: " + String(e)) + "}")

            var lower_dst = FlintStudioState._ascii_lower(rel_dst)
            if not _is_supported_asset_ext(lower_dst):
                return (True, '{"ok":false,"error":' + json_quote("invalid destination asset extension: " + rel_dst) + "}")

            # The source must live in the workspace or in a directory the user allowed for imports
            # (`allow_import_dir` / `FLINT_MCP_IMPORT_DIRS`); it is opened one component at a time
            # with O_NOFOLLOW, so no symlink (anywhere on the path) can redirect the read.
            var abs_src: String
            var src_root = self.workspace_root
            if raw_src.startswith("/"):
                if _is_forbidden_abs_src(raw_src):
                    return (True, '{"ok":false,"error":"forbidden system source path rejected"}')
                abs_src = _normalize_abs_lexical(raw_src)
                if _is_forbidden_abs_src(abs_src) or _abs_path_has_hidden_segment(abs_src):
                    return (True, '{"ok":false,"error":"forbidden system source path rejected"}')
                var lower_src = FlintStudioState._ascii_lower(abs_src)
                if not _is_supported_asset_ext(lower_src):
                    return (True, '{"ok":false,"error":"invalid source asset extension"}')
                var ws_abs = self.workspace_root
                try:
                    ws_abs = _resolve_workspace_root(self.workspace_root)[0]
                except:
                    pass
                var found_root = abs_src.startswith(_strip_trailing_slashes(ws_abs) + "/")
                if found_root:
                    src_root = ws_abs
                else:
                    for di in range(len(self.import_allow_dirs)):
                        ref ad = self.import_allow_dirs[di]
                        if abs_src.startswith(ad + "/") or ad == "/":
                            src_root = ad
                            found_root = True
                            break
                if not found_root:
                    return (
                        True,
                        '{"ok":false,"error":"source_path is outside the workspace and the import allow-list (FLINT_MCP_IMPORT_DIRS)"}',
                    )
            else:
                try:
                    var san_src = _sanitize_workspace_rel_and_abs(self.workspace_root, raw_src, allow_root_dir=False)
                    abs_src = san_src[0]
                except e:
                    return (True, '{"ok":false,"error":' + json_quote("sandbox rejected source_path: " + String(e)) + "}")

            var src_read = read_agent_file(src_root, abs_src if raw_src.startswith("/") else raw_src, MCP_MAX_IMPORT_BYTES)
            if src_read[0] == SAFE_FS_MISSING:
                return (True, '{"ok":false,"error":"source asset file not found"}')
            if src_read[0] == SAFE_FS_NOT_REGULAR:
                return (True, '{"ok":false,"error":"source path must be a regular non-symlink file"}')
            if src_read[0] == SAFE_FS_TOO_LARGE:
                return (True, '{"ok":false,"error":"source asset is too large to import"}')
            if src_read[0] != SAFE_FS_OK:
                return (True, '{"ok":false,"error":' + json_quote("source_path rejected: " + src_read[2]) + "}")
            var raw_data = src_read[1].copy()
            var vres = FlintStudioState._validate_asset_payload(lower_dst, raw_data)
            if not vres[0]:
                return (True, '{"ok":false,"error":' + json_quote("asset validation failed: " + vres[1]) + "}")

            if abs_src != abs_dst:
                # Durable, confined replace: parents are created below the workspace without following
                # symlinks, then `.tmp` + fsync + rename + dir fsync, so a crash never leaves a torn asset.
                var dst_cp: ConfinedPath
                try:
                    dst_cp = resolve_confined_path(self.workspace_root, rel_dst)
                except e:
                    return (True, '{"ok":false,"error":' + json_quote("sandbox rejected dest_path: " + String(e)) + "}")
                var wr = write_confined_durable_bytes(dst_cp, raw_data)
                if not wr[0]:
                    return (True, '{"ok":false,"error":' + json_quote("failed to write imported asset: " + wr[1]) + "}")

            if assets.loose_root.byte_length() == 0:
                assets.loose_root = self.workspace_root
            assets.index_loose_directory()
            _ = assets._hot_reload_path(rel_dst)
            var app_srv = studio.app.resources.get_ptr_mut[AssetServer]()
            if app_srv:
                if app_srv.value()[].loose_root.byte_length() == 0:
                    app_srv.value()[].loose_root = self.workspace_root
                app_srv.value()[].index_loose_directory()
                _ = app_srv.value()[]._hot_reload_path(rel_dst)
            studio.asset_browser_scanned = False

            var kind = FlintStudioState._asset_kind_for_ext(lower_dst)
            var aref = AssetRef.from_path(rel_dst, kind)
            return (
                False,
                '{"ok":true,"rel_path":' + json_quote(rel_dst)
                + ',"path":' + json_quote(rel_dst)
                + ',"bytes":' + String(len(raw_data))
                + ',"asset_ref":' + aref.write_json() + "}",
            )


        # 20. asset.list
        if tool_name == "asset.list":
            var raw_dir = doc.text(doc.object_get(args_node, "dir"), "assets")
            if raw_dir.byte_length() == 0:
                raw_dir = "assets"
            var abs_dir: String
            var rel_dir: String
            try:
                var san_dir = _sanitize_workspace_rel_and_abs(self.workspace_root, raw_dir, allow_root_dir=True)
                abs_dir = san_dir[0]
                rel_dir = san_dir[1]
            except e:
                return (True, '{"ok":false,"error":' + json_quote("sandbox rejected dir: " + String(e)) + "}")

            if not is_directory(abs_dir, follow_symlinks=False):
                return (False, '{"ok":true,"count":0,"assets":[]}')

            var found_rels = List[String]()
            var dir_stack = List[String]()
            var rel_stack = List[String]()
            var depth_stack = List[Int]()
            dir_stack.append(abs_dir)
            rel_stack.append(rel_dir)
            depth_stack.append(0)
            while len(dir_stack) > 0:
                var cur_d = dir_stack.pop()
                var cur_r = rel_stack.pop()
                var cur_depth = depth_stack.pop()
                var names = list_directory(cur_d)
                for nm in names:
                    if (
                        nm == "."
                        or nm == ".."
                        or nm == ".git"
                        or nm == "build"
                        or nm == ".pixi"
                        or nm == "__pycache__"
                        or nm == ".agents"
                        or nm == "scenes"
                        or nm == "flint.toml"
                        or nm.endswith(".flmeta")
                    ):
                        continue
                    var full = cur_d + "/" + nm
                    if is_symlink(full):
                        continue
                    var rpath = (cur_r + "/" + nm) if cur_r.byte_length() > 0 else nm
                    if is_directory(full, follow_symlinks=False):
                        if cur_depth < 16:
                            dir_stack.append(full)
                            rel_stack.append(rpath)
                            depth_stack.append(cur_depth + 1)
                    else:
                        var low_nm = FlintStudioState._ascii_lower(nm)
                        if (
                            _is_supported_asset_ext(low_nm)
                            and not low_nm.endswith(".flscn")
                            and not low_nm.endswith(".flscnb")
                            and not low_nm.endswith(".flscene")
                        ):
                            found_rels.append(rpath)

            for i in range(1, len(found_rels)):
                var k = found_rels[i]
                var j = i - 1
                while j >= 0 and found_rels[j] > k:
                    found_rels[j + 1] = found_rels[j]
                    j -= 1
                found_rels[j + 1] = k

            var arr_json = String("[")
            for i in range(len(found_rels)):
                if i > 0:
                    arr_json += ","
                var rp = found_rels[i]
                var sz = file_size(self.workspace_root + "/" + rp)
                arr_json += (
                    '{"rel_path":' + json_quote(rp)
                    + ',"path":' + json_quote(rp)
                    + ',"bytes":' + String(max(0, sz)) + "}"
                )
            arr_json += "]"
            return (
                False,
                '{"ok":true,"count":' + String(len(found_rels))
                + ',"assets":' + arr_json + "}",
            )


        # 22. prefab.spawn
        if tool_name == "prefab.spawn":
            if studio.pie.mode != PIE_STOPPED:
                return (True, '{"ok":false,"error":"prefab.spawn requires PIE to be stopped (PIE is active)"}')
            var raw_pf = _first_str_arg(doc, args_node, "prefab_path", "path", "asset_path")
            if raw_pf.byte_length() == 0:
                return (True, '{"ok":false,"error":"prefab_path string is required"}')
            var p_node = doc.object_get(args_node, "position")
            var r_node = doc.object_get(args_node, "rotation")
            var s_node = doc.object_get(args_node, "scale")
            var p_res = _parse_vec3_arg(doc, p_node, Vec3(0.0, 0.0, 0.0))
            var r_res = _parse_quat_arg(doc, r_node, Quat(0.0, 0.0, 0.0, 1.0))
            var s_res = _parse_vec3_arg(doc, s_node, Vec3(1.0, 1.0, 1.0))
            if not (p_res[0] and r_res[0] and s_res[0]):
                return (True, '{"ok":false,"error":"invalid transform argument in prefab.spawn"}')

            var abs_pf: String
            var rel_pf: String
            try:
                var san_pf = _sanitize_workspace_rel_and_abs(self.workspace_root, raw_pf, allow_root_dir=False)
                abs_pf = san_pf[0]
                rel_pf = san_pf[1]
            except e:
                return (True, '{"ok":false,"error":' + json_quote("sandbox rejected prefab_path: " + String(e)) + "}")

            var ls = _lstat_mode_uid(abs_pf)
            if not ls[0] or (ls[1] & _S_IFMT) != UInt32(0o100000):
                return (True, '{"ok":false,"error":"prefab file not found"}')
            var raw_bytes = read_bytes(abs_pf)
            if len(raw_bytes) == 0:
                return (True, '{"ok":false,"error":"empty prefab file"}')
            var pf: Prefab
            try:
                pf = load_flprefab_bytes(raw_bytes)
            except e:
                return (True, '{"ok":false,"error":' + json_quote("invalid .flprefab payload: " + String(e)) + "}")
            if len(pf.nodes) == 0:
                return (True, '{"ok":false,"error":"prefab contains zero nodes"}')

            var before_blob = studio._capture_world_blob()
            var prev_ids = studio.selected_entity_ids.copy()
            var prev_primary = studio.selected_entity_id
            var prev_anchor = studio.selection_anchor_id
            var spawned: List[Entity]
            try:
                spawned = pf.instantiate(studio.app.world, studio.registry)
            except e:
                return (True, '{"ok":false,"error":' + json_quote("prefab instantiate failed: " + String(e)) + "}")
            if len(spawned) == 0:
                return (True, '{"ok":false,"error":"prefab instantiated zero entities"}')

            var pf_ref = AssetRef.from_path(rel_pf, ASSET_KIND_RAW)
            var aff = List[Int]()
            var eids_json = String("[")
            for si in range(len(spawned)):
                var se = spawned[si]
                var seid = Int(se.index)
                aff.append(seid)
                if si > 0:
                    eids_json += ","
                eids_json += String(seid)
                var nname = pf.nodes[si].name if si < len(pf.nodes) else (pf.name + "_" + String(si))
                if not studio.app.world.has[StudioEntityMetaComponent](se):
                    _ = studio.app.world.insert[StudioEntityMetaComponent](se, StudioEntityMetaComponent(name=nname))
                if not studio.app.world.has[StudioStyleComponent](se):
                    _ = studio.app.world.insert[StudioStyleComponent](se, StudioStyleComponent())
                if si < len(pf.nodes) and pf.nodes[si].parent_slot < 0:
                    var lt_opt = studio.app.world.get_ptr_mut[LocalTransform](se)
                    if lt_opt:
                        if p_node >= 0:
                            lt_opt.value()[unsafe_offset=0].translation = p_res[1]
                        if r_node >= 0:
                            lt_opt.value()[unsafe_offset=0].rotation = r_res[1]
                        if s_node >= 0:
                            lt_opt.value()[unsafe_offset=0].scale = s_res[1]
                    else:
                        _ = studio.app.world.insert[LocalTransform](se, LocalTransform(p_res[1], r_res[1], s_res[1]))
                var lt_cur = studio.app.world.get[LocalTransform](se) if studio.app.world.has[LocalTransform](se) else LocalTransform()
                var gt_cur = GlobalTransform.from_local(lt_cur)
                if not studio.app.world.has[GlobalTransform](se):
                    _ = studio.app.world.insert[GlobalTransform](se, gt_cur.copy())
                if not studio.app.world.has[PrevGlobalTransform](se):
                    _ = studio.app.world.insert[PrevGlobalTransform](se, PrevGlobalTransform(gt_cur^))
                if si == 0:
                    var pf_cur = studio.app.world.get_ptr_mut[PrefabInstanceComponent](se)
                    if pf_cur:
                        pf_cur.value()[unsafe_offset=0].prefab_ref = pf_ref.copy()
                    else:
                        _ = studio.app.world.insert[PrefabInstanceComponent](se, PrefabInstanceComponent(pf.name, pf_ref.copy(), 0))
            eids_json += "]"

            var root_eid = Int(spawned[0].index)
            studio._sync_ecs_and_physics()
            studio._record_world_tx(
                TX_SPAWN_ENTITY, root_eid, aff^, before_blob^, prev_ids, prev_primary, prev_anchor, "MCP Spawn Prefab " + pf.name
            )
            return (
                False,
                '{"ok":true,"entity_id":' + String(root_eid)
                + ',"entity_ids":' + eids_json
                + ',"name":' + json_quote(pf.name)
                + ',"prefab_path":' + json_quote(rel_pf)
                + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}",
            )


        # 27. project.package
        if tool_name == "project.package":
            if studio.pie.mode != PIE_STOPPED:
                return (True, '{"ok":false,"error":"project.package requires PIE to be stopped (PIE is active)"}')
            if args_node >= 0 and doc.nodes[args_node].kind != 5:
                return (True, '{"ok":false,"error":"arguments must be a JSON object"}')

            var raw_out = String("dist/package")
            var out_node = doc.object_get(args_node, "output_dir") if args_node >= 0 else -1
            if out_node < 0 and args_node >= 0:
                out_node = doc.object_get(args_node, "out_dir")
            if out_node >= 0:
                if doc.nodes[out_node].kind != 3:
                    return (True, '{"ok":false,"error":"output_dir must be a string"}')
                raw_out = doc.text(out_node, "")
                if raw_out.byte_length() == 0:
                    return (True, '{"ok":false,"error":"output_dir must be non-empty"}')

            var abs_out: String
            var rel_out: String
            try:
                var san = _sanitize_workspace_rel_and_abs(self.workspace_root, raw_out, allow_root_dir=False)
                abs_out = san[0]
                rel_out = san[1]
            except e:
                return (True, '{"ok":false,"error":' + json_quote("sandbox rejected output_dir: " + String(e)) + "}")

            var ls = _lstat_mode_uid(abs_out)
            if ls[0] and (ls[1] & _S_IFMT) != _S_IFDIR:
                return (True, '{"ok":false,"error":"output_dir exists and is not a directory"}')

            var profile = String("")
            var prof_node = doc.object_get(args_node, "profile") if args_node >= 0 else -1
            if prof_node >= 0:
                if doc.nodes[prof_node].kind != 3:
                    return (True, '{"ok":false,"error":"profile must be a string"}')
                profile = doc.text(prof_node, "")
                if profile.byte_length() > 0 and not FlintStudioState._is_valid_profile_name(profile):
                    return (True, '{"ok":false,"error":"invalid profile name"}')

            var loose_assets = False
            var loose_node = doc.object_get(args_node, "loose_assets") if args_node >= 0 else -1
            if loose_node >= 0:
                if doc.nodes[loose_node].kind != 1:
                    return (True, '{"ok":false,"error":"loose_assets must be a boolean"}')
                loose_assets = doc.boolean(loose_node, False)

            var target = String("")
            var tgt_node = doc.object_get(args_node, "target") if args_node >= 0 else -1
            if tgt_node >= 0:
                if doc.nodes[tgt_node].kind != 3:
                    return (True, '{"ok":false,"error":"target must be a string"}')
                target = doc.text(tgt_node, "")
                if target.byte_length() > 0:
                    if profile.byte_length() > 0:
                        return (True, '{"ok":false,"error":"cannot specify both profile and target"}')
                    if _has_forbidden_path_bytes(target) or target.startswith("-") or target.startswith("/") or target.find("..") >= 0:
                        return (True, '{"ok":false,"error":"invalid target"}')
                    var is_shorthand = (
                        target == "spark"
                        or target == "world"
                        or target == "studio"
                        or target == "cycles"
                        or target == "kms"
                        or target == "kms3d"
                    )
                    if not is_shorthand:
                        try:
                            _ = _sanitize_workspace_rel_and_abs(self.workspace_root, target, allow_root_dir=False)
                        except e:
                            return (True, '{"ok":false,"error":' + json_quote("invalid target: " + String(e)) + "}")

            var extra = (
                ',"profile":' + json_quote(profile)
                + ',"loose_assets":' + ("true" if loose_assets else "false")
            )
            if self.active_client_key != 0:
                # Socket clients: same `tools/flint.sh package` run, in the background.
                var proj = studio.project_root if studio.project_root.byte_length() > 0 else env_value("FLINT_STUDIO_PROJECT")
                while proj.byte_length() > 1 and proj.endswith("/"):
                    var proj_trim = String(proj[byte = 0 : proj.byte_length() - 1])
                    proj = proj_trim^
                if proj.byte_length() == 0 or not is_directory(proj):
                    return (True, '{"ok":false,"error":"no valid project_root is open"}')
                if target.byte_length() == 0 and file_size(proj + "/flint.toml") < 0:
                    return (True, '{"ok":false,"error":' + json_quote("project flint.toml not found in " + proj) + "}")
                var launcher = _resolve_flint_launcher_path()
                if launcher.byte_length() == 0:
                    return (True, '{"ok":false,"error":"could not locate tools/flint.sh launcher"}')
                var pargv = List[String]()
                pargv.append("/bin/bash")
                pargv.append(launcher)
                pargv.append("package")
                pargv.append("--out")
                pargv.append(abs_out)
                if profile.byte_length() > 0:
                    pargv.append("--profile")
                    pargv.append(profile)
                if loose_assets:
                    pargv.append("--loose-assets")
                if target.byte_length() > 0:
                    pargv.append("--target")
                    pargv.append(target)
                return self._start_async_job(
                    MCP_PENDING_PACKAGE, JOB_KIND_TASK, "project.package", pargv, proj, rel_out, abs_out, extra
                )

            var res = studio.package_project(
                output_dir=abs_out,
                profile=profile,
                loose_assets=loose_assets,
                target=target,
            )
            if not res[0]:
                return (True, '{"ok":false,"error":' + json_quote(res[1]) + "}")
            return (False, self._package_result_json(studio, abs_out, rel_out, extra))

        return (True, '{"ok":false,"error":' + json_quote("unknown tool: " + tool_name) + "}")

    def _dispatch_code_pie_runtime_tool(
        mut self,
        tool_name: String,
        doc: JsonDocument,
        args_node: Int,
        mut studio: FlintStudioState,
        mut assets: AssetServer,
        mut pool: JobPool,
        has_renderer: Bool = False,
        ren_ptr: Int = 0,
        record_undo: Bool = True,
    ) -> Tuple[Bool, String]:
        # 9. physics.step_deterministic (optional checkpoint output strictly sandboxed inside `workspace_root`)
        if tool_name == "physics.step_deterministic":
            if studio.pie.mode != PIE_STOPPED:
                return (True, '{"ok":false,"error":"physics.step_deterministic requires PIE to be stopped (PIE is active)"}')
            var ticks = max(1, min(3600, doc.integer(doc.object_get(args_node, "ticks"), 1)))
            var dt_raw = doc.number(doc.object_get(args_node, "dt"), 1.0 / 60.0)
            if not isfinite(dt_raw):
                return (True, '{"ok":false,"error":"invalid non-finite dt"}')
            var dt = Float32(max(0.0005, min(0.1, dt_raw)))
            var raw_out_cp = doc.text(doc.object_get(args_node, "output_path"), "")
            var safe_out_cp = String("")
            if raw_out_cp.byte_length() > 0:
                try:
                    safe_out_cp = sanitize_output_path(self.workspace_root, raw_out_cp)
                except e:
                    return (True, '{"ok":false,"error":' + json_quote("sandbox rejected output_path: " + String(e)) + "}")

            var done = studio.step_physics_deterministic(ticks, dt)
            if safe_out_cp.byte_length() > 0:
                var pdir = parent_directory(safe_out_cp)
                if pdir.byte_length() > 0 and pdir != ".":
                    _ = make_dirs(pdir)
                var w = BlobWriter()
                studio.serialize(w)
                var cp_bytes = pack_checkpoint_lz4(w)
                if not write_bytes(safe_out_cp, cp_bytes):
                    return (True, '{"ok":false,"error":"failed to write physics checkpoint"}')

            return (
                False,
                '{"ok":true,"ticks_advanced":' + String(done)
                + ',"sim_tick":' + String(studio.sim_tick)
                + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}",
            )


        # 10. physics.raycast_query
        if tool_name == "physics.raycast_query":
            var o_res = _parse_vec3_arg(doc, doc.object_get(args_node, "origin"), Vec3(0.0, 5.0, 0.0))
            var d_res = _parse_vec3_arg(doc, doc.object_get(args_node, "direction"), Vec3(0.0, -1.0, 0.0))
            var su_node = doc.object_get(args_node, "screen_u") if args_node >= 0 else -1
            var sv_node = doc.object_get(args_node, "screen_v") if args_node >= 0 else -1
            if su_node >= 0 or sv_node >= 0:
                # Screen-space query: a point in the scene panel (what a capture shows), cast from the
                # editor camera exactly as a mouse click there would be.
                var su = _parse_finite_f32_arg(doc, su_node, Float32(0.5))
                var sv = _parse_finite_f32_arg(doc, sv_node, Float32(0.5))
                if not (su[0] and sv[0]) or su[1] < 0.0 or su[1] > 1.0 or sv[1] < 0.0 or sv[1] > 1.0:
                    return (True, '{"ok":false,"error":"screen_u and screen_v must be numbers in 0..1"}')
                var pnl = studio.viewport_xf.panel_phys()
                var ray = studio.viewport_xf.ray_phys(
                    pnl.x + su[1] * pnl.w, pnl.y + sv[1] * pnl.h,
                    studio.cam_pos, studio.cam_fwd, studio.cam_right, studio.cam_up, studio.fov_y_deg,
                )
                o_res = (True, ray.origin)
                d_res = (True, ray.dir)
            if not (o_res[0] and d_res[0]):
                return (True, '{"ok":false,"error":"origin and direction must be [x,y,z]"}')
            var md_res = _parse_finite_f32_arg(doc, doc.object_get(args_node, "max_distance"), Float32(1000.0))
            if not md_res[0]:
                return (True, '{"ok":false,"error":"invalid max_distance"}')
            var max_d = max(Float32(0.01), md_res[1])
            var hit = studio.raycast_scene(o_res[1], d_res[1], max_d)
            var ename = String("")
            if hit.hit and hit.entity_id >= 0 and hit.entity_id < len(studio.entities):
                ename = studio.entities[hit.entity_id].name
            elif hit.hit and hit.entity_id == -2:
                ename = "__ground_plane__"
            return (
                False,
                '{"ok":true,"hit":' + ("true" if hit.hit else "false")
                + ',"entity_id":' + String(hit.entity_id)
                + ',"entity_name":' + json_quote(ename)
                + ',"distance":' + _fmt_json_f64(Float64(hit.distance if hit.hit else Float32(0.0)))
                + ',"point":' + _fmt_vec3_json(hit.point)
                + ',"normal":' + _fmt_vec3_json(hit.normal) + "}",
            )


        # 23. physics.trigger_events
        if tool_name == "physics.trigger_events":
            if studio.pie.mode == PIE_STOPPED:
                return (True, '{"ok":false,"error":"physics.trigger_events requires an active PIE session (PIE is stopped)"}')
            var filter_eid = -1
            if args_node >= 0:
                if doc.nodes[args_node].kind != 5:
                    return (True, '{"ok":false,"error":"arguments must be a JSON object"}')
                var eid_node = doc.object_get(args_node, "entity_id")
                if eid_node >= 0:
                    var parsed_eid = _parse_strict_json_int(doc, eid_node)
                    if not parsed_eid[0] or not studio.is_alive_id(parsed_eid[1]):
                        return (True, '{"ok":false,"error":"invalid or non-existent entity_id"}')
                    filter_eid = parsed_eid[1]

            studio._capture_pie_trigger_events()
            if self.trigger_event_cursor > studio._pie_trigger_buffer.total_seq:
                self.trigger_event_cursor = 0
            var evs = studio._pie_trigger_buffer.read_since(self.trigger_event_cursor)
            var evs_json = String("[")
            var cnt = 0
            for i in range(len(evs)):
                ref ev = evs[i]
                var trig_eid = ev.trigger_entity_id
                var body_eid = ev.entity_id
                if filter_eid >= 0 and trig_eid != filter_eid and body_eid != filter_eid:
                    continue
                var kind_s = String("unknown")
                if ev.kind == TRIGGER_ENTER:
                    kind_s = "enter"
                elif ev.kind == TRIGGER_STAY:
                    kind_s = "stay"
                elif ev.kind == TRIGGER_EXIT:
                    kind_s = "exit"
                if cnt > 0:
                    evs_json += ","
                evs_json += (
                    '{"kind":' + json_quote(kind_s)
                    + ',"trigger_id":' + String(ev.trigger_id)
                    + ',"body_id":' + String(ev.body_id)
                    + ',"trigger_entity_id":' + String(trig_eid)
                    + ',"entity_id":' + String(body_eid)
                    + ',"point":' + _fmt_vec3_json(ev.point) + "}"
                )
                cnt += 1
            evs_json += "]"
            return (False, '{"ok":true,"count":' + String(cnt) + ',"events":' + evs_json + "}")


        # 30. nav.bake
        if tool_name == "nav.bake":
            if args_node >= 0 and doc.nodes[args_node].kind != 5:
                return (True, '{"ok":false,"error":"arguments must be a JSON object"}')
            var poly_count = studio.bake_navmesh()
            return (
                False,
                '{"ok":true,"polygon_count":'
                + String(poly_count)
                + ',"state_hash":'
                + json_quote(String(studio.state_hash()))
                + "}",
            )


        # 26. nav.query_path
        if tool_name == "nav.query_path":
            if studio.pie.mode == PIE_STOPPED:
                return (True, '{"ok":false,"error":"nav.query_path requires an active PIE session (PIE is stopped)"}')
            if args_node < 0 or doc.nodes[args_node].kind != 5:
                return (True, '{"ok":false,"error":"arguments object is required"}')
            var start_node = doc.object_get(args_node, "start")
            var goal_node = doc.object_get(args_node, "goal")
            if start_node < 0 or goal_node < 0:
                return (True, '{"ok":false,"error":"start and goal 3-element numeric arrays are required"}')
            var start_res = _parse_vec3_arg(doc, start_node, Vec3())
            var goal_res = _parse_vec3_arg(doc, goal_node, Vec3())
            if not start_res[0] or not goal_res[0]:
                return (True, '{"ok":false,"error":"start and goal must be 3-element finite numeric arrays"}')
            var sr_res = _parse_finite_f32_arg(doc, doc.object_get(args_node, "search_radius"), Float32(10.0))
            if not sr_res[0] or sr_res[1] <= Float32(0.0):
                return (True, '{"ok":false,"error":"search_radius must be a positive finite number"}')

            var nav_opt = studio.app.resources.get_ptr[NavPluginStateResource]()
            if not nav_opt or not nav_opt.value()[unsafe_offset=0].baked or nav_opt.value()[unsafe_offset=0].navmesh.poly_count() == 0:
                _ = studio.bake_navmesh()
                nav_opt = studio.app.resources.get_ptr[NavPluginStateResource]()
            if not nav_opt:
                return (True, '{"ok":false,"error":"NavPluginStateResource unavailable"}')

            ref nav_state = nav_opt.value()[unsafe_offset=0]
            var path = nav_state.navmesh.find_path(start_res[1], goal_res[1], max(Float32(0.1), sr_res[1]))
            var wps_json = String("[")
            for wi in range(len(path.waypoints)):
                if wi > 0:
                    wps_json += ","
                wps_json += _fmt_vec3_json(path.waypoints[wi])
            wps_json += "]"
            return (
                False,
                '{"ok":true,"found":' + ("true" if path.found else "false")
                + ',"total_length":' + _fmt_json_f64(Float64(path.total_length))
                + ',"poly_count":' + String(nav_state.navmesh.poly_count())
                + ',"waypoints":' + wps_json + "}",
            )


        # 24. anim.set_state
        if tool_name == "anim.set_state":
            if studio.pie.mode == PIE_STOPPED:
                return (True, '{"ok":false,"error":"anim.set_state requires an active PIE session (PIE is stopped)"}')
            if args_node < 0 or doc.nodes[args_node].kind != 5:
                return (True, '{"ok":false,"error":"arguments object is required"}')
            var eid_node = doc.object_get(args_node, "entity_id")
            var parsed_eid = _parse_strict_json_int(doc, eid_node)
            if not parsed_eid[0]:
                return (True, '{"ok":false,"error":"invalid entity_id"}')
            var eid = parsed_eid[1]
            var ent = studio.resolve_entity(eid)
            if not ent.valid():
                return (True, '{"ok":false,"error":"invalid or non-existent entity_id"}')
            var state = _first_str_arg(doc, args_node, "state", "state_name", "clip")
            if state.byte_length() == 0:
                return (True, '{"ok":false,"error":"non-empty state string is required"}')

            var spd_res = _parse_finite_f32_arg(doc, doc.object_get(args_node, "speed"), Float32(1.0))
            if not spd_res[0]:
                return (True, '{"ok":false,"error":"speed must be a finite number"}')
            var pl_node = doc.object_get(args_node, "playing")
            if pl_node >= 0 and doc.nodes[pl_node].kind != 1:
                return (True, '{"ok":false,"error":"playing must be a boolean"}')
            var lp_node = doc.object_get(args_node, "loop")
            if lp_node >= 0 and doc.nodes[lp_node].kind != 1:
                return (True, '{"ok":false,"error":"loop must be a boolean"}')
            var playing = doc.boolean(pl_node, True)
            var loop = doc.boolean(lp_node, True)

            if not studio.app.world.has[AnimatorComponent](ent):
                _ = studio.app.world.insert[AnimatorComponent](
                    ent,
                    AnimatorComponent(clip_name=state, playing=playing, loop=loop, speed=spd_res[1]),
                )
            var clip_idx = -1
            var ac_opt = studio.app.world.get_ptr_mut[AnimatorComponent](ent)
            if ac_opt:
                ref ac = ac_opt.value()[unsafe_offset=0]
                ac.clip_name = state
                ac.playing = playing
                ac.loop = loop
                ac.speed = spd_res[1]
                ac.time = Float32(0.0)
                var ac_cache = studio.app.resources.get_ptr[AnimAssetCache]()
                if ac_cache:
                    ref cache = ac_cache.value()[unsafe_offset=0]
                    var st_low = FlintStudioState._ascii_lower(state)
                    var matched_graph_state = False
                    if ac.graph_id != 0:
                        var gi = cache.find_graph(ac.graph_id)
                        if gi >= 0:
                            for si in range(len(cache.graphs[gi].states)):
                                var sname = cache.graphs[gi].states[si].name
                                if sname == state or FlintStudioState._ascii_lower(sname) == st_low:
                                    ac.animator.set_manual_state(si)
                                    matched_graph_state = True
                                    break
                    if not matched_graph_state and ac.animator.configured():
                        for si in range(len(ac.animator.graph.states)):
                            var sname = ac.animator.graph.states[si].name
                            if sname == state or FlintStudioState._ascii_lower(sname) == st_low:
                                ac.animator.set_manual_state(si)
                                matched_graph_state = True
                                break
                    if not matched_graph_state:
                        ac.animator.clear_manual_state()
                    var sk_opt = studio.app.world.get_ptr[SkeletonComponent](ent)
                    if sk_opt and sk_opt.value()[unsafe_offset=0].model_id != 0:
                        var mi = cache.find_model(sk_opt.value()[unsafe_offset=0].model_id)
                        if mi >= 0:
                            ref mdl = cache.models[mi]
                            for ci in range(len(mdl.animations)):
                                var cname = mdl.animations[ci].name
                                if cname == state or FlintStudioState._ascii_lower(cname) == st_low:
                                    ac.clip_index = ci
                                    break
                clip_idx = ac.clip_index
            studio._sync_compat_view()
            return (
                False,
                '{"ok":true,"entity_id":' + String(eid)
                + ',"state":' + json_quote(state)
                + ',"playing":' + ("true" if playing else "false")
                + ',"clip_index":' + String(clip_idx) + "}",
            )


        # 25. audio.play
        if tool_name == "audio.play":
            if studio.pie.mode == PIE_STOPPED:
                return (True, '{"ok":false,"error":"audio.play requires an active PIE session (PIE is stopped)"}')
            if args_node < 0 or doc.nodes[args_node].kind != 5:
                return (True, '{"ok":false,"error":"arguments object is required"}')
            var raw_path = _first_str_arg(doc, args_node, "asset_path", "path", "sound")
            if raw_path.byte_length() == 0:
                raw_path = _first_str_arg(doc, args_node, "clip")
            if raw_path.byte_length() == 0:
                return (True, '{"ok":false,"error":"asset_path is required"}')
            var abs_path: String
            var rel_path: String
            try:
                var san = _sanitize_workspace_rel_and_abs(self.workspace_root, raw_path, allow_root_dir=False)
                abs_path = san[0]
                rel_path = san[1]
            except e:
                return (True, '{"ok":false,"error":' + json_quote(String(e)) + "}")

            var st = _lstat_mode_uid(abs_path)
            if not st[0] or (st[1] & _S_IFMT) != UInt32(0o100000):
                return (True, '{"ok":false,"error":"audio file does not exist or is not a regular file"}')
            var lower_rel = FlintStudioState._ascii_lower(rel_path)
            if not (lower_rel.endswith(".wav") or lower_rel.endswith(".qoa")):
                return (True, '{"ok":false,"error":"audio.play supports only .wav and .qoa files"}')

            var vol_res = _parse_finite_f32_arg(doc, doc.object_get(args_node, "volume"), Float32(1.0))
            if not vol_res[0]:
                return (True, '{"ok":false,"error":"volume must be a finite number"}')
            var pch_res = _parse_finite_f32_arg(doc, doc.object_get(args_node, "pitch"), Float32(1.0))
            if not pch_res[0]:
                return (True, '{"ok":false,"error":"pitch must be a finite number"}')
            var lp_node = doc.object_get(args_node, "looping")
            if lp_node >= 0 and doc.nodes[lp_node].kind != 1:
                return (True, '{"ok":false,"error":"looping must be a boolean"}')
            var looping = doc.boolean(lp_node, False)
            var pos_node = doc.object_get(args_node, "position")
            var pos_res = _parse_vec3_arg(doc, pos_node, Vec3())
            if not pos_res[0]:
                return (True, '{"ok":false,"error":"position must be a 3-element finite numeric array"}')

            var aud_opt = studio.app.resources.get_ptr_mut[AudioServer]()
            if not aud_opt:
                return (True, '{"ok":false,"error":"AudioServer resource unavailable"}')
            ref aud_srv = aud_opt.value()[unsafe_offset=0]
            var aid = aud_srv.load_audio_cached(abs_path)
            if aid < 0:
                return (True, '{"ok":false,"error":"failed to decode audio file"}')
            var vol = max(Float32(0.0), min(Float32(4.0), vol_res[1]))
            var pch = max(Float32(0.1), min(Float32(4.0), pch_res[1]))
            var h = (
                aud_srv.play_3d(aid, pos_res[1], Vec3(), vol, pch, BUS_SFX, looping)
                if pos_node >= 0
                else aud_srv.play_2d(aid, vol, pch, Float32(0.0), BUS_SFX, looping)
            )
            return (
                False,
                '{"ok":true,"asset_path":' + json_quote(rel_path)
                + ',"asset_id":' + String(aid)
                + ',"slot":' + String(Int(h.slot))
                + ',"generation":' + String(Int(h.generation)) + "}",
            )


        # 11. studio.pie_control
        if tool_name == "studio.pie_control":
            var act = doc.text(doc.object_get(args_node, "action"), "play")
            var ticks = max(1, min(3600, doc.integer(doc.object_get(args_node, "ticks"), 1)))
            var restored_exact = False
            var was_stopped = studio.pie.mode == PIE_STOPPED
            if act == "play":
                if not studio.pie_play():
                    return (True, '{"ok":false,"error":"pie_play failed"}')
                if was_stopped:
                    self.trigger_event_cursor = studio._pie_trigger_buffer.total_seq
            elif act == "pause":
                _ = studio.pie_pause()
            elif act == "step":
                if was_stopped:
                    self.trigger_event_cursor = studio._pie_trigger_buffer.total_seq
                _ = studio.pie_step(ticks)
                studio.invalidate_capture_cache()
            elif act == "stop":
                try:
                    restored_exact = studio.pie_stop()
                except:
                    return (True, '{"ok":false,"error":"pie_stop LZ4 verification failed"}')
                self.trigger_event_cursor = studio._pie_trigger_buffer.total_seq
                studio.invalidate_capture_cache()
            else:
                return (True, '{"ok":false,"error":"unknown PIE action"}')

            var m_str = "playing" if studio.pie.mode == PIE_PLAYING else ("paused" if studio.pie.mode == PIE_PAUSED else "stopped")
            return (
                False,
                '{"ok":true,"pie_mode":' + json_quote(m_str)
                + ',"ticks_simulated":' + String(studio.pie.ticks_simulated)
                + ',"restored_exact":' + ("true" if restored_exact else "false")
                + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}",
            )


        # 12. studio.undo_redo
        if tool_name == "studio.undo_redo":
            if studio.pie.mode != PIE_STOPPED:
                return (True, '{"ok":false,"error":"studio.undo_redo requires PIE to be stopped (PIE is active)"}')
            var act = doc.text(doc.object_get(args_node, "action"), "undo")
            var steps = max(1, min(1024, doc.integer(doc.object_get(args_node, "steps"), 1)))
            var applied = 0
            # A socket agent may only undo / redo its own entries: stepping over the user's (or another
            # agent's) edits would silently throw their work away. It stops at the first foreign entry.
            var caller = studio._active_tx_agent_id
            var own_only = self.active_client_key != 0 and caller > 0
            var stopped_at_foreign = False
            if act == "undo":
                for _ in range(steps):
                    if own_only and len(studio.undo_stack) > 0 and studio.undo_stack[len(studio.undo_stack) - 1].agent_id != caller:
                        stopped_at_foreign = True
                        break
                    if studio.undo():
                        applied += 1
                    else:
                        break
            elif act == "redo":
                for _ in range(steps):
                    if own_only and len(studio.redo_stack) > 0 and studio.redo_stack[len(studio.redo_stack) - 1].agent_id != caller:
                        stopped_at_foreign = True
                        break
                    if studio.redo():
                        applied += 1
                    else:
                        break
            else:
                return (True, '{"ok":false,"error":"action must be undo or redo"}')
            if stopped_at_foreign and applied == 0:
                return (True, '{"ok":false,"error":"the next entry was made by the user or another agent; only your own edits can be undone or redone"}')
            return (
                False,
                '{"ok":true,"action":' + json_quote(act)
                + ',"applied_steps":' + String(applied)
                + ',"undo_depth":' + String(len(studio.undo_stack))
                + ',"redo_depth":' + String(len(studio.redo_stack))
                + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}",
            )


        # 28. code.build_hot_reload
        if tool_name == "code.build_hot_reload":
            if args_node >= 0 and doc.nodes[args_node].kind != 5:
                return (True, '{"ok":false,"error":"arguments must be a JSON object"}')

            var reload_only = False
            if args_node >= 0:
                var ro_node = doc.object_get(args_node, "reload_only")
                if ro_node >= 0:
                    if doc.nodes[ro_node].kind != 1:
                        return (True, '{"ok":false,"error":"reload_only must be a boolean"}')
                    reload_only = doc.boolean(ro_node, False)

            var raw_entry = _first_str_arg(doc, args_node, "entry_path", "entry", "source_path")
            if raw_entry.byte_length() == 0:
                raw_entry = String("src/gameplay.mojo")
            var raw_so = _first_str_arg(doc, args_node, "output_so", "so_path", "output_path")
            if raw_so.byte_length() == 0:
                raw_so = String("build/gameplay.so")

            var abs_entry: String
            var abs_so: String
            var rel_so: String
            try:
                abs_entry = _sanitize_workspace_rel_and_abs(
                    self.workspace_root, raw_entry, allow_root_dir=False
                )[0]
                var so_san = _sanitize_workspace_rel_and_abs(
                    self.workspace_root, raw_so, allow_root_dir=False
                )
                abs_so = so_san[0]
                rel_so = so_san[1]
            except e:
                return (
                    True,
                    '{"ok":false,"error":' + json_quote("sandbox rejected path: " + String(e)) + "}",
                )
            # Only build products are written or loaded: a `.so` under `build/`, compiled from a `.mojo`
            # source. Anything else would let a tool call overwrite workspace files (or the toolchain)
            # with compiler output, or `dlopen` an arbitrary library.
            if not rel_so.startswith("build/") or not rel_so.endswith(".so"):
                return (True, '{"ok":false,"error":"output_so must be a .so file under build/"}')
            if not reload_only and not raw_entry.endswith(".mojo"):
                return (True, '{"ok":false,"error":"entry_path must be a .mojo source file"}')

            var opt_level = _first_str_arg(doc, args_node, "opt_level")
            if opt_level.byte_length() == 0:
                opt_level = String("-O1")
            if opt_level != "-O0" and opt_level != "-O1" and opt_level != "-O2" and opt_level != "-O3":
                return (True, '{"ok":false,"error":"opt_level must be one of -O0, -O1, -O2, -O3"}')

            var compiled = False
            var build_ok = True
            var build_output = String("")
            var build_diags = List[Diagnostic]()

            if not reload_only:
                if file_size(abs_entry) <= 0:
                    return (
                        True,
                        '{"ok":false,"compiled":false,"reloaded":false,"error":'
                        + json_quote("entry file not found: " + raw_entry)
                        + "}",
                    )
                var so_parent = parent_directory(abs_so)
                if so_parent.byte_length() > 0 and so_parent != ".":
                    _ = make_dirs(so_parent)
                # The compiler job starts in the downstream project. Resolve the
                # engine checkout in the Studio process before handing paths to it.
                var launcher = _resolve_flint_launcher_path()
                var engine_root = parent_directory(parent_directory(launcher)) if launcher else String(".")
                var engine_src = _realpath_existing(engine_root + "/src")
                if not engine_src[0] or not is_directory(engine_src[1] + "/flint"):
                    engine_src = _realpath_existing("src")
                # The agent may only *name* the toolchain: any other `compiler` value would let a tool call
                # exec an arbitrary binary (`make`, `/usr/bin/env`, ...). The real binary comes from the
                # user's environment (`FLINT_MOJO_BIN`) or the workspace / engine pixi env.
                var req_compiler = _first_str_arg(doc, args_node, "compiler")
                if req_compiler.byte_length() > 0 and req_compiler != "mojo":
                    return (True, '{"ok":false,"error":"compiler must be \\"mojo\\" (other executables are not allowed)"}')
                var compiler = env_now("FLINT_MOJO_BIN")
                if compiler.byte_length() == 0:
                    var ws_mojo = self.workspace_root + "/.pixi/envs/default/bin/mojo"
                    var engine_mojo = _realpath_existing(engine_root + "/.pixi/envs/default/bin/mojo")
                    var cwd_mojo = _realpath_existing(".pixi/envs/default/bin/mojo")
                    if self.workspace_root.byte_length() > 0 and file_size(ws_mojo) > 0:
                        compiler = ws_mojo
                    elif engine_mojo[0]:
                        compiler = engine_mojo[1]
                    elif cwd_mojo[0]:
                        compiler = cwd_mojo[1]
                    else:
                        compiler = String("mojo")
                if _has_forbidden_path_bytes(compiler):
                    return (True, '{"ok":false,"error":"invalid compiler path"}')

                var inc = List[String]()
                var proj_root = self.workspace_root
                try:
                    proj_root = _resolve_workspace_root(self.workspace_root)[0]
                except:
                    pass
                inc.append(proj_root + "/src")
                if engine_src[0] and is_directory(engine_src[1] + "/flint") and proj_root + "/src" != engine_src[1]:
                    inc.append(engine_src[1])

                # Socket clients default to an async build: the UI thread must not stall for a whole
                # compile. The call returns a `build_id`; `code.build_status` finishes the reload.
                # A socket client can never ask for a blocking build: `async:false` would freeze the
                # editor for the whole compile. Only the in-process / stdio client may build inline.
                var want_async = self.active_client_key != 0
                if args_node >= 0 and self.active_client_key == 0:
                    var as_node = doc.object_get(args_node, "async")
                    if as_node >= 0:
                        if doc.nodes[as_node].kind != 1:
                            return (True, '{"ok":false,"error":"async must be a boolean"}')
                        want_async = doc.boolean(as_node, want_async)
                if want_async:
                    if len(self.pending_build_ids) >= MCP_MAX_PENDING_BUILDS:
                        return (True, '{"ok":false,"compiled":false,"reloaded":false,"error":"too many builds in flight; poll code.build_status first"}')
                    var ajid = self.build_jobs.start_gameplay_so_build(
                        proj_root, abs_entry, abs_so, inc, compiler=compiler, opt_flag=opt_level, werror=True
                    )
                    if ajid < 0:
                        return (True, '{"ok":false,"compiled":false,"reloaded":false,"error":"failed to start mojo build"}')
                    self.pending_build_ids.append(ajid)
                    self.pending_build_rel_so.append(rel_so)
                    self.pending_build_abs_so.append(abs_so)
                    self.pending_build_deadline.append(get_time() + MCP_ASYNC_BUILD_TIMEOUT_SEC)
                    self.pending_build_owner.append(self.active_client_key)
                    self.pending_build_kind.append(MCP_PENDING_GAMEPLAY_BUILD)
                    self.pending_build_extra.append(String(""))
                    return (
                        False,
                        '{"ok":true,"pending":true,"build_id":' + String(ajid)
                        + ',"so_path":' + json_quote(rel_so) + ',"poll":"code.build_status"}',
                    )
                var runner = JobRunner()
                var jid = runner.start_gameplay_so_build(
                    proj_root, abs_entry, abs_so, inc, compiler=compiler, opt_flag=opt_level, werror=True
                )
                if jid < 0:
                    return (True, '{"ok":false,"compiled":false,"reloaded":false,"error":"failed to start mojo build"}')
                var deadline = get_time() + 60.0
                var finished = False
                while get_time() < deadline:
                    var done_ids = runner.poll_all()
                    if len(done_ids) > 0:
                        finished = True
                        break
                    _ = external_call["usleep", Int32](UInt32(10000))
                if not finished:
                    _ = runner.cancel(jid)
                    return (True, '{"ok":false,"compiled":false,"reloaded":false,"error":"gameplay.so build timed out after 60s"}')
                var jidx = runner.find_index(jid)
                if jidx >= 0:
                    build_ok = runner.jobs[jidx].state == JOB_SUCCEEDED
                    build_output = runner.jobs[jidx].output_text()
                    build_diags = runner.jobs[jidx].diagnostics.copy()
                compiled = build_ok
                self.diagnostics_store.replace_source(DIAG_SRC_BUILD, build_diags)

            return self._finish_gameplay_build(studio, compiled, build_ok, build_output, build_diags, rel_so, abs_so)


        # 28b. code.build_status (async `code.build_hot_reload`)
        if tool_name == "code.build_status":
            var bid_parsed = _parse_strict_json_int(doc, doc.object_get(args_node, "build_id") if args_node >= 0 else -1)
            if not bid_parsed[0]:
                return (True, '{"ok":false,"error":"build_id must be an integer"}')
            var bid = bid_parsed[1]
            # A build belongs to the client that started it: others see it as unknown.
            var done_res = self.finished_build_results.get(bid, String(""))
            if done_res.byte_length() > 0 and self.finished_build_owner.get(bid, -1) == self.active_client_key:
                return (self.finished_build_failed.get(bid, False), done_res)
            var pi = -1
            for k in range(len(self.pending_build_ids)):
                if self.pending_build_ids[k] == bid and self.pending_build_owner[k] == self.active_client_key:
                    pi = k
            if pi < 0:
                return (True, '{"ok":false,"error":"unknown build_id","build_id":' + String(bid) + "}")
            _ = self.build_jobs.poll_all()
            var bj = self.build_jobs.find_index(bid)
            var running = bj >= 0 and self.build_jobs.jobs[bj].is_running()
            if running and get_time() < self.pending_build_deadline[pi]:
                return (
                    False,
                    '{"ok":true,"pending":true,"build_id":' + String(bid)
                    + ',"elapsed_s":' + _fmt_json_f64(self.build_jobs.jobs[bj].elapsed_sec()) + "}",
                )
            var rel_so_b = self.pending_build_rel_so[pi]
            var abs_so_b = self.pending_build_abs_so[pi]
            var kind_b = self.pending_build_kind[pi]
            var extra_b = self.pending_build_extra[pi]
            self._pop_pending(pi)
            var res: Tuple[Bool, String]
            if running:
                # Cancel is non-blocking; `tick_builds` keeps reaping the group until it is gone.
                _ = self.build_jobs.cancel(bid)
                res = (True, '{"ok":false,"compiled":false,"reloaded":false,"error":"job timed out"}')
            elif bj < 0:
                res = (True, '{"ok":false,"compiled":false,"reloaded":false,"error":"build job lost"}')
            elif kind_b == MCP_PENDING_PACKAGE:
                var p_ok = self.build_jobs.jobs[bj].state == JOB_SUCCEEDED
                if p_ok and file_size(abs_so_b + "/run.sh") > 0:
                    res = (False, self._package_result_json(studio, abs_so_b, rel_so_b, extra_b))
                else:
                    var p_out = self.build_jobs.jobs[bj].output_text()
                    var p_tail = String(p_out[byte = max(0, p_out.byte_length() - 2048) : p_out.byte_length()]) if p_out.byte_length() > 0 else String("")
                    var p_msg = "package failed (exit " + String(self.build_jobs.jobs[bj].exit_code) + ")" if not p_ok else String("package finished without executable run.sh")
                    res = (True, '{"ok":false,"error":' + json_quote(p_msg) + ',"log_tail":' + json_quote(p_tail) + "}")
            elif kind_b == MCP_PENDING_COOK:
                var c_ok = self.build_jobs.jobs[bj].state == JOB_SUCCEEDED
                var c_out = self.build_jobs.jobs[bj].output_text()
                var c_tail = String(c_out[byte = max(0, c_out.byte_length() - 2048) : c_out.byte_length()]) if c_out.byte_length() > 0 else String("")
                if c_ok:
                    _ = assets.mount_flpk(abs_so_b)
                var c_rep = _extract_cook_report_fields(c_out)
                res = (
                    not c_ok,
                    '{"ok":' + ("true" if c_ok else "false")
                    + ',"cook_report":{"ok":' + ("true" if c_ok else "false") + c_rep
                    + ',"output_flpk":' + json_quote(rel_so_b) + ',"log_tail":' + json_quote(c_tail) + "}"
                    + ',"mounted_archives":' + String(len(assets.mounts)) + "}",
                )
            else:
                var b_ok = self.build_jobs.jobs[bj].state == JOB_SUCCEEDED
                var b_out = self.build_jobs.jobs[bj].output_text()
                var b_diags = self.build_jobs.jobs[bj].diagnostics.copy()
                self.diagnostics_store.replace_source(DIAG_SRC_BUILD, b_diags)
                res = self._finish_gameplay_build(studio, b_ok, b_ok, b_out, b_diags, rel_so_b, abs_so_b)
            self._remember_build_result(bid, res[0], res[1])
            # The result is remembered above; the finished job (and its output buffer) goes now.
            if not running:
                _ = self.build_jobs.remove(bid)
            return res


        # 29. code.diagnostics
        if tool_name == "code.diagnostics":
            if args_node >= 0 and doc.nodes[args_node].kind != 5:
                return (True, '{"ok":false,"error":"arguments must be a JSON object"}')
            var file_filter = _first_str_arg(doc, args_node, "file", "path")
            var sev_filter = _first_str_arg(doc, args_node, "severity")
            var max_items = 100
            if args_node >= 0:
                var mn = doc.object_get(args_node, "max_items")
                if mn >= 0:
                    var mi = _parse_strict_json_int(doc, mn)
                    if not mi[0] or mi[1] <= 0:
                        return (True, '{"ok":false,"error":"max_items must be a positive integer"}')
                    max_items = min(500, mi[1])

            var pf = ProblemFilter()
            if sev_filter == "error":
                pf.warnings = False
                pf.infos = False
            elif sev_filter == "warning":
                pf.errors = False
                pf.infos = False
            elif sev_filter == "info" or sev_filter == "note":
                pf.errors = False
                pf.warnings = False
            var matched = self.diagnostics_store.query(pf, file_filter)

            var items_json = String("[")
            var emitted = 0
            var errs = 0
            var warns = 0
            for i in range(len(matched)):
                ref d = matched[i]
                if file_filter.byte_length() > 0 and d.path != file_filter and not d.path.endswith(file_filter):
                    continue
                if d.severity == DIAG_ERROR:
                    errs += 1
                elif d.severity == DIAG_WARNING:
                    warns += 1
                if emitted < max_items:
                    if emitted > 0:
                        items_json += ","
                    var notes_json = String("[")
                    for ni in range(len(d.notes)):
                        if ni > 0:
                            notes_json += ","
                        notes_json += json_quote(d.notes[ni])
                    notes_json += "]"
                    items_json += (
                        '{"source":'
                        + json_quote(source_label(d.source))
                        + ',"severity":'
                        + json_quote(severity_label(d.severity))
                        + ',"path":'
                        + json_quote(d.path)
                        + ',"line":'
                        + String(d.line)
                        + ',"col":'
                        + String(d.col)
                        + ',"message":'
                        + json_quote(d.message)
                        + ',"notes":'
                        + notes_json
                        + "}"
                    )
                    emitted += 1
            items_json += "]"
            return (
                False,
                '{"ok":true,"errors":'
                + String(errs)
                + ',"warnings":'
                + String(warns)
                + ',"total":'
                + String(emitted)
                + ',"items":'
                + items_json
                + "}",
            )


        if tool_name == "tweaks.list":
            return self._tool_tweaks_list(doc, args_node, studio)
        if tool_name == "tweaks.set":
            return self._tool_tweaks_set(doc, args_node, studio)
        if tool_name == "pie.inject_input":
            return self._tool_pie_inject_input(doc, args_node, studio)
        if tool_name == "pie.run_playtest":
            return self._tool_pie_run_playtest(doc, args_node, studio, has_renderer, ren_ptr)

        return (True, '{"ok":false,"error":' + json_quote("unknown tool: " + tool_name) + "}")

    @no_inline
    def _tool_tweaks_list(self, doc: JsonDocument, args_node: Int, studio: FlintStudioState) -> Tuple[Bool, String]:
        var group_filter = doc.text(doc.object_get(args_node, "group") if args_node >= 0 else -1, "")
        var items_json = String("[")
        var seen = List[String]()
        var cnt = 0
        var res_tp = studio.app.resources.get_ptr[TweakPanel]()
        if res_tp:
            _append_tweaks_from_panel(res_tp.value()[unsafe_offset=0], "world_resource", group_filter, seen, items_json, cnt)
        _append_tweaks_from_panel(studio.pie_tweaks, "studio_pie", group_filter, seen, items_json, cnt)
        items_json += "]"
        var rev = res_tp.value()[unsafe_offset=0].revision if res_tp else studio.pie_tweaks.revision
        return (
            False,
            '{"ok":true,"count":' + String(cnt)
            + ',"revision":' + String(rev)
            + ',"tweaks":' + items_json + "}",
        )



    @no_inline
    def _tool_tweaks_set(mut self, doc: JsonDocument, args_node: Int, mut studio: FlintStudioState) -> Tuple[Bool, String]:
        var tname = doc.text(doc.object_get(args_node, "name") if args_node >= 0 else -1, "")
        if tname.byte_length() == 0:
            return (True, '{"ok":false,"error":"tweak name string is required"}')
        var do_reset = doc.boolean(doc.object_get(args_node, "reset") if args_node >= 0 else -1, False)
        var do_press = doc.boolean(doc.object_get(args_node, "press") if args_node >= 0 else -1, False)
        var do_save = doc.boolean(doc.object_get(args_node, "save") if args_node >= 0 else -1, False)
        var val_node = doc.object_get(args_node, "value") if args_node >= 0 else -1

        var res_tp = studio.app.resources.get_ptr_mut[TweakPanel]()
        var in_res = Bool(res_tp) and res_tp.value()[unsafe_offset=0].find(tname) >= 0
        var in_pie = studio.pie_tweaks.find(tname) >= 0
        if not in_res and not in_pie:
            return (True, '{"ok":false,"error":' + json_quote("unknown tweak: " + tname) + "}")

        var updated_ok = False
        var out_val = Float32(0.0)
        var out_shown = String("")
        var out_rev = 0

        # Apply helper over whichever panel owns the tweak (world resource takes precedence, mirrored to pie_tweaks if present)
        for pass_i in range(2):
            if pass_i == 0 and not in_res:
                continue
            if pass_i == 1 and not in_pie:
                continue
            var tp_ptr = Int(res_tp.value()) if pass_i == 0 else Int(Pointer(to=studio.pie_tweaks))
            ref tp = Pointer[TweakPanel, MutAnyOrigin](unsafe_from_address=tp_ptr)[unsafe_offset=0]
            var idx = tp.find(tname)
            if idx < 0:
                continue
            var kind = tp.tweaks[idx].kind
            if do_reset:
                tp.reset(tname)
                updated_ok = True
            elif do_press or kind == TWEAK_ACTION:
                if kind != TWEAK_ACTION:
                    return (True, '{"ok":false,"error":"press=true is only valid for action tweaks"}')
                tp.press(tname)
                updated_ok = True
            else:
                if val_node < 0:
                    return (True, '{"ok":false,"error":"value, press, or reset is required"}')
                var knd = doc.nodes[val_node].kind
                if kind == TWEAK_TOGGLE and knd == 1:
                    updated_ok = tp.set_index(idx, Float32(1.0) if doc.boolean(val_node) else Float32(0.0))
                elif kind == TWEAK_CHOICE and knd == 3:
                    var opt_s = doc.text(val_node, "")
                    var picked = -1
                    for oi in range(len(tp.tweaks[idx].options)):
                        if tp.tweaks[idx].options[oi] == opt_s:
                            picked = oi
                            break
                    if picked < 0:
                        return (True, '{"ok":false,"error":' + json_quote("invalid choice option: " + opt_s) + "}")
                    updated_ok = tp.set_index(idx, Float32(picked))
                elif knd == 2:
                    var fr = _parse_finite_f32_arg(doc, val_node, Float32(0.0))
                    if not fr[0]:
                        return (True, '{"ok":false,"error":"non-finite tweak value"}')
                    updated_ok = tp.set_index(idx, fr[1])
                else:
                    return (True, '{"ok":false,"error":"incompatible value type for tweak"}')
            out_val = tp.tweaks[idx].value
            out_shown = tp.tweaks[idx].shown_value()
            out_rev = tp.revision
            if do_save:
                try:
                    var save_p = sanitize_output_path(self.workspace_root, tp.path if tp.path.byte_length() > 0 else String("tweaks.cfg"))
                    tp.path = save_p
                    _ = tp.save()
                except:
                    pass

        if not updated_ok:
            return (True, '{"ok":false,"error":"failed to update tweak"}')
        return (
            False,
            '{"ok":true,"name":' + json_quote(tname)
            + ',"value":' + _fmt_json_f64(Float64(out_val))
            + ',"shown_value":' + json_quote(out_shown)
            + ',"revision":' + String(out_rev)
            + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}",
        )



    @no_inline
    def _tool_pie_inject_input(mut self, doc: JsonDocument, args_node: Int, mut studio: FlintStudioState) -> Tuple[Bool, String]:
        if studio.pie.mode == PIE_STOPPED:
            return (True, '{"ok":false,"error":"pie.inject_input requires an active PIE session (PIE is stopped)"}')
        var action = doc.text(doc.object_get(args_node, "action") if args_node >= 0 else -1, "")
        var pressed = doc.boolean(doc.object_get(args_node, "pressed") if args_node >= 0 else -1, True)
        var a1_node = doc.object_get(args_node, "axis_1d") if args_node >= 0 else -1
        var a2_node = doc.object_get(args_node, "axis_2d") if args_node >= 0 else -1
        var key_node = doc.object_get(args_node, "key") if args_node >= 0 else -1
        var mb_node = doc.object_get(args_node, "mouse_button") if args_node >= 0 else -1
        var md_node = doc.object_get(args_node, "mouse_delta") if args_node >= 0 else -1
        var hold_ticks = max(1, min(600, doc.integer(doc.object_get(args_node, "hold_ticks") if args_node >= 0 else -1, 1)))
        var do_step = doc.boolean(doc.object_get(args_node, "step_ticks") if args_node >= 0 else -1, True)

        var has_a1 = a1_node >= 0
        var a1_val = Float32(0.0)
        if has_a1:
            var a1r = _parse_finite_f32_arg(doc, a1_node, Float32(0.0))
            if not a1r[0]:
                return (True, '{"ok":false,"error":"invalid axis_1d"}')
            a1_val = a1r[1]

        var has_a2 = a2_node >= 0
        var a2_x = Float32(0.0)
        var a2_y = Float32(0.0)
        if has_a2:
            if doc.nodes[a2_node].kind != 4 or doc.array_size(a2_node) != 2:
                return (True, '{"ok":false,"error":"axis_2d must be a 2-element numeric array [x, y]"}')
            var r0 = _parse_finite_f32_arg(doc, doc.at(a2_node, 0), Float32(0.0))
            var r1 = _parse_finite_f32_arg(doc, doc.at(a2_node, 1), Float32(0.0))
            if not (r0[0] and r1[0]):
                return (True, '{"ok":false,"error":"axis_2d values must be finite numbers"}')
            a2_x = r0[1]
            a2_y = r1[1]

        var key_code = -1
        if key_node >= 0:
            var kp = _parse_strict_json_int(doc, key_node)
            if not kp[0] or kp[1] < 0 or kp[1] >= 512:
                return (True, '{"ok":false,"error":"key must be an integer in 0..511"}')
            key_code = kp[1]

        var mouse_btn = -1
        if mb_node >= 0:
            var mp = _parse_strict_json_int(doc, mb_node)
            if not mp[0] or mp[1] < 0 or mp[1] > 2:
                return (True, '{"ok":false,"error":"mouse_button must be 0, 1, or 2"}')
            mouse_btn = mp[1]

        var has_md = md_node >= 0
        var mdx = Float32(0.0)
        var mdy = Float32(0.0)
        if has_md:
            if doc.nodes[md_node].kind != 4 or doc.array_size(md_node) != 2:
                return (True, '{"ok":false,"error":"mouse_delta must be [dx, dy]"}')
            mdx = _parse_finite_f32_arg(doc, doc.at(md_node, 0), Float32(0.0))[1]
            mdy = _parse_finite_f32_arg(doc, doc.at(md_node, 1), Float32(0.0))[1]

        if action.byte_length() == 0 and key_code < 0 and mouse_btn < 0 and not has_md:
            return (True, '{"ok":false,"error":"at least one of action, key, mouse_button, or mouse_delta is required"}')

        if not studio.app.resources.has[InputStateResource]():
            studio.app.insert_resource[InputStateResource](InputStateResource())
        if not studio.app.resources.has[InputMap]():
            studio.app.insert_resource[InputMap](InputMap())

        var ticks_adv = 0
        var dt = Float32(1.0 / 60.0)
        var loops = hold_ticks if do_step else 1
        for tk in range(loops):
            self._inject_pie_input_frame(
                studio,
                action,
                pressed,
                has_a1,
                a1_val,
                has_a2,
                a2_x,
                a2_y,
                key_code,
                mouse_btn,
                has_md,
                mdx,
                mdy,
                is_first=(tk == 0),
                dt=dt,
            )
            if do_step:
                ticks_adv += studio.pie_step(1, dt)

        return (
            False,
            '{"ok":true,"action":' + json_quote(action)
            + ',"pressed":' + ("true" if pressed else "false")
            + ',"hold_ticks":' + String(hold_ticks)
            + ',"ticks_advanced":' + String(ticks_adv)
            + ',"pie_ticks_simulated":' + String(studio.pie.ticks_simulated)
            + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}",
        )



    @no_inline
    def _tool_pie_run_playtest(
        mut self,
        doc: JsonDocument,
        args_node: Int,
        mut studio: FlintStudioState,
        has_renderer: Bool = False,
        ren_ptr: Int = 0,
    ) -> Tuple[Bool, String]:
        if studio.pie.mode != PIE_STOPPED:
            return (True, '{"ok":false,"error":"pie.run_playtest requires PIE to be stopped so it can run an isolated session and restore cleanly"}')
        var max_ticks = max(1, min(6000, doc.integer(doc.object_get(args_node, "max_ticks") if args_node >= 0 else -1, 300)))
        var dt_r = _parse_finite_f32_arg(doc, doc.object_get(args_node, "dt") if args_node >= 0 else -1, Float32(1.0 / 60.0))
        if not dt_r[0] or dt_r[1] <= Float32(0.0):
            return (True, '{"ok":false,"error":"dt must be a positive finite number"}')
        var dt = max(Float32(0.001), min(Float32(0.1), dt_r[1]))
        var seed = max(1, doc.integer(doc.object_get(args_node, "seed") if args_node >= 0 else -1, 1))
        var move_speed = max(
            Float32(0.25),
            min(Float32(30.0), _parse_finite_f32_arg(doc, doc.object_get(args_node, "move_speed") if args_node >= 0 else -1, Float32(4.0))[1]),
        )
        var raw_mode = String(doc.text(doc.object_get(args_node, "mode") if args_node >= 0 else -1, "").strip()).lower()
        var cap_on_fail = doc.boolean(doc.object_get(args_node, "capture_on_failure") if args_node >= 0 else -1, True)
        var inline_img = doc.boolean(doc.object_get(args_node, "inline_image") if args_node >= 0 else -1, False)

        var raw_replay_path = doc.text(doc.object_get(args_node, "replay_path") if args_node >= 0 else -1, "build/playtest_repro.flrp")
        var replay_abs = String("")
        if raw_replay_path.byte_length() > 0:
            try:
                replay_abs = sanitize_output_path(self.workspace_root, raw_replay_path)
            except e:
                return (True, '{"ok":false,"error":' + json_quote("sandbox rejected replay_path: " + String(e)) + "}")

        # Resolve player entity before starting PIE
        var player_eid = _resolve_entity_ref(studio, doc, args_node, "player_entity_id", "player_editor_id")
        var player_name_req = doc.text(doc.object_get(args_node, "player_name") if args_node >= 0 else -1, "")
        if player_eid < 0 and player_name_req.byte_length() > 0:
            for i in range(len(studio.entities)):
                if studio.entities[i].alive and studio.entities[i].name == player_name_req:
                    player_eid = i
                    break
        if player_eid < 0:
            for i in range(len(studio.entities)):
                if studio.entities[i].alive and FlintStudioState._ascii_lower(studio.entities[i].name).find("player") >= 0:
                    player_eid = i
                    break
        if player_eid < 0:
            for i in range(len(studio.entities)):
                if studio.entities[i].alive and studio.entities[i].mass > Float32(0.0):
                    player_eid = i
                    break
        if player_eid < 0:
            for i in range(len(studio.entities)):
                if studio.entities[i].alive:
                    player_eid = i
                    break

        # Resolve goal position for navigate_to mode
        var has_goal = False
        var goal_pos = Vec3()
        var goal_eid = _resolve_entity_ref(studio, doc, args_node, "goal_entity_id", "goal_editor_id")
        if goal_eid >= 0 and studio.is_alive_id(goal_eid):
            goal_pos = studio.entities[goal_eid].translation
            has_goal = True
        else:
            var gn = Self._first_arg_node(doc, args_node, "goal", "goal_position")
            if gn >= 0:
                var gr = _parse_vec3_arg(doc, gn, Vec3())
                if gr[0]:
                    goal_pos = gr[1]
                    has_goal = True

        var script_node = doc.object_get(args_node, "script") if args_node >= 0 else -1
        var mode = raw_mode
        if mode.byte_length() == 0:
            if has_goal:
                mode = String("navigate_to")
            elif script_node >= 0:
                mode = String("scripted")
            else:
                mode = String("scripted")

        # Parse invariants
        var inv_node = doc.object_get(args_node, "invariants") if args_node >= 0 else -1
        var check_fall = False
        var min_fall_y = Float32(-10.0)
        var check_nan = True
        var check_pen = False
        var max_pen_m = Float32(0.15)
        var check_stuck = False
        var stuck_limit = 60
        var check_trigger = False
        var trig_target_name = String("")
        var trig_target_eid = -1
        var trig_within_ticks = max_ticks
        var check_comp = False
        var comp_eid = -1
        var comp_name = String("")
        var comp_field = String("")
        var comp_op = String("==")
        var comp_val_num = Float64(0.0)
        var comp_val_is_num = False
        var comp_val_str = String("")

        if inv_node >= 0 and doc.nodes[inv_node].kind == 5:
            var fy_n = doc.object_get(inv_node, "no_fall_below_y")
            if fy_n >= 0:
                var fyr = _parse_finite_f32_arg(doc, fy_n, Float32(-10.0))
                if fyr[0]:
                    check_fall = True
                    min_fall_y = fyr[1]
            check_nan = doc.boolean(doc.object_get(inv_node, "no_nan_state"), True)
            var mp_n = doc.object_get(inv_node, "max_penetration_m")
            if mp_n >= 0:
                var mpr = _parse_finite_f32_arg(doc, mp_n, Float32(0.15))
                if mpr[0]:
                    check_pen = True
                    max_pen_m = max(Float32(0.001), mpr[1])
            var st_n = doc.object_get(inv_node, "stagnation_stuck_ticks")
            if st_n >= 0:
                var stp = _parse_strict_json_int(doc, st_n)
                if stp[0] and stp[1] > 0:
                    check_stuck = True
                    stuck_limit = stp[1]
            var tr_n = doc.object_get(inv_node, "trigger_reached")
            if tr_n >= 0:
                check_trigger = True
                if doc.nodes[tr_n].kind == 3:
                    trig_target_name = doc.text(tr_n, "")
                elif doc.nodes[tr_n].kind == 5:
                    trig_target_name = doc.text(doc.object_get(tr_n, "name"), "")
                    trig_target_eid = _resolve_entity_ref(studio, doc, tr_n, "entity_id", "editor_id")
                    trig_within_ticks = max(1, doc.integer(doc.object_get(tr_n, "within_ticks"), max_ticks))
            var cc_n = doc.object_get(inv_node, "component_check")
            if cc_n >= 0 and doc.nodes[cc_n].kind == 5:
                comp_eid = _resolve_entity_ref(studio, doc, cc_n, "entity_id", "editor_id")
                if comp_eid < 0:
                    comp_eid = player_eid
                comp_name = doc.text(doc.object_get(cc_n, "component"), "")
                comp_field = doc.text(doc.object_get(cc_n, "field"), "")
                comp_op = doc.text(doc.object_get(cc_n, "op"), "==")
                var cv_n = doc.object_get(cc_n, "value")
                if cv_n >= 0 and comp_name.byte_length() > 0 and comp_field.byte_length() > 0:
                    check_comp = True
                    if doc.nodes[cv_n].kind == 2:
                        comp_val_is_num = True
                        comp_val_num = doc.nodes[cv_n].number
                    else:
                        comp_val_str = doc.text(cv_n, "")

        # Parse scripted actions into flat arrays for zero-overhead 100x-realtime stepping
        var sc_start = List[Int]()
        var sc_end = List[Int]()
        var sc_action = List[String]()
        var sc_pressed = List[Bool]()
        var sc_has_a1 = List[Bool]()
        var sc_a1 = List[Float32]()
        var sc_has_a2 = List[Bool]()
        var sc_a2x = List[Float32]()
        var sc_a2y = List[Float32]()
        var sc_key = List[Int]()
        var sc_has_vel = List[Bool]()
        var sc_vel = List[Vec3]()
        if script_node >= 0 and doc.nodes[script_node].kind == 4:
            for si in range(doc.array_size(script_node)):
                var sn = doc.at(script_node, si)
                if sn < 0 or doc.nodes[sn].kind != 5:
                    continue
                var st_t = max(0, doc.integer(doc.object_get(sn, "start_tick"), 0))
                var ht_t = max(1, doc.integer(doc.object_get(sn, "hold_ticks"), 1))
                sc_start.append(st_t)
                sc_end.append(st_t + ht_t)
                sc_action.append(doc.text(doc.object_get(sn, "action"), ""))
                sc_pressed.append(doc.boolean(doc.object_get(sn, "pressed"), True))
                var a1n = doc.object_get(sn, "axis_1d")
                sc_has_a1.append(a1n >= 0)
                sc_a1.append(_parse_finite_f32_arg(doc, a1n, Float32(0.0))[1])
                var a2n = doc.object_get(sn, "axis_2d")
                var ok_a2 = a2n >= 0 and doc.nodes[a2n].kind == 4 and doc.array_size(a2n) == 2
                sc_has_a2.append(ok_a2)
                sc_a2x.append(_parse_finite_f32_arg(doc, doc.at(a2n, 0), Float32(0.0))[1] if ok_a2 else Float32(0.0))
                sc_a2y.append(_parse_finite_f32_arg(doc, doc.at(a2n, 1), Float32(0.0))[1] if ok_a2 else Float32(0.0))
                sc_key.append(doc.integer(doc.object_get(sn, "key"), -1))
                var vn = doc.object_get(sn, "velocity")
                var vr = _parse_vec3_arg(doc, vn, Vec3())
                sc_has_vel.append(vn >= 0 and vr[0])
                sc_vel.append(vr[1])

        # Start isolated cloned PIE session
        var t_start = get_time()
        if not studio.pie_play():
            return (True, '{"ok":false,"error":"pie_play failed to start isolated playtest"}')
        var pre_hash = studio.pie.pre_play_hash
        self.trigger_event_cursor = studio._pie_trigger_buffer.total_seq
        if not studio.app.resources.has[InputStateResource]():
            studio.app.insert_resource[InputStateResource](InputStateResource())
        if not studio.app.resources.has[InputMap]():
            studio.app.insert_resource[InputMap](InputMap())

        # Plan NavMesh waypoints if navigate_to / explore_reachable
        var nav_wps = List[Vec3]()
        var nav_wp_idx = 0
        if (mode == "navigate_to" or mode == "explore_reachable") and player_eid >= 0 and studio.is_alive_id(player_eid):
            var nav_opt = studio.app.resources.get_ptr[NavPluginStateResource]()
            if not nav_opt or not nav_opt.value()[unsafe_offset=0].baked or nav_opt.value()[unsafe_offset=0].navmesh.poly_count() == 0:
                _ = studio.bake_navmesh()
                nav_opt = studio.app.resources.get_ptr[NavPluginStateResource]()
            var start_p = studio.entities[player_eid].translation
            var tgt_p = goal_pos if has_goal else (start_p + Vec3(Float32(4.0), Float32(0.0), Float32(0.0)))
            if nav_opt and nav_opt.value()[unsafe_offset=0].navmesh.poly_count() > 0:
                var np = nav_opt.value()[unsafe_offset=0].navmesh.find_path(start_p, tgt_p, Float32(10.0))
                if np.found and len(np.waypoints) > 0:
                    for wi in range(len(np.waypoints)):
                        nav_wps.append(np.waypoints[wi])
            if len(nav_wps) == 0:
                nav_wps.append(tgt_p)

        # FlintGym v2 Autonomous RL-Policy Playtesting (`mode == "rl_explorer"` / `"rl_adversarial"`)
        var is_rl_mode = mode == "rl_explorer" or mode == "rl_adversarial"
        var rl_arenas = max(4, min(256, doc.integer(doc.object_get(args_node, "rl_arenas") if args_node >= 0 else -1, 64)))
        var rl_ledge_max_h = max(
            Float32(0.5),
            min(
                Float32(12.0),
                _parse_finite_f32_arg(doc, doc.object_get(args_node, "max_reach_ledge_height_m") if args_node >= 0 else -1, Float32(2.2))[1],
            ),
        )
        var rl_policy_path = doc.text(doc.object_get(args_node, "policy_path") if args_node >= 0 else -1, "")
        var rl_policy_loaded = False
        var rl_res = _RlPlaytestRollout()
        if is_rl_mode:
            var rl_pol = NeuralPolicyComponent(GYM_OBS_DIM, GYM_DEFAULT_HIDDEN, GYM_ACT_DIM)
            if rl_policy_path.byte_length() > 0:
                try:
                    var pol_abs = _sanitize_workspace_path(self.workspace_root, rl_policy_path)
                    rl_pol = NeuralPolicyComponent.load_safetensors(pol_abs)
                    rl_policy_loaded = True
                except:
                    rl_policy_loaded = False
            else:
                var fg_pol_opt = studio.app.resources.get_ptr[FlintGymPanelState]()
                if fg_pol_opt and fg_pol_opt.value()[unsafe_offset=0].policy_ready:
                    rl_pol = fg_pol_opt.value()[unsafe_offset=0].policy.copy()
                    rl_policy_loaded = True
            rl_res = _run_flintgym_rl_playtest_rollout(
                studio,
                player_eid,
                mode == "rl_adversarial",
                rl_arenas,
                max_ticks,
                dt,
                move_speed,
                seed,
                min_fall_y if check_fall else Float32(-10.0),
                max_pen_m if check_pen else Float32(0.15),
                rl_ledge_max_h,
                rl_pol,
            )

        # Prepare deterministic .flrp replay header + tick stream
        var meta_json = (
            '{"tool":"pie.run_playtest","mode":' + json_quote(mode)
            + ',"seed":' + String(seed)
            + ',"max_ticks":' + String(max_ticks)
            + ',"pre_hash":' + json_quote(String(pre_hash)) + "}"
        )
        var meta_bytes = List[UInt8](capacity=meta_json.byte_length())
        for b in meta_json.as_bytes():
            meta_bytes.append(b)
        var blobs = List[ReplayBlob]()
        blobs.append(ReplayBlob("playtest_meta.json", meta_bytes^))
        var replay_bytes = encode_header(0, 0, blobs)

        var violations = List[String]()
        var viol_diags = List[Diagnostic]()
        var trigger_hit = False
        var trigger_hit_tick = -1
        var nav_goal_reached = False
        var stuck_counter = 0
        var prev_player_pos = studio.entities[player_eid].translation if (player_eid >= 0 and studio.is_alive_id(player_eid)) else Vec3()
        var ticks_run = 0
        var has_plugin = studio.hot_reload_host.is_loaded()
        var fail_png_path = String("")
        var fail_inline_attached = False

        for tk in range(max_ticks):
            var actively_moving = False

            # Apply any active scripted entries for this tick
            for si in range(len(sc_start)):
                if tk >= sc_start[si] and tk < sc_end[si]:
                    if sc_action[si].byte_length() > 0 or sc_key[si] >= 0:
                        self._inject_pie_input_frame(
                            studio,
                            sc_action[si],
                            sc_pressed[si],
                            sc_has_a1[si],
                            sc_a1[si],
                            sc_has_a2[si],
                            sc_a2x[si],
                            sc_a2y[si],
                            sc_key[si],
                            -1,
                            False,
                            Float32(0.0),
                            Float32(0.0),
                            is_first=(tk == sc_start[si]),
                            dt=dt,
                        )
                        actively_moving = True
                    if sc_has_vel[si] and player_eid >= 0 and studio.is_alive_id(player_eid):
                        var nd = studio.entities[player_eid].copy()
                        nd.translation = nd.translation + sc_vel[si] * dt
                        _ = studio.set_entity_transform(player_eid, nd.translation, nd.rotation, nd.scale)
                        actively_moving = True

            var player_has_kcc = False
            if player_eid >= 0 and studio.is_alive_id(player_eid):
                var p_ent = studio.resolve_entity(player_eid)
                if p_ent.valid() and studio.app.world.has[CharacterControllerComponent](p_ent):
                    player_has_kcc = True

            # Autonomous NavMesh-guided steering
            if (mode == "navigate_to" or mode == "explore_reachable") and player_eid >= 0 and studio.is_alive_id(player_eid) and nav_wp_idx < len(nav_wps):
                var ppos = studio.entities[player_eid].translation
                var wp = nav_wps[nav_wp_idx]
                var dx = wp.x - ppos.x
                var dz = wp.z - ppos.z
                var d_xz = sqrt(dx * dx + dz * dz)
                if d_xz < Float32(0.35):
                    nav_wp_idx += 1
                    if nav_wp_idx >= len(nav_wps):
                        nav_goal_reached = True
                else:
                    var ux = dx / d_xz
                    var uz = dz / d_xz
                    actively_moving = True
                    self._inject_pie_input_frame(
                        studio, "move", True, False, Float32(0.0), True, ux, uz, -1, -1, False, Float32(0.0), Float32(0.0), is_first=(tk == 0), dt=dt
                    )
                    if not has_plugin and not player_has_kcc:
                        var step_dist = min(d_xz, move_speed * dt)
                        var cand_pos = Vec3(ppos.x + ux * step_dist, ppos.y, ppos.z + uz * step_dist)
                        # Check static obstacle collision along movement ray so geometry traps/walls block the bot!
                        var obs_hit = studio.raycast_scene(
                            ppos + Vec3(0.0, Float32(0.25), 0.0),
                            Vec3(ux, Float32(0.0), uz),
                            step_dist + max(Float32(0.2), studio.entities[player_eid].collider_half_extents.x),
                        )
                        var blocked = (
                            obs_hit.hit
                            and obs_hit.entity_id >= 0
                            and obs_hit.entity_id != player_eid
                            and obs_hit.entity_id != goal_eid
                            and obs_hit.entity_id != trig_target_eid
                            and not studio.entities[obs_hit.entity_id].is_trigger
                        )
                        if not blocked:
                            var prot = studio.entities[player_eid].rotation
                            var pscl = studio.entities[player_eid].scale
                            _ = studio.set_entity_transform(player_eid, cand_pos, prot, pscl)

            # Distilled FlintGym v2 RL-policy steering (`rl_explorer` / `rl_adversarial`)
            if is_rl_mode and player_eid >= 0 and studio.is_alive_id(player_eid) and tk < len(rl_res.distilled_vel):
                var rvel = rl_res.distilled_vel[tk]
                var rlen = sqrt(rvel.x * rvel.x + rvel.z * rvel.z)
                if rlen > Float32(1.0e-4):
                    actively_moving = True
                    self._inject_pie_input_frame(
                        studio,
                        "move",
                        True,
                        False,
                        Float32(0.0),
                        True,
                        rvel.x / rlen,
                        rvel.z / rlen,
                        -1,
                        -1,
                        False,
                        Float32(0.0),
                        Float32(0.0),
                        is_first=(tk == 0),
                        dt=dt,
                    )
                if rvel.y > Float32(0.5):
                    self._inject_pie_input_frame(
                        studio,
                        "jump",
                        True,
                        False,
                        Float32(0.0),
                        False,
                        Float32(0.0),
                        Float32(0.0),
                        -1,
                        -1,
                        False,
                        Float32(0.0),
                        Float32(0.0),
                        is_first=(tk == 0),
                        dt=dt,
                    )
                if not has_plugin and not player_has_kcc:
                    var rp = studio.entities[player_eid].translation
                    var next_p = rp + Vec3(rvel.x * dt, Float32(0.0), rvel.z * dt)
                    var rrot = studio.entities[player_eid].rotation
                    var rscl = studio.entities[player_eid].scale
                    _ = studio.set_entity_transform(player_eid, next_p, rrot, rscl)

            # Route InputMap actions (`move`, `jump`) directly into CharacterControllerComponent when no .so plugin is loaded
            if not has_plugin and player_has_kcc and player_eid >= 0 and studio.is_alive_id(player_eid):
                var p_ent = studio.resolve_entity(player_eid)
                var kcc_opt = studio.app.world.get_ptr_mut[CharacterControllerComponent](p_ent)
                var imap_opt = studio.app.resources.get_ptr[InputMap]()
                if kcc_opt and imap_opt:
                    ref kcc = kcc_opt.value()[unsafe_offset=0]
                    ref imap = imap_opt.value()[unsafe_offset=0]
                    var mv = imap.axis_2d("move")
                    var mx = mv[0]
                    var mz = mv[1]
                    var mlen = sqrt(mx * mx + mz * mz)
                    if mlen > Float32(1.0):
                        mx /= mlen
                        mz /= mlen
                    kcc.desired_vel = Vec3(mx * move_speed, Float32(0.0), mz * move_speed)
                    if imap.just_pressed("jump") or imap.is_down("jump"):
                        kcc.jump_speed = Float32(6.5)
                    else:
                        kcc.jump_speed = Float32(0.0)

            # Advance 1 deterministic PIE tick
            _ = studio.pie_step(1, dt)
            ticks_run += 1

            # Record tick input + state checksum into .flrp stream
            var in_opt = studio.app.resources.get_ptr[InputStateResource]()
            if in_opt:
                write_input(replay_bytes, in_opt.value()[unsafe_offset=0].input)
            var chk = List[UInt64](capacity=8)
            var cur_hash = studio.state_hash()
            chk.append(cur_hash)
            for _ in range(7):
                chk.append(UInt64(ticks_run))
            encode_checks(replay_bytes, chk)

            # Evaluate per-tick invariants
            if check_nan:
                for ei in range(len(studio.entities)):
                    ref e = studio.entities[ei]
                    if not e.alive:
                        continue
                    if not (
                        isfinite(e.translation.x) and isfinite(e.translation.y) and isfinite(e.translation.z)
                        and isfinite(e.rotation.x) and isfinite(e.rotation.y) and isfinite(e.rotation.z) and isfinite(e.rotation.w)
                        and isfinite(e.scale.x) and isfinite(e.scale.y) and isfinite(e.scale.z)
                    ):
                        var msg = "no_nan_state violated at tick " + String(ticks_run) + " on entity " + e.name
                        violations.append(msg)
                        viol_diags.append(Diagnostic(DIAG_SRC_TEST, DIAG_ERROR, replay_abs, ticks_run, 1, msg))
                        break

            if check_fall and len(violations) == 0:
                for ei in range(len(studio.entities)):
                    ref e = studio.entities[ei]
                    if not e.alive or (ei != player_eid and e.mass <= Float32(0.0)):
                        continue
                    if e.translation.y < min_fall_y:
                        var msg = "no_fall_below_y violated at tick " + String(ticks_run) + ": " + e.name + " y=" + String(e.translation.y) + " < " + String(min_fall_y)
                        violations.append(msg)
                        viol_diags.append(Diagnostic(DIAG_SRC_TEST, DIAG_ERROR, replay_abs, ticks_run, 1, msg))
                        break

            if check_pen and len(violations) == 0 and player_eid >= 0 and studio.is_alive_id(player_eid):
                var pab = _entity_world_aabb(studio, player_eid)
                for ei in range(len(studio.entities)):
                    if ei == player_eid or not studio.entities[ei].alive or not studio.entities[ei].enabled or studio.entities[ei].is_trigger:
                        continue
                    var oab = _entity_world_aabb(studio, ei)
                    var ox = min(pab[1].x, oab[1].x) - max(pab[0].x, oab[0].x)
                    var oy = min(pab[1].y, oab[1].y) - max(pab[0].y, oab[0].y)
                    var oz = min(pab[1].z, oab[1].z) - max(pab[0].z, oab[0].z)
                    if ox > Float32(0.0) and oy > Float32(0.0) and oz > Float32(0.0):
                        var depth = min(ox, min(oy, oz))
                        if depth > max_pen_m:
                            var msg = "max_penetration_m violated at tick " + String(ticks_run) + ": depth=" + String(depth) + "m > " + String(max_pen_m) + "m with " + studio.entities[ei].name
                            violations.append(msg)
                            viol_diags.append(Diagnostic(DIAG_SRC_TEST, DIAG_ERROR, replay_abs, ticks_run, 1, msg))
                            break

            if check_trigger and not trigger_hit:
                studio._capture_pie_trigger_events()
                var evs = studio._pie_trigger_buffer.read_since(self.trigger_event_cursor)
                for evi in range(len(evs)):
                    var teid = evs[evi].trigger_entity_id
                    if trig_target_eid >= 0 and teid == trig_target_eid:
                        trigger_hit = True
                        trigger_hit_tick = ticks_run
                    elif trig_target_name.byte_length() > 0 and teid >= 0 and studio.is_alive_id(teid) and studio.entities[teid].name == trig_target_name:
                        trigger_hit = True
                        trigger_hit_tick = ticks_run
                    elif trig_target_eid < 0 and trig_target_name.byte_length() == 0:
                        trigger_hit = True
                        trigger_hit_tick = ticks_run
                # Also check direct AABB trigger volume intersection for deterministic playtest triggers
                if not trigger_hit and player_eid >= 0 and studio.is_alive_id(player_eid):
                    var pab = _entity_world_aabb(studio, player_eid)
                    for ei in range(len(studio.entities)):
                        if ei == player_eid or not studio.entities[ei].alive or not studio.entities[ei].enabled:
                            continue
                        var matches_t = (
                            (trig_target_eid >= 0 and ei == trig_target_eid)
                            or (trig_target_name.byte_length() > 0 and studio.entities[ei].name == trig_target_name)
                            or (trig_target_eid < 0 and trig_target_name.byte_length() == 0 and studio.entities[ei].is_trigger)
                        )
                        if not matches_t:
                            continue
                        var oab = _entity_world_aabb(studio, ei)
                        if (
                            pab[1].x >= oab[0].x and pab[0].x <= oab[1].x
                            and pab[1].y >= oab[0].y and pab[0].y <= oab[1].y
                            and pab[1].z >= oab[0].z and pab[0].z <= oab[1].z
                        ):
                            trigger_hit = True
                            trigger_hit_tick = ticks_run
                            break

            if check_stuck and len(violations) == 0 and player_eid >= 0 and studio.is_alive_id(player_eid):
                var cur_p = studio.entities[player_eid].translation
                var moved = (cur_p - prev_player_pos).length()
                prev_player_pos = cur_p
                if actively_moving and moved < Float32(0.02):
                    stuck_counter += 1
                    if stuck_counter >= stuck_limit:
                        var msg = "stagnation_stuck_ticks violated at tick " + String(ticks_run) + ": player stuck for " + String(stuck_counter) + " ticks"
                        violations.append(msg)
                        viol_diags.append(Diagnostic(DIAG_SRC_TEST, DIAG_ERROR, replay_abs, ticks_run, 1, msg))
                else:
                    stuck_counter = 0

            if len(violations) > 0:
                break
            if mode == "navigate_to" and nav_goal_reached and (not check_trigger or trigger_hit):
                break

        # End-of-run invariants
        if check_trigger and (not trigger_hit or trigger_hit_tick > trig_within_ticks):
            var msg = "trigger_reached violated: target not reached within " + String(trig_within_ticks) + " ticks"
            violations.append(msg)
            viol_diags.append(Diagnostic(DIAG_SRC_TEST, DIAG_ERROR, replay_abs, ticks_run, 1, msg))

        if check_comp and comp_eid >= 0 and studio.is_alive_id(comp_eid):
            var ent_c = studio.resolve_entity(comp_eid)
            var ridx = studio.registry.find_by_name(comp_name)
            var comp_ok = False
            if ent_c.valid() and ridx >= 0 and studio.registry.has_on_entity(ridx, studio.app.world, ent_c):
                var cjs = String("")
                if studio.registry.write_entity_json(ridx, studio.app.world, ent_c, cjs):
                    var cb = List[UInt8](capacity=cjs.byte_length())
                    for b in cjs.as_bytes():
                        cb.append(b)
                    var cdoc = parse_json(cb)
                    if cdoc.valid and cdoc.root >= 0:
                        var field_n = cdoc.object_get(cdoc.root, comp_field)
                        if field_n >= 0:
                            if comp_val_is_num and cdoc.nodes[field_n].kind == 2:
                                var actual = cdoc.nodes[field_n].number
                                if comp_op == "==": comp_ok = abs(actual - comp_val_num) <= 1.0e-4
                                elif comp_op == "!=": comp_ok = abs(actual - comp_val_num) > 1.0e-4
                                elif comp_op == ">": comp_ok = actual > comp_val_num
                                elif comp_op == ">=": comp_ok = actual >= comp_val_num
                                elif comp_op == "<": comp_ok = actual < comp_val_num
                                elif comp_op == "<=": comp_ok = actual <= comp_val_num
                            else:
                                var actual_s = cdoc.text(field_n, "")
                                comp_ok = (actual_s == comp_val_str) if comp_op == "==" else (actual_s != comp_val_str)
            if not comp_ok:
                var msg = "component_check violated on " + comp_name + "." + comp_field
                violations.append(msg)
                viol_diags.append(Diagnostic(DIAG_SRC_TEST, DIAG_ERROR, replay_abs, ticks_run, 1, msg))

        # Surface distilled RL playtester findings (soft-locks, unreachable ledges, collision escapes)
        if is_rl_mode and len(rl_res.findings) > 0:
            for fi in range(len(rl_res.findings)):
                violations.append(rl_res.findings[fi])
                viol_diags.append(Diagnostic(DIAG_SRC_TEST, DIAG_ERROR, replay_abs, ticks_run, 1, rl_res.findings[fi]))

        var end_hash = studio.state_hash()
        var passed = len(violations) == 0
        studio.last_playtest_violations = len(violations)

        # Capture failure PNG before pie_stop() so the failure state is visible (restoring live renderer dims!)
        if not passed and cap_on_fail:
            var prev_ren_w = 0
            var prev_ren_h = 0
            var rend_save_opt = studio.app.resources.get_ptr[ScalableRenderer]()
            if rend_save_opt:
                prev_ren_w = rend_save_opt.value()[unsafe_offset=0].width
                prev_ren_h = rend_save_opt.value()[unsafe_offset=0].height
            var fc_w = 384
            var fc_h = 216
            var fc_px: List[UInt32]
            if has_renderer and ren_ptr != 0:
                ref ren = Pointer[FlintAaaVulkanRenderer, MutAnyOrigin](unsafe_from_address=ren_ptr)[unsafe_offset=0]
                if ren.active:
                    var prev_rb = ren.force_readback
                    ren.force_readback = True
                    fc_w = ren.output_w
                    fc_h = ren.output_h
                    studio.render_editor_frame(fc_w, fc_h, emit_ui=False)
                    ren.flush_deferred_frame()
                    ren.force_readback = prev_rb
                    fc_px = ren.readback_pixels()
                else:
                    var fc = studio.render_viewport_capture(384, 216, suppress_stdio=self.suppress_stdio_on_gpu_init)
                    fc_w = fc[0]; fc_h = fc[1]; fc_px = fc[2].copy()
            else:
                var fc = studio.render_viewport_capture(384, 216, suppress_stdio=self.suppress_stdio_on_gpu_init)
                fc_w = fc[0]; fc_h = fc[1]; fc_px = fc[2].copy()
            # Restore live renderer dimensions if render_viewport_capture resized it to 384x216
            if prev_ren_w > 0 and prev_ren_h > 0:
                var rend_rst_opt = studio.app.resources.get_ptr_mut[ScalableRenderer]()
                if rend_rst_opt:
                    ref rr = rend_rst_opt.value()[unsafe_offset=0]
                    if rr.width != prev_ren_w or rr.height != prev_ren_h:
                        _ = rr.resize(prev_ren_w, prev_ren_h)
            var fcanvas = SimdCanvas(384, 216)
            _blit_pixels_into_canvas(fcanvas, fc_px, fc_w, fc_h, 0, 0, 384, 216)
            fcanvas.draw_rect(4, 4, min(384 - 8, 180), 14, UInt32(0xFF7F1D1D))
            fcanvas.draw_text(8, 6, "PLAYTEST FAIL T=" + String(ticks_run), UInt32(0xFFFEF08A), scale=1, shadow=False)
            var fpng = encode_png(fcanvas.pixels, fcanvas.width, fcanvas.height)
            if replay_abs.byte_length() > 0:
                fail_png_path = replay_abs + ".fail.png"
                var fdir = parent_directory(fail_png_path)
                if fdir.byte_length() > 0 and fdir != ".":
                    _ = make_dirs(fdir)
                _ = write_bytes(fail_png_path, fpng)
            if inline_img:
                fail_inline_attached = self._attach_inline_png(fpng)

        # Write deterministic .flrp repro file
        var wrote_replay = False
        if replay_abs.byte_length() > 0:
            var rdir = parent_directory(replay_abs)
            if rdir.byte_length() > 0 and rdir != ".":
                _ = make_dirs(rdir)
            wrote_replay = write_bytes(replay_abs, replay_bytes)

        # Record diagnostics into ProblemStore (`code.diagnostics`)
        self.diagnostics_store.replace_source(DIAG_SRC_TEST, viol_diags)

        # Atomically restore untouched authoring scene via `pie_stop()`
        var restored_exact: Bool
        try:
            restored_exact = studio.pie_stop()
        except:
            restored_exact = False
        self.trigger_event_cursor = studio._pie_trigger_buffer.total_seq
        studio.invalidate_capture_cache()

        var elapsed_ms = max(0.01, (get_time() - t_start) * 1000.0)
        var sim_ms = Float64(ticks_run) * Float64(dt) * 1000.0
        var speedup = sim_ms / elapsed_ms

        var vjson = String("[")
        for vi in range(len(violations)):
            if vi > 0:
                vjson += ","
            vjson += json_quote(violations[vi])
        vjson += "]"

        return (
            False,
            '{"ok":true,"passed":' + ("true" if passed else "false")
            + ',"mode":' + json_quote(mode)
            + ',"ticks_simulated":' + String(ticks_run)
            + ',"elapsed_ms":' + _fmt_json_f64(elapsed_ms)
            + ',"realtime_speedup":' + _fmt_json_f64(speedup)
            + ',"nav_goal_reached":' + ("true" if nav_goal_reached else "false")
            + ',"trigger_reached":' + ("true" if trigger_hit else "false")
            + ',"trigger_reached_tick":' + String(trigger_hit_tick)
            + ',"violation_count":' + String(len(violations))
            + ',"violations":' + vjson
            + ',"replay_written":' + ("true" if wrote_replay else "false")
            + ',"replay_path":' + json_quote(replay_abs)
            + ',"replay_bytes":' + String(len(replay_bytes))
            + ',"failure_png_path":' + json_quote(fail_png_path)
            + ',"inline_image_attached":' + ("true" if fail_inline_attached else "false")
            + ',"restored_exact":' + ("true" if restored_exact else "false")
            + ',"pre_hash":' + json_quote(String(pre_hash))
            + ',"end_hash":' + json_quote(String(end_hash))
            + ',"rl_arenas":' + String(rl_res.arenas_run if is_rl_mode else 0)
            + ',"rl_total_steps":' + String(rl_res.total_steps if is_rl_mode else 0)
            + ',"coverage_cells":' + String(rl_res.coverage_cells if is_rl_mode else 0)
            + ',"unreachable_ledges":' + String(rl_res.unreachable_ledges if is_rl_mode else 0)
            + ',"collision_escapes":' + String(rl_res.collision_escapes if is_rl_mode else 0)
            + ',"soft_locks":' + String(rl_res.soft_locks if is_rl_mode else 0)
            + ',"distilled_arena_id":' + String(rl_res.distilled_arena_id if is_rl_mode else -1)
            + ',"policy_loaded":' + ("true" if rl_policy_loaded else "false")
            + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}",
        )

    # =========================================================================
    # Bet B/C/D Supertool MCP v2 Handlers (all `@no_inline` for fast `-O3` build)
    # =========================================================================

    @no_inline
    def _tool_studio_publish_web(
        mut self,
        doc: JsonDocument,
        args_node: Int,
        mut studio: FlintStudioState,
    ) -> Tuple[Bool, String]:
        var target = String(doc.text(doc.object_get(args_node, "target") if args_node >= 0 else -1, "web").strip()).lower()
        if target != "web" and target != "itch" and target != "steamdeck" and target != "appimage" and target != "flatpak":
            return (True, '{"ok":false,"error":"target must be one of web, itch, steamdeck, appimage, flatpak"}')
        var raw_out = doc.text(doc.object_get(args_node, "output_dir") if args_node >= 0 else -1, "dist/" + target)
        var out_dir: String
        try:
            out_dir = sanitize_output_path(self.workspace_root, raw_out)
        except e:
            return (True, '{"ok":false,"error":' + json_quote("sandbox rejected output_dir: " + String(e)) + "}")
        var title = doc.text(doc.object_get(args_node, "title") if args_node >= 0 else -1, studio.scene_file_path)
        if title.byte_length() == 0:
            title = String("flint-scene")
        var remix = doc.boolean(doc.object_get(args_node, "remix") if args_node >= 0 else -1, True)
        var execute = doc.boolean(doc.object_get(args_node, "execute") if args_node >= 0 else -1, False)

        var remix_hash = String("#remix=lut:") + studio.stylized_lookdev.lut_preset
        if len(studio.pie_tweaks.tweaks) > 0:
            remix_hash += "&tweaks=" + String(len(studio.pie_tweaks.tweaks))
        var embed = (
            '<flint-stage src="' + raw_out + '/index.html" title=' + json_quote(title)
            + (' remix="' + remix_hash + '"' if remix else '')
            + '></flint-stage>'
        )
        var cli_cmd = "python3 tools/flint_cli.py publish " + target + " --out " + raw_out
        _ = make_dirs(out_dir)
        var manifest_path = out_dir + "/publish_manifest.json"
        var alive_n = 0
        for ei in range(len(studio.entities)):
            if studio.entities[ei].alive:
                alive_n += 1
        var manifest_json = (
            '{"target":' + json_quote(target)
            + ',"title":' + json_quote(title)
            + ',"output_dir":' + json_quote(out_dir)
            + ',"embed_html":' + json_quote(embed)
            + ',"remix_hash":' + json_quote(remix_hash)
            + ',"cli_command":' + json_quote(cli_cmd)
            + ',"entity_count":' + String(alive_n) + "}\n"
        )
        var mbytes = List[UInt8](capacity=manifest_json.byte_length())
        for b in manifest_json.as_bytes():
            mbytes.append(b)
        var wrote_manifest = write_bytes(manifest_path, mbytes)

        var executed = False
        if execute:
            var argv = List[String]()
            argv.append(String("python3"))
            argv.append(String("tools/flint_cli.py"))
            argv.append(String("publish"))
            argv.append(target)
            argv.append(String("--out"))
            argv.append(out_dir)
            _ = self.build_jobs.start_argv_job(JOB_KIND_TASK, "Publish " + target, argv, self.workspace_root)
            executed = True

        studio.last_share_embed_html = embed
        studio.last_share_status = "Manifest written: " + manifest_path

        return (
            False,
            '{"ok":true,"target":' + json_quote(target)
            + ',"output_dir":' + json_quote(out_dir)
            + ',"manifest_path":' + json_quote(manifest_path)
            + ',"manifest_written":' + ("true" if wrote_manifest else "false")
            + ',"executed":' + ("true" if executed else "false")
            + ',"cli_command":' + json_quote(cli_cmd)
            + ',"remix_hash":' + json_quote(remix_hash)
            + ',"embed_html":' + json_quote(embed) + "}",
        )

    def _evaluate_agent_recipe(mut self, source: String, resolution: Int) raises -> ModelAssembly:
        if is_model_assembly(source):
            return evaluate_assembly_cached(source, resolution, 40, self.model_part_cache)
        return evaluate_model_source(source, resolution, 40)

    def _model_proof(self, mut built: ModelAssembly, view: String) raises -> String:
        var encoded = encode_native_glb(built.model)
        var model = parse_native_glb(encoded)
        if len(model.meshes) != len(built.model.meshes) or len(model.nodes) != len(built.model.nodes):
            raise Error("candidate GLB could not be reopened for review")
        var png = render_model_contact_sheet(model) if view == "sheet" else render_model_material_preview(model)
        var path = "captures/model/" + revision_digest(png) + ".png"
        publish_revision_artifact(self.workspace_root, path, png)
        return path

    @no_inline
    def _model_declaration_call(
        mut self, mode: String, doc: JsonDocument, args: Int, mut studio: FlintStudioState,
        target: Int, source: String, path: String, resolution: Int, revision: String, record_undo: Bool,
    ) raises -> Tuple[Bool, String]:
        if target < 0:
            raise Error("a named model operation requires target_editor_id")
        for name in doc.nodes[args].keys:
            if (name != "mode" and name != "target_editor_id" and name != "kind" and name != "key"
                and name != "offset" and name != "field" and name != "value" and name != "proof"
                and name != "expected_revision" and name != "preview_token" and name != "preview_revision" and name != "rebase_subject_revision"):
                raise Error("unexpected named model argument: " + name)
        var kind = doc.text(doc.object_get(args, "kind"), "placement")
        var key = doc.text(doc.object_get(args, "key"))
        var offset = 0
        if doc.object_get(args, "offset") >= 0:
            var parsed = _parse_strict_json_int(doc, doc.object_get(args, "offset"))
            if not parsed[0] or parsed[1] < 0 or parsed[1] > 2048:
                raise Error("offset must be an integer in 0..2048")
            offset = parsed[1]
        if mode == "read" and not key and kind == "placement":
            var id = _parse_strict_json_int(doc, doc.object_get(args, "target_editor_id"))
            var picked = studio.resolve_entity(studio.slot_for_editor_id(UInt64(id[1])))
            key = studio.app.world.get_ptr[StudioModelSource](picked).value()[].key.copy()
        var decl = read_model_declaration(source, kind, key, offset, read_member=mode == "read")
        var identity = ',"kind":' + json_quote(kind) + ',"key":' + json_quote(key)
        var end = decl.body_end if kind == "part" else decl.start + decl.line.byte_length()
        if end < decl.start:
            raise Error("incomplete model declaration")
        var subject_revision = String(FlintStudioState._hash_str_u64(String(source[byte=decl.start:end])))
        var current = ',"revision":' + json_quote(revision) + ',"subject_revision":' + json_quote(subject_revision) + identity
        if mode == "read":
            return (False, '{"ok":true' + current + decl.evidence + "}")
        var field = doc.text(doc.object_get(args, "field"))
        var value = doc.object_get(args, "value")
        var expected = doc.text(doc.object_get(args, "expected_revision"))
        var proposed = doc.text(doc.object_get(args, "preview_revision"))
        var token = doc.text(doc.object_get(args, "preview_token"))
        if value < 0 or not expected:
            raise Error("patch requires field, value and expected_revision")
        var changed: String
        var next: String
        if field == "geometry":
            next = decl.geometry_edit(source, doc.text(value))
            changed = doc.text(value)
        else:
            changed = decl.edit(field, doc, value)
            next = String(source[byte=0:decl.start]) + changed + String(source[byte=decl.start + decl.line.byte_length():])
        var next_rev = String(FlintStudioState._hash_str_u64(String(resolution) + "\n" + path + "\n" + next))
        if mode == "preview_patch" and revision != expected and doc.text(doc.object_get(args, "rebase_subject_revision")) == subject_revision:
            expected = revision.copy()
        var signature = String(studio.editor_id_of(target)) + "|" + kind + "|" + key + "|" + field + "|" + json_text(doc, value) + "|" + expected + "|" + next_rev
        var receipt = String(FlintStudioState._hash_str_u64(signature))
        var commit = mode == "apply_patch"
        if commit and (not proposed or not token):
            raise Error("apply_patch requires preview_revision and preview_token from preview_patch")
        if revision != expected:
            if commit and revision == proposed and next == source and receipt == token:
                return (False, '{"ok":true,"already_applied":true' + current + "}")
            return (True, '{"ok":false,"error":"stale source revision"' + current + decl.evidence + "}")
        if commit and (proposed != next_rev or token != receipt):
            raise Error("preview does not match this patch")
        if commit and (studio.pie.mode != PIE_STOPPED or studio.agent_bus.time_travel_active):
            raise Error("exit play or time travel to apply a model patch")
        var built = evaluate_assembly_cached(next, resolution, 40, self.model_part_cache)
        studio.validate_agent_model_update(target, built.model)
        var evidence = ',"field":' + json_quote(field) + ',"after":' + json_quote(changed) + decl.evidence
        if doc.object_get(args, "proof") >= 0:
            if not record_undo:
                raise Error("request image evidence outside a scene batch")
            var proof = doc.text(doc.object_get(args, "proof"))
            if mode != "preview_patch" or (proof != "finish" and proof != "sheet"):
                raise Error("proof accepts finish or sheet on preview_patch")
            var before = self._evaluate_agent_recipe(source, resolution)
            var before_path = self._model_proof(before, proof)
            var after_path = self._model_proof(built, proof)
            evidence += ',"proof":{"before":' + json_quote(before_path) + ',"after":' + json_quote(after_path) + "}"
        var result = '{"ok":true' + identity + ',"base_revision":' + json_quote(revision) + ',"revision":' + json_quote(next_rev) + ',"preview_token":' + json_quote(receipt) + evidence + ',"reused_parts":' + String(built.cache_hits) + ',"total_parts":' + String(len(built.part_names)) + "}"
        if commit and source != next:
            _ = studio.apply_model_source(built.model, next, resolution, path, target, Vec3(), "", record_undo)
        return (False, result^)

    @no_inline
    def _tool_model_source(
        mut self, mode: String, doc: JsonDocument, args: Int,
        mut studio: FlintStudioState, record_undo: Bool,
    ) -> Tuple[Bool, String]:
        var scoped = mode == "read" or mode == "preview_patch" or mode == "apply_patch"
        if not scoped and mode != "inspect" and mode != "apply" and mode != "source":
            return (True, '{"ok":false,"error":"unknown model mode"}')
        var excluded: List[String] = ["ops", "preset", "spawn", "bounds_min", "bounds_max", "bake_weathering", "base_color"]
        for key in excluded:
            if doc.object_get(args, key) >= 0:
                return (True, '{"ok":false,"error":' + json_quote(String(key) + " conflicts with recipe mode") + "}")
        var target = -1
        var old_source = String("")
        var source_path = String("")
        var resolution = 32
        var old_revision = String("")
        if doc.object_get(args, "target_editor_id") >= 0:
            var id = _parse_strict_json_int(doc, doc.object_get(args, "target_editor_id"))
            if id[0] and id[1] > 0:
                var picked = studio.slot_for_editor_id(UInt64(id[1]))
                if studio.is_alive_id(picked) and studio.app.world.has[StudioModelSource](studio.resolve_entity(picked)):
                    target = studio.model_root(picked)
            if target < 0:
                return (True, '{"ok":false,"error":"target_editor_id is not an editable model"}')
            ref saved = studio.app.world.get_ptr[StudioModelSource](studio.resolve_entity(target)).value()[]
            old_source = saved.source.copy()
            source_path = saved.source_path.copy()
            resolution = saved.resolution
            old_revision = String(FlintStudioState._hash_str_u64(String(resolution) + "\n" + source_path + "\n" + old_source))
        if scoped:
            try:
                return self._model_declaration_call(mode, doc, args, studio, target, old_source, source_path, resolution, old_revision, record_undo)
            except e:
                return (True, '{"ok":false,"error":' + json_quote(String(e)) + "}")
        if mode == "source":
            if target < 0:
                return (True, '{"ok":false,"error":"source requires target_editor_id"}')
            return (False, '{"ok":true,"recipe":' + json_quote(old_source) + ',"recipe_path":' + json_quote(source_path) + ',"revision":' + json_quote(old_revision)
                    + ',"editor_id":' + String(studio.editor_id_of(target)) + ',"resolution":' + String(resolution) + "}")
        if mode == "apply":
            if studio.pie.mode != PIE_STOPPED or studio.agent_bus.time_travel_active:
                return (True, '{"ok":false,"error":"exit play or time travel to apply a model"}')
            var expected = doc.object_get(args, "expected_revision")
            if target >= 0 and (expected < 0 or doc.text(expected) != old_revision):
                return (True, '{"ok":false,"error":"stale or missing expected_revision","revision":' + json_quote(old_revision) + "}")
            if target < 0 and expected >= 0:
                return (True, '{"ok":false,"error":"expected_revision requires target_editor_id"}')
        var src_n = doc.object_get(args, "recipe")
        var path_n = doc.object_get(args, "recipe_path")
        if src_n >= 0 and path_n >= 0:
            return (True, '{"ok":false,"error":"choose recipe or recipe_path"}')
        if src_n < 0 and path_n < 0 and (mode == "apply" or target < 0):
            return (True, '{"ok":false,"error":"provide recipe or recipe_path"}')
        var source = doc.text(src_n) if src_n >= 0 else old_source.copy()
        if path_n >= 0:
            source_path = doc.text(path_n)
            if source_path.startswith("/") or not source_path.endswith(".flmodel"):
                return (True, '{"ok":false,"error":"expected a project-relative .flmodel path"}')
            var project = studio.project_root if studio.project_root else self.workspace_root
            var file = read_agent_file(project, source_path, 1024 * 1024)
            if file[0] != SAFE_FS_OK:
                return (True, '{"ok":false,"error":' + json_quote(file[2]) + "}")
            try:
                source = String(from_utf8=file[1].copy())
            except:
                return (True, '{"ok":false,"error":"recipe file must contain UTF-8 text"}')
        var res_n = doc.object_get(args, "resolution")
        if res_n >= 0:
            var value = _parse_strict_json_int(doc, res_n)
            if not value[0] or value[1] < 8 or value[1] > 96:
                return (True, '{"ok":false,"error":"resolution must be an integer in 8..96"}')
            resolution = value[1]
        var position = _parse_vec3_arg(doc, doc.object_get(args, "position"), Vec3())
        if not position[0] or (target >= 0 and doc.object_get(args, "position") >= 0):
            return (True, '{"ok":false,"error":"position is a three-vector for a new model"}')
        try:
            var built = self._evaluate_agent_recipe(source, resolution)
            var revision = String(FlintStudioState._hash_str_u64(String(resolution) + "\n" + source_path + "\n" + source))
            if mode == "inspect":
                var base = ',"expected_revision":' + json_quote(old_revision) if target >= 0 else String("")
                return (False, '{"ok":true,"report":' + built.report + ',"revision":' + json_quote(revision) + base + "}")
            var root = studio.apply_model_source(
                built.model, source, resolution, source_path, target, position[1],
                doc.text(doc.object_get(args, "name"), "Model"), record_undo,
            )
            return (False, '{"ok":true,"entity_id":' + String(root) + ',"editor_id":' + String(studio.editor_id_of(root))
                    + ',"revision":' + json_quote(revision) + ',"report":' + built.report + "}")
        except e:
            return (True, '{"ok":false,"error":' + json_quote(String(e)) + "}")

    @no_inline
    def _tool_procedural_eval_sdf(
        mut self,
        doc: JsonDocument,
        args_node: Int,
        mut studio: FlintStudioState,
        record_undo: Bool = True,
    ) -> Tuple[Bool, String]:
        var mode = doc.object_get(args_node, "mode")
        if mode >= 0:
            return self._tool_model_source(doc.text(mode), doc, args_node, studio, record_undo)
        var recipe_n = doc.object_get(args_node, "recipe")
        var default_preset = String("recipe") if recipe_n >= 0 else String("arch")
        var preset = String(doc.text(doc.object_get(args_node, "preset") if args_node >= 0 else -1, default_preset).strip()).lower()
        var name = doc.text(doc.object_get(args_node, "name") if args_node >= 0 else -1, "")
        if name.byte_length() == 0:
            name = "Sdf_" + preset
        var res = max(8, min(40, doc.integer(doc.object_get(args_node, "resolution") if args_node >= 0 else -1, 32 if recipe_n >= 0 else 14)))
        var do_weather = doc.boolean(doc.object_get(args_node, "bake_weathering") if args_node >= 0 else -1, True)
        var do_spawn = doc.boolean(doc.object_get(args_node, "spawn") if args_node >= 0 else -1, True)
        var pos_r = _parse_vec3_arg(doc, doc.object_get(args_node, "position") if args_node >= 0 else -1, Vec3(0.0, 0.0, 0.0))
        var col_r = _parse_vec3_arg(doc, doc.object_get(args_node, "base_color") if args_node >= 0 else -1, Vec3(0.72, 0.68, 0.62))
        var bmin_r = _parse_vec3_arg(doc, doc.object_get(args_node, "bounds_min") if args_node >= 0 else -1, Vec3(-1.2, -1.2, -1.2))
        var bmax_r = _parse_vec3_arg(doc, doc.object_get(args_node, "bounds_max") if args_node >= 0 else -1, Vec3(1.2, 1.2, 1.2))
        if not (pos_r[0] and col_r[0] and bmin_r[0] and bmax_r[0]):
            return (True, '{"ok":false,"error":"invalid vector arguments for procedural.eval_sdf"}')

        var g = SdfGraph()
        var ops_n = doc.object_get(args_node, "ops") if args_node >= 0 else -1
        var cur_root = -1
        var bounds_min = bmin_r[1]
        var bounds_max = bmax_r[1]
        if recipe_n >= 0:
            if ops_n >= 0 or doc.object_get(args_node, "preset") >= 0:
                return (True, '{"ok":false,"error":"supply one of recipe, ops or preset"}')
            try:
                var recipe = parse_model_recipe(doc.text(recipe_n))
                var config = recipe.config(res)
                if doc.object_get(args_node, "bounds_min") < 0:
                    bounds_min = config.bounds_min
                if doc.object_get(args_node, "bounds_max") < 0:
                    bounds_max = config.bounds_max
                g = recipe.graph.copy()
            except e:
                return (True, '{"ok":false,"error":' + json_quote(String(e)) + "}")
        elif ops_n >= 0 and doc.nodes[ops_n].kind == 4 and doc.array_size(ops_n) > 0:
            for oi in range(min(32, doc.array_size(ops_n))):
                var on = doc.at(ops_n, oi)
                if on < 0 or doc.nodes[on].kind != 5:
                    continue
                var kind = String(doc.text(doc.object_get(on, "shape"), "sphere").strip()).lower()
                var op_k = String(doc.text(doc.object_get(on, "op"), "union").strip()).lower()
                var op_pos = _parse_vec3_arg(doc, doc.object_get(on, "pos"), Vec3(0.0, 0.0, 0.0))[1]
                var op_sz = _parse_vec3_arg(doc, doc.object_get(on, "size"), Vec3(0.5, 0.5, 0.5))[1]
                var rad = Float32(doc.number(doc.object_get(on, "radius"), 0.5))
                var sm = Float32(doc.number(doc.object_get(on, "smoothness"), 0.12))
                var nid: Int
                if kind == "box":
                    nid = g.box(op_sz, op_pos)
                elif kind == "round_box":
                    nid = g.round_box(op_sz, Float32(0.06), op_pos)
                elif kind == "cylinder":
                    nid = g.cylinder(rad, max(Float32(0.1), op_sz.y), op_pos)
                elif kind == "torus":
                    nid = g.torus(rad, max(Float32(0.05), rad * Float32(0.3)), op_pos)
                elif kind == "capsule":
                    nid = g.capsule(op_pos - Vec3(0.0, op_sz.y, 0.0), op_pos + Vec3(0.0, op_sz.y, 0.0), rad)
                else:
                    nid = g.sphere(rad, op_pos)
                if cur_root < 0:
                    cur_root = nid
                elif op_k == "subtract":
                    cur_root = g.subtract(cur_root, nid)
                elif op_k == "smooth_subtract":
                    cur_root = g.smooth_subtract(cur_root, nid, sm)
                elif op_k == "intersect":
                    cur_root = g.intersect(cur_root, nid)
                elif op_k == "smooth_union":
                    cur_root = g.smooth_union(cur_root, nid, sm)
                else:
                    cur_root = g.union(cur_root, nid)
            if cur_root >= 0:
                g.set_root(cur_root)
        else:
            if preset == "boulder":
                var s0 = g.sphere(Float32(0.65), Vec3(0.0, 0.0, 0.0))
                var s1 = g.sphere(Float32(0.45), Vec3(0.35, -0.1, 0.2))
                g.set_root(g.smooth_union(s0, s1, Float32(0.22)))
            elif preset == "lantern":
                var body = g.round_box(Vec3(0.42, 0.55, 0.42), Float32(0.06), Vec3(0.0, 0.0, 0.0))
                var core = g.sphere(Float32(0.38), Vec3(0.0, 0.0, 0.0))
                g.set_root(g.smooth_subtract(body, core, Float32(0.06)))
            elif preset == "crystal":
                var c0 = g.cone(Float32(0.42), Float32(1.1), Vec3(0.0, -0.5, 0.0))
                var c1 = g.sphere(Float32(0.45), Vec3(0.0, -0.35, 0.0))
                g.set_root(g.smooth_union(c0, c1, Float32(0.10)))
            else:
                var base = g.round_box(Vec3(0.68, 0.72, 0.36), Float32(0.08), Vec3(0.0, 0.0, 0.0))
                var hole = g.cylinder(Float32(0.34), Float32(0.9), Vec3(0.0, -0.15, 0.0))
                var hole_r = g.rotate(hole, Quat.from_axis_angle(Vec3(1.0, 0.0, 0.0), Float32(1.5707963)))
                g.set_root(g.smooth_subtract(base, hole_r, Float32(0.10)))

        var mesh = contour_sdf(g, SdfDcConfig.default(resolution=res, bounds_min=bounds_min, bounds_max=bounds_max))
        var v_cnt = mesh.vertex_count()
        var t_cnt = mesh.triangle_count()
        if v_cnt == 0 or t_cnt == 0:
            return (True, '{"ok":false,"error":"contour_sdf produced an empty mesh; check bounds/ops"}')

        var weathered = False
        if do_weather:
            var w_an = bake_weathering_masks(mesh, WeatheringConfig.default())
            weathered = len(w_an.edge_wear) == v_cnt

        var mesh_id = 0
        var mat_id = 0
        var rend_opt = studio.app.resources.get_ptr_mut[ScalableRenderer]()
        if rend_opt:
            ref ren = rend_opt.value()[unsafe_offset=0]
            mat_id = ren.register_material(MaterialAsset(base_color=col_r[1], roughness=0.72, metallic=0.04))
            mesh_id = ren.register_mesh(mesh, mat_id, build_lods=False)

        var spawned_eid = -1
        var spawned_ed_id = UInt64(0)
        if do_spawn:
            var prev_sup = studio._suppress_undo_record
            studio._suppress_undo_record = not record_undo
            spawned_eid = studio.spawn_entity(
                name=name,
                position=pos_r[1],
                collider_half_extents=(bounds_max - bounds_min) * Float32(0.35),
                base_color=col_r[1],
                roughness=Float32(0.72),
                metallic=Float32(0.04),
                mesh_id=mesh_id,
                record_undo=record_undo,
            )
            studio._suppress_undo_record = prev_sup
            if spawned_eid >= 0:
                spawned_ed_id = studio.editor_id_of(spawned_eid)
            studio.invalidate_capture_cache()

        return (
            False,
            '{"ok":true,"name":' + json_quote(name)
            + ',"preset":' + json_quote(preset)
            + ',"node_count":' + String(g.node_count())
            + ',"vertex_count":' + String(v_cnt)
            + ',"triangle_count":' + String(t_cnt)
            + ',"weathered":' + ("true" if weathered else "false")
            + ',"mesh_id":' + String(mesh_id)
            + ',"entity_id":' + String(spawned_eid)
            + ',"editor_id":' + String(spawned_ed_id)
            + ',"undo_depth":' + String(len(studio.undo_stack))
            + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}",
        )

    @no_inline
    def _tool_procedural_biome_scatter(
        mut self,
        doc: JsonDocument,
        args_node: Int,
        mut studio: FlintStudioState,
        record_undo: Bool = True,
    ) -> Tuple[Bool, String]:
        var seed = max(1, doc.integer(doc.object_get(args_node, "seed") if args_node >= 0 else -1, 42))
        var patch_sz = Float32(doc.number(doc.object_get(args_node, "patch_size") if args_node >= 0 else -1, 12.0))
        if not isfinite(patch_sz) or patch_sz < Float32(1.0):
            patch_sz = Float32(12.0)
        var do_spawn = doc.boolean(doc.object_get(args_node, "spawn_entities") if args_node >= 0 else -1, True)
        var spawn_cap = max(1, min(64, doc.integer(doc.object_get(args_node, "spawn_cap") if args_node >= 0 else -1, 24)))

        var surf_eid = _resolve_entity_ref(studio, doc, args_node, "surface_entity_id", "surface_editor_id")
        var surf_mesh = NativeMesh()
        var got_mesh = False
        if surf_eid >= 0 and studio.is_alive_id(surf_eid):
            var mid = studio.entities[surf_eid].mesh_id
            var rend_opt = studio.app.resources.get_ptr[ScalableRenderer]()
            if rend_opt and mid >= 0 and mid < len(rend_opt.value()[unsafe_offset=0].cpu_meshes):
                surf_mesh = rend_opt.value()[unsafe_offset=0].cpu_meshes[mid].copy()
                got_mesh = surf_mesh.triangle_count() > 0
        if not got_mesh:
            var mb = MeshBuilder()
            var half = patch_sz * Float32(0.5)
            mb.add_beveled_box(Vec3(0.0, -0.1, 0.0), Vec3(half, 0.1, half), bevel=Float32(0.0))
            surf_mesh = mb^.finish()

        var bg = BiomeScatterGraph(seed=seed)
        var layers_n = doc.object_get(args_node, "layers") if args_node >= 0 else -1
        if layers_n >= 0 and doc.nodes[layers_n].kind == 4 and doc.array_size(layers_n) > 0:
            for li in range(min(8, doc.array_size(layers_n))):
                var ln = doc.at(layers_n, li)
                if ln < 0 or doc.nodes[ln].kind != 5:
                    continue
                var lname = doc.text(doc.object_get(ln, "name"), "layer_" + String(li))
                var sp_id = doc.integer(doc.object_get(ln, "species_id"), li + 1)
                var spc = Float32(doc.number(doc.object_get(ln, "min_spacing"), 1.5))
                var smin = Float32(doc.number(doc.object_get(ln, "scale_min"), 0.5))
                var smax = Float32(doc.number(doc.object_get(ln, "scale_max"), 1.1))
                var max_i = max(1, min(512, doc.integer(doc.object_get(ln, "max_instances"), 32)))
                var sl_max = Float32(doc.number(doc.object_get(ln, "max_slope_deg"), 45.0))
                var rule = BiomeLayerRule.make(lname, sp_id, target_count=max_i, exclusion_radius=max(Float32(0.25), spc))
                rule.min_slope_deg = Float32(0.0)
                rule.max_slope_deg = sl_max
                rule.scale_min = max(Float32(0.1), smin)
                rule.scale_max = max(Float32(0.1), smax)
                _ = bg.add_layer(rule^)
        else:
            var rule = BiomeLayerRule.make("rocks", 1, target_count=24, exclusion_radius=Float32(1.6))
            rule.min_slope_deg = Float32(0.0)
            rule.max_slope_deg = Float32(45.0)
            rule.scale_min = Float32(0.4)
            rule.scale_max = Float32(0.9)
            _ = bg.add_layer(rule^)

        var ex_n = doc.object_get(args_node, "exclusions") if args_node >= 0 else -1
        if ex_n >= 0 and doc.nodes[ex_n].kind == 4:
            for ei in range(min(16, doc.array_size(ex_n))):
                var en = doc.at(ex_n, ei)
                if en < 0 or doc.nodes[en].kind != 5:
                    continue
                var ek = String(doc.text(doc.object_get(en, "kind"), "disc_xz").strip()).lower()
                if ek == "aabb":
                    var mn = _parse_vec3_arg(doc, doc.object_get(en, "min"), Vec3(-1.0, -1.0, -1.0))[1]
                    var mx = _parse_vec3_arg(doc, doc.object_get(en, "max"), Vec3(1.0, 1.0, 1.0))[1]
                    bg.add_exclusion(BiomeExclusionZone.aabb(mn, mx))
                elif ek == "corridor_xz":
                    var st = _parse_vec3_arg(doc, doc.object_get(en, "start"), Vec3(-2.0, 0.0, 0.0))[1]
                    var ed = _parse_vec3_arg(doc, doc.object_get(en, "end"), Vec3(2.0, 0.0, 0.0))[1]
                    var hw = Float32(doc.number(doc.object_get(en, "half_width"), 1.0))
                    bg.add_exclusion(BiomeExclusionZone.corridor_xz(st, ed, hw))
                else:
                    var ctr = _parse_vec3_arg(doc, doc.object_get(en, "center"), Vec3(0.0, 0.0, 0.0))[1]
                    var rad = Float32(doc.number(doc.object_get(en, "radius"), 1.5))
                    bg.add_exclusion(BiomeExclusionZone.disc_xz(ctr, rad))

        var res = bg.evaluate(surf_mesh)
        var spawned_eids = List[Int]()
        if do_spawn and res.total_count() > 0:
            var n_spawn = min(spawn_cap, res.total_count())
            var before_blob = studio._capture_world_blob() if record_undo else List[UInt8]()
            var prev_ids = studio.selected_entity_ids.copy()
            var prev_primary = studio.selected_entity_id
            var prev_anchor = studio.selection_anchor_id
            var prev_sup = studio._suppress_undo_record
            studio._suppress_undo_record = True
            for ii in range(n_spawn):
                ref inst = res.instances[ii]
                var eid = studio.spawn_entity(
                    name="Biome_" + String(inst.species_id) + "_" + String(ii + 1),
                    position=inst.pos + Vec3(0.0, inst.scale.y * Float32(0.35), 0.0),
                    rotation=inst.rot,
                    scale=inst.scale,
                    collider_half_extents=Vec3(0.35, 0.35, 0.35),
                    base_color=Vec3(0.45, 0.56, 0.36),
                    roughness=Float32(0.80),
                    metallic=Float32(0.0),
                    mesh_id=1,
                    record_undo=False,
                )
                if eid >= 0:
                    spawned_eids.append(eid)
            studio._suppress_undo_record = prev_sup
            studio._sync_ecs_and_physics()
            studio.invalidate_capture_cache()
            if record_undo and len(spawned_eids) > 0:
                studio._record_world_tx(
                    TX_BATCH_EDIT,
                    spawned_eids[0],
                    spawned_eids.copy(),
                    before_blob^,
                    prev_ids,
                    prev_primary,
                    prev_anchor,
                    "Biome Scatter (" + String(len(spawned_eids)) + " props)",
                )

        var eids_json = String("[")
        for i in range(len(spawned_eids)):
            if i > 0:
                eids_json += ","
            eids_json += String(spawned_eids[i])
        eids_json += "]"

        return (
            False,
            '{"ok":true,"seed":' + String(seed)
            + ',"layer_count":' + String(bg.layer_count())
            + ',"total_instances":' + String(res.total_count())
            + ',"spawned_count":' + String(len(spawned_eids))
            + ',"entity_ids":' + eids_json
            + ',"undo_depth":' + String(len(studio.undo_stack))
            + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}",
        )

    @no_inline
    def _tool_studio_fit_material_from_image(
        mut self,
        doc: JsonDocument,
        args_node: Int,
        mut studio: FlintStudioState,
        record_undo: Bool = True,
    ) -> Tuple[Bool, String]:
        var raw_img = doc.text(doc.object_get(args_node, "image_path") if args_node >= 0 else -1, "")
        var mname = doc.text(doc.object_get(args_node, "name") if args_node >= 0 else -1, "fitted_pbr")
        var steps = max(4, min(80, doc.integer(doc.object_get(args_node, "steps") if args_node >= 0 else -1, 16)))
        var starts = max(1, min(16, doc.integer(doc.object_get(args_node, "num_starts") if args_node >= 0 else -1, 8)))
        var use_gpu = doc.boolean(doc.object_get(args_node, "use_gpu") if args_node >= 0 else -1, True)
        var reg_tweaks = doc.boolean(doc.object_get(args_node, "register_tweaks") if args_node >= 0 else -1, True)
        var col_r = _parse_vec3_arg(doc, doc.object_get(args_node, "target_color") if args_node >= 0 else -1, Vec3(0.62, 0.44, 0.32))
        if not col_r[0]:
            return (True, '{"ok":false,"error":"invalid target_color"}')

        var fit_w = 64 if use_gpu else 16
        var fit_h = 64 if use_gpu else 16
        var target_rgb = List[Float32](capacity=fit_w * fit_h * 3)
        var source_kind = String("swatch")
        if raw_img.byte_length() > 0:
            var img_abs: String
            try:
                img_abs = sanitize_output_path(self.workspace_root, raw_img)
            except e:
                return (True, '{"ok":false,"error":' + json_quote("sandbox rejected image_path: " + String(e)) + "}")
            var img_bytes = read_bytes(img_abs)
            var dec = decode_png(img_bytes, 4096)
            if not dec.valid or dec.width <= 0 or dec.height <= 0:
                return (True, '{"ok":false,"error":"failed to decode PNG image_path"}')
            source_kind = String("png")
            for py in range(fit_h):
                var sy = min(dec.height - 1, (py * dec.height) // fit_h)
                for px in range(fit_w):
                    var sx = min(dec.width - 1, (px * dec.width) // fit_w)
                    var argb = dec.pixels[sy * dec.width + sx]
                    var r = Float32((argb >> 16) & 0xFF) / Float32(255.0)
                    var g = Float32((argb >> 8) & 0xFF) / Float32(255.0)
                    var b = Float32(argb & 0xFF) / Float32(255.0)
                    target_rgb.append(r * r)
                    target_rgb.append(g * g)
                    target_rgb.append(b * b)
        else:
            for py in range(fit_h):
                for px in range(fit_w):
                    var wave = Float32(0.92) + Float32(0.08) * sin(Float32(px + py) * Float32(0.5))
                    target_rgb.append(max(Float32(0.0), min(Float32(1.0), col_r[1].x * wave)))
                    target_rgb.append(max(Float32(0.0), min(Float32(1.0), col_r[1].y * wave)))
                    target_rgb.append(max(Float32(0.0), min(Float32(1.0), col_r[1].z * wave)))

        var cfg = MaterialFitConfig(num_starts=starts, steps=steps, use_gpu=use_gpu)
        var fit = fit_material_from_rgb(target_rgb, fit_w, fit_h, cfg, mname)
        var rjson = fit.recipe.to_json()
        var ma = fit.recipe.to_material_asset()
        var baked = fit.recipe.bake_to_canvas(64, 64)
        var baked_mat_id = -1
        var albedo_slot = -1
        var normal_slot = -1
        var orm_slot = -1
        var rend_fit = studio.app.resources.get_ptr_mut[ScalableRenderer]()
        if rend_fit:
            ref rf = rend_fit.value()[unsafe_offset=0]
            albedo_slot = rf.upload_procedural_texture(baked.albedo.pixels, baked.albedo.width, baked.albedo.height, 0, srgb=True, generate_mips=True)
            if albedo_slot >= 0:
                ma.set_albedo_slot(albedo_slot)
            normal_slot = rf.upload_procedural_texture(baked.normal.pixels, baked.normal.width, baked.normal.height, 1, srgb=False, generate_mips=True)
            if normal_slot >= 0:
                ma.set_normal_slot(normal_slot)
            orm_slot = rf.upload_procedural_texture(baked.orm.pixels, baked.orm.width, baked.orm.height, 2, srgb=False, generate_mips=True)
            if orm_slot >= 0:
                ma.set_orm_slot(orm_slot)
            baked_mat_id = rf.register_material(ma)

        var tweak_ids = List[Int]()
        if reg_tweaks:
            tweak_ids = fit.recipe.register_tweaks(studio.pie_tweaks, prefix=mname)

        self._ensure_memory_store(studio)
        var mem_mat = studio.app.resources.get_ptr_mut[AgentMemoryStore]()
        if mem_mat:
            mem_mat.value()[unsafe_offset=0].save_material_recipe(mname, rjson, raw_img, "diff_material,fitted")

        var eid = _resolve_entity_ref(studio, doc, args_node, "entity_id", "editor_id")
        var assigned = False
        if eid >= 0 and studio.is_alive_id(eid):
            var cur = studio.entities[eid].copy()
            cur.base_color = ma.base_color
            cur.roughness = ma.roughness
            cur.metallic = ma.metallic
            cur.clearcoat = ma.clearcoat
            if baked_mat_id >= 0:
                cur.material_id = baked_mat_id
            var prev_sup = studio._suppress_undo_record
            studio._suppress_undo_record = not record_undo
            assigned = studio.commit_node_edit(eid, cur^, "Fit Material " + mname)
            studio._suppress_undo_record = prev_sup
            studio.invalidate_capture_cache()

        return (
            False,
            '{"ok":true,"name":' + json_quote(mname)
            + ',"source":' + json_quote(source_kind)
            + ',"fit_resolution":' + String(fit_w)
            + ',"requested_gpu":' + ("true" if use_gpu else "false")
            + ',"initial_loss":' + _fmt_json_f64(Float64(fit.initial_loss))
            + ',"final_loss":' + _fmt_json_f64(Float64(fit.final_loss))
            + ',"used_gpu":' + ("true" if fit.used_gpu else "false")
            + ',"material_id":' + String(baked_mat_id)
            + ',"albedo_slot":' + String(albedo_slot)
            + ',"normal_slot":' + String(normal_slot)
            + ',"orm_slot":' + String(orm_slot)
            + ',"textures_baked":true'
            + ',"recipe_bytes":' + String(rjson.byte_length())
            + ',"recipe":' + rjson
            + ',"tweaks_registered":' + String(len(tweak_ids))
            + ',"entity_id":' + String(eid)
            + ',"assigned":' + ("true" if assigned else "false")
            + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}",
        )

    @no_inline
    def _tool_studio_preview_neural_transition(
        mut self,
        doc: JsonDocument,
        args_node: Int,
        mut studio: FlintStudioState,
    ) -> Tuple[Bool, String]:
        var dur_r = _parse_finite_f32_arg(doc, doc.object_get(args_node, "duration_sec") if args_node >= 0 else -1, Float32(0.6))
        var duration_sec = max(Float32(0.1), min(Float32(5.0), dur_r[1] if dur_r[0] else Float32(0.6)))
        var num_frames = max(4, min(120, doc.integer(doc.object_get(args_node, "num_frames") if args_node >= 0 else -1, 18)))
        var attach = doc.boolean(doc.object_get(args_node, "attach_component") if args_node >= 0 else -1, True)
        var head_x = Float32(1.0)
        var head_z = Float32(0.0)
        if args_node >= 0:
            var hn = doc.object_get(args_node, "heading")
            if hn >= 0 and doc.nodes[hn].kind == 4 and doc.array_size(hn) >= 2:
                head_x = Float32(doc.number(doc.at(hn, 0), 1.0))
                head_z = Float32(doc.number(doc.at(hn, 1), 0.0))

        var comp = NeuralInbetweenComponent()
        var n_joints = 8
        for f in range(NEURAL_CONTEXT_FRAMES):
            var pose = List[MbXform](capacity=n_joints)
            for j in range(n_joints):
                var px = Float32(f) * Float32(0.04) * head_x if j == 0 else Float32(0.0)
                var py = Float32(0.92) if j == 0 else Float32(0.15) * Float32(j)
                var pz = Float32(f) * Float32(0.04) * head_z if j == 0 else Float32(0.0)
                pose.append(MbXform(MbVec3(px, py, pz), MbQuat.identity()))
            comp.push_context_pose(pose)

        var tgt_poses = List[List[MbXform]]()
        var goal_pose = List[MbXform](capacity=n_joints)
        for j in range(n_joints):
            var px = Float32(1.0) * head_x if j == 0 else Float32(0.0)
            var py = Float32(0.92) if j == 0 else Float32(0.15) * Float32(j)
            var pz = Float32(1.0) * head_z if j == 0 else Float32(0.0)
            goal_pose.append(MbXform(MbVec3(px, py, pz), MbQuat.identity()))
        tgt_poses.append(goal_pose^)
        var req_id = comp.enqueue_target(tgt_poses^, desired_heading_x=head_x, desired_heading_z=head_z, priority=2)

        # Pump REAL `MotionBricksWorker` (ONNX if loaded, else procedural foot-locked inbetweening — NEVER a sine-bob fake!)
        if not studio.app.resources.has[MotionBricksBridgeResource]():
            studio.app.insert_resource(
                MotionBricksBridgeResource(MotionBricksWorker.procedural(make_default_soma_skeleton()))
            )
        var mb_opt = studio.app.resources.get_ptr_mut[MotionBricksBridgeResource]()
        var pumped = False
        if mb_opt:
            pumped = mb_opt.value()[unsafe_offset=0].worker.pump_sync(comp)
        if not pumped:
            var fallback_w = MotionBricksWorker.procedural(make_default_soma_skeleton())
            pumped = fallback_w.pump_sync(comp)
        var swapped = comp.swap_buffers_if_ready(force=True)
        var actual_frames = comp.front_clip.num_frames()
        var from_model = comp.front_clip.from_neural_model
        var samp = comp.sample_current(Float32(1.0) / NEURAL_SAMPLE_RATE)
        var stance = comp.foot_stance_mask(samp.contacts)
        var rem_sec = comp.remaining_seconds()

        var eid = _resolve_entity_ref(studio, doc, args_node, "entity_id", "editor_id")
        var attached = False
        if attach and eid >= 0 and studio.is_alive_id(eid):
            var ent = studio.resolve_entity(eid)
            if ent.valid() and studio.app.world.is_alive(ent):
                _ = studio.app.world.register_component[NeuralInbetweenComponent]()
                _ = studio.app.world.insert[NeuralInbetweenComponent](ent, comp^)
                attached = True

        var st_json = String("[")
        for si in range(len(stance)):
            if si > 0:
                st_json += ","
            st_json += "true" if stance[si] else "false"
        st_json += "]"

        return (
            False,
            '{"ok":true,"request_id":' + String(req_id)
            + ',"clip_frames":' + String(actual_frames)
            + ',"requested_frames":' + String(num_frames)
            + ',"duration_sec":' + _fmt_json_f64(Float64(duration_sec))
            + ',"pumped":' + ("true" if pumped else "false")
            + ',"swapped":' + ("true" if swapped else "false")
            + ',"from_neural_model":' + ("true" if from_model else "false")
            + ',"used_neural":' + ("true" if samp.used_neural else "false")
            + ',"remaining_sec":' + _fmt_json_f64(Float64(rem_sec))
            + ',"foot_stance_mask":' + st_json
            + ',"entity_id":' + String(eid)
            + ',"component_attached":' + ("true" if attached else "false") + "}",
        )



    def _inject_pie_input_frame(
        self,
        mut studio: FlintStudioState,
        action: String,
        pressed: Bool,
        has_a1: Bool,
        a1_val: Float32,
        has_a2: Bool,
        a2_x: Float32,
        a2_y: Float32,
        key_code: Int,
        mouse_btn: Int,
        has_md: Bool,
        mdx: Float32,
        mdy: Float32,
        is_first: Bool,
        dt: Float32,
    ):
        """Injects one tick of InputMap action and/or raw key/pointer input into PIE `InputStateResource` & `InputMap`."""
        var in_opt = studio.app.resources.get_ptr_mut[InputStateResource]()
        if in_opt:
            ref ist = in_opt.value()[unsafe_offset=0].input
            if key_code >= 0 and key_code < len(ist.keys):
                ist.keys[key_code] = pressed
                ist.pressed[key_code] = pressed and is_first
                ist.released[key_code] = not pressed
            if mouse_btn >= 0 and mouse_btn < len(ist.mouse):
                ist.mouse[mouse_btn] = pressed
                ist.mouse_pressed_state[mouse_btn] = pressed and is_first
                ist.mouse_released_state[mouse_btn] = not pressed
            if has_md:
                ist.delta_x = mdx
                ist.delta_y = mdy
            # Also press any physical key bound to `action` in Studio's InputMap
            if action.byte_length() > 0:
                for ci in range(len(studio.input_map.contexts)):
                    ref ctx = studio.input_map.contexts[ci]
                    for bi in range(len(ctx.bindings)):
                        ref b = ctx.bindings[bi]
                        if b.action_name == action and b.source_kind == BIND_KEY and b.code >= 0 and b.code < len(ist.keys):
                            ist.keys[b.code] = pressed
                            ist.pressed[b.code] = pressed and is_first
                            ist.released[b.code] = not pressed

        var act_kind = ACTION_AXIS2D if has_a2 else (ACTION_AXIS1D if has_a1 else ACTION_BOOL)
        var map_opt = studio.app.resources.get_ptr_mut[InputMap]()
        for pass_i in range(2):
            if pass_i == 0 and not map_opt:
                continue
            var mptr = Int(map_opt.value()) if pass_i == 0 else Int(Pointer(to=studio.input_map))
            ref imap = Pointer[InputMap, MutAnyOrigin](unsafe_from_address=mptr)[unsafe_offset=0]
            if in_opt:
                imap.update(in_opt.value()[unsafe_offset=0].input, dt)
            if action.byte_length() > 0:
                var ai = imap._action_index(action)
                if ai < 0:
                    ai = imap.register_action(action, act_kind)
                if ai >= 0 and ai < len(imap.actions):
                    imap.actions[ai].down = pressed or has_a1 or has_a2
                    imap.actions[ai].pressed = (pressed or has_a1 or has_a2) and is_first
                    imap.actions[ai].released = (not pressed) and (not has_a1) and (not has_a2)
                    if has_a2:
                        imap.actions[ai].value_x = a2_x
                        imap.actions[ai].value_y = a2_y
                    elif has_a1:
                        imap.actions[ai].value_x = a1_val
                        imap.actions[ai].value_y = Float32(0.0)
                    else:
                        imap.actions[ai].value_x = Float32(1.0) if pressed else Float32(0.0)
                        imap.actions[ai].value_y = Float32(0.0)
                    if imap.actions[ai].pressed:
                        imap.actions[ai].last_pressed_time = imap.elapsed_time
                        imap.actions[ai].has_unconsumed_press = True

    # ---- Bet E: Studio 2.0 Autonomous Director, Critic, Memory, Profiler, Timeline, Brush & IDE MCP Tools ----

    @no_inline
    def _ensure_memory_store(self, mut studio: FlintStudioState):
        if not studio.app.resources.has[AgentMemoryStore]():
            var store = AgentMemoryStore(self.workspace_root)
            _ = store.load_from_disk(self.workspace_root)
            studio.app.insert_resource(store^)

    @no_inline
    def _dispatch_studio2_tool(
        mut self,
        tool_name: String,
        doc: JsonDocument,
        args_node: Int,
        mut studio: FlintStudioState,
        has_renderer: Bool,
        ren_ptr: Int,
    ) -> Tuple[Bool, String]:
        if tool_name == "memory.read":
            return self._tool_memory_read(doc, args_node, studio)
        if tool_name == "memory.write":
            return self._tool_memory_write(doc, args_node, studio)
        if tool_name == "scene.diff_since":
            return self._tool_scene_diff_since(doc, args_node, studio)
        if tool_name == "director.plan":
            return self._tool_director_plan(doc, args_node, studio)
        if tool_name == "director.step":
            return self._tool_director_step(doc, args_node, studio)
        if tool_name == "director.render_sequence":
            return self._tool_director_render_sequence(doc, args_node)
        if tool_name == "director.scrub_and_capture":
            return self._tool_director_scrub_and_capture(doc, args_node, studio, has_renderer, ren_ptr)
        if tool_name == "studio.gate_define":
            return self._tool_studio_gate_define(doc, args_node, studio)
        if tool_name == "studio.ratchet_verify":
            return self._tool_studio_ratchet_verify(doc, args_node, studio, has_renderer, ren_ptr)
        if tool_name == "profiler.capture_frame_breakdown":
            return self._tool_profiler_capture_frame_breakdown(studio, has_renderer, ren_ptr)
        if tool_name == "brush.configure_and_stroke":
            return self._tool_brush_configure_and_stroke(doc, args_node, studio)
        if tool_name == "brush.get_ai_region":
            return self._tool_brush_get_ai_region(studio)
        if tool_name == "brush.csg_import_map":
            return self._tool_brush_csg_import_map(doc, args_node, studio)
        if tool_name == "brush.csg_audit":
            return self._tool_brush_csg_audit(doc, args_node, studio)
        if tool_name == "brush.csg_export_recipe":
            return self._tool_brush_csg_export_recipe(doc, args_node, studio)
        if tool_name == "studio.generate_kimodo_motion":
            return self._tool_studio_generate_kimodo_motion(doc, args_node, studio)
        if tool_name == "ide.open":
            return self._tool_ide_open(doc, args_node, studio)
        if tool_name == "world.build_recipe":
            return self._tool_world_build_recipe(doc, args_node, studio)
        if tool_name == "world.erode_terrain":
            return self._tool_world_erode_terrain(doc, args_node, studio)
        if tool_name == "world.generate_wfc":
            return self._tool_world_generate_wfc(doc, args_node, studio)
        if tool_name == "gameplay.configure_entity":
            return self._tool_gameplay_configure_entity(doc, args_node, studio)
        if tool_name == "physics.make_destructible":
            return self._tool_physics_make_destructible(doc, args_node, studio)
        if tool_name == "audio.configure_spatial":
            return self._tool_audio_configure_spatial(doc, args_node, studio)
        if tool_name == "audio.eval_cycles_pattern":
            return self._tool_audio_eval_cycles_pattern(doc, args_node, studio)
        if tool_name == "audio.inspect_spectrum_lufs":
            return self._tool_audio_inspect_spectrum_lufs(doc, args_node, studio)
        if tool_name == "studio.inspect_graph":
            return self._tool_studio_inspect_graph(doc, args_node, studio)
        if tool_name == "flook.set_wipe":
            return self._tool_flook_set_wipe(doc, args_node, studio)
        if tool_name == "gym.control":
            return self._tool_gym_control(doc, args_node, studio)
        return (True, '{"ok":false,"error":' + json_quote("unknown studio2 tool: " + tool_name) + "}")

    @no_inline
    def _tool_memory_read(
        self,
        doc: JsonDocument,
        args_node: Int,
        mut studio: FlintStudioState,
    ) -> Tuple[Bool, String]:
        self._ensure_memory_store(studio)
        var scope = doc.text(doc.object_get(args_node, "scope"), "decisions") if args_node >= 0 else String("decisions")
        var key = doc.text(doc.object_get(args_node, "key"), "") if args_node >= 0 else String("")
        var mem_opt = studio.app.resources.get_ptr[AgentMemoryStore]()
        if not mem_opt:
            return (True, '{"ok":false,"error":"memory store unavailable"}')
        var r = mem_opt.value()[unsafe_offset=0].read_entry(scope, key)
        return (not r[0], r[1])

    @no_inline
    def _tool_memory_write(
        self,
        doc: JsonDocument,
        args_node: Int,
        mut studio: FlintStudioState,
    ) -> Tuple[Bool, String]:
        self._ensure_memory_store(studio)
        var scope = doc.text(doc.object_get(args_node, "scope"), "decisions") if args_node >= 0 else String("decisions")
        var key = doc.text(doc.object_get(args_node, "key"), "") if args_node >= 0 else String("")
        var value = doc.text(doc.object_get(args_node, "value"), "") if args_node >= 0 else String("")
        var category = doc.text(doc.object_get(args_node, "category"), "decision") if args_node >= 0 else String("decision")
        var rationale = doc.text(doc.object_get(args_node, "rationale"), "") if args_node >= 0 else String("")
        var author_role = doc.text(doc.object_get(args_node, "author_role"), self.client_name) if args_node >= 0 else self.client_name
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
    def _tool_scene_diff_since(
        self,
        doc: JsonDocument,
        args_node: Int,
        mut studio: FlintStudioState,
    ) -> Tuple[Bool, String]:
        self._ensure_memory_store(studio)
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
        return (False, '{"ok":true,"diff":' + diff.to_json() + "}")

    @no_inline
    def _tool_director_plan(
        self,
        doc: JsonDocument,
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
    def _tool_director_step(
        mut self,
        doc: JsonDocument,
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
            var synced_auth = self.sync_director_auth_sessions(studio)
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
                + String(synced_auth)
                + ',"director":'
                + g_json_r
                + "}",
            )

        if action == "begin":
            var dispatch_acp = doc.boolean(doc.object_get(args_node, "dispatch_acp"), False) if args_node >= 0 else False
            if dispatch_acp and studio.agent_runtime.agent_configured():
                var ok_disp = studio.dispatch_director_stage(stage_id)
                var synced_auth = self.sync_director_auth_sessions(studio)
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
                    + String(synced_auth)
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
            var synced_auth = self.sync_director_auth_sessions(studio)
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
                + String(synced_auth)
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
    def _tool_director_render_sequence(self, doc: JsonDocument, args_node: Int) -> Tuple[Bool, String]:
        var job: String
        var output: String
        try:
            job = _sanitize_workspace_path(self.workspace_root, doc.text(doc.object_get(args_node, "job")))
            output = sanitize_output_path(self.workspace_root, doc.text(doc.object_get(args_node, "output")))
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
        args.append(self.workspace_root)
        var sample = doc.object_get(args_node, "frame")
        var artifact = output + "/preview.mp4"
        if sample >= 0:
            var frame = doc.integer(sample, -1)
            if frame < 0:
                return (True, '{"ok":false,"error":"frame must be a nonnegative index"}')
            args.append("--sample")
            args.append(String(frame))
            artifact = output + "/frames/" + String(frame) + ".png"
        if run_process_redirected(args, cwd=self.workspace_root) != 0 or file_size(artifact) <= 0:
            return (True, '{"ok":false,"error":"render failed; run render-sequence on this job for diagnostics"}')
        return (False, '{"ok":true,"artifact":' + json_quote(artifact) + ',"receipt":' + json_quote(output + "/render.json") + "}")

    @no_inline
    def _tool_director_scrub_and_capture(
        self,
        doc: JsonDocument,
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
                safe_out = sanitize_output_path(self.workspace_root, out_rel)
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
    def _tool_studio_gate_define(
        self,
        doc: JsonDocument,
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
    def _tool_studio_ratchet_verify(
        self,
        doc: JsonDocument,
        args_node: Int,
        mut studio: FlintStudioState,
        has_renderer: Bool,
        ren_ptr: Int,
    ) -> Tuple[Bool, String]:
        if not studio.app.resources.has[AgentCritic]():
            studio.app.insert_resource(AgentCritic())
        var mem_root = studio.project_root if studio.project_root.byte_length() > 0 else self.workspace_root
        var mem_dir = (mem_root + "/.flint/memory") if mem_root.byte_length() > 0 else String("")
        if mem_dir.byte_length() > 0:
            var c_init = studio.app.resources.get_ptr_mut[AgentCritic]()
            if c_init and not c_init.value()[unsafe_offset=0].has_baseline:
                _ = c_init.value()[unsafe_offset=0].load_baselines(mem_dir)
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
                rsafe = _sanitize_workspace_path(self.workspace_root, ref_rel)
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

        # Always compute LIVE semantic health directly from Studio scene (NEVER trust caller JSON zeros!)
        var live_health = compute_studio_semantic_health(studio)
        var exp = compute_image_exposure_ratios(pixels)
        var metrics = CriticMetrics()
        metrics.clipped_white_ratio = exp[0]
        metrics.crushed_black_ratio = exp[1]
        metrics.hero_thirds_offset = compute_hero_thirds_offset(pixels, cap_w, cap_h)
        metrics.state_hash = studio.state_hash()
        metrics.floating_count = live_health.floating_count
        metrics.penetration_count = live_health.penetration_count
        metrics.nav_walkable_ratio = live_health.nav_walkable_ratio
        metrics.playtest_violations = studio.last_playtest_violations
        for oi in range(min(len(live_health.offending_editor_ids), len(live_health.offending_reasons))):
            metrics.add_offender(live_health.offending_editor_ids[oi], live_health.offending_reasons[oi])
        # Caller-supplied numbers may only raise severity for strict synthetic probes, NEVER lower live defects!
        if args_node >= 0:
            var fl_n = doc.object_get(args_node, "floating_count")
            if fl_n >= 0:
                metrics.floating_count = max(metrics.floating_count, max(0, doc.integer(fl_n, 0)))
            var pen_n = doc.object_get(args_node, "penetration_count")
            if pen_n >= 0:
                metrics.penetration_count = max(metrics.penetration_count, max(0, doc.integer(pen_n, 0)))
            var pv_n = doc.object_get(args_node, "playtest_violations")
            if pv_n >= 0:
                metrics.playtest_violations = max(metrics.playtest_violations, max(0, doc.integer(pv_n, 0)))
            var ht_n = doc.object_get(args_node, "hero_thirds_offset")
            if ht_n >= 0:
                metrics.hero_thirds_offset = max(metrics.hero_thirds_offset, Float32(max(0.0, doc.number(ht_n, 0.0))))
            var eh_n = doc.object_get(args_node, "expected_hash")
            if eh_n >= 0:
                if doc.nodes[eh_n].kind == 3:
                    var ehs = doc.text(eh_n, "0")
                    var ehb = ehs.as_bytes()
                    var ehv: UInt64 = 0
                    for hi in range(len(ehb)):
                        if ehb[hi] >= 48 and ehb[hi] <= 57:
                            ehv = ehv * UInt64(10) + UInt64(ehb[hi] - 48)
                    metrics.expected_hash = ehv
                else:
                    var ehi = doc.integer(eh_n, 0)
                    if ehi > 0:
                        metrics.expected_hash = UInt64(ehi)
            var wpf_n = doc.object_get(args_node, "web_parity_flip")
            if wpf_n >= 0:
                metrics.has_web_parity = True
                metrics.web_parity_flip = max(0.0, doc.number(wpf_n, 0.0))

        var web_px = List[UInt32]()
        var web_w = 0
        var web_h = 0
        if web_rel.byte_length() > 0:
            var wsafe = String("")
            var wok: Bool
            try:
                wsafe = _sanitize_workspace_path(self.workspace_root, web_rel)
                wok = True
            except:
                wok = False
            if wok:
                var wimg = decode_png(read_bytes(wsafe))
                if wimg.valid and wimg.width > 0 and wimg.height > 0:
                    web_px = wimg.pixels.copy()
                    web_w = wimg.width
                    web_h = wimg.height

        var c_opt = studio.app.resources.get_ptr_mut[AgentCritic]()
        if not c_opt:
            return (True, '{"ok":false,"error":"critic unavailable"}')
        ref critic = c_opt.value()[unsafe_offset=0]
        var prev_ht = metrics.hero_thirds_offset
        var prev_eh = metrics.expected_hash
        var prev_has_wp = metrics.has_web_parity
        var prev_wp = metrics.web_parity_flip
        critic.populate_derived_metrics(metrics, pixels, cap_w, cap_h, web_px, web_w, web_h, prev_eh)
        metrics.hero_thirds_offset = max(metrics.hero_thirds_offset, prev_ht)
        if prev_has_wp:
            metrics.has_web_parity = True
            metrics.web_parity_flip = max(metrics.web_parity_flip, prev_wp)
        var prev_px = critic.baseline_pixels.copy()
        var prev_w = critic.baseline_w
        var prev_h = critic.baseline_h
        var base_tx = critic.baseline_tx_id
        var base_step = critic.baseline_step_id
        var verdict = critic.evaluate(metrics, pixels, cap_w, cap_h, ref_px, ref_w, ref_h)

        if ab_rel.byte_length() > 0 and len(prev_px) > 0 and prev_w > 0 and prev_h > 0:
            var ab_prev = (
                prev_px.copy()
                if (prev_w == cap_w and prev_h == cap_h and len(prev_px) == cap_w * cap_h)
                else resample_argb_bilinear(prev_px, prev_w, prev_h, cap_w, cap_h)
            )
            var ab_safe = String("")
            var ab_ok: Bool
            try:
                ab_safe = sanitize_output_path(self.workspace_root, ab_rel)
                ab_ok = True
            except:
                ab_ok = False
            if ab_ok and len(ab_prev) == cap_w * cap_h:
                var ab_dir = parent_directory(ab_safe)
                if ab_dir.byte_length() > 0:
                    _ = make_dirs(ab_dir)
                if critic.write_ab_proof(ab_prev, pixels, cap_w, cap_h, ab_safe):
                    verdict.ab_split_png_path = ab_safe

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

        return (
            False,
            '{"ok":true,"ratchet_step":'
            + String(ratchet_step)
            + ',"live_floating":'
            + String(live_health.floating_count)
            + ',"live_penetrations":'
            + String(live_health.penetration_count)
            + ',"reference_resampled":'
            + ("true" if ref_resampled else "false")
            + ',"rolled_back_steps":'
            + String(rolled_steps)
            + ',"verdict":'
            + verdict.to_json()
            + "}",
        )

    @no_inline
    def _tool_profiler_capture_frame_breakdown(
        self,
        mut studio: FlintStudioState,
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
    def _tool_brush_configure_and_stroke(
        self,
        doc: JsonDocument,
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
    def _tool_brush_get_ai_region(self, mut studio: FlintStudioState) -> Tuple[Bool, String]:
        if not studio.app.resources.has[BrushToolState]():
            studio.app.insert_resource(BrushToolState())
        var b_opt = studio.app.resources.get_ptr[BrushToolState]()
        if not b_opt:
            return (True, '{"ok":false,"error":"brush state unavailable"}')
        return (False, '{"ok":true,"region":' + b_opt.value()[unsafe_offset=0].ai_lasso.to_mcp_json() + "}")

    @no_inline
    def _tool_brush_csg_import_map(
        self,
        doc: JsonDocument,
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
                sp = _sanitize_workspace_path(self.workspace_root, raw_path, allow_root_dir=False)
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
    def _tool_brush_csg_audit(
        self,
        doc: JsonDocument,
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
    def _tool_brush_csg_export_recipe(
        self,
        doc: JsonDocument,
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
                so = sanitize_output_path(self.workspace_root, raw_out)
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
                smo = sanitize_output_path(self.workspace_root, raw_map_out)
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
    def _tool_studio_generate_kimodo_motion(
        self,
        doc: JsonDocument,
        args_node: Int,
        mut studio: FlintStudioState,
    ) -> Tuple[Bool, String]:
        """Generates a Pure-Mojo Kimodo text-to-motion clip in-process (ONNX when `model_dir` has Kimodo weights,
        procedural SOMA fallback otherwise) and binds it onto the target or selected entity."""
        var prompt = doc.text(doc.object_get(args_node, "prompt"), "walk forward") if args_node >= 0 else String("walk forward")
        var raw_model_dir = doc.text(doc.object_get(args_node, "model_dir"), "") if args_node >= 0 else String("")
        var frames = max(8, min(600, doc.integer(doc.object_get(args_node, "frames"), 60))) if args_node >= 0 else 60
        var fps = Float32(max(10.0, min(120.0, doc.number(doc.object_get(args_node, "fps"), 30.0)))) if args_node >= 0 else Float32(30.0)
        var target_eid = _resolve_entity_ref(studio, doc, args_node, "entity_id", "editor_id") if args_node >= 0 else -1
        var safe_model_dir = String("")
        if raw_model_dir.byte_length() > 0:
            try:
                safe_model_dir = _sanitize_workspace_path(self.workspace_root, raw_model_dir, allow_root_dir=True)
            except e:
                return (True, '{"ok":false,"error":' + json_quote("sandbox rejected model_dir: " + String(e)) + "}")
        var res = studio.run_kimodo_generation(prompt, frames, UInt32(1337), safe_model_dir, fps, target_eid)
        return (
            False,
            '{"ok":' + ("true" if res[0] else "false")
            + ',"prompt":' + json_quote(prompt)
            + ',"frames":' + String(res[1])
            + ',"channels":' + String(res[2])
            + ',"used_onnx":' + ("true" if res[3] else "false")
            + ',"entity_id":' + String(target_eid if target_eid >= 0 else studio.selected_entity_id)
            + ',"status":' + json_quote(res[4]) + "}",
        )

    @no_inline
    def _tool_ide_open(
        self,
        doc: JsonDocument,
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
            safe_path = _sanitize_workspace_path(self.workspace_root, raw_path)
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
        if bridge_url.byte_length() == 0 and self.workspace_root.byte_length() > 0:
            var bmeta = read_bytes(self.workspace_root + "/.flint/ide_bridge.json")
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
    def _tool_world_build_recipe(
        self,
        doc: JsonDocument,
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
    def _tool_world_erode_terrain(
        self,
        doc: JsonDocument,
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
    def _tool_world_generate_wfc(
        self,
        doc: JsonDocument,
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
    def _tool_gameplay_configure_entity(
        self,
        doc: JsonDocument,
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
    def _tool_physics_make_destructible(
        self,
        doc: JsonDocument,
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
    def _tool_audio_configure_spatial(
        self,
        doc: JsonDocument,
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
    def _tool_audio_eval_cycles_pattern(
        self,
        doc: JsonDocument,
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
    def _tool_audio_inspect_spectrum_lufs(
        self,
        doc: JsonDocument,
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
    def _tool_studio_inspect_graph(
        self,
        doc: JsonDocument,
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
    def _tool_flook_set_wipe(
        self,
        doc: JsonDocument,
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
                var abs_l = _sanitize_workspace_path(self.workspace_root, load_p)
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
                var abs_s = sanitize_output_path(self.workspace_root, save_p)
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
    def _tool_gym_control(
        self,
        doc: JsonDocument,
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
                var abs_ep = sanitize_output_path(self.workspace_root, raw_ep)
                var pdir = parent_directory(abs_ep)
                if pdir.byte_length() > 0 and pdir != ".":
                    _ = make_dirs(pdir)
                _ = fg.export_policy_safetensors(abs_ep)
            except e:
                return (True, '{"ok":false,"error":' + json_quote("policy export failed: " + String(e)) + "}")

        return (False, '{"ok":true,"action":' + json_quote(action) + ',"gym":' + fg.to_json() + "}")

    def _handle_request_bytes(
        mut self,
        raw: List[UInt8],
        mut studio: FlintStudioState,
        mut assets: AssetServer,
        mut pool: JobPool,
        has_renderer: Bool,
        ren_ptr: Int,
    ) -> String:
        self.requests_handled += 1
        self._active_signed_envelope = String("")
        var doc: JsonDocument
        if self.hmac_auth_enabled and not self._gate_bypass:
            var raw_str = String(unsafe_from_utf8=raw)
            var auth_res = verify_mcp_envelope(self.session_auth, raw_str)
            if not auth_res.ok:
                self.hmac_rejected_count += 1
                self.last_auth_error = auth_res.error_code
                return _jsonrpc_err(
                    "null",
                    MCP_ERR_UNAUTHORIZED,
                    "Unauthorized: MCP HMAC envelope verification failed ("
                    + auth_res.error_code
                    + ")",
                )
            self.hmac_verified_count += 1
            self.last_verified_seq = auth_res.seq
            self.last_auth_error = String("")
            self.session_authenticated = True
            self._active_signed_envelope = raw_str
            var payload_bytes = List[UInt8](capacity=auth_res.payload.byte_length())
            for pb in auth_res.payload.as_bytes():
                payload_bytes.append(pb)
            doc = parse_json(payload_bytes)
        else:
            doc = parse_json(raw)
        if doc.valid and doc.root >= 0 and doc.nodes[doc.root].kind == 4:
            return _jsonrpc_err("null", JSONRPC_PARSE_ERROR, "Parse error: JSON-RPC batches are not supported; send one object per message")
        if not doc.valid or doc.root < 0 or doc.nodes[doc.root].kind != 5:
            return _jsonrpc_err("null", JSONRPC_PARSE_ERROR, "Parse error: invalid JSON object")

        var jv = doc.text(doc.object_get(doc.root, "jsonrpc"), "")
        var method_node = doc.object_get(doc.root, "method")
        var id_node = doc.object_get(doc.root, "id")
        var has_id = id_node >= 0
        var id_raw = _json_raw_id(doc, id_node)

        if jv != "2.0" or method_node < 0 or doc.nodes[method_node].kind != 3:
            return _jsonrpc_err(id_raw, JSONRPC_INVALID_REQUEST, "Invalid JSON-RPC 2.0 request")

        var method = doc.text(method_node)

        # Enforce optional `auth_token` on `initialize` and all requests!
        if self.auth_token.byte_length() > 0:
            var supplied_tok = Self._extract_auth_token(doc)
            if method == "initialize":
                if not _const_time_str_eq(supplied_tok, self.auth_token):
                    if not has_id:
                        return String()
                    return _jsonrpc_err(id_raw, MCP_ERR_UNAUTHORIZED, "Unauthorized: invalid or missing auth_token")
                self.session_authenticated = True
            else:
                if not self.session_authenticated:
                    if supplied_tok.byte_length() > 0 and _const_time_str_eq(supplied_tok, self.auth_token):
                        self.session_authenticated = True
                    else:
                        if not has_id:
                            return String()
                        return _jsonrpc_err(id_raw, MCP_ERR_UNAUTHORIZED, "Unauthorized: session not authenticated")

        # Lifecycle: socket clients (and the stdio loop) must `initialize` before anything but `ping`.
        if (
            (self.active_client_key != 0 or self.require_initialize)
            and not self.initialized
            and method != "initialize"
            and method != "ping"
        ):
            if not has_id:
                return String()
            return _jsonrpc_err(id_raw, MCP_ERR_NOT_INITIALIZED, "Server not initialized: send initialize first")

        # Notifications (`id` omitted) produce no response frame per JSON-RPC 2.0 / MCP spec
        if not has_id:
            if method == "notifications/initialized":
                self.initialized = True
            return String()

        if method == "initialize":
            self.initialized = True
            var params_node = doc.object_get(doc.root, "params")
            var want_ver = String("")
            if params_node >= 0:
                var ci = doc.object_get(params_node, "clientInfo")
                if ci >= 0:
                    self.client_name = doc.text(doc.object_get(ci, "name"), "mcp-client")
                var pv = doc.object_get(params_node, "protocolVersion")
                if pv >= 0 and doc.nodes[pv].kind == 3:
                    want_ver = doc.text(pv)
            self.protocol_version = negotiate_mcp_protocol_version(want_ver)
            # The tool/resource/prompt catalogs are live-backed; listChanged notifications are unused.
            var init_res = (
                '{"protocolVersion":' + json_quote(self.protocol_version)
                + ',"capabilities":{"tools":{"listChanged":false},"resources":{"subscribe":false,"listChanged":false},"prompts":{"listChanged":false}}'
                + ',"serverInfo":{"name":"flint-engine-mcp-v2","version":"5.0.0","build":'
                + json_quote(build_stamp()) + "}}"
            )
            return _jsonrpc_ok(id_raw, init_res)

        if method == "ping":
            return _jsonrpc_ok(id_raw, "{}")

        if method == "tools/list":
            return _jsonrpc_ok(
                id_raw,
                _studio2_augment_tools_list_json(_mcp_tools_list_json(self._structured()), self._structured()),
            )

        if method == "resources/list":
            return _jsonrpc_ok(id_raw, _studio2_augment_resources_list_json(_mcp_resources_list_json()))

        if method == "resources/read":
            var params_node = doc.object_get(doc.root, "params")
            if params_node < 0 or doc.nodes[params_node].kind != 5:
                return _jsonrpc_err(id_raw, JSONRPC_INVALID_PARAMS, "resources/read requires params object")
            var uri = doc.text(doc.object_get(params_node, "uri"), "")
            if uri.byte_length() == 0:
                return _jsonrpc_err(id_raw, JSONRPC_INVALID_PARAMS, "resources/read requires uri string")
            return self._handle_resources_read(id_raw, uri, studio, assets)

        if method == "prompts/list":
            return _jsonrpc_ok(id_raw, _mcp_prompts_list_json())

        if method == "prompts/get":
            var params_node = doc.object_get(doc.root, "params")
            if params_node < 0 or doc.nodes[params_node].kind != 5:
                return _jsonrpc_err(id_raw, JSONRPC_INVALID_PARAMS, "prompts/get requires params object")
            var pname = doc.text(doc.object_get(params_node, "name"), "")
            if pname.byte_length() == 0:
                return _jsonrpc_err(id_raw, JSONRPC_INVALID_PARAMS, "prompts/get requires prompt name")
            var pargs = doc.object_get(params_node, "arguments")
            return self._handle_prompts_get(id_raw, pname, doc, pargs, studio)

        if method == "tools/call":
            var params_node = doc.object_get(doc.root, "params")
            if params_node < 0 or doc.nodes[params_node].kind != 5:
                return _jsonrpc_err(id_raw, JSONRPC_INVALID_PARAMS, "tools/call requires params object")
            var tname = doc.text(doc.object_get(params_node, "name"), "")
            if tname.byte_length() == 0:
                return _jsonrpc_err(id_raw, JSONRPC_INVALID_PARAMS, "tools/call missing tool name")
            var args_node = doc.object_get(params_node, "arguments")
            var args_str = json_text(doc, args_node) if args_node >= 0 else String("{}")
            # Stable identity: `editor_id` (never reused) resolves to the current slot and wins over a
            # legacy integer `entity_id`, which may point at a different entity after a slot is reused.
            var ed_node = doc.object_get(args_node, "editor_id") if args_node >= 0 else -1
            if ed_node >= 0:
                var ed_parsed = _parse_strict_json_int(doc, ed_node)
                if not ed_parsed[0] or ed_parsed[1] <= 0:
                    return _jsonrpc_ok(id_raw, _mcp_tool_result('{"ok":false,"error":"editor_id must be a positive integer"}', is_error=True, structured=self._structured()))
                var slot = studio.slot_for_editor_id(UInt64(ed_parsed[1]))
                if slot < 0:
                    return _jsonrpc_ok(
                        id_raw,
                        _mcp_tool_result(
                            '{"ok":false,"error":"unknown editor_id","editor_id":' + String(ed_parsed[1]) + "}",
                            is_error=True,
                            structured=self._structured(),
                        ),
                    )
                var inner = args_str
                var ib = inner.as_bytes()
                var body = String("")
                if len(ib) >= 2:
                    body = String(unsafe_from_utf8=ib[1 : len(ib) - 1])
                var sep = "," if body.strip().byte_length() > 0 else ""
                # Keys are looked up first-match, so the resolved slot goes in front of any old `entity_id`.
                var new_args = '{"entity_id":' + String(slot) + sep + body + "}"
                var new_req = (
                    '{"jsonrpc":"2.0","id":0,"method":"tools/call","params":{"name":'
                    + json_quote(tname) + ',"arguments":' + new_args + "}}"
                )
                var nb = List[UInt8](capacity=new_req.byte_length())
                for b in new_req.as_bytes():
                    nb.append(b)
                var ndoc = parse_json(nb)
                if not ndoc.valid:
                    return _jsonrpc_err(id_raw, JSONRPC_INVALID_PARAMS, "could not rewrite arguments for editor_id")
                var np = ndoc.object_get(ndoc.root, "params")
                var na = ndoc.object_get(np, "arguments")
                return self._finish_tool_call(id_raw, tname, new_args, ndoc, na, studio, assets, pool, has_renderer, ren_ptr)
            return self._finish_tool_call(id_raw, tname, args_str, doc, args_node, studio, assets, pool, has_renderer, ren_ptr)

        return _jsonrpc_err(id_raw, JSONRPC_METHOD_NOT_FOUND, "Method not found: " + method)

    def _handle_resources_read(
        self,
        id_raw: String,
        uri: String,
        studio: FlintStudioState,
        assets: AssetServer,
    ) -> String:
        """Serves live `flint://scene/digest`, `flint://project/schema`, and `flint://docs/art_recipes`."""
        if uri == "flint://scene/digest":
            var bnd = _scene_world_bounds(studio, -1)
            var live_cnt = 0
            var vis_cnt = 0
            var light_cnt = 0
            var ents_brief = String("[")
            for i in range(len(studio.entities)):
                ref e = studio.entities[i]
                if not e.alive:
                    continue
                live_cnt += 1
                if e.visible and e.enabled:
                    vis_cnt += 1
                var eh = studio.resolve_entity(i)
                if eh.valid() and (
                    studio.app.world.has[PointLightComponent](eh)
                    or studio.app.world.has[SpotLightComponent](eh)
                ):
                    light_cnt += 1
                if live_cnt <= 32:
                    if live_cnt > 1:
                        ents_brief += ","
                    ents_brief += (
                        '{"editor_id":' + String(studio.editor_id_of(i))
                        + ',"entity_id":' + String(i)
                        + ',"name":' + json_quote(e.name)
                        + ',"position":' + _fmt_vec3_json(e.translation) + "}"
                    )
            ents_brief += "]"
            var nav_opt = studio.app.resources.get_ptr[NavPluginStateResource]()
            var nav_polys = nav_opt.value()[unsafe_offset=0].navmesh.poly_count() if nav_opt else 0
            var digest = (
                '{"live_entities":' + String(live_cnt)
                + ',"visible_entities":' + String(vis_cnt)
                + ',"light_count":' + String(light_cnt)
                + ',"mood":' + json_quote(studio.art_env.mood_name)
                + ',"exposure":' + _fmt_json_f64(Float64(studio.art_env.exposure))
                + ',"fog_density":' + _fmt_json_f64(Float64(studio.art_env.fog_density))
                + ',"camera":{"eye":' + _fmt_vec3_json(studio.cam_pos)
                + ',"target":' + _fmt_vec3_json(studio.cam_target)
                + ',"fov_deg":' + _fmt_json_f64(Float64(studio.fov_y_deg)) + "}"
                + ',"bounds_min":' + _fmt_vec3_json(bnd[0])
                + ',"bounds_max":' + _fmt_vec3_json(bnd[1])
                + ',"navmesh_polys":' + String(nav_polys)
                + ',"state_hash":' + json_quote(String(studio.state_hash()))
                + ',"entities":' + ents_brief + "}"
            )
            return _jsonrpc_ok(
                id_raw,
                '{"contents":[{"uri":' + json_quote(uri) + ',"mimeType":"application/json","text":' + json_quote(digest) + "}]}",
            )

        if uri == "flint://project/schema":
            var comps_json = String("[")
            var sorted_idx = studio.registry.sorted_entry_indices()
            for si in range(len(sorted_idx)):
                ref entry = studio.registry.entries[sorted_idx[si]]
                if si > 0:
                    comps_json += ","
                comps_json += (
                    '{"name":' + json_quote(entry.schema_name)
                    + ',"is_pod":' + ("true" if entry.is_pod else "false")
                    + ',"version":' + String(entry.schema_version) + "}"
                )
            comps_json += "]"

            var acts_json = String("[")
            for ai in range(len(studio.input_map.actions)):
                if ai > 0:
                    acts_json += ","
                acts_json += json_quote(studio.input_map.actions[ai].name)
            acts_json += "]"

            var ctxs_json = String("[")
            for ci in range(len(studio.input_map.contexts)):
                if ci > 0:
                    ctxs_json += ","
                ctxs_json += json_quote(studio.input_map.contexts[ci].name)
            ctxs_json += "]"

            var tweaks_json = String("[")
            var seen_tw = List[String]()
            var tw_cnt = 0
            var res_tp = studio.app.resources.get_ptr[TweakPanel]()
            if res_tp:
                _append_tweaks_from_panel(res_tp.value()[unsafe_offset=0], "world_resource", "", seen_tw, tweaks_json, tw_cnt)
            _append_tweaks_from_panel(studio.pie_tweaks, "studio_pie", "", seen_tw, tweaks_json, tw_cnt)
            tweaks_json += "]"

            var schema_json = (
                '{"components":' + comps_json
                + ',"input_actions":' + acts_json
                + ',"input_contexts":' + ctxs_json
                + ',"tweaks":' + tweaks_json
                + ',"mounted_archives":' + String(len(assets.mounts))
                + ',"live_meshes":' + String(assets.meshes.live_count)
                + ',"live_textures":' + String(assets.textures.live_count) + "}"
            )
            return _jsonrpc_ok(
                id_raw,
                '{"contents":[{"uri":' + json_quote(uri) + ',"mimeType":"application/json","text":' + json_quote(schema_json) + "}]}",
            )

        if uri == "flint://docs/art_recipes" or uri.startswith("flint://docs/art_recipes#"):
            var section_q = String("")
            var hash_pos = uri.find("#")
            if hash_pos >= 0 and hash_pos + 1 < uri.byte_length():
                section_q = String(uri[byte = hash_pos + 1 : uri.byte_length()])
            var doc_bytes = read_bytes(self.workspace_root + "/docs/FLINT_ART_RECIPES.md")
            if len(doc_bytes) == 0:
                var launcher = _resolve_flint_launcher_path()
                if launcher.byte_length() > 0:
                    var eng_root = parent_directory(parent_directory(launcher))
                    doc_bytes = read_bytes(eng_root + "/docs/FLINT_ART_RECIPES.md")
            if len(doc_bytes) == 0:
                doc_bytes = read_bytes("docs/FLINT_ART_RECIPES.md")
            var body = (
                _extract_markdown_section(String(unsafe_from_utf8=doc_bytes), section_q)
                if len(doc_bytes) > 0
                else String("# Flint Art Recipes\nUse scene.set_mood, procedural.create_mesh, material.create_procedural, light.spawn, scene.solve_layout, and render.capture_multiview.\n")
            )
            return _jsonrpc_ok(
                id_raw,
                '{"contents":[{"uri":' + json_quote(uri) + ',"mimeType":"text/markdown","text":' + json_quote(body) + "}]}",
            )

        if uri.startswith("flint://memory/"):
            var mem_opt = studio.app.resources.get_ptr[AgentMemoryStore]()
            var found = False
            var mime = String("application/json")
            var body = String("")
            if mem_opt:
                var r = mem_opt.value()[unsafe_offset=0].render_resource(uri)
                found = r[0]
                mime = r[1]
                body = r[2]
            else:
                var tmp_mem = AgentMemoryStore(self.workspace_root)
                _ = tmp_mem.load_from_disk(self.workspace_root)
                var r = tmp_mem.render_resource(uri)
                found = r[0]
                mime = r[1]
                body = r[2]
            if found:
                return _jsonrpc_ok(
                    id_raw,
                    '{"contents":[{"uri":'
                    + json_quote(uri)
                    + ',"mimeType":'
                    + json_quote(mime)
                    + ',"text":'
                    + json_quote(body)
                    + "}]}",
                )

        return _jsonrpc_err(id_raw, JSONRPC_INVALID_PARAMS, "Unknown MCP resource URI: " + uri)

    def _handle_prompts_get(
        self,
        id_raw: String,
        pname: String,
        doc: JsonDocument,
        args_node: Int,
        studio: FlintStudioState,
    ) -> String:
        """Hydrates live task prompt templates (`compose-scene`, `lookdev-audit`, `debug-gameplay`, `web-export`)."""
        var live_cnt = studio.live_entity_count()
        var mood_cur = studio.art_env.mood_name if studio.art_env.mood_name.byte_length() > 0 else String("default")
        var desc: String
        var text: String

        if pname == "compose-scene":
            var theme = doc.text(doc.object_get(args_node, "theme") if args_node >= 0 else -1, "architectural courtyard")
            var style = doc.text(doc.object_get(args_node, "style") if args_node >= 0 else -1, mood_cur)
            desc = "Compose and ground a 3D scene with declarative layout solving and multiview critique"
            text = (
                "Compose a 3D scene for theme '" + theme + "' in style '" + style + "' "
                + "(current live entities: " + String(live_cnt) + "). "
                + "1) Read flint://scene/digest and flint://docs/art_recipes. "
                + "2) Spawn procedural meshes, materials, and lights atomically via scene.batch_apply. "
                + "3) Ground and arrange props declaratively with scene.solve_layout (preview dry_run:true, then commit with settle_ticks). "
                + "4) Run scene.inspect_semantic until floating_count==0 and penetration_count==0, then verify with render.capture_multiview."
            )
        elif pname == "lookdev-audit":
            var focus = doc.text(doc.object_get(args_node, "focus_entity") if args_node >= 0 else -1, "scene")
            var mood = doc.text(doc.object_get(args_node, "mood") if args_node >= 0 else -1, mood_cur)
            desc = "Closed-loop lookdev exposure, framing, material, and FLIP diff audit"
            text = (
                "Perform a lookdev audit focused on '" + focus + "' (mood: '" + mood + "', live entities: " + String(live_cnt) + "). "
                + "1) Capture a 4-angle turnaround via render.capture_multiview (preset='turntable_4', annotate_som=true, inline_image=true). "
                + "2) Inspect luminance p05/p50/p95, clipped_white_ratio, crushed_black_ratio, and hero_thirds_offset telemetry. "
                + "3) Tune lighting/atmosphere/materials and F6 tweaks (tweaks.list / tweaks.set). "
                + "4) Re-capture with reference_path to verify FLIP improvement."
            )
        elif pname == "debug-gameplay":
            var symptom = doc.text(doc.object_get(args_node, "symptom") if args_node >= 0 else -1, "verify gameplay invariants")
            var target = doc.text(doc.object_get(args_node, "target_entity") if args_node >= 0 else -1, "Player")
            desc = "100x-realtime autonomous PIE playtest and invariant debugging"
            text = (
                "Debug gameplay issue '" + symptom + "' for target '" + target + "' (live entities: " + String(live_cnt) + "). "
                + "1) Inspect flint://project/schema and ecs.inspect_components on the target entity. "
                + "2) Run pie.run_playtest with invariants (no_fall_below_y, no_nan_state, max_penetration_m, trigger_reached, stagnation_stuck_ticks) to capture a deterministic .flrp repro. "
                + "3) Check code.diagnostics, fix gameplay code if authorized via code.build_hot_reload, and re-run pie.run_playtest to prove 0 violations."
            )
        elif pname == "web-export":
            var title = doc.text(doc.object_get(args_node, "title") if args_node >= 0 else -1, "Flint Showcase")
            var profile = doc.text(doc.object_get(args_node, "profile") if args_node >= 0 else -1, "web")
            desc = "Verify scene readiness for zero-npm single-file WebGL2+WASM publishing"
            text = (
                "Prepare '" + title + "' for profile '" + profile + "' (live entities: " + String(live_cnt) + "). "
                + "1) Audit grounding and frustum framing with scene.inspect_semantic and render.capture_multiview. "
                + "2) Check tweaks.list and flint://project/schema for portable controls. "
                + "3) Save the scene via scene.save and run the single-file WebGL2+WASM export pipeline."
            )
        else:
            return _jsonrpc_err(id_raw, JSONRPC_INVALID_PARAMS, "Unknown MCP prompt: " + pname)

        var res = (
            '{"description":' + json_quote(desc)
            + ',"messages":[{"role":"user","content":{"type":"text","text":' + json_quote(text) + "}}]}"
        )
        return _jsonrpc_ok(id_raw, res)

    def _finish_tool_call(
        mut self,
        id_raw: String,
        tname: String,
        args_str: String,
        doc: JsonDocument,
        args_node: Int,
        mut studio: FlintStudioState,
        mut assets: AssetServer,
        mut pool: JobPool,
        has_renderer: Bool,
        ren_ptr: Int,
    ) -> String:
        var mutating = (
            mcp_tool_is_mutating(tname)
            or _studio2_tool_is_mutating(tname)
            or (
                (
                    tname == "render.capture_viewport"
                    or tname == "render.capture_multiview"
                    or tname == "render.capture_turntable_gif"
                )
                and _capture_writes_outside_scratch(self.workspace_root, doc, args_node)
            )
        )
        if tname == "procedural.eval_sdf" and args_node >= 0:
            var mode = doc.text(doc.object_get(args_node, "mode"))
            if mode == "inspect" or mode == "source" or mode == "read" or mode == "preview_patch":
                mutating = False
        if tname == "asset.revise_motion":
            var mode = doc.text(doc.object_get(args_node, "mode"))
            mutating = mode != "read" and mode != "preview_patch"
        if tname == "scene.solve_layout" and args_node >= 0 and doc.boolean(doc.object_get(args_node, "dry_run"), False):
            mutating = False
        var ev_seq = self.next_event_seq
        self.next_event_seq += 1

        # The agent retrying a call the user approved (Studio already ran it): hand back that result.
        if not self._gate_bypass:
            var replayed = self._take_replayed_result(Self.call_fingerprint(self.active_client_key, tname, args_str))
            if replayed[0]:
                return _jsonrpc_ok(id_raw, _mcp_tool_result(replayed[1], is_error=False, structured=self._structured()))

        # HARD Director DAG role allowlist, session authorization & stage turn-budget enforcement
        var dir_opt = studio.app.resources.get_ptr_mut[DirectorGraph]()
        if dir_opt:
            ref dgraph = dir_opt.value()[unsafe_offset=0]
            var arg_mode = doc.text(doc.object_get(args_node, "mode")) if args_node >= 0 else String("")
            var arg_kind = doc.text(doc.object_get(args_node, "kind")) if args_node >= 0 else String("")
            var arg_field = doc.text(doc.object_get(args_node, "field")) if args_node >= 0 else String("")
            var bound_sid = self.director_session_id
            var active_sid = self.director_stage_id if self.director_stage_id >= 0 else dgraph.active_running_stage()
            var has_dir_check = False
            var allow_chk = (True, String("allowed"))
            if bound_sid.byte_length() > 0 and dgraph.find_session_index(bound_sid) >= 0:
                has_dir_check = True
                allow_chk = dgraph.authorize_session_tool(
                    bound_sid, tname, self._active_signed_envelope, arg_mode, arg_kind, arg_field
                )
            elif active_sid >= 0:
                has_dir_check = True
                var stage_sess = String("")
                for dni in range(len(dgraph.nodes)):
                    if dgraph.nodes[dni].stage_id == active_sid:
                        stage_sess = dgraph.nodes[dni].session_id
                        break
                if stage_sess.byte_length() > 0 and dgraph.find_session_index(stage_sess) >= 0:
                    allow_chk = dgraph.authorize_session_tool(
                        stage_sess, tname, self._active_signed_envelope, arg_mode, arg_kind, arg_field
                    )
                else:
                    allow_chk = dgraph.check_tool_allowed(active_sid, tname, arg_mode, arg_kind, arg_field)
            if has_dir_check and not allow_chk[0]:
                var forbid_json = (
                    '{"ok":false,"forbidden_by_director":true,"stage_id":'
                    + String(active_sid)
                    + ',"tool":'
                    + json_quote(tname)
                    + ',"error":'
                    + json_quote(allow_chk[1])
                    + "}"
                )
                var fev = McpToolEvent(
                    seq=ev_seq,
                    tool_name=tname,
                    params_json=args_str,
                    result_json=forbid_json,
                    elapsed_ms=0.0,
                    ok=False,
                    is_mutating=mutating,
                    blocked_by_gate=True,
                )
                self._record_tool_event(fev^)
                return _jsonrpc_err(id_raw, MCP_ERR_FORBIDDEN, allow_chk[1])

        # `code.build_status` only finishes a build the gate already let through.
        var gate_ok = tname == "code.build_status" or self._consume_gate_allowance(tname, mutating, args_str)
        if not gate_ok:
            var blocked_json = (
                '{"ok":false,"approval_required":true,"gate_seq":'
                + String(ev_seq)
                + ',"tool":'
                + json_quote(tname)
                + ',"message":"Tool call requires user approval in Studio Agent Mission Control"}'
            )
            var bev = McpToolEvent(
                seq=ev_seq,
                tool_name=tname,
                params_json=args_str,
                result_json=blocked_json,
                elapsed_ms=0.0,
                ok=False,
                is_mutating=mutating,
                blocked_by_gate=True,
            )
            bev.affected_entities = _extract_affected_entities(doc, args_node, "")
            self._record_tool_event(bev^)
            return _jsonrpc_ok(id_raw, _mcp_tool_result(blocked_json, is_error=True, structured=self._structured()))

        var t0 = get_time()
        self._last_inline_images_b64.clear()
        self._last_inline_images_mime.clear()
        # Undo entries made by this call are tagged with the calling agent (Phase 6 origin): socket
        # clients map to their own agent session, the in-process / stdio client to -1 ("external").
        var prev_origin = studio._active_tx_agent_id
        studio._active_tx_agent_id = (
            Int(studio.agent_for_mcp_client(self.active_client_key, self.client_name)) if self.active_client_key != 0 else -1
        )
        var outcome = self._dispatch_tool_call(
            tname, doc, args_node, studio, assets, pool, has_renderer, ren_ptr
        )
        studio._active_tx_agent_id = prev_origin
        self._last_outcome_json = outcome[1]
        self._last_outcome_failed = outcome[0]
        var elapsed_ms = max(0.0, (get_time() - t0) * 1000.0)
        var ev = McpToolEvent(
            seq=ev_seq,
            tool_name=tname,
            params_json=args_str,
            result_json=outcome[1],
            elapsed_ms=elapsed_ms,
            ok=not outcome[0],
            is_mutating=mutating,
            blocked_by_gate=False,
        )
        ev.replay_step_id = self._replay_step_id
        ev.affected_entities = _extract_affected_entities(doc, args_node, outcome[1])
        self._record_tool_event(ev^)
        var res_json = _mcp_tool_result_with_images(
            outcome[1],
            is_error=outcome[0],
            structured=self._structured(),
            inline_images_b64=self._last_inline_images_b64,
            inline_images_mime=self._last_inline_images_mime,
        )
        self._last_inline_images_b64.clear()
        self._last_inline_images_mime.clear()
        return _jsonrpc_ok(id_raw, res_json)

    def handle_jsonrpc(
        mut self,
        req_json: String,
        mut studio: FlintStudioState,
        mut assets: AssetServer,
        mut pool: JobPool,
    ) -> String:
        var raw = List[UInt8](capacity=req_json.byte_length())
        for b in req_json.as_bytes():
            raw.append(b)
        return self._handle_request_bytes(raw, studio, assets, pool, False, 0)

    def handle_jsonrpc_with_renderer(
        mut self,
        req_json: String,
        mut studio: FlintStudioState,
        mut assets: AssetServer,
        mut pool: JobPool,
        mut ren: FlintAaaVulkanRenderer,
    ) -> String:
        var raw = List[UInt8](capacity=req_json.byte_length())
        for b in req_json.as_bytes():
            raw.append(b)
        return self._handle_request_bytes(raw, studio, assets, pool, True, Int(Pointer(to=ren)))

    def serve_stdio_loop(
        mut self,
        mut studio: FlintStudioState,
        mut assets: AssetServer,
        mut pool: JobPool,
    ) -> Int:
        """Runs a blocking MCP `stdio` server reading bounded `Content-Length` or newline JSON-RPC from `stdin` (fd 0).
        Like socket clients, the stdio client must `initialize` first: anything but `ping` before it gets
        `MCP_ERR_NOT_INITIALIZED` (-32002)."""
        self.require_initialize = True
        var stream_buf = List[UInt8]()
        var scratch = List[UInt8](length=8192, fill=0)
        var answered = 0
        var rx_off = 0
        var rx_hint = 0
        while True:
            var space = (MAX_MCP_MESSAGE_BYTES + 1) - (len(stream_buf) - rx_off)
            var ask = min(8192, max(1, space))
            var n = Int(external_call["read", Int64](Int32(0), scratch.unsafe_ptr(), Int64(ask)))
            if n < 0:
                if last_errno() == _EINTR:
                    continue
                break
            if n == 0:
                break
            for i in range(n):
                stream_buf.append(scratch[i])

            var fatal_err = False
            while True:
                var frame = parse_mcp_frame_at(stream_buf, rx_off, rx_hint)
                if frame.protocol_error:
                    var err_resp = _jsonrpc_err("null", frame.error_code, frame.error_message)
                    var err_bytes = encode_mcp_frame(err_resp, use_content_length=frame.used_content_length)
                    _ = send_span_bounded(1, Span(err_bytes), timeout_ms=2000, is_socket=False)
                    if frame.recoverable:
                        continue
                    fatal_err = True
                    break
                if not frame.has_frame:
                    break
                var resp = self._handle_request_bytes(frame.payload, studio, assets, pool, False, 0)
                if resp.byte_length() > 0:
                    var out_bytes = encode_mcp_frame(resp, use_content_length=frame.used_content_length)
                    if not send_span_bounded(1, Span(out_bytes), timeout_ms=2000, is_socket=False):
                        fatal_err = True
                        break
                    answered += 1
            rx_hint -= rx_off
            _compact_rx(stream_buf, rx_off)
            rx_off = 0
            if rx_hint < 0:
                rx_hint = 0
            if fatal_err:
                break
        return answered


comptime MCP_ERR_FORBIDDEN: Int = -32003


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
    var slash = rest.find("/")
    if slash >= 0:
        var hostport = String(rest[byte=0:slash])
        rest = hostport^
    var colon = rest.find(":")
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
            ok = head.find(" 200 ") >= 0
    _ = external_call["close", Int32](sock)
    return ok


@no_inline
def _studio2_tool_is_mutating(tool_name: String) -> Bool:
    return (
        tool_name == "memory.write"
        or tool_name == "director.plan"
        or tool_name == "director.step"
        or tool_name == "director.render_sequence"
        or tool_name == "studio.gate_define"
        or tool_name == "studio.ratchet_verify"
        or tool_name == "brush.configure_and_stroke"
        or tool_name == "brush.csg_import_map"
        or tool_name == "studio.generate_kimodo_motion"
        or tool_name == "world.build_recipe"
        or tool_name == "world.erode_terrain"
        or tool_name == "world.generate_wfc"
        or tool_name == "gameplay.configure_entity"
        or tool_name == "physics.make_destructible"
        or tool_name == "audio.configure_spatial"
        or tool_name == "audio.eval_cycles_pattern"
        or tool_name == "flook.set_wipe"
        or tool_name == "gym.control"
    )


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
    extra += ',{"name":"studio.ratchet_verify","description":"Runs deterministic AgentCritic evaluation (FLIP diff + exposure + semantic + PIE invariants), ratcheting baseline forward with optional A/B split PNG or rolling back regressions.","inputSchema":{"type":"object","properties":{"reference_path":{"type":"string"},"ab_output_path":{"type":"string"},"auto_rollback":{"type":"boolean"},"floating_count":{"type":"integer"},"penetration_count":{"type":"integer"},"playtest_violations":{"type":"integer"},"width":{"type":"integer"},"height":{"type":"integer"}}}}'
    extra += ',{"name":"profiler.capture_frame_breakdown","description":"Returns live CPU/GPU frame timings, AaaRenderGraph VkQueryPool pass timings (AaaGpuPassTiming), OffsetAllocator VRAM aliasing savings (RgAliasingMetrics), and bottleneck summary.","inputSchema":{"type":"object","properties":{}}}'
    extra += ',{"name":"brush.configure_and_stroke","description":"Configures the Viewport Brush Suite (foliage, decal, sdf, ai_lasso, csg) and applies deterministic world-space strokes.","inputSchema":{"type":"object","properties":{"mode":{"type":"string"},"radius_m":{"type":"number"},"strength":{"type":"number"},"subtractive":{"type":"boolean"},"prompt_hint":{"type":"string"},"points":{"type":"array"}}}}'
    extra += ',{"name":"brush.get_ai_region","description":"Returns the active painted 3D AI-region lasso bounding volume, polygon, and contained editor_ids for targeted agent scene dressing.","inputSchema":{"type":"object","properties":{}}}'
    extra += ',{"name":"brush.csg_import_map","description":"Imports a Quake / TrenchBroom Valve 220 .map text or workspace file into Studio CSG whitebox brushes and materializes per-material submeshes + static BVH colliders.","inputSchema":{"type":"object","properties":{"map_text":{"type":"string"},"map_path":{"type":"string"},"name":{"type":"string"},"materialize":{"type":"boolean"}}}}'
    extra += ',{"name":"brush.csg_audit","description":"Runs CSG sightline LOS, hard-cover ratio, and standing capsule clearance audit on Studio CSG whitebox brushes.","inputSchema":{"type":"object","properties":{"observer":{"type":"array"},"target":{"type":"array"},"capsule_radius":{"type":"number"},"capsule_height":{"type":"number"}}}}'
    extra += ',{"name":"brush.csg_export_recipe","description":"Exports Studio CSG whitebox brushes as a deterministic Pure-Mojo BrushLevel recipe and Valve 220 .map text.","inputSchema":{"type":"object","properties":{"out_path":{"type":"string"},"map_out_path":{"type":"string"}}}}'
    extra += ',{"name":"studio.generate_kimodo_motion","description":"Generates a Pure-Mojo Kimodo text-to-motion clip in-process (ONNX when model_dir is provided, procedural SOMA fallback otherwise) and binds it to the target or selected entity.","inputSchema":{"type":"object","properties":{"prompt":{"type":"string"},"model_dir":{"type":"string"},"frames":{"type":"integer"},"fps":{"type":"number"},"entity_id":{"type":"integer"},"editor_id":{"type":"integer"}}}}'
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


struct _RlPlaytestRollout(Copyable, Movable):
    var arenas_run: Int
    var total_steps: Int
    var coverage_cells: Int
    var unreachable_ledges: Int
    var collision_escapes: Int
    var soft_locks: Int
    var distilled_arena_id: Int
    var distilled_vel: List[Vec3]
    var findings: List[String]

    def __init__(out self):
        self.arenas_run = 0
        self.total_steps = 0
        self.coverage_cells = 0
        self.unreachable_ledges = 0
        self.collision_escapes = 0
        self.soft_locks = 0
        self.distilled_arena_id = -1
        self.distilled_vel = List[Vec3]()
        self.findings = List[String]()


@no_inline
def _run_flintgym_rl_playtest_rollout(
    studio: FlintStudioState,
    player_eid: Int,
    adversarial: Bool,
    num_arenas: Int,
    max_ticks: Int,
    dt: Float32,
    move_speed: Float32,
    seed: Int,
    min_fall_y: Float32,
    max_pen_m: Float32,
    max_reach_ledge_h: Float32,
    policy: NeuralPolicyComponent,
) -> _RlPlaytestRollout:
    """Runs `num_arenas` parallel FlintGym v2 policy rollouts against Studio's live level AABBs
    to measure coverage and discover soft-locks, unreachable ledges, and collision escapes."""
    var out = _RlPlaytestRollout()
    var na = max(4, min(256, num_arenas))
    var steps = min(48, max(8, min(max_ticks, 48)))
    out.arenas_run = na

    var start_pos = studio.entities[player_eid].translation if (player_eid >= 0 and studio.is_alive_id(player_eid)) else Vec3(0.0, 0.5, 0.0)
    var p_ext = studio.entities[player_eid].collider_half_extents if (player_eid >= 0 and studio.is_alive_id(player_eid)) else Vec3(0.35, 0.9, 0.35)

    # Extract level obstacle & ledge AABBs from live Studio entities
    var obs_min = List[Vec3]()
    var obs_max = List[Vec3]()
    var unreachable_names = List[String]()
    for ei in range(len(studio.entities)):
        if ei == player_eid or not studio.entities[ei].alive or not studio.entities[ei].enabled or studio.entities[ei].is_trigger:
            continue
        var ab = _entity_world_aabb(studio, ei)
        var top_y = ab[1].y
        var span_xz = max(ab[1].x - ab[0].x, ab[1].z - ab[0].z)
        # Detect elevated platform/ledge exceeding jump reach with no intermediate step
        if top_y - start_pos.y > max_reach_ledge_h and span_xz >= Float32(0.8) and span_xz <= Float32(18.0):
            var has_step = False
            for ej in range(len(studio.entities)):
                if ej == ei or ej == player_eid or not studio.entities[ej].alive or not studio.entities[ej].enabled:
                    continue
                var ab2 = _entity_world_aabb(studio, ej)
                var mid_y = ab2[1].y
                if mid_y > start_pos.y + Float32(0.3) and mid_y < top_y - Float32(0.2) and (top_y - mid_y) <= max_reach_ledge_h:
                    has_step = True
                    break
            if not has_step:
                out.unreachable_ledges += 1
                unreachable_names.append(studio.entities[ei].name)
        # Solid obstacle (exclude flat ground planes below player feet)
        if ab[1].y > start_pos.y + Float32(0.15):
            obs_min.append(ab[0])
            obs_max.append(ab[1])

    # Drive real BatchedRigidWorld + NeuralPolicyComponent across `na` arenas
    var gym = BatchedRigidWorld(na)
    var step_acts = List[Float32](length=na * GYM_ACT_DIM, fill=Float32(0.0))
    var obs_row = List[Float32](length=GYM_OBS_DIM, fill=Float32(0.0))
    var act_row = List[Float32](length=GYM_ACT_DIM, fill=Float32(0.0))

    var ax = List[Float32](length=na, fill=start_pos.x)
    var ay = List[Float32](length=na, fill=start_pos.y)
    var az = List[Float32](length=na, fill=start_pos.z)
    var stuck_cnt = List[Int](length=na, fill=0)
    var arena_score = List[Int](length=na, fill=0)
    var arena_failed = List[Bool](length=na, fill=False)
    var visited_keys = Dict[Int, Bool]()
    var traj = List[Vec3](length=na * steps, fill=Vec3())

    var fail_arena = -1
    for tk in range(steps):
        for a in range(na):
            var base_o = a * GYM_OBS_DIM
            for k in range(GYM_OBS_DIM):
                obs_row[k] = gym.obs[base_o + k]
            policy.evaluate_into(obs_row, act_row)

            # Deterministic per-arena exploration / adversarial heading bias fused with policy output
            var angle = Float32(a) * Float32(6.2831853) / Float32(na) + Float32(tk) * (Float32(0.11) if adversarial else Float32(0.07))
            var dir_x = cos(angle) + act_row[0] * Float32(0.45)
            var dir_z = sin(angle) + act_row[1] * Float32(0.45)
            var dlen = max(Float32(1.0e-4), sqrt(dir_x * dir_x + dir_z * dir_z))
            var vx = (dir_x / dlen) * move_speed * (Float32(1.35) if adversarial else Float32(1.0))
            var vz = (dir_z / dlen) * move_speed * (Float32(1.35) if adversarial else Float32(1.0))
            var vy = Float32(1.0) if (act_row[2] > Float32(0.35) or (adversarial and (tk % 9 == 0))) else Float32(0.0)
            traj[a * steps + tk] = Vec3(vx, vy, vz)
            for k in range(GYM_ACT_DIM):
                step_acts[a * GYM_ACT_DIM + k] = act_row[k]

            var nx = ax[a] + vx * dt
            var nz = az[a] + vz * dt
            var blocked = False
            var pen_hit = False
            for oi in range(len(obs_min)):
                var ox = min(nx + p_ext.x, obs_max[oi].x) - max(nx - p_ext.x, obs_min[oi].x)
                var oy = min(ay[a] + p_ext.y, obs_max[oi].y) - max(ay[a] - p_ext.y, obs_min[oi].y)
                var oz = min(nz + p_ext.z, obs_max[oi].z) - max(nz - p_ext.z, obs_min[oi].z)
                if ox > Float32(0.0) and oy > Float32(0.0) and oz > Float32(0.0):
                    var depth = min(ox, min(oy, oz))
                    if depth > max_pen_m:
                        pen_hit = True
                    blocked = True
                    break
            if pen_hit and not arena_failed[a]:
                out.collision_escapes += 1
                arena_failed[a] = True
                if fail_arena < 0:
                    fail_arena = a
            if not blocked:
                ax[a] = nx
                az[a] = nz
                stuck_cnt[a] = 0
            else:
                stuck_cnt[a] += 1
                if stuck_cnt[a] >= 12 and not arena_failed[a]:
                    out.soft_locks += 1
                    arena_failed[a] = True
                    if fail_arena < 0:
                        fail_arena = a
            if ay[a] < min_fall_y and not arena_failed[a]:
                arena_failed[a] = True
                if fail_arena < 0:
                    fail_arena = a

            var gx = Int(ax[a])
            var gz = Int(az[a])
            var cell_key = (gx + 4096) * 8192 + (gz + 4096)
            if not visited_keys.get(cell_key, False):
                visited_keys[cell_key] = True
                arena_score[a] += 1
        gym.step_cpu(step_acts)
        out.total_steps += na

    out.coverage_cells = len(visited_keys)

    # Pick winning arena to distill into exact Studio PIE `.flrp` V4 repro
    var best_a = fail_arena
    if best_a < 0:
        best_a = 0
        var best_sc = arena_score[0]
        for a in range(1, na):
            if arena_score[a] > best_sc:
                best_sc = arena_score[a]
                best_a = a
    out.distilled_arena_id = best_a
    for tk in range(steps):
        out.distilled_vel.append(traj[best_a * steps + tk])

    if out.unreachable_ledges > 0:
        var u_name = unreachable_names[0] if len(unreachable_names) > 0 else String("ledge")
        out.findings.append(
            "rl_unreachable_ledge: " + String(out.unreachable_ledges) + " ledge(s) exceed reach height (" + u_name + ")"
        )
    if adversarial and out.collision_escapes > 0:
        out.findings.append(
            "rl_collision_escape: " + String(out.collision_escapes) + " arena(s) penetrated obstacle > " + String(max_pen_m) + "m"
        )
    if adversarial and out.soft_locks > 0:
        out.findings.append(
            "rl_soft_lock: " + String(out.soft_locks) + " arena(s) trapped in stagnation corner"
        )

    return out^



