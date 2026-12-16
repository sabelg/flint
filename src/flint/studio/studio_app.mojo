"""Flint Studio Visual Scene Editor State, Reversible Undo/Redo, 1-Click LZ4 PIE & Procedural Forge (`studio_app.mojo`).

Implements:
  1. Unified Engine v5 Spine (`EngineApp` + `WindowPlugin` + `TransformPlugin` + `InputPlugin` +
     `PhysicsPlugin` + `RenderPlugin` + `flint.ecs.World` + `flint.scene.Scene` + `PhysicsWorld`):
     Authoritative ECS components (`LocalTransform`, `GlobalTransform`, `PrevGlobalTransform`,
     `Parent`, `Children`, `HierarchyDepth`, `MeshRendererComponent`, `MaterialOverrideComponent`,
     `RigidBodyComponent`, `ColliderComponent`, `StudioEntityMetaComponent`, `StudioStyleComponent`)
     with a derived `StudioEntityView` projection for MCP/Inspector reflection.
  2. Multi-Select & Cycle-Safe Hierarchy Reparenting (`selected_entity_ids`, Ctrl/Shift selection,
     `reparent_entity`, `reparent_selected_to`, centroid gizmos, bulk Inspector/duplicate/delete).
  3. Reversible Coalesced `EditorTransaction` Undo/Redo Stack (`World.snapshot_blob`/`restore_blob`)
     with bit-exact `fnv64` `state_hash()` invertibility.
  4. **1-Click Play-In-Editor (`PieSession`)** backed by `Scene` + `World.snapshot_blob`/`restore_blob`
     + `PhysicsWorld.serialize`/`deserialize` + LZ4 `checkpoint.mojo`.
  5. `.flscn` / `.flscnb` scene persistence, `PhysicsWorld.raycast_all` scene raycasting,
     Procedural Forge bake-to-`.glb`, and docked AAA Studio Editor UI (`emit_studio_ui_draw_list`)
     with collapsible indented hierarchy tree & drag-and-drop reparenting.
"""
from flint.studio.source_editor import EmbeddedIde
from flint.studio import scene_menu
from flint.studio.autosave import (
    delta_journal_path,
    discard_snapshot,
    read_delta_journal,
    recovery_directory,
    recovery_original,
    snapshot_path,
    write_delta_journal,
    write_snapshot,
)
from std.collections import Dict, Optional
from std.ffi import external_call
from std.math import abs, acos, cos, isfinite, max, min, sin, sqrt, tan
from std.memory import bitcast
from std.utils import StaticTuple
from flint.ai import AiPlugin, register_ai_codecs
from flint.app.game_runtime import create_game_hot_reload_host
from flint.app.hot_reload import (
    HotReloadHost,
    HotReloadTrustPolicy,
    HotReloadTrustPolicyResource,
    PodComponentSchema,
    PodSchemaRegistryResource,
    resolve_effective_plugin_pubkey,
)
from flint.anim.flanim_ecs import (
    SteppedAnimClock,
    load_flanim_bytes,
)
from flint.anim.flrig import load_flrig_bytes
from flint.anim.plugin import (
    AnimAssetCache,
    AnimPlugin,
    AnimatorComponent,
    RigComponent,
    SkeletonComponent,
    register_anim_codecs,
)
from flint.anim.pose import SkeletonInstance
from flint.assets.asset_plugin import (
    AssetPlugin,
    PieResolverEpochSnapshot,
    SceneAssetResolver,
    _compute_skeleton_topo_order,
)
from flint.assets.asset_ref import AssetRef, normalize_asset_rel_path
from flint.assets.flmat import (
    FlmatAsset,
    load_flmat_bytes,
    load_flmat_file,
    save_flmat_file,
)
from flint.assets.server import AssetServer
from flint.audio.plugin import (
    AudioEmitterComponent,
    AudioPlugin,
    register_audio_codecs,
)
from flint.audio.server import SoundHandle
from flint.app.engine_app import (
    AppConfig,
    EngineApp,
    FixedTime,
    STAGE_LAST,
    STAGE_POST_UPDATE,
    STAGE_PRE_UPDATE,
    STAGE_UPDATE,
    WorldTickSyncResource,
)
from flint.app.window_plugin import WindowPlugin, WindowStateResource
from flint.core.log import state_directory
from flint.assets.checkpoint import pack_checkpoint_lz4, unpack_checkpoint_lz4
from flint.core.lz4 import lz4_packed_raw_size, lz4_unpack
from flint.assets.flpk_v3 import (
    ASSET_KIND_AUDIO,
    ASSET_KIND_MESH,
    ASSET_KIND_RAW,
    ASSET_KIND_TEXTURE,
    FlpkV3MappedArchive,
    decode_cooked_rig_slab,
    load_or_init_flmeta,
    read_flmeta,
    write_flmeta,
)
from flint.assets.glb_native import load_native_glb, parse_native_glb
from flint.assets.glb_writer import merge_native_model_meshes
from flint.assets.image import decode_png, srgb_u8_to_linear
from flint.assets.jpeg import decode_image_auto
from flint.assets.json import JsonDocument, parse_json
from flint.assets.json_write import json_quote, json_text
from flint.assets.mesh_builder import MeshBuilder
from flint.assets.model import NativeMesh, NativeModel
from flint.procedural.model_assembly import evaluate_model_source
from flint.studio.model_source import StudioModelSource, model_part_fingerprint
from flint.studio.creative_panel import CreativePanel
from flint.studio.model_inspector import ModelInspectorState
from flint.audio.qoa import decode_qoa
from flint.camera.rig import CAM_MODE_FREE_FLY, CAM_MODE_ORBIT_FOLLOW, CameraRig
from flint.core.detmath import PI, det_atan2
from flint.core.math import Quat, Vec3
from flint.platform.audio import decode_wav
from flint.core.serial import BlobReader, BlobWriter, fnv64
from flint.core.transform import Mat4
from flint.ecs.world import (
    Entity,
    NULL_ENTITY,
    World,
)
from flint.input.input_map import (
    ACTION_AXIS2D,
    ACTION_BOOL,
    BIND_KEY,
    BIND_MOUSE_BUTTON,
    BIND_PAD_BUTTON,
    InputBinding,
    InputContext,
    InputMap,
    MOD_ALT,
    MOD_CTRL,
    MOD_SHIFT,
    _keycode_display_name,
)
from flint.input.plugin import InputPlugin
from flint.physics.bvh import Bvh8MeshCollider
from flint.physics.narrowphase import ConvexHull
from flint.physics.plugin import (
    ColliderComponent,
    PhysicsPlugin,
    PhysicsSyncStateResource,
    RigidBodyComponent,
    register_physics_codecs,
)
from flint.physics.world import (
    BODY_MOTION_DYNAMIC,
    BODY_SHAPE_CAPSULE,
    BODY_SHAPE_CONVEX_HULL,
    BODY_SHAPE_SPHERE,
    PhysicsWorld,
)
from flint.devtools.safe_fs import (
    SAFE_FS_MISSING,
    SAFE_FS_OK,
    ConfinedPath,
    read_agent_file,
    read_confined_regular,
    resolve_confined_path,
    text_hash64,
    write_confined_durable,
)
from flint.devtools.tweaks import TWEAK_ACTION, TWEAK_KEY_TOGGLE, TweakPanel
from flint.nav.navmesh import NavMesh
from flint.camera.plugin import (
    CameraPlugin,
    register_camera_codecs,
)
from flint.nav.plugin import NavPlugin, NavPluginStateResource, register_nav_codecs
from flint.procedural.biome_scatter import BiomeLayerRule, BiomeScatterGraph
from flint.procedural.sdf import SdfDcConfig, SdfGraph, contour_sdf
from flint.procedural.weathering import WeatheringConfig, bake_weathering_masks
from flint.ml.diff_material import MaterialFitConfig, fit_material_from_rgb, rasterize_uv_atlas_mask
from flint.ml.neural_motion_bridge import (
    MotionBricksBridgeResource,
    MotionBricksWorker,
    make_default_soma_skeleton,
)
from flint.render.aaa_render_graph import AaaGpuPassTiming, RgAliasingMetrics
from flint.render.sketch_effects import (
    FlookLookdevProfile,
    STYLIZED_FX_CREASE_INK,
    STYLIZED_FX_CROSS_HATCH,
    STYLIZED_FX_HALFTONE,
    STYLIZED_FX_KUWAHARA,
    STYLIZED_FX_LUT3D,
    StylizedLookdevConfig,
)
from flint.sketch.stage_capture import (
    TurntableConfig,
    compute_turntable_eye,
    write_animated_gif,
)
from flint.platform.input import InputState
from flint.platform.os import (
    close_fd,
    env_value,
    file_size,
    file_stamp,
    remove_file,
    is_directory,
    is_symlink,
    list_directory,
    make_dirs,
    open_path_fd,
    parent_directory,
    read_bytes,
    real_path,
    run_process_redirected,
    unix_time_sec,
    write_bytes,
    write_file_durable,
)
from flint.procedural.arch_kit import build_colonnade_arcade_bay
from flint.procedural.foliage import build_botanical_pine
from flint.render.aaa_clustered_lights import AaaClusterLight
from flint.render.aaa_post_tsr import AAA_DISPLAY_AGX_REC709
from flint.render.aaa_sky_atmosphere import BrunetonAtmosphereParams
from flint.render.font import SdfFont
from flint.render.material_graph import (
    GpuDecalVolume,
    MaterialAsset,
)
from flint.render.plugin import (
    release_scene_skin,
    CameraComponent,
    EnvironmentComponent,
    MaterialOverrideComponent,
    MeshRendererComponent,
    PointLightComponent,
    RenderPlugin,
    RenderPluginStateResource,
    SpotLightComponent,
    register_render_codecs,
)
from flint.render.render_world import (
    RENDER_TIER_0_HEADLESS_SIMD,
    RenderCameraPacket,
    RenderWorld,
    ScalableRenderer,
    material_asset_from_native_mesh,
)
from flint.scene.scene import (
    ComponentRegistry,
    Prefab,
    PrefabInstanceComponent,
    Scene,
    duplicate_entities,
    load_flprefab_file,
    save_flprefab_file,
)
from flint.scene.transform_hierarchy import (
    Children,
    GlobalTransform,
    LocalTransform,
    Parent,
    PrevGlobalTransform,
    SerializableComponent,
    TransformPlugin,
    TransformPropagationCache,
    clear_parent,
    propagate_transforms_parallel_cached,
    set_parent,
    snapshot_prev_global_transforms,
)
from flint.devtools.mcp_transport import McpToolEvent
from flint.studio.agent_bridge import StudioAgentRuntime
from flint.studio.studio_scene_io import (
    StudioArtEnvState,
    _copy_str_u64_dict,
    _read_blob_bytes,
    _write_blob_bytes,
    compose_flscn_with_art_json,
    compose_flscnb_with_art_meta,
    format_art_camera_json,
    is_valid_profile_name,
    parse_art_meta_from_flscnb_bytes,
    parse_art_meta_from_json_nodes,
    raw_starts_with_json_object,
    read_package_log_tail,
    resolve_default_scene_path,
    resolve_scene_io_path,
    studio_tweaks_cfg_path,
    untitled_save_suggestion,
    unwrap_autosave_payload,
    wrap_autosave_payload,
)
from flint.studio.rig_panel import RigPanelState
from flint.studio.studio_ecs_sync import (
    COLLIDER_BOX,
    COLLIDER_CAPSULE,
    COLLIDER_NONE,
    COLLIDER_SPHERE,
    COLLIDER_STATIC_MESH,
    FIELD_BOOL,
    FIELD_COLOR_RGB,
    FIELD_F32,
    FIELD_INT,
    FIELD_QUAT,
    FIELD_STRING,
    FIELD_VEC3,
    SHADING_NPR_CEL,
    SHADING_PBR,
    SHADING_STYLIZED_VFX,
    STUDIO_CHECKPOINT_FOURCC,
    EntityRef,
    FieldVisitor,
    HierarchyRow,
    HierarchyRowCache,
    Inspectable,
    InspectedField,
    StudioCachedProcMaterial,
    StudioEditorIdComponent,
    StudioEntityMetaComponent,
    StudioEntityView,
    StudioFlmatStyleSyncResource,
    StudioGpuMaterials,
    StudioRaycastHit,
    StudioSemanticHealth,
    StudioStyleComponent,
    _apply_flmat_to_studio_style,
    _copy_proc_mat_dict,
    _copy_u64_style_epoch_dict,
    _euler_deg_to_quat,
    _fmt_f32_2dp,
    _quat_to_euler_deg,
    _studio_mat_ref_key,
    _sync_studio_flmat_styles,
    _sys_studio_sync_flmat_styles,
    bake_procedural_to_glb,
    build_studio_reference_grid_mesh,
    build_studio_unit_cube_mesh,
    build_subd_catmull_torus,
    build_subd_material_orb,
    ecs_apply_collider_and_rb,
    ecs_apply_coop_component_patch,
    ecs_apply_art_env_to_renderer,
    ecs_apply_view_to_world,
    ecs_build_mood_preset,
    ecs_compute_semantic_health,
    ecs_compute_world_state_hash,
    ecs_emit_collider_overlay_and_check_lights,
    ecs_fill_render_instance_entity_maps,
    ecs_raycast_scene,
    ecs_sync_compat_view_slot,
    ecs_sync_gpu_materials_pre_render,
    ecs_sync_proc_materials_to_gpu,
    ecs_sync_smear_and_preview_anim,
    generate_procedural_forge_model,
    studio_pan_world_per_px,
    studio_signed_recip,
    studio_signed_scale,
    studio_wheel_dolly_factor,
)
from flint.studio.studio_pie import (
    PIE_PAUSED,
    PIE_PLAYING,
    PIE_STOPPED,
    PieAuthoringMetaSnapshot,
    PieSession,
    PieTriggerEventBuffer,
    pie_advance_frame_time,
    pie_apply_tweaks,
    pie_capture_trigger_events,
    pie_compute_tweak_scene_defaults,
    pie_invoke_event_swap_hooks,
    pie_isolate_world_and_physics,
    pie_refresh_tweak_default,
    pie_reset_trigger_buffer,
    pie_reset_tweaks_for_scene,
    pie_reset_tweaks_ui,
    pie_restore_epochs_after_stop,
    pie_seed_tweaks,
    pie_step_frame,
    pie_step_simulation,
    pie_teardown_runtime_subsystems,
)
from flint.core.jobs import NO_JOB
from flint.studio.studio_ai_jobs import (
    _MocapCaptureJobBox,
    _PendingKimodoJob,
    ai_apply_mocap_to_entity,
    ai_commit_kimodo_clip,
    ai_compose_agent_prompt,
    ai_export_mocap_take,
    ai_index_creative_asset_siglip,
    ai_package_project,
    ai_poll_art_and_code_builds,
    ai_poll_mocap_capture,
    ai_submit_kimodo_generation_async,
    ai_submit_mocap_capture_async,
    ai_user_edits_since,
    ai_validate_asset_payload,
)
from flint.studio.studio_ui_panels import emit_studio_ui_draw_list
from flint.net.coop_oplog import (
    ACTOR_HUMAN,
    CoopPeerPresence,
    coop_editor_id_seq,
    make_coop_editor_id,
)
from flint.net.crypto import AeadKey
from flint.net.hub import NetHub
from flint.net.socket_udp import NetTransport
from flint.studio.coop_controller import (
    StudioCoopTransport,
    apply_coop_env_and_tweaks,
    encode_studio_art_env_patch,
    pump_nethub_coop_authenticated,
)
from flint.studio.viewport_controller import (
    SelectedTransformSnap,
    StudioCameraState,
    StudioViewportController,
)
from flint.studio.studio_undo import (
    MAX_UNDO_BLOB_BYTES,
    MAX_UNDO_STACK,
    OP_CAP_DEFAULT_NON_ADMIN,
    TX_BATCH_EDIT,
    TX_DESPAWN_ENTITY,
    TX_FILE_EDIT,
    TX_PATCH_ENTITY,
    TX_REPARENT_ENTITY,
    TX_SPAWN_ENTITY,
    TX_TIMELINE_EDIT,
    EditorTransaction,
    StudioCoopBridge,
    capture_entity_delta_blob,
    decode_entity_delta_transform,
    drop_undo_front,
    encode_transform_delta_blob,
    enforce_undo_budget,
    pack_undo_blob,
    restore_entity_delta_blob,
    undo_history_bytes_of,
)
from flint.studio.agent_bus import (
    AGENT_STATUS_BUILDING,
    AGENT_STATUS_EDITING_SCENE,
    AGENT_STATUS_ERROR,
    AGENT_STATUS_PLANNING,
    AGENT_STATUS_TESTING_PIE,
    AGENT_STATUS_THINKING,
    AGENT_STATUS_WAITING_APPROVAL,
    AGENT_STATUS_WRITING_CODE,
    APPROVAL_EDITS,
    APPROVAL_SRC_MCP_TOOL,
    GHOST_TRANSFORM,
    APPROVAL_STEP,
    ROLE_EXTERNAL_MCP,
    ROLE_GAMEPLAY_CODER,
    ROLE_LOOKDEV_ARTIST,
    ROLE_QA_PLAYTESTER,
    ROLE_SCENE_BUILDER,
    AgentTelemetryBus,
)
from flint.studio.agent_critic import (
    AgentCritic,
    CriticMetrics,
    CriticVerdict,
    GATE_STATUS_AMBER,
    GATE_STATUS_RED,
    cache_web_preview_png,
    compute_hero_thirds_offset,
    compute_image_exposure_ratios,
    resample_argb_bilinear,
)
from flint.studio.agent_director import (
    DirectorGraph,
    close_hmac_secret_fd,
    format_mcp_servers_with_secret_fd,
    provision_hmac_secret_fd,
)
from flint.studio.studio_memory_io import (
    load_critic_verdict_state,
    load_memory_scene_state,
    save_critic_verdict_state,
    save_memory_scene_state,
)
from flint.studio.agent_memory import (
    AgentMemoryStore,
    SceneEntitySnap,
    SceneSnapshotDigest,
    SemanticSceneDiff,
)
from flint.studio.agent_panel import (
    AgentMissionControlPanel,
    AgentPanelAction,
    PANEL_ACT_APPROVE,
    PANEL_ACT_APPROVE_TURN,
    PANEL_ACT_CANCEL_TURN,
    PANEL_ACT_CLEAR_QUEUED_PROMPTS,
    PANEL_ACT_DIRECTOR_NEXT,
    PANEL_ACT_DIRECTOR_ROLLBACK,
    PANEL_ACT_DIRECTOR_START,
    PANEL_ACT_DISMISS_UNTRUSTED_AGENT,
    PANEL_ACT_FOCUS_ENTITY,
    PANEL_ACT_MEMORY_SAVE,
    PANEL_ACT_OPEN_FILE_DIFF,
    PANEL_ACT_REJECT,
    PANEL_ACT_REMOVE_QUEUED_PROMPT,
    PANEL_ACT_REVERT_STEP,
    PANEL_ACT_REVERT_TURN,
    PANEL_ACT_RUN_CRITIC,
    PANEL_ACT_QUEUE_PROMPT,
    PANEL_ACT_RUN_PROMPT,
    PANEL_ACT_STEER,
    PANEL_ACT_SELECT_OR_SPAWN_ROLE,
    PANEL_ACT_SET_POLICY,
    PANEL_ACT_TIME_TRAVEL_EXIT,
    PANEL_ACT_TIME_TRAVEL_SCRUB,
    PANEL_ACT_TOGGLE_FOLLOW_CAMERA,
    PANEL_ACT_TOGGLE_THEATRE,
    PANEL_ACT_TRUST_PROJECT_AGENT,
)
from flint.studio.brush_tool import BrushToolState
from flint.studio.timeline_panel import TimelinePanelState
from flint.studio.agent_theatre_3d import (
    TheatrePillHit,
    emit_agent_viewport_3d_overlays,
    emit_coop_peer_3d_overlays,
)
from flint.devtools.job_runner import JOB_KIND_TASK, JobRunner
from flint.devtools.mcp_transport import pid_is_descendant_of
from flint.ml.gpu import try_create_max_context
from flint.ml.kimodo import KimodoConditioner
from flint.ml.kimodo_text import KimodoTextEncoder, KimodoTokenizer
from flint.ml.neural_motion_bridge import (
    KimodoWorker,
    NeuralMotionClip,
)
from flint.ml.siglip.search import AssetIndex
from flint.render.flip import hdr_flip_error
from flint.render.nbv_planner import certify_asset
from flint.procedural.brush_level import BrushLevel, compile_level_meshes_by_material
from flint.platform.vulkan import VulkanGpu
from flint.studio.picking import ViewportPickResult
from flint.platform.wayland import (
    CURSOR_SHAPE_CROSSHAIR,
    CURSOR_SHAPE_EW_RESIZE,
    CURSOR_SHAPE_GRABBING,
    CURSOR_SHAPE_MOVE,
    CURSOR_SHAPE_NS_RESIZE,
    CURSOR_SHAPE_TEXT,
)
from flint.platform.text_input_v3 import (
    TI3_CHANGE_CAUSE_OTHER,
    TI3_CONTENT_HINT_NONE,
    TI3_CONTENT_PURPOSE_NORMAL,
    TI3_CONTENT_PURPOSE_NUMBER,
)
from flint.platform.os import get_time as code_build_now
from flint.studio.code_drawer import (
    BUILD_STATUS_BUILDING,
    BUILD_STATUS_ERROR,
    BUILD_STATUS_OK,
    CODE_MODE_DIFF_UNIFIED,
    CodeDrawer,
)
from flint.studio.viewport_transform import (
    OffscreenViewportTarget,
    ViewportTransform,
)
from flint.studio.picking import (
    MarqueeSelectionRect,
    ViewportPickFeedback,
)
from flint.studio.gizmo import (
    GIZMO_AXIS_NONE,
    GIZMO_MODE_ROTATE,
    GIZMO_MODE_SCALE,
    GIZMO_MODE_SELECT,
    GIZMO_MODE_TRANSLATE,
    ViewportRay,
    project_world_to_viewport,
    project_world_to_viewport_ortho,
    ray_plane_hit,
)
from flint.studio.mocap_panel import MocapStudioState
from flint.studio.notifications import (
    JobProgressTracker,
    TOAST_AGENT,
    TOAST_ERROR,
    TOAST_INFO,
    TOAST_SUCCESS,
    TOAST_WARN,
    ToastManager,
)
from flint.studio.interaction_export import export_plate_gate
from flint.studio.palette import (
    KeyChordHud,
    PALETTE_ALL,
    PALETTE_ITEM_ASSET,
    PALETTE_ITEM_ENTITY,
    PALETTE_SPAWN,
    PaletteActionResult,
    StudioCommandPalette,
)
from flint.studio.hero_library import (
    find_hero_asset,
    instantiate_hero_asset as lib_instantiate_hero_asset,
    instantiate_hero_material as lib_instantiate_hero_material,
)
from flint.studio.palette_registry import (
    PAL_CMD_OPEN_SOURCE_EDITOR,
    studio_chord_key_label,
    PAL_CMD_AGENT_APPROVE_STEP,
    PAL_CMD_AGENT_EXIT_TIME_TRAVEL,
    PAL_CMD_AGENT_GAMEPLAY_CODER,
    PAL_CMD_AGENT_LOOKDEV_ARTIST,
    PAL_CMD_AGENT_PAUSE_RESUME,
    PAL_CMD_AGENT_QA_PLAYTESTER,
    PAL_CMD_AGENT_REJECT_STEP,
    PAL_CMD_AGENT_REVERT_LAST_STEP,
    PAL_CMD_AGENT_SCENE_BUILDER,
    PAL_CMD_AGENT_TOGGLE_FOLLOW_CAM,
    PAL_CMD_AGENT_TOGGLE_PANEL,
    PAL_CMD_AGENT_TOGGLE_THEATRE_3D,
    PAL_CMD_AGENT_WATCH_DEMO,
    PAL_CMD_BAKE_NAVMESH,
    PAL_CMD_BUILD_HOT_RELOAD,
    PAL_CMD_CLEAR_SELECTION,
    PAL_CMD_COPY,
    PAL_CMD_DELETE,
    PAL_CMD_DUPLICATE,
    PAL_CMD_FRAME_SELECTION,
    PAL_CMD_LOAD_SCENE,
    PAL_CMD_AGENT_TRUST_WORKSPACE,
    PAL_CMD_BIOME_SCATTER,
    PAL_CMD_CAPTURE_TURNTABLE_GIF,
    PAL_CMD_FIT_MATERIAL_PHOTO,
    PAL_CMD_LOOKDEV_STYLIZED_PRESET,
    PAL_CMD_MOCAP_EXPORT_BVH,
    PAL_CMD_MOCAP_LOAD_DEMO,
    PAL_CMD_MOCAP_OPEN,
    PAL_CMD_OPEN_HERO_LIBRARY,
    PAL_CMD_PUBLISH_WEB,
    PAL_CMD_SCENE_SEMANTIC_AUDIT,
    PAL_CMD_SHARE_HUB,
    PAL_CMD_SPAWN_SDF_SCULPT,
    PAL_CMD_RECOVER_AUTOSAVE,
    PAL_CMD_NEW_SCENE,
    PAL_CMD_OPEN_PALETTE,
    PAL_CMD_OPEN_QUICK_SPAWN,
    PAL_CMD_PACKAGE_PROFILES,
    PAL_CMD_PACKAGE_PROJECT,
    PAL_CMD_PARENT_TO_PRIMARY,
    PAL_CMD_PASTE,
    PAL_CMD_PIE_EJECT_CAMERA,
    PAL_CMD_PIE_PAUSE,
    PAL_CMD_PIE_PLAY,
    PAL_CMD_PIE_STEP,
    PAL_CMD_PIE_STOP,
    PAL_CMD_PIE_TWEAKS,
    PAL_CMD_REDO,
    PAL_CMD_RELOAD_SCENE,
    PAL_CMD_RECOVER_AUTOSAVE,
    PAL_CMD_RENAME,
    PAL_CMD_RESCAN_ASSETS,
    PAL_CMD_RESET_CAMERA,
    PAL_CMD_RESET_TRANSFORM,
    PAL_CMD_SAVE_SCENE,
    PAL_CMD_SELECT_ALL,
    PAL_CMD_SHOW_DIAGNOSTICS,
    PAL_CMD_SNAP_VIEW_FRONT,
    PAL_CMD_SNAP_VIEW_RIGHT,
    PAL_CMD_SNAP_VIEW_TOP,
    PAL_CMD_SPAWN_AUDIO,
    PAL_CMD_SPAWN_CAMERA,
    PAL_CMD_SPAWN_CUBE,
    PAL_CMD_SPAWN_EMPTY,
    PAL_CMD_SPAWN_PHYSICS_BOX,
    PAL_CMD_SPAWN_PLANE,
    PAL_CMD_SPAWN_POINT_LIGHT,
    PAL_CMD_SPAWN_PREFAB,
    PAL_CMD_SPAWN_SPHERE,
    PAL_CMD_SPAWN_SPOT_LIGHT,
    PAL_CMD_SPAWN_SUN_LIGHT,
    PAL_CMD_SPAWN_TRIGGER,
    PAL_CMD_THEME_CYCLE,
    PAL_CMD_THEME_MIDNIGHT,
    PAL_CMD_THEME_OBSIDIAN,
    PAL_CMD_THEME_OKABE_ITO,
    PAL_CMD_THEME_PAPER_LIGHT,
    PAL_CMD_TOGGLE_CODE_DRAWER,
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
    PAL_CMD_UNDO,
    PAL_CMD_UNPARENT,
    PAL_CMD_WORKSPACE_AGENT_STUDIO,
    PAL_CMD_WORKSPACE_CODE_SCENE,
    PAL_CMD_WORKSPACE_EDIT,
    PAL_CMD_WORKSPACE_LOOKDEV,
    PAL_CMD_WORKSPACE_PLAY,
    begin_studio_chord,
    populate_studio_palette,
)
from flint.studio.studio_panels import (
    AssetBrowserPanelState,
    ENTITY_KIND_AUDIO,
    ENTITY_KIND_CAMERA,
    ENTITY_KIND_COLLIDER,
    ENTITY_KIND_EMPTY,
    ENTITY_KIND_FOLIAGE,
    ENTITY_KIND_LIGHT_POINT,
    ENTITY_KIND_LIGHT_SPOT,
    ENTITY_KIND_MESH,
    ENTITY_KIND_PREFAB,
    InspectorPanelState,
    OutlinerPanelState,
    ascii_contains_ci,
)
from flint.studio.studio_workspace import (
    AgentCheckpointLog,
    PANEL_AGENTS,
    PANEL_ASSET_BROWSER,
    PANEL_CODE_DRAWER,
    PANEL_HIERARCHY,
    PANEL_INPUT_MAP,
    PANEL_INSPECTOR,
    PANEL_MOCAP,
    PANEL_RIG,
    PANEL_PROFILER,
    PANEL_TIMELINE,
    WorkspacePresetManager,
    build_workspace_dockspace,
    build_creative_dockspace,
)
from flint.studio.viewport_hud import (
    STUDIO_HEADER_BAR_H,
    STUDIO_STATUS_BAR_H,
    StudioHeaderBar,
    ViewportHud,
    WORKSPACE_AGENT_STUDIO,
    WORKSPACE_CODE_SCENE,
    WORKSPACE_EDIT,
    WORKSPACE_LOOKDEV,
    WORKSPACE_PLAY,
)
from flint.ui.animator import UI_ANIM_INSTANT, UI_ANIM_NORMAL
from flint.ui.context import (
    utf8_drop_last_char,
    UI_KEY_BACKSPACE,
    UI_KEY_DOWN,
    UI_KEY_ENTER,
    UI_KEY_ESCAPE,
    UI_KEY_TAB,
    UI_KEY_UP,
    UiContext,
    hash_ui_id,
)
from flint.ui.draw_list import UiDrawList
from flint.ui.theme import (
    AGENT_STATE_EDITING_SCENE,
    AGENT_STATE_ERROR,
    AGENT_STATE_IDLE,
    AGENT_STATE_TESTING_PIE,
    AGENT_STATE_THINKING,
    AGENT_STATE_WAITING_APPROVAL,
    AGENT_STATE_WRITING_CODE,
    StudioTheme,
    THEME_FLINT_OBSIDIAN,
    THEME_MIDNIGHT_STUDIO,
    THEME_OKABE_ITO,
    THEME_PAPER_LIGHT,
)
from flint.ui.flexbox_dock import (
    DOCK_TABS,
    DockSpace,
    RectF,
)

comptime PIVOT_BOUNDS_CENTER: Int = 0
comptime PIVOT_ACTIVE: Int = 1
comptime GIZMO_DRAG_SEQ_TAG: UInt64 = 0x4000000000000000
comptime STUDIO_CONSOLE_CAP: Int = 300
comptime STUDIO_RECENT_SCENES_CAP: Int = 10
"""High bit marking gizmo-drag coalesce keys, so they never collide with UI-widget coalesce keys."""
comptime STUDIO_MESH_DEFAULT_CUBE: Int = -2  # `spawn_entity` sentinel: use the unit cube mesh

comptime SPAWN_CARD_EMPTY: Int = 0
comptime SPAWN_CARD_CUBE: Int = 1
comptime SPAWN_CARD_POINT_LIGHT: Int = 2
comptime SPAWN_CARD_SPOT_LIGHT: Int = 3
comptime SPAWN_CARD_CAMERA: Int = 4
comptime SPAWN_CARD_AUDIO: Int = 5
comptime SPAWN_CARD_SPHERE: Int = 6
comptime SPAWN_CARD_PLANE: Int = 7
comptime SPAWN_CARD_SUN: Int = 8
comptime SPAWN_PLANE_SIZE_M: Float32 = 10.0


# ============================================================================
# 1. `FieldVisitor` & `trait Inspectable` Reflection
# ============================================================================

def _studio_layout_path() -> String:
    return state_directory("flint") + "/studio_layout.json"


def _studio_palette_frecency_path() -> String:
    """Per-user Command Palette frecency table, next to the dock layout."""
    return state_directory("flint") + "/studio_palette_frecency.txt"


def _create_studio_dockspace() -> DockSpace:
    """Builds the default Studio v2 Edit `DockSpace` layout (`Hierarchy` left,
    `SceneViewport` center, `Inspector`/`Agents`/`CameraRig` right,
    `AssetBrowser`/`CodeDrawer`/`InputMap`/`MCP v2` bottom)."""
    return build_workspace_dockspace(WORKSPACE_EDIT, True)


def _ensure_dock_panel_tab(
    mut d: DockSpace,
    panel_name: String,
    preferred_sibling: String = "AssetBrowser",
):
    if d.find_panel(panel_name)[0] >= 0:
        return
    var sib = d.find_panel(preferred_sibling)
    if sib[0] >= 0 and sib[0] < len(d.nodes) and d.nodes[sib[0]].kind == DOCK_TABS:
        d.nodes[sib[0]].tabs.append(panel_name)
        return
    for ni in range(len(d.nodes)):
        if d.nodes[ni].kind == DOCK_TABS:
            d.nodes[ni].tabs.append(panel_name)
            return


def _load_studio_dockspace() -> DockSpace:
    var d = _create_studio_dockspace()
    var path = _studio_layout_path()
    if file_size(path) <= 0:
        return d^
    var raw = read_bytes(path)
    if len(raw) == 0:
        return d^
    var loaded = _create_studio_dockspace()
    var json_text = String(unsafe_from_utf8=raw)
    var ok = loaded.load_json(json_text)
    if (
        ok
        and len(loaded.nodes) >= 5
        and loaded.find_panel("SceneViewport")[0] >= 0
        and loaded.find_panel("Hierarchy")[0] >= 0
        and loaded.find_panel("Inspector")[0] >= 0
        and loaded.find_panel("AssetBrowser")[0] >= 0
        and loaded.find_panel("Agents")[0] >= 0
        and loaded.find_panel("Toolbar")[0] < 0
    ):
        _ensure_dock_panel_tab(loaded, "CodeDrawer", "AssetBrowser")
        _ensure_dock_panel_tab(loaded, "InputMap", "AssetBrowser")
        _ensure_dock_panel_tab(loaded, "MCP v2", "AssetBrowser")
        _ensure_dock_panel_tab(loaded, PANEL_MOCAP, PANEL_INSPECTOR)
        _ensure_dock_panel_tab(loaded, PANEL_RIG, PANEL_INSPECTOR)
        return loaded^
    return d^


def _save_studio_dockspace(d: DockSpace):
    if len(d.nodes) < 5:
        return
    var path = _studio_layout_path()
    var pdir = parent_directory(path)
    if pdir.byte_length() > 0:
        _ = make_dirs(pdir)
    var json_text = d.save_json()
    var sb = json_text.as_bytes()
    var out = List[UInt8](capacity=len(sb))
    for i in range(len(sb)):
        out.append(sb[i])
    _ = write_file_durable(path, out)


def _resolve_flint_launcher_path() -> String:
    var env_l = env_value("FLINT_STUDIO_IDE_LAUNCHER")
    if env_l.byte_length() > 0 and file_size(env_l) > 0:
        return env_l
    var flint_root = env_value("FLINT_ROOT")
    while flint_root.byte_length() > 1 and flint_root.endswith("/"):
        var trimmed = String(flint_root[byte=0 : flint_root.byte_length() - 1])
        flint_root = trimmed^
    if flint_root.byte_length() > 0:
        var cand = (flint_root + "/tools/flint.sh") if flint_root != "/" else String("/tools/flint.sh")
        if file_size(cand) > 0:
            return cand
    var exe_rp = real_path("/proc/self/exe")
    if exe_rp[0] and exe_rp[1].byte_length() > 0:
        var dir = parent_directory(exe_rp[1])
        for _ in range(6):
            if dir.byte_length() == 0:
                break
            var cand = (dir + "/tools/flint.sh") if dir != "/" else String("/tools/flint.sh")
            if file_size(cand) > 0:
                return cand
            if dir == "/" or dir == ".":
                break
            dir = parent_directory(dir)
    var cwd_cand = real_path("tools/flint.sh")
    if cwd_cand[0] and cwd_cand[1].byte_length() > 0 and file_size(cwd_cand[1]) > 0:
        return cwd_cand[1]
    var cwd_rp = real_path(".")
    if cwd_rp[0] and cwd_rp[1].byte_length() > 0:
        var dir = cwd_rp[1]
        for _ in range(6):
            if dir.byte_length() == 0:
                break
            var cand = (dir + "/tools/flint.sh") if dir != "/" else String("/tools/flint.sh")
            if file_size(cand) > 0:
                return cand
            if dir == "/" or dir == ".":
                break
            dir = parent_directory(dir)
    return String("")


def _resolve_default_scene_path(project_root: String) -> String:
    return resolve_default_scene_path(project_root)


def _studio_tweaks_cfg_path(project_root: String) -> String:
    return studio_tweaks_cfg_path(project_root)


def _create_studio_input_map() -> InputMap:
    """Declarative `InputMap` for `Flint Studio`: split `StudioEditor` (prio 10) and `StudioPlay` (prio 20)."""
    var imap = InputMap()
    _ = imap.register_action("gizmo_translate", ACTION_BOOL)
    _ = imap.register_action("gizmo_rotate", ACTION_BOOL)
    _ = imap.register_action("gizmo_scale", ACTION_BOOL)
    _ = imap.register_action("gizmo_toggle_space", ACTION_BOOL)
    _ = imap.register_action("frame_selection", ACTION_BOOL)
    _ = imap.register_action("editor_undo", ACTION_BOOL)
    _ = imap.register_action("editor_redo", ACTION_BOOL)
    _ = imap.register_action("source_editor", ACTION_BOOL)
    _ = imap.register_action("editor_save", ACTION_BOOL)
    _ = imap.register_action("editor_load", ACTION_BOOL)
    _ = imap.register_action("editor_new", ACTION_BOOL)
    _ = imap.register_action("editor_duplicate", ACTION_BOOL)
    _ = imap.register_action("editor_copy", ACTION_BOOL)
    _ = imap.register_action("editor_paste", ACTION_BOOL)
    _ = imap.register_action("editor_delete", ACTION_BOOL)
    _ = imap.register_action("pie_toggle", ACTION_BOOL)
    _ = imap.register_action("pie_stop", ACTION_BOOL)
    _ = imap.register_action("pie_pause", ACTION_BOOL)
    _ = imap.register_action("pie_step", ACTION_BOOL)
    _ = imap.register_action("pie_release_cursor", ACTION_BOOL)
    _ = imap.register_action("pie_toggle_camera", ACTION_BOOL)
    _ = imap.register_action("editor_quit", ACTION_BOOL)
    _ = imap.register_action("editor_rename", ACTION_BOOL)
    _ = imap.register_action("editor_select_all", ACTION_BOOL)
    _ = imap.register_action("tool_select", ACTION_BOOL)
    _ = imap.register_action("toggle_snap", ACTION_BOOL)
    _ = imap.register_action("build_reload", ACTION_BOOL)
    _ = imap.register_action("editor_save_as", ACTION_BOOL)
    _ = imap.register_action("editor_open", ACTION_BOOL)
    _ = imap.register_action("editor_help", ACTION_BOOL)
    _ = imap.register_action("editor_clear_selection", ACTION_BOOL)
    _ = imap.register_action("cam_orbit", ACTION_AXIS2D)

    # Strict modifiers: plain-key hotkeys (W/E/R/X/F/G/Q, arrows) never fire while Ctrl or Alt is held.
    var ctx = InputContext("StudioEditor", priority=10, strict_modifiers=True)
    ctx.bind_key("gizmo_translate", 87)                  # W
    ctx.bind_key("gizmo_rotate", 69)                     # E
    ctx.bind_key("gizmo_scale", 82)                      # R
    ctx.bind_key("gizmo_toggle_space", 88)               # X (Local/World)
    ctx.bind_key("frame_selection", 70)                  # F (Frame selection)
    ctx.bind_key("editor_undo", 90, modifiers=MOD_CTRL)  # Ctrl+Z
    ctx.bind_key("editor_redo", 89, modifiers=MOD_CTRL)  # Ctrl+Y
    ctx.bind_key("editor_redo", 90, modifiers=MOD_CTRL | MOD_SHIFT)  # Ctrl+Shift+Z
    ctx.bind_key("source_editor", 297)                   # F8
    ctx.bind_key("editor_save", 83, modifiers=MOD_CTRL)  # Ctrl+S
    ctx.bind_key("editor_new", 78, modifiers=MOD_CTRL)   # Ctrl+N
    ctx.bind_key("editor_duplicate", 68, modifiers=MOD_CTRL)  # Ctrl+D
    ctx.bind_key("editor_copy", 67, modifiers=MOD_CTRL)  # Ctrl+C
    ctx.bind_key("editor_paste", 86, modifiers=MOD_CTRL) # Ctrl+V
    ctx.bind_key("editor_delete", 261)                   # Delete
    ctx.bind_key("pie_stop", 294, modifiers=MOD_SHIFT)   # Shift+F5 (Stop: no-op in Edit, never Play)
    ctx.bind_key("pie_toggle", 294)                      # F5
    ctx.bind_key("pie_pause", 295, modifiers=MOD_SHIFT)  # Shift+F6
    ctx.bind_key("pie_step", 296)                        # F7
    ctx.bind_key("editor_clear_selection", 256)          # Esc clears the selection (Edit mode only)
    ctx.bind_key("editor_quit", 81, modifiers=MOD_CTRL)  # Ctrl+Q (bare Esc never quits!)
    ctx.bind_key("editor_rename", 291)                   # F2
    ctx.bind_key("editor_select_all", 65, modifiers=MOD_CTRL)  # Ctrl+A
    ctx.bind_key("tool_select", 81)                      # Q (select tool, no gizmo)
    ctx.bind_key("toggle_snap", 71)                      # G (grid snap)
    ctx.bind_key("build_reload", 66, modifiers=MOD_CTRL) # Ctrl+B (reload gameplay .so)
    ctx.bind_key("editor_save_as", 83, modifiers=MOD_CTRL | MOD_SHIFT)  # Ctrl+Shift+S
    ctx.bind_key("editor_open", 79, modifiers=MOD_CTRL)  # Ctrl+O opens the scene dialog (revert has no default key)
    ctx.bind_key("editor_help", 290)                     # F1
    ctx.bind_key("cam_orbit", 263, scale_x=-1.0, scale_y=0.0, consume=False)  # Left
    ctx.bind_key("cam_orbit", 262, scale_x=1.0, scale_y=0.0, consume=False)   # Right
    ctx.bind_key("cam_orbit", 265, scale_x=0.0, scale_y=-1.0, consume=False)  # Up (look up)
    ctx.bind_key("cam_orbit", 264, scale_x=0.0, scale_y=1.0, consume=False)   # Down (look down)
    imap.add_context(ctx^)

    var play_ctx = InputContext("StudioPlay", priority=20, blocks_lower_all=True)
    play_ctx.bind_key("pie_stop", 294, modifiers=MOD_SHIFT)  # Shift+F5
    play_ctx.bind_key("pie_toggle", 294)                     # F5
    play_ctx.bind_key("pie_pause", 295, modifiers=MOD_SHIFT) # Shift+F6
    play_ctx.bind_key("pie_step", 296)                       # F7
    play_ctx.bind_key("pie_toggle_camera", 290, modifiers=MOD_SHIFT)   # Shift+F1 toggles PIE camera possession
    play_ctx.bind_key("pie_release_cursor", 256)             # Esc releases pointer lock in PIE
    imap.add_context(play_ctx^)

    imap.push_context("StudioEditor")
    return imap^


def _studio_format_input_binding(b: InputBinding) -> String:
    if b.source_kind == BIND_KEY:
        var prefix = String()
        if (b.modifiers & MOD_CTRL) != 0:
            prefix += "Ctrl+"
        if (b.modifiers & MOD_SHIFT) != 0:
            prefix += "Shift+"
        if (b.modifiers & MOD_ALT) != 0:
            prefix += "Alt+"
        return prefix + _keycode_display_name(b.code)
    if b.source_kind == BIND_MOUSE_BUTTON:
        return "Mouse" + String(b.code)
    if b.source_kind == BIND_PAD_BUTTON:
        return "Pad" + String(b.code)
    return "Code" + String(b.code)




def _ui_coalesce_key(seq: UInt64, widget_tag: String) -> UInt64:
    return hash_ui_id(seq, widget_tag)


@fieldwise_init
struct StudioToast(Copyable, ImplicitlyCopyable, Movable):
    var message: String
    var severity: Int  # 0=info, 1=warn, 2=error
    var ttl_sec: Float32


struct FlintStudioState(Movable):
    """Unified Engine v5 Studio State backed by `EngineApp`, `World`, `Scene`, and `PhysicsWorld`."""
    var app: EngineApp
    var scene: Scene
    var registry: ComponentRegistry
    var entities: List[StudioEntityView]  # Derived compat projection synced from `app.world`
    var static_bvh_colliders: List[Bvh8MeshCollider]
    var gpu_materials: StudioGpuMaterials

    var selected_entity_id: Int
    var selected_entity_ids: List[Int]
    var selection_anchor_id: Int
    var hierarchy_expanded: Dict[Int, Bool]
    var scene_version: UInt64
    """Bumped on every edit that can change the Outliner rows (spawn / despawn / reparent / rename /
    flag changes, undo / redo / load); keys `hierarchy_row_cache`."""
    var hierarchy_expand_version: UInt64
    var hierarchy_row_cache: HierarchyRowCache

    var gizmo_mode: Int
    var gizmo_local_space: Bool
    var active_gizmo_handle: Int
    var viewport_xf: ViewportTransform
    """Compat mirror synced with `viewport_ctrl.viewport_xf` (physical pixels)."""
    var pivot_mode: Int
    """`PIVOT_BOUNDS_CENTER` (centre of the selection's bounds) or `PIVOT_ACTIVE` (the primary entity)."""
    var scale_snap: Float32
    """Scale-factor step used when snapping is on (0.1 = 10%)."""
    var gz_dragging: Bool
    """Compat mirror synced with `viewport_ctrl.gizmo.dragging`."""
    var marquee_active: Bool
    var viewport_hovered: Bool
    """Set by the host each frame: the mouse is over the scene panel (wheel / middle / Alt navigation)."""
    var marquee_x0: Float32
    var marquee_y0: Float32
    var marquee_x1: Float32
    var marquee_y1: Float32
    var snap_enabled: Bool
    var grid_snap_m: Float32
    var angle_snap_deg: Float32
    var sim_tick: Int
    var gravity: Vec3
    var ground_plane_y: Float32
    var has_ground_plane: Bool
    var _ground_body_id: Int

    var undo_stack: List[EditorTransaction]
    var redo_stack: List[EditorTransaction]
    var pie: PieSession
    var pie_authoring_world: Optional[World]
    """Untouched authoring `World` parked outside `self.app.world` while PIE runs on a cloned `World`."""
    var pie_authoring_physics: Optional[PhysicsWorld]
    """Untouched authoring `PhysicsWorld` parked outside `self.app.resources` while PIE runs."""
    var pie_authoring_physics_sync: Optional[PhysicsSyncStateResource]
    """Untouched authoring `PhysicsSyncStateResource` paired with `pie_authoring_physics` during PIE."""
    var _pie_authoring_meta: PieAuthoringMetaSnapshot
    """Authoring Studio metadata paired with `pie_authoring_world` for instantaneous restore & inspection."""
    var pie_camera_ejected: Bool
    var _pie_frame_updated: Bool
    var _pie_trigger_buffer: PieTriggerEventBuffer
    var _pie_trigger_drain_cursor: Int
    var pie_tweaks: TweakPanel
    var _pie_tweaks_seeded: Bool
    var _pie_tweaks_applied_rev: Int
    var stylized_lookdev: StylizedLookdevConfig
    var active_shader_name: String
    var active_shader_wgsl_bytes: Int
    var active_shader_glsl_bytes: Int
    var share_modal_open: Bool
    var last_share_status: String
    var last_share_embed_html: String
    var _stylized_preset_cycle: Int
    var _rmb_fly_active: Bool
    var input_rebind_active: Bool
    var input_rebind_context: String
    var input_rebind_action: String
    var hot_reload_host: HotReloadHost
    var _hot_reload_policy_root: String
    var gameplay_so_path: String
    var _synced_pod_schema_epoch: UInt64
    var _insp_add_comp_idx: Int
    var _int_edit_wid: UInt64
    var _int_edit_entity_id: Int
    var _int_edit_buf: String

    var stepped_clock: SteppedAnimClock
    var preview_impact_blend: Float32
    var preview_impact_invert: Bool
    var preview_shockwave_active: Bool
    var preview_shockwave_radius: Float32
    var viewport_anim_preview: Bool
    var preview_anim_time: Float32
    var _last_preview_anim_time: Float32
    var _last_hot_reload_count: Int
    var _pie_entry_hot_reloads: Int
    var _pie_entry_epochs: PieResolverEpochSnapshot
    var _pie_entry_style_epochs: Dict[UInt64, Tuple[String, UInt64]]
    var import_src_input: String
    var import_dst_subdir: String

    var dock: DockSpace
    var editor_font_slot: Int
    var editor_font_bold_slot: Int
    var editor_font_mono_slot: Int
    var ui_ctx: UiContext
    var camera_rig: CameraRig
    var _cam_dummy_world: PhysicsWorld
    var input_map: InputMap
    var cam_target: Vec3
    var ui_edit_seq: UInt64
    var _edit_focus_id: UInt64
    var menu: scene_menu.SceneMenu
    var source_editor: EmbeddedIde
    var scene_file_path: String
    var project_root: String
    var asset_browser_dir: String
    var asset_browser_pack: String
    var asset_browser_entries: List[String]
    var asset_browser_scanned: Bool

    var dirty: Bool
    var _autosave_pending: Bool
    var _autosave_base_entity_count: Int
    """Edits since the last autosave (set by `mark_dirty(True)`, cleared by each autosave write)."""
    var quit_requested: Bool
    var confirm_modal_open: Bool
    var confirm_modal_action: Int  # 0=none, 1=quit, 2=new_scene, 3=load_scene (`pending_load_path`)
    var pending_load_path: String
    var file_modal_open: Bool
    var file_modal_save_as: Bool
    """True for File -> Save As, False for File -> Open."""
    var file_modal_path: String
    var recent_scenes: List[String]
    var console_open: Bool
    var console_log: List[String]
    """Every toast message (newest last, capped) so a missed toast can be read again."""
    var help_open: Bool
    var welcome_open: Bool
    var rename_focus_requested: Bool
    var last_prefab_entry: String
    var prefab_edit_active: Bool
    var prefab_edit_path: String
    var prefab_edit_return_scene_blob: List[UInt8]
    var prefab_edit_saved_undo: List[EditorTransaction]
    var prefab_edit_saved_redo: List[EditorTransaction]
    var prefab_edit_saved_dirty: Bool
    var prefab_edit_saved_tx_id: UInt64
    var next_editor_id: UInt64
    var autosave_interval_sec: Float32
    """Seconds of dirty editing between autosaves (0 disables)."""
    var _autosave_accum_sec: Float32
    var last_autosave_path: String
    var editor_id_slots: Dict[UInt64, Int]
    var _saved_tx_id: UInt64
    """Top undo entry when the scene was last saved / loaded (`_refresh_dirty_from_history`)."""
    var mcp_replay_queue: List[McpToolEvent]
    """Unified typed MCP approval-replay queue (`McpToolEvent` from `flint.devtools.mcp_transport`)."""
    var mcp_client_agents: Dict[Int, UInt32]
    """MCP connection key -> its own agent session in the Agents panel."""
    var flmat_pending_path: String
    """Disk path of a .flmat whose Inspector text fields are being edited; saved once on blur, not per keystroke."""
    var flmat_pending: FlmatAsset
    var flmat_pending_eid: Int
    var flmat_pending_ref: String
    var flmat_pending_editor_id: UInt64
    """Stable id of the entity the pending material edit is for (the slot may be reused)."""
    var flmat_pending_stamp: Tuple[Int, Int]
    """(size, mtime) of the .flmat when the edit began: a file changed on disk is never overwritten."""
    var flmat_pending_touch_sec: Float32
    """Last time the Inspector showed the pending edit; once it is gone from view the edit is saved."""
    var toasts: List[StudioToast]
    var clipboard_editor_ids: List[UInt64]
    """Copied entities by stable `editor_id` (slots are reused after delete / undo / load)."""
    var _time_travel_view_blob: List[UInt8]
    """The checkpoint time travel is showing; an edit attempted meanwhile is rolled back to it."""
    var gz_saved_redo: List[EditorTransaction]
    """Redo history parked while a gizmo drag runs; a cancelled (or motionless) drag gives it back."""
    var fail_world_capture_for_test: Bool
    """Test hook: `_capture_world_blob` fails, as a world that cannot be serialized would."""
    var show_navmesh_overlay: Bool
    var show_collider_overlay: Bool

    var cam_pos: Vec3
    var cam_fwd: Vec3
    var cam_right: Vec3
    var cam_up: Vec3
    var fov_y_deg: Float32
    var near_z: Float32

    # ---- Studio v2 Redesign State (Theme, Workspaces, Floating HUD, Palette, Agents, Code) ----
    var studio_theme: StudioTheme
    var studio_theme_idx: Int
    var ui_time_sec: Float32
    var anim_mode: Int
    var ui_scale: Float32
    var _next_tx_id: UInt64
    var _agent_turn_tx_mark: UInt64  # the undo id when the agent last got a prompt; 0 before the first
    var _agent_steering: Bool  # the prompt being started redirects a turn the user stopped
    var _user_history_seq: UInt64
    var _agent_turn_history_mark: UInt64
    var _undo_redo_tx_marks: List[UInt64]
    var _undo_redo_seqs: List[UInt64]
    var _undo_redo_labels: List[String]
    var undo_byte_budget: Int  # undo + redo history cap in bytes (default `MAX_UNDO_BLOB_BYTES`)
    var _active_tx_agent_id: Int
    var _active_tx_step_id: UInt64
    var workspace_mgr: WorkspacePresetManager
    var header_bar: StudioHeaderBar
    var viewport_hud: ViewportHud
    var command_palette: StudioCommandPalette
    var key_chord_hud: KeyChordHud
    var toast_mgr: ToastManager
    var job_tracker: JobProgressTracker
    var outliner_state: OutlinerPanelState
    var inspector_state: InspectorPanelState
    var asset_browser_state: AssetBrowserPanelState
    var agent_bus: AgentTelemetryBus
    var coop_bridge: StudioCoopBridge
    var coop_transport: StudioCoopTransport
    var agent_panel: AgentMissionControlPanel
    var agent_runtime: StudioAgentRuntime
    var agent_checkpoints: AgentCheckpointLog
    var _last_theatre_hits: List[TheatrePillHit]
    var code_drawer: CodeDrawer
    var mocap: MocapStudioState
    var _mocap_initialized: Bool
    var rig: RigPanelState
    var rig_revision: Int
    var last_file_edit_path: String
    var viewport_model_path: String
    var viewport_model_revision: Int
    var viewport_model_origin: Vec3
    var viewport_model_yaw_deg: Float32
    var creative: CreativePanel
    var model_inspector: ModelInspectorState
    var art_jobs: JobRunner
    var code_build_jobs: JobRunner
    """Async gameplay `.so` build started by Build & Reload (polled by `poll_code_build`)."""
    var code_build_id: Int
    var code_build_so: String
    var code_build_deadline: Float64
    var show_grid_overlay: Bool
    var cam_ortho: Bool
    var cam_ortho_half_height: Float32
    var viewport_ctrl: StudioViewportController
    var pick_feedback: ViewportPickFeedback
    var _director_secret_fds: List[Int]
    var creative_asset_index_dirty: Bool
    var creative_approved_assets: List[String]
    var _last_kimodo_status: String
    var gallery_play_hud_active: Bool
    var _last_screen_w: Float32
    var _last_screen_h: Float32
    var allow_lazy_headless_vulkan: Bool
    var _suppress_undo_record: Bool
    var art_env: StudioArtEnvState
    var proc_materials: Dict[String, StudioCachedProcMaterial]
    var hero_mesh_cache: Dict[String, Tuple[Int, Int]]
    var hero_tex_cache: Dict[String, Tuple[Int, Int]]
    var _capture_cache_sig: UInt64
    var _capture_cache_w: Int
    var _capture_cache_h: Int
    var _capture_cache_px: List[UInt32]
    var flook_profile: FlookLookdevProfile
    var last_frame_cpu_ms: Float32
    var last_playtest_violations: Int
    var _live_gpu_pass_timings: List[AaaGpuPassTiming]
    var _live_rg_aliasing: RgAliasingMetrics
    var _has_live_gpu_timings: Bool
    var _critic_checkpoint_seq: Int
    var _last_offscreen_pane_sig: UInt64
    var _applying_remote_coop: Bool
    var pending_pane_pick_mods: List[Tuple[Int, UInt64, Int]]
    var coop_peer_input: String
    var last_web_preview_pixels: List[UInt32]
    var last_web_preview_w: Int
    var last_web_preview_h: Int
    var last_web_preview_state_hash: UInt64
    var last_web_preview_is_webgpu: Bool
    var last_web_preview_source: String
    var last_web_parity_flip: Float64
    var last_web_preview_has_parity: Bool
    var _pre_ui_panes_frame_epoch: UInt64
    # Persistent lazy-loaded Kimodo text encoder + GPU motion worker (`#054`)
    var _kimodo_tok: Optional[KimodoTokenizer]
    var _kimodo_enc: Optional[KimodoTextEncoder]
    var _kimodo_worker: Optional[KimodoWorker]
    var _kimodo_loaded_dir: String
    var _kimodo_loaded_text_path: String
    var _kimodo_loaded_tok_path: String
    var _kimodo_worker_loads: Int
    var _kimodo_jobs: List[_PendingKimodoJob]
    var _next_kimodo_job_id: Int
    var kimodo_steps: Int
    var kimodo_guidance: Float32
    var kimodo_spatial_guidance: Float32
    var kimodo_max_frames: Int
    var kimodo_conditioner: KimodoConditioner
    # Configurable RGBMocap capture limit, async worker slot & CPU fallback tracking (`#053`)
    var mocap_max_frames: Int
    var _last_mocap_used_cpu_fallback: Bool
    var _last_mocap_frame_limit: Int
    var _mocap_job_box: List[_MocapCaptureJobBox]
    var _mocap_job_handle: Int

    def __init__(
        out self,
        headless: Bool = True,
        render_tier: UInt32 = RENDER_TIER_0_HEADLESS_SIMD,
        width: Int = 1280,
        height: Int = 720,
        worker_threads: Int = 0,
        project_root: String = "",
    ):
        self.app = EngineApp(
            AppConfig(
                title="FLINT STUDIO v5 — AAA VISUAL EDITOR",
                headless=headless,
                worker_threads=worker_threads,
                fixed_hz=60.0,
            )
        )
        self.app.add_plugin(WindowPlugin(headless=headless, width=width, height=height, title="FLINT STUDIO v5 — AAA VISUAL EDITOR"))
        self.app.add_plugin(TransformPlugin())
        self.app.add_plugin(InputPlugin())
        self.app.add_plugin(PhysicsPlugin(gravity=9.81))
        self.app.add_plugin(RenderPlugin(tier=render_tier, width=width, height=height, tsr_scale=1.0))
        self.app.add_plugin(AnimPlugin())
        self.app.add_plugin(CameraPlugin())
        self.app.add_plugin(AudioPlugin(headless=headless))
        self.app.add_plugin(NavPlugin(draw_debug=True))
        self.app.add_plugin(AiPlugin())
        self.app.add_plugin(
            AssetPlugin(
                loose_root=project_root,
                enable_watcher=(not headless) and project_root.byte_length() > 0,
                enable_resolver=True,
            )
        )
        self.app.resources.insert(StudioFlmatStyleSyncResource())
        self.app.resources.insert(PodSchemaRegistryResource())

        self.registry = ComponentRegistry.with_builtins()
        register_physics_codecs(self.registry)
        register_render_codecs(self.registry)
        register_anim_codecs(self.registry)
        register_audio_codecs(self.registry)
        register_nav_codecs(self.registry)
        register_ai_codecs(self.registry)
        register_camera_codecs(self.registry)
        self.registry.register[StudioEntityMetaComponent]()
        self.registry.register[StudioModelSource]()
        self.registry.register[StudioStyleComponent]()
        self.registry.register[StudioEditorIdComponent]()
        self.registry.ensure_registered_in_world(self.app.world)
        self.app.startup()
        var asset_pre_sid = -1
        for si in range(len(self.app.schedule.stages[STAGE_PRE_UPDATE].systems)):
            if self.app.schedule.stages[STAGE_PRE_UPDATE].systems[si].name == "asset_tick_resolve_pre":
                asset_pre_sid = self.app.schedule.stages[STAGE_PRE_UPDATE].systems[si].id
                break
        _ = self.app.add_system(
            STAGE_PRE_UPDATE,
            "studio_sync_flmat_styles",
            _sys_studio_sync_flmat_styles,
            after_system_id=asset_pre_sid,
        )
        self.app.schedule.compile_all()

        self.scene = Scene("FlintStudioScene")
        self.entities = List[StudioEntityView]()
        self.static_bvh_colliders = List[Bvh8MeshCollider]()
        self.gpu_materials = StudioGpuMaterials()

        self.selected_entity_id = -1
        self.selected_entity_ids = List[Int]()
        self.selection_anchor_id = -1
        self.hierarchy_expanded = Dict[Int, Bool]()
        self.scene_version = UInt64(0)
        self.hierarchy_expand_version = UInt64(0)
        self.hierarchy_row_cache = HierarchyRowCache()

        self.gizmo_mode = GIZMO_MODE_TRANSLATE
        self.gizmo_local_space = False
        self.active_gizmo_handle = GIZMO_AXIS_NONE
        self.viewport_xf = ViewportTransform(
            RectF(0.0, 0.0, Float32(max(1, width)), Float32(max(1, height))),
            Float32(max(1, width)),
            Float32(max(1, height)),
            Float32(1.0),
        )
        self.pivot_mode = PIVOT_BOUNDS_CENTER
        self.scale_snap = Float32(0.1)
        self.gz_dragging = False
        self.marquee_active = False
        self.viewport_hovered = False
        self.marquee_x0 = Float32(0.0)
        self.marquee_y0 = Float32(0.0)
        self.marquee_x1 = Float32(0.0)
        self.marquee_y1 = Float32(0.0)
        self.snap_enabled = True
        self.grid_snap_m = Float32(0.25)
        self.angle_snap_deg = Float32(15.0)
        self.sim_tick = 0
        self.gravity = Vec3(0.0, -9.81, 0.0)
        self.ground_plane_y = Float32(0.0)
        self.has_ground_plane = True
        self._ground_body_id = -1

        self.undo_stack = List[EditorTransaction]()
        self.redo_stack = List[EditorTransaction]()
        self.pie = PieSession()
        self.pie_authoring_world = None
        self.pie_authoring_physics = None
        self.pie_authoring_physics_sync = None
        self._pie_authoring_meta = PieAuthoringMetaSnapshot()
        self.pie_camera_ejected = False
        self._pie_frame_updated = False
        self._pie_trigger_buffer = PieTriggerEventBuffer()
        self._pie_trigger_drain_cursor = 0
        self.pie_tweaks = TweakPanel(path=_studio_tweaks_cfg_path(project_root), visible=False)
        self._pie_tweaks_seeded = False
        self._pie_tweaks_applied_rev = -1
        self.stylized_lookdev = StylizedLookdevConfig()
        self.active_shader_name = String("standard_pbr")
        self.active_shader_wgsl_bytes = 0
        self.active_shader_glsl_bytes = 0
        self.share_modal_open = False
        self.last_share_status = String("")
        self.last_share_embed_html = String("")
        self._stylized_preset_cycle = 0
        self._rmb_fly_active = False
        self.input_rebind_active = False
        self.input_rebind_context = ""
        self.input_rebind_action = ""
        self.hot_reload_host = create_game_hot_reload_host(self.app)
        self._hot_reload_policy_root = String()
        self.gameplay_so_path = String()
        self._synced_pod_schema_epoch = UInt64(0)
        self._insp_add_comp_idx = 0
        self._int_edit_wid = UInt64(0)
        self._int_edit_entity_id = -1
        self._int_edit_buf = String()

        self.stepped_clock = SteppedAnimClock()
        self.preview_impact_blend = Float32(0.0)
        self.preview_impact_invert = False
        self.preview_shockwave_active = False
        self.preview_shockwave_radius = Float32(0.22)
        self.viewport_anim_preview = True
        self.preview_anim_time = Float32(0.0)
        self._last_preview_anim_time = Float32(0.0)
        self._last_hot_reload_count = 0
        self._pie_entry_hot_reloads = 0
        self._pie_entry_epochs = PieResolverEpochSnapshot()
        self._pie_entry_style_epochs = Dict[UInt64, Tuple[String, UInt64]]()
        self.import_src_input = ""
        self.import_dst_subdir = "assets"

        self.dock = _load_studio_dockspace()
        self.editor_font_slot = -2
        self.editor_font_bold_slot = -2
        self.editor_font_mono_slot = -2
        self.ui_ctx = UiContext(preset_hud=False)
        self.ui_ctx.theme.font_size = Float32(13.0)
        self.ui_ctx.theme.row_height = Float32(22.0)
        self.studio_theme = StudioTheme.flint_obsidian()
        self.studio_theme_idx = THEME_FLINT_OBSIDIAN
        self.ui_time_sec = Float32(0.0)
        self.anim_mode = UI_ANIM_NORMAL
        self.ui_scale = Float32(1.0)
        self._next_tx_id = UInt64(1)
        self._agent_turn_tx_mark = UInt64(0)
        self._agent_steering = False
        self._user_history_seq = UInt64(0)
        self._agent_turn_history_mark = UInt64(0)
        self._undo_redo_tx_marks = List[UInt64]()
        self._undo_redo_seqs = List[UInt64]()
        self._undo_redo_labels = List[String]()
        self.undo_byte_budget = MAX_UNDO_BLOB_BYTES
        self._active_tx_agent_id = 0
        self._active_tx_step_id = UInt64(0)
        self.ui_ctx.dock_style_v2 = True
        self.ui_ctx.set_studio_theme(self.studio_theme.copy())
        self.workspace_mgr = WorkspacePresetManager()
        self.header_bar = StudioHeaderBar()
        self.viewport_hud = ViewportHud()
        self.command_palette = StudioCommandPalette()
        _ = self.command_palette.frecency.load_file(_studio_palette_frecency_path())
        self.key_chord_hud = KeyChordHud()
        self.toast_mgr = ToastManager()
        self.job_tracker = JobProgressTracker()
        self.outliner_state = OutlinerPanelState()
        self.inspector_state = InspectorPanelState()
        self.asset_browser_state = AssetBrowserPanelState()
        self.agent_bus = AgentTelemetryBus()
        self.coop_bridge = StudioCoopBridge(UInt16(1))
        self.coop_transport = StudioCoopTransport()
        self.agent_panel = AgentMissionControlPanel()
        self.agent_runtime = StudioAgentRuntime()
        self.agent_runtime.workspace_root = project_root
        self.agent_checkpoints = AgentCheckpointLog()
        self._last_theatre_hits = List[TheatrePillHit]()
        self.code_drawer = CodeDrawer()
        self.mocap = MocapStudioState()
        self._mocap_initialized = False
        self.rig = RigPanelState()
        self.rig_revision = 0
        self.last_file_edit_path = String()
        self.viewport_model_path = String()
        self.viewport_model_revision = 0
        self.viewport_model_origin = Vec3(Float32(3.5), Float32(0.0), Float32(0.0))
        self.viewport_model_yaw_deg = Float32(180.0)
        self.creative = CreativePanel()
        self.model_inspector = ModelInspectorState()
        self.art_jobs = JobRunner()
        self.code_build_jobs = JobRunner()
        self.code_build_id = -1
        self.code_build_so = String()
        self.code_build_deadline = 0.0
        self.show_grid_overlay = True
        self.cam_ortho = False
        self.cam_ortho_half_height = Float32(6.0)
        self.viewport_ctrl = StudioViewportController()
        self.pick_feedback = ViewportPickFeedback()
        self._director_secret_fds = List[Int]()
        self.creative_asset_index_dirty = False
        self.creative_approved_assets = List[String]()
        self._last_kimodo_status = String("")
        self.gallery_play_hud_active = False
        self._last_screen_w = Float32(max(320, width))
        self._last_screen_h = Float32(max(240, height))
        self.allow_lazy_headless_vulkan = False
        self._suppress_undo_record = False
        self.art_env = StudioArtEnvState()
        self.proc_materials = Dict[String, StudioCachedProcMaterial]()
        self.hero_mesh_cache = Dict[String, Tuple[Int, Int]]()
        self.hero_tex_cache = Dict[String, Tuple[Int, Int]]()
        self._capture_cache_sig = UInt64(0)
        self._capture_cache_w = 0
        self._capture_cache_h = 0
        self._capture_cache_px = List[UInt32]()
        self.flook_profile = FlookLookdevProfile("default")
        self.last_frame_cpu_ms = Float32(0.0)
        self.last_playtest_violations = 0
        self._live_gpu_pass_timings = List[AaaGpuPassTiming]()
        self._live_rg_aliasing = RgAliasingMetrics(0, 0, 0, Float32(0.0), 0, 0)
        self._has_live_gpu_timings = False
        self._critic_checkpoint_seq = 100000
        self._last_offscreen_pane_sig = UInt64(0)
        self._applying_remote_coop = False
        self.pending_pane_pick_mods = List[Tuple[Int, UInt64, Int]]()
        self.coop_peer_input = String("127.0.0.1:47777")
        self.last_web_preview_pixels = List[UInt32]()
        self.last_web_preview_w = 0
        self.last_web_preview_h = 0
        self.last_web_preview_state_hash = UInt64(0)
        self.last_web_preview_is_webgpu = False
        self.last_web_preview_source = String("missing")
        self.last_web_parity_flip = Float64(0.0)
        self.last_web_preview_has_parity = False
        self._pre_ui_panes_frame_epoch = UInt64(0)
        self._kimodo_tok = None
        self._kimodo_enc = None
        self._kimodo_worker = None
        self._kimodo_loaded_dir = String("")
        self._kimodo_loaded_text_path = String("")
        self._kimodo_loaded_tok_path = String("")
        self._kimodo_worker_loads = 0
        self._kimodo_jobs = List[_PendingKimodoJob]()
        self._next_kimodo_job_id = 1
        self.kimodo_steps = 50
        self.kimodo_guidance = Float32(3.5)
        self.kimodo_spatial_guidance = Float32(2.0)
        self.kimodo_max_frames = 300
        self.kimodo_conditioner = KimodoConditioner(steps=50, text_guidance=Float32(3.5), spatial_guidance=Float32(2.0))
        self.mocap_max_frames = 600
        self._last_mocap_used_cpu_fallback = False
        self._last_mocap_frame_limit = 600
        self._mocap_job_box = List[_MocapCaptureJobBox]()
        self._mocap_job_handle = NO_JOB
        self.viewport_ctrl.ensure_logical_pane_targets_bound()
        self.app.insert_resource(
            MotionBricksBridgeResource(MotionBricksWorker.auto_load(make_default_soma_skeleton()))
        )
        self.camera_rig = CameraRig(CAM_MODE_ORBIT_FOLLOW)
        # Editor views must reach straight top-down / bottom-up (Top view used to stop at 85 degrees).
        self.camera_rig.min_pitch_deg = Float32(-89.5)
        self.camera_rig.max_pitch_deg = Float32(89.5)
        self.camera_rig.fov_deg = Float32(52.0)
        self.camera_rig.look_offset = Vec3(0.0, 0.0, 0.0)
        self._cam_dummy_world = PhysicsWorld()
        self.input_map = _create_studio_input_map()
        self.cam_target = Vec3(0.0, 0.9, 1.0)
        self.ui_edit_seq = UInt64(50000)
        self._edit_focus_id = UInt64(0)
        self.source_editor = EmbeddedIde()
        self.menu = scene_menu.SceneMenu(project_root)
        self.project_root = project_root
        self.scene_file_path = _resolve_default_scene_path(project_root)
        self.asset_browser_dir = project_root if project_root.byte_length() > 0 else ""
        self.asset_browser_pack = ""
        self.asset_browser_entries = List[String]()
        self.asset_browser_scanned = False
        self.dirty = False
        self._autosave_pending = False
        self._autosave_base_entity_count = -1
        self.quit_requested = False
        self.confirm_modal_open = False
        self.confirm_modal_action = 0
        self.pending_load_path = String("")
        self.file_modal_open = False
        self.file_modal_save_as = False
        self.file_modal_path = String("")
        self.recent_scenes = List[String]()
        self.console_open = False
        self.console_log = List[String]()
        self.help_open = False
        self.welcome_open = False
        self.rename_focus_requested = False
        self.last_prefab_entry = ""
        self.prefab_edit_active = False
        self.prefab_edit_path = String("")
        self.prefab_edit_return_scene_blob = List[UInt8]()
        self.prefab_edit_saved_undo = List[EditorTransaction]()
        self.prefab_edit_saved_redo = List[EditorTransaction]()
        self.prefab_edit_saved_dirty = False
        self.prefab_edit_saved_tx_id = UInt64(0)
        self._saved_tx_id = UInt64(0)
        self.next_editor_id = UInt64(1)
        self.autosave_interval_sec = Float32(120.0)
        self._autosave_accum_sec = Float32(0.0)
        self.last_autosave_path = String("")
        self.editor_id_slots = Dict[UInt64, Int]()
        self.mcp_replay_queue = List[McpToolEvent]()
        self.mcp_client_agents = Dict[Int, UInt32]()
        self.flmat_pending_path = String("")
        self.flmat_pending = FlmatAsset()
        self.flmat_pending_eid = -1
        self.flmat_pending_ref = String("")
        self.flmat_pending_editor_id = UInt64(0)
        self.flmat_pending_stamp = (-1, 0)
        self.flmat_pending_touch_sec = Float32(0.0)
        self.toasts = List[StudioToast]()
        self.clipboard_editor_ids = List[UInt64]()
        self._time_travel_view_blob = List[UInt8]()
        self.gz_saved_redo = List[EditorTransaction]()
        self.fail_world_capture_for_test = False
        self.show_navmesh_overlay = True
        self.show_collider_overlay = False

        self.cam_pos = Vec3(-6.5, 4.2, -9.5)
        self.cam_fwd = Vec3(0.52, -0.26, 0.81).normalized()
        self.cam_right = Vec3(0.0, 1.0, 0.0).cross(self.cam_fwd).normalized()
        self.cam_up = self.cam_fwd.cross(self.cam_right).normalized()
        self.fov_y_deg = Float32(52.0)
        self.near_z = Float32(0.15)
        self.look_at(Vec3(-6.5, 4.2, -9.5), Vec3(0.0, 0.9, 1.0))
        var rps_init = self.app.resources.get_ptr_mut[RenderPluginStateResource]()
        if rps_init:
            rps_init.value()[unsafe_offset=0].editor_camera_override = True
            rps_init.value()[unsafe_offset=0].editor_camera = RenderCameraPacket(
                self.cam_pos,
                self.cam_pos + self.cam_fwd * Float32(10.0),
                Vec3(0.0, 1.0, 0.0),
                self.fov_y_deg,
                self.near_z,
                Float32(1000.0),
                Float32(1.08),
            )
            rps_init.value()[unsafe_offset=0].has_editor_camera = True
        var fix_init = self.app.resources.get_ptr_mut[FixedTime]()
        if fix_init:
            fix_init.value()[unsafe_offset=0].overstep_alpha = Float32(1.0)
        # Registered once at startup so the unit cube's mesh id is identical in every session
        # (saved scenes store renderer mesh ids; a lazy registration order would differ per session).
        _ = self.default_cube_mesh_id()
        self.configure_hot_reload_trust_policy(project_root)

    def shutdown(mut self):
        if self._mocap_job_handle != NO_JOB and self.app.pool.address != 0:
            self.app.pool.wait(self._mocap_job_handle)
            self._mocap_job_handle = NO_JOB
        if self._kimodo_worker:
            self._kimodo_worker.value().wait_all(self.app.pool)
        self.art_jobs.cancel_all()
        if self.hot_reload_host.is_loaded():
            _ = self.hot_reload_host.unload(self.app.world, self.app.resources, is_reload=False)
        self.pie_authoring_world = None
        self.pie_authoring_physics = None
        self.pie_authoring_physics_sync = None
        self._pie_authoring_meta = PieAuthoringMetaSnapshot()
        _save_studio_dockspace(self.dock)
        _ = self.command_palette.frecency.save_file(_studio_palette_frecency_path())
        self.menu.close()
        self.source_editor.close()
        self.shutdown_viewport_panes()
        # The swapchain goes before the window: STAGE_SHUTDOWN closes the window (and its wl_display /
        # xcb connection, which the driver's swapchain buffers live on) before the renderer.
        var sc_ren = self.app.resources.get_ptr_mut[ScalableRenderer]()
        if sc_ren and sc_ren.value()[unsafe_offset=0].uses_vulkan():
            sc_ren.value()[unsafe_offset=0].gpu_slot[0].vk.close_swapchain()
        self.app.shutdown()

    # ---- Entity Resolution & Sync Helpers ----

    @always_inline
    def resolve_entity(self, entity_id: Int) -> Entity:
        if entity_id < 0 or entity_id >= len(self.app.world.entities):
            return NULL_ENTITY
        if not self.app.world.entities[entity_id].alive:
            return NULL_ENTITY
        return Entity(UInt32(entity_id), self.app.world.entities[entity_id].generation)

    @always_inline
    def is_alive_id(self, entity_id: Int) -> Bool:
        return self.resolve_entity(entity_id).valid()

    def entity_ids(self) -> List[Int]:
        var out = List[Int]()
        for i in range(len(self.app.world.entities)):
            if self.app.world.entities[i].alive:
                out.append(i)
        return out^

    def parent_of(self, entity_id: Int) -> Int:
        var e = self.resolve_entity(entity_id)
        if not e.valid():
            return -1
        var p_opt = self.app.world.get_ptr[Parent](e)
        if not p_opt:
            return -1
        var pe = p_opt.value()[unsafe_offset=0].entity
        if not self.app.world.is_alive(pe):
            return -1
        return Int(pe.index)

    def children_of(self, entity_id: Int) -> List[Int]:
        var out = List[Int]()
        var e = self.resolve_entity(entity_id)
        if not e.valid():
            return out^
        var ch_opt = self.app.world.get_ptr[Children](e)
        if not ch_opt:
            return out^
        ref ch = ch_opt.value()[unsafe_offset=0]
        for i in range(ch.len()):
            var ce = ch.at(i)
            if self.app.world.is_alive(ce):
                out.append(Int(ce.index))
        # Sort ascending by entity_id for deterministic tree ordering
        for i in range(1, len(out)):
            var key = out[i]
            var j = i - 1
            while j >= 0 and out[j] > key:
                out[j + 1] = out[j]
                j -= 1
            out[j + 1] = key
        return out^

    def _ensure_ground_plane(mut self):
        var phys_opt = self.app.resources.get_ptr_mut[PhysicsWorld]()
        if not phys_opt:
            return
        ref physics = phys_opt.value()[unsafe_offset=0]
        physics.gravity = -self.gravity.y
        if self.has_ground_plane:
            var floor_center = Vec3(0.0, self.ground_plane_y - Float32(1.0), 0.0)
            var slot = physics.find_slot_by_id_any(self._ground_body_id) if self._ground_body_id >= 0 else -1
            if slot < 0:
                slot = physics.add_box(
                    floor_center,
                    Vec3(500.0, 1.0, 500.0),
                    mass=0.0,
                    restitution=0.32,
                    friction=0.55,
                )
                self._ground_body_id = physics.body_id(slot)
            else:
                physics.bodies[slot].pos = floor_center
                physics.bodies[slot].active = True
        elif self._ground_body_id >= 0:
            var slot = physics.find_slot_by_id_any(self._ground_body_id)
            if slot >= 0:
                physics.swap_remove_body(slot)
            self._ground_body_id = -1

    def _propagate_transforms_immediate(mut self):
        var cache_opt = self.app.resources.get_ptr_mut[TransformPropagationCache]()
        if cache_opt:
            cache_opt.value()[unsafe_offset=0].invalidate()
            propagate_transforms_parallel_cached(
                self.app.world,
                self.app.pool,
                cache_opt.value()[unsafe_offset=0],
                copy_to_prev=False,
                allow_insert_missing=True,
            )

    def _sync_physics_pre_only(mut self):
        self._ensure_ground_plane()
        self.app.schedule.run_stage(
            STAGE_PRE_UPDATE,
            self.app.world,
            self.app.resources,
            self.app.pool,
            self.app.commands,
        )
        self.app.world.flush_commands(self.app.commands)

    def _reset_physics_world_and_sync(mut self):
        var phys_opt = self.app.resources.get_ptr_mut[PhysicsWorld]()
        if phys_opt:
            phys_opt.value()[unsafe_offset=0] = PhysicsWorld(gravity=-self.gravity.y)
            phys_opt.value()[unsafe_offset=0].gravity = -self.gravity.y
        var sync_opt = self.app.resources.get_ptr_mut[PhysicsSyncStateResource]()
        if sync_opt:
            sync_opt.value()[unsafe_offset=0] = PhysicsSyncStateResource()
        self._ground_body_id = -1
        self._sync_ecs_and_physics()

    def _ensure_editor_ids(mut self):
        """Gives every live entity a unique `editor_id` and rebuilds the id -> slot map. Entities from
        older scenes get fresh ids; a duplicated id (copied components) is reassigned on the later slot.
        In Noise-PFS co-op sessions (`#094`), fresh ids encode `coop_bridge.peer_id` in the upper 16 bits
        via `make_coop_editor_id` so non-admin ownership checks match the creating peer automatically."""
        var seen = Dict[UInt64, Int]()
        var max_seq = UInt64(0)
        var missing = List[Int]()
        for i in range(len(self.app.world.entities)):
            if not self.app.world.entities[i].alive:
                continue
            var e = Entity(UInt32(i), self.app.world.entities[i].generation)
            var id_opt = self.app.world.get_ptr[StudioEditorIdComponent](e)
            if not id_opt:
                missing.append(i)
                continue
            var eid_v = id_opt.value()[unsafe_offset=0].editor_id
            if eid_v == 0 or eid_v in seen:
                missing.append(i)
                continue
            seen[eid_v] = i
            var seq_v = coop_editor_id_seq(eid_v)
            if seq_v > max_seq:
                max_seq = seq_v
        var cur_seq = coop_editor_id_seq(self.next_editor_id)
        if cur_seq <= max_seq:
            cur_seq = max_seq + 1
        for mi in range(len(missing)):
            var slot = missing[mi]
            var e = Entity(UInt32(slot), self.app.world.entities[slot].generation)
            var nid = (
                make_coop_editor_id(self.coop_bridge.oplog.peer_id, cur_seq)
                if self.coop_bridge.noise_pfs_enabled
                else cur_seq
            )
            cur_seq += 1
            _ = self.app.world.insert[StudioEditorIdComponent](e, StudioEditorIdComponent(nid))
            seen[nid] = slot
        self.next_editor_id = cur_seq
        self.editor_id_slots = seen^

    def editor_id_of(self, entity_id: Int) -> UInt64:
        """Stable `editor_id` of a live slot, or 0."""
        var e = self.resolve_entity(entity_id)
        if not e.valid():
            return UInt64(0)
        var id_opt = self.app.world.get_ptr[StudioEditorIdComponent](e)
        if not id_opt:
            return UInt64(0)
        return id_opt.value()[unsafe_offset=0].editor_id

    def slot_for_editor_id(self, editor_id: UInt64) -> Int:
        """Current slot of the entity with this `editor_id`, or -1 when it no longer exists."""
        if editor_id == 0:
            return -1
        var slot = self.editor_id_slots.get(editor_id, -1)
        if slot >= 0 and self.editor_id_of(slot) == editor_id:
            return slot
        # Map is stale (restore/load since the last sync): scan once.
        for i in range(len(self.app.world.entities)):
            if self.app.world.entities[i].alive and self.editor_id_of(i) == editor_id:
                return i
        return -1

    def entity_ref(self, entity_id: Int) -> EntityRef:
        var e = self.resolve_entity(entity_id)
        if not e.valid():
            return EntityRef.null()
        return EntityRef(self.editor_id_of(entity_id), entity_id, e.generation)

    def resolve_ref(self, r: EntityRef) -> Int:
        """Slot the reference points at now, or -1. A slot that was reused by another entity never
        resolves: the generation (and `editor_id`, when the ref has one) must still match."""
        if r.editor_id != 0:
            return self.slot_for_editor_id(r.editor_id)
        var e = self.resolve_entity(r.slot)
        if e.valid() and e.generation == r.generation:
            return r.slot
        return -1

    def _sync_compat_view_slot(mut self, i: Int) -> Bool:
        var new_par = self.parent_of(i) if self.app.world.entities[i].alive else -1
        return ecs_sync_compat_view_slot(self.app.world, self.app.resources, self.entities, i, new_par)

    def _sync_compat_view_entity(mut self, entity_id: Int):
        """Fast $O(1)$ single-entity dirty compat-view refresh for transform/property edits."""
        var cap = len(self.app.world.entities)
        if len(self.entities) != cap or entity_id < 0 or entity_id >= cap:
            self._sync_compat_view()
            return
        if self.app.world.entities[entity_id].alive:
            var e = Entity(UInt32(entity_id), self.app.world.entities[entity_id].generation)
            if not self.app.world.has[StudioEditorIdComponent](e):
                self._ensure_editor_ids()
        if self._sync_compat_view_slot(entity_id):
            self.bump_scene_version()

    def _sync_compat_view(mut self):
        self._ensure_editor_ids()
        var cap = len(self.app.world.entities)
        # Any change to what the Outliner shows (slot count, alive, parent, name, flags) bumps
        # `scene_version`, whichever path changed the world (MCP, PIE, plugins, ...).
        var outline_changed = len(self.entities) != cap
        while len(self.entities) < cap:
            self.entities.append(StudioEntityView(len(self.entities), "Entity", alive=False))
        while len(self.entities) > cap:
            _ = self.entities.pop()

        for i in range(cap):
            if self._sync_compat_view_slot(i):
                outline_changed = True
        if outline_changed:
            self.bump_scene_version()

    def _sync_ecs_and_physics_entity(mut self, entity_id: Int):
        """Fast single-entity sync: propagates transforms, updates physics pre-sync, and refreshes one compat slot."""
        self._propagate_transforms_immediate()
        self._sync_physics_pre_only()
        self._sync_compat_view_entity(entity_id)

    def _sync_ecs_and_physics(mut self):
        self._propagate_transforms_immediate()
        self._sync_physics_pre_only()
        self._sync_compat_view()

    def _sync_ecs_physics_and_render(mut self):
        self._sync_ecs_and_physics()

    def _capture_world_blob(self) -> List[UInt8]:
        """Whole-world snapshot, or an empty list when it cannot be taken: callers must then refuse the
        edit / load rather than record an undo entry that can never be restored."""
        if self.fail_world_capture_for_test:
            return List[UInt8]()
        var w = BlobWriter()
        try:
            self.app.world.snapshot_blob(w)
        except:
            return List[UInt8]()
        var out = List[UInt8]()
        swap(out, w.data)
        return out^

    def sync_flmat_studio_styles(mut self):
        _sync_studio_flmat_styles(self.app.world, self.app.resources)
        self._sync_compat_view()

    def _restore_world_blob(
        mut self,
        data: List[UInt8],
        tx_ext_epochs: Dict[String, UInt64] = Dict[String, UInt64](),
    ) -> Bool:
        if len(data) == 0:
            return False
        try:
            # Undo entries are stored LZ4-packed (`_pack_undo_blob`); checkpoints and captures are raw.
            var r = BlobReader(lz4_unpack(data) if lz4_packed_raw_size(data) >= 0 else data.copy())
            self.app.world.restore_blob(r)
            self.bump_scene_version()
            if r.failed:
                return False
        except:
            self.bump_scene_version()
            return False
        self.registry.ensure_registered_in_world(self.app.world)
        self.gpu_materials.clear_entity_slots()

        var res_opt = self.app.resources.get_ptr_mut[SceneAssetResolver]()
        var sync_opt = self.app.resources.get_ptr_mut[StudioFlmatStyleSyncResource]()
        if res_opt and sync_opt:
            ref res = res_opt.value()[unsafe_offset=0]
            ref sync = sync_opt.value()[unsafe_offset=0]
            var stale_keys = Dict[String, Bool]()
            for item in sync.external_mat_reload_epochs.items():
                var k = item.key
                var cur_ext = item.value
                var tx_ext_opt = tx_ext_epochs.get(k)
                var tx_ext = tx_ext_opt.value() if tx_ext_opt else UInt64(0)
                if cur_ext != tx_ext:
                    stale_keys[k] = True
                    res.mat_epochs[k] = UInt64(0)
            var next_synced = Dict[UInt64, Tuple[String, UInt64]]()
            var has_mo = self.app.world.component_id[MaterialOverrideComponent]() >= 0
            var has_mr = self.app.world.component_id[MeshRendererComponent]() >= 0
            var has_st = self.app.world.component_id[StudioStyleComponent]() >= 0
            for i in range(len(self.app.world.entities)):
                if not self.app.world.entities[i].alive:
                    continue
                var e = Entity(UInt32(i), self.app.world.entities[i].generation)
                var mkey = String()
                if has_mo:
                    var mo_p = self.app.world.get_ptr[MaterialOverrideComponent](e)
                    if mo_p and not mo_p.value()[].material_ref.is_empty():
                        mkey = _studio_mat_ref_key(mo_p.value()[].material_ref)
                if mkey.byte_length() == 0 and has_mr:
                    var mr_p = self.app.world.get_ptr[MeshRendererComponent](e)
                    if mr_p and not mr_p.value()[].material_ref.is_empty():
                        mkey = _studio_mat_ref_key(mr_p.value()[].material_ref)
                if mkey.byte_length() > 0 and has_st and self.app.world.has[StudioStyleComponent](e):
                    var is_stale = stale_keys.get(mkey)
                    if not (is_stale and is_stale.value()):
                        var ep_opt = res.mat_epochs.get(mkey)
                        if ep_opt and ep_opt.value() > 0:
                            next_synced[e.to_bits()] = (mkey, ep_opt.value())
            sync.synced_entity_epochs = next_synced^

        self._reset_physics_world_and_sync()
        return True

    # ---- Camera ----

    def _sync_from_camera_rig(mut self):
        self.cam_pos = self.camera_rig.world_pos
        self.cam_fwd = self.camera_rig.forward()
        self.cam_right = self.camera_rig.right()
        self.cam_up = self.camera_rig.up()
        self.fov_y_deg = self.camera_rig.fov_deg
        self.viewport_ctrl.camera = StudioCameraState(
            self.cam_pos,
            self.cam_fwd,
            self.cam_right,
            self.cam_up,
            self.cam_target,
            self.fov_y_deg,
            self.near_z,
            Float32(1000.0),
            self.cam_ortho,
            self.cam_ortho_half_height,
        )

    def look_at(mut self, eye: Vec3, target: Vec3):
        self.cam_target = target
        var d = target - eye
        var dist = max(Float32(0.35), d.length())
        var fwd = (d * (Float32(1.0) / dist)) if dist > Float32(1.0e-5) else Vec3(0.0, 0.0, 1.0)
        var horiz = sqrt(max(Float32(1.0e-8), fwd.x * fwd.x + fwd.z * fwd.z))
        var rad_to_deg = Float32(180.0) / PI
        self.camera_rig.yaw_deg = det_atan2(fwd.x, fwd.z) * rad_to_deg
        self.camera_rig.pitch_deg = det_atan2(-fwd.y, horiz) * rad_to_deg
        self.camera_rig.fov_deg = self.fov_y_deg
        self.camera_rig.look_offset = Vec3(0.0, 0.0, 0.0)
        self.camera_rig.shoulder_offset = Vec3()
        self.camera_rig.pivot_spring.value = target
        self.camera_rig.pivot_spring.velocity = Vec3()
        self.camera_rig.pivot_initialized = True
        self.camera_rig.spring_arm.target_length = dist
        self.camera_rig.spring_arm.current_length.value = dist
        self.camera_rig.spring_arm.current_length.velocity = Float32(0.0)
        self.camera_rig.fly_pos = eye
        self.camera_rig.update(self._cam_dummy_world, target, Float32(0.0))
        self._sync_from_camera_rig()

    def update_camera(
        mut self,
        dt: Float32,
        orbit_delta_yaw_deg: Float32 = 0.0,
        orbit_delta_pitch_deg: Float32 = 0.0,
        fly_move_local: Vec3 = Vec3(),
        fly_speed: Float32 = 8.0,
    ):
        var user_cam_moved = (
            orbit_delta_yaw_deg != Float32(0.0)
            or orbit_delta_pitch_deg != Float32(0.0)
            or fly_move_local.length_squared() > Float32(1.0e-6)
        )
        if user_cam_moved:
            self.agent_bus.notify_user_camera_input()
        if orbit_delta_yaw_deg != Float32(0.0) or orbit_delta_pitch_deg != Float32(0.0):
            self.camera_rig.rotate_orbit(orbit_delta_yaw_deg, orbit_delta_pitch_deg)
        self.camera_rig.update(self._cam_dummy_world, self.cam_target, dt, fly_move_local=fly_move_local, fly_speed=fly_speed)
        self._sync_from_camera_rig()

    def set_ui_scale(mut self, scale: Float32):
        if isfinite(scale):
            self.ui_scale = max(Float32(0.75), min(Float32(3.0), scale))

    @always_inline
    def effective_ui_scale(self) -> Float32:
        return max(Float32(0.75), min(Float32(3.0), self.ui_scale))

    def viewport_rect(mut self, screen_w: Int, screen_h: Int) -> RectF:
        var s = self.effective_ui_scale()
        var lw = Float32(screen_w) / s
        var lh = Float32(screen_h) / s
        self.dock.solve_layout(
            RectF(
                0.0,
                STUDIO_HEADER_BAR_H,
                lw,
                max(Float32(64.0), lh - STUDIO_HEADER_BAR_H - STUDIO_STATUS_BAR_H),
            )
        )
        var vp = self.dock.find_panel("SceneViewport")
        if vp[0] >= 0:
            var r = vp[3]
            return RectF(r.x * s, r.y * s, r.w * s, r.h * s)
        return RectF(
            Float32(236.0),
            STUDIO_HEADER_BAR_H + Float32(14.0),
            Float32(max(160, screen_w - 524)),
            Float32(max(120, screen_h - 184)),
        )

    # ---- Multi-Select & Hierarchy Tree Queries ----

    def _normalize_selection_from_primary(mut self):
        if len(self.selected_entity_ids) == 0 and self.selected_entity_id >= 0 and self.is_alive_id(self.selected_entity_id):
            self.selected_entity_ids.append(self.selected_entity_id)
            if self.selection_anchor_id < 0:
                self.selection_anchor_id = self.selected_entity_id

    def _prune_selection(mut self):
        self._normalize_selection_from_primary()
        var kept = List[Int]()
        for i in range(len(self.selected_entity_ids)):
            var eid = self.selected_entity_ids[i]
            if not self.is_alive_id(eid):
                continue
            var dup = False
            for j in range(len(kept)):
                if kept[j] == eid:
                    dup = True
                    break
            if not dup:
                kept.append(eid)
        self.selected_entity_ids = kept^
        if not self.is_alive_id(self.selected_entity_id):
            if len(self.selected_entity_ids) > 0:
                self.selected_entity_id = self.selected_entity_ids[len(self.selected_entity_ids) - 1]
            else:
                self.selected_entity_id = -1
        if not self.is_alive_id(self.selection_anchor_id):
            self.selection_anchor_id = self.selected_entity_id

    def _restore_selection(mut self, ids: List[Int], primary_id: Int, anchor_id: Int = -1):
        self.selected_entity_ids = ids.copy()
        self.selected_entity_id = primary_id
        self.selection_anchor_id = anchor_id if anchor_id >= 0 else primary_id
        self._prune_selection()

    def is_selected(self, entity_id: Int) -> Bool:
        if entity_id < 0:
            return False
        for i in range(len(self.selected_entity_ids)):
            if self.selected_entity_ids[i] == entity_id:
                return True
        return len(self.selected_entity_ids) == 0 and self.selected_entity_id == entity_id

    def selected_count(self) -> Int:
        if len(self.selected_entity_ids) > 0:
            return len(self.selected_entity_ids)
        if self.selected_entity_id >= 0 and self.is_alive_id(self.selected_entity_id):
            return 1
        return 0

    def selected_entities(self) -> List[Entity]:
        var out = List[Entity]()
        if len(self.selected_entity_ids) > 0:
            for i in range(len(self.selected_entity_ids)):
                var e = self.resolve_entity(self.selected_entity_ids[i])
                if e.valid():
                    out.append(e)
        elif self.selected_entity_id >= 0:
            var e = self.resolve_entity(self.selected_entity_id)
            if e.valid():
                out.append(e)
        return out^

    def clear_selection(mut self):
        self.selected_entity_ids.clear()
        self.selected_entity_id = -1
        self.selection_anchor_id = -1

    def is_hierarchy_expanded(self, entity_id: Int) -> Bool:
        var found = self.hierarchy_expanded.get(entity_id)
        if found:
            return found.value()
        return True

    def set_hierarchy_expanded(mut self, entity_id: Int, expanded: Bool):
        self.hierarchy_expanded[entity_id] = expanded
        self.hierarchy_expand_version += 1

    def toggle_hierarchy_expanded(mut self, entity_id: Int) -> Bool:
        var next_v = not self.is_hierarchy_expanded(entity_id)
        self.set_hierarchy_expanded(entity_id, next_v)
        return next_v

    def bump_scene_version(mut self):
        """Marks the scene structure / names / flags as changed, so cached Outliner rows rebuild."""
        self.scene_version += 1

    def outliner_rows(mut self) -> List[HierarchyRow]:
        """The rows the Outliner shows for its current search, served from the row cache."""
        var q = self.outliner_state.search_query
        return self.cached_hierarchy_rows(q)

    def cached_hierarchy_rows(mut self, query: String) -> List[HierarchyRow]:
        """`hierarchy_rows_for_query(query)`, served from `hierarchy_row_cache` while its key is unchanged."""
        ref c = self.hierarchy_row_cache
        var w_slots = len(self.app.world.entities)
        if not (
            c.valid
            and c.scene_version == self.scene_version
            and c.expand_version == self.hierarchy_expand_version
            and c.restore_epoch == self.app.world.restore_epoch
            and c.world_slots == w_slots
            and c.world_live == self.app.world.live_entities
            and c.query == query
        ):
            var rows = self.hierarchy_rows_for_query(query)
            ref cm = self.hierarchy_row_cache
            cm.rows = rows^
            cm.valid = True
            cm.scene_version = self.scene_version
            cm.expand_version = self.hierarchy_expand_version
            cm.restore_epoch = self.app.world.restore_epoch
            cm.world_slots = w_slots
            cm.world_live = self.app.world.live_entities
            cm.query = query
            cm.rebuild_count += 1
        return self.hierarchy_row_cache.rows.copy()

    def _collect_hierarchy_dfs(
        self,
        entity_id: Int,
        parent_id: Int,
        depth: Int,
        mut out: List[HierarchyRow],
        mut visited: List[Bool],
        ignore_collapse: Bool = False,
    ):
        if entity_id < 0 or entity_id >= len(visited) or visited[entity_id] or depth >= 64:
            return
        visited[entity_id] = True
        var ch = self.children_of(entity_id)
        var has_ch = len(ch) > 0
        var exp = self.is_hierarchy_expanded(entity_id)
        out.append(HierarchyRow(entity_id, parent_id, depth, has_ch, exp))
        if has_ch and (exp or ignore_collapse):
            for i in range(len(ch)):
                self._collect_hierarchy_dfs(ch[i], entity_id, depth + 1, out, visited, ignore_collapse)

    def hierarchy_key_nav(mut self, up: Bool, down: Bool, left: Bool, right: Bool) -> Bool:
        """Arrow keys in the Hierarchy: Up/Down move the selection through the visible rows,
        Left collapses (or jumps to the parent), Right expands (or steps into the first child)."""
        if not (up or down or left or right):
            return False
        # Walk exactly the rows the Outliner shows, so a search filter is respected.
        var rows = self.outliner_rows()
        if len(rows) == 0:
            return False
        var cur = -1
        for i in range(len(rows)):
            if rows[i].entity_id == self.selected_entity_id:
                cur = i
                break
        if cur < 0:
            self.select_entity(rows[0].entity_id)
            return True
        var row = rows[cur]
        if up and cur > 0:
            self.select_entity(rows[cur - 1].entity_id)
        elif down and cur + 1 < len(rows):
            self.select_entity(rows[cur + 1].entity_id)
        elif left:
            if row.has_children and row.expanded:
                self.set_hierarchy_expanded(row.entity_id, False)
            elif row.parent_id >= 0:
                self.select_entity(row.parent_id)
        elif right and row.has_children:
            if not row.expanded:
                self.set_hierarchy_expanded(row.entity_id, True)
            elif cur + 1 < len(rows):
                self.select_entity(rows[cur + 1].entity_id)
        return True

    def hierarchy_visible_rows(self, ignore_collapse: Bool = False, include_collapsed: Bool = False) -> List[HierarchyRow]:
        """Outliner rows in DFS order. `ignore_collapse` (alias `include_collapsed`) also emits the
        children of collapsed parents (used by search)."""
        var out = List[HierarchyRow]()
        var all_branches = ignore_collapse or include_collapsed
        var n = len(self.app.world.entities)
        if n == 0:
            return out^
        var visited = List[Bool](length=n, fill=False)
        for i in range(n):
            if self.app.world.entities[i].alive and self.parent_of(i) < 0:
                self._collect_hierarchy_dfs(i, -1, 0, out, visited, all_branches)
        # Fallback for any orphan whose parent died externally (never emit children of collapsed live parents)
        for i in range(n):
            if self.app.world.entities[i].alive and not visited[i] and self.parent_of(i) < 0:
                self._collect_hierarchy_dfs(i, -1, 0, out, visited, all_branches)
        return out^

    def hierarchy_rows_for_query(self, query: String) -> List[HierarchyRow]:
        """Outliner rows for a search: every entity whose name matches, including children of collapsed
        parents (a search that skips collapsed branches hides exactly what the user is looking for)."""
        var q = Self._ascii_lower(String(query.strip()))
        if q.byte_length() == 0:
            return self.hierarchy_visible_rows()
        var all_rows = self.hierarchy_visible_rows(ignore_collapse=True)
        var out = List[HierarchyRow]()
        for i in range(len(all_rows)):
            var eid = all_rows[i].entity_id
            if eid < len(self.entities) and ascii_contains_ci(self.entities[eid].name, q):
                out.append(all_rows[i])
        return out^

    def set_entity_locked(mut self, entity_id: Int, locked: Bool) -> Bool:
        """Locks an entity against viewport picking, marquee and gizmo moves. Stored on the entity's
        metadata component, so it is saved with the scene and follows the entity (never a reused slot)."""
        var e = self.resolve_entity(entity_id)
        if not e.valid():
            return False
        var m = self.app.world.get_ptr_mut[StudioEntityMetaComponent](e)
        if not m:
            return False
        m.value()[unsafe_offset=0].locked = locked
        if entity_id < len(self.entities):
            self.entities[entity_id].locked = locked
        self.bump_scene_version()
        self.mark_dirty(True)
        return True

    def is_entity_locked(self, entity_id: Int) -> Bool:
        return entity_id >= 0 and entity_id < len(self.entities) and self.is_alive_id(entity_id) and self.entities[entity_id].locked

    def apply_viewport_click_pick(mut self, hit: Bool, entity_id: Int, additive: Bool) -> Bool:
        """Viewport click result: select the hit entity; a hit on a locked entity is ignored (the
        selection is left as it is); a miss clears the selection unless the click is additive."""
        if hit and self.is_alive_id(entity_id):
            if self.is_entity_locked(entity_id):
                return False
            self.select_entity(entity_id, multi_select=additive)
            return True
        if not additive:
            self.clear_selection()
        return False

    def hierarchy_display_order(self) -> List[Int]:
        var rows = self.hierarchy_visible_rows()
        var order = List[Int](capacity=len(rows))
        for i in range(len(rows)):
            order.append(rows[i].entity_id)
        return order^

    def select_entity(
        mut self,
        entity_id: Int,
        multi_select: Bool = False,
        range_select: Bool = False,
        visible_order: List[Int] = List[Int](),
        add_only: Bool = False,
    ):
        """`multi_select` toggles `entity_id` in the selection (Ctrl+click); with `add_only` it only
        ever adds (Shift+click / Shift+marquee) and makes an already-selected entity the primary."""
        self._normalize_selection_from_primary()
        if not self.is_alive_id(entity_id):
            if (not multi_select) and (not range_select):
                self.clear_selection()
            return

        if range_select:
            var order = visible_order.copy() if len(visible_order) > 0 else self.hierarchy_display_order()
            var anchor = self.selection_anchor_id if self.is_alive_id(self.selection_anchor_id) else self.selected_entity_id
            if not self.is_alive_id(anchor):
                anchor = entity_id
            var ia = -1
            var ib = -1
            for i in range(len(order)):
                if order[i] == anchor:
                    ia = i
                if order[i] == entity_id:
                    ib = i
            if ia >= 0 and ib >= 0:
                var lo = min(ia, ib)
                var hi = max(ia, ib)
                if not multi_select:
                    self.selected_entity_ids.clear()
                    self.selected_entity_id = -1
                for k in range(lo, hi + 1):
                    var cand = order[k]
                    if self.is_alive_id(cand) and not self.is_selected(cand):
                        self.selected_entity_ids.append(cand)
                self.selected_entity_id = entity_id
                self.selection_anchor_id = anchor
                return

        if multi_select:
            var found_idx = -1
            for i in range(len(self.selected_entity_ids)):
                if self.selected_entity_ids[i] == entity_id:
                    found_idx = i
                    break
            if found_idx >= 0 and add_only:
                self.selected_entity_id = entity_id
                self.selection_anchor_id = entity_id
            elif found_idx >= 0:
                var next_list = List[Int](capacity=max(0, len(self.selected_entity_ids) - 1))
                for i in range(len(self.selected_entity_ids)):
                    if i != found_idx:
                        next_list.append(self.selected_entity_ids[i])
                self.selected_entity_ids = next_list^
                if self.selected_entity_id == entity_id:
                    self.selected_entity_id = (
                        self.selected_entity_ids[len(self.selected_entity_ids) - 1]
                        if len(self.selected_entity_ids) > 0
                        else -1
                    )
                if self.selection_anchor_id == entity_id:
                    self.selection_anchor_id = self.selected_entity_id
            else:
                self.selected_entity_ids.append(entity_id)
                self.selected_entity_id = entity_id
                self.selection_anchor_id = entity_id
            return

        self.selected_entity_ids.clear()
        self.selected_entity_ids.append(entity_id)
        self.selected_entity_id = entity_id
        self.selection_anchor_id = entity_id

    def _top_level_selected_ids(self) -> List[Int]:
        """Filters selection to exclude any entity whose ancestor is also selected (avoids double-transform)."""
        var ids = List[Int]()
        if len(self.selected_entity_ids) > 0:
            for i in range(len(self.selected_entity_ids)):
                if self.is_alive_id(self.selected_entity_ids[i]):
                    ids.append(self.selected_entity_ids[i])
        elif self.is_alive_id(self.selected_entity_id):
            ids.append(self.selected_entity_id)

        var top = List[Int](capacity=len(ids))
        for i in range(len(ids)):
            var eid = ids[i]
            var has_sel_anc = False
            var cur = self.parent_of(eid)
            var hops = 0
            while cur >= 0 and hops < 64:
                var found_anc = False
                for j in range(len(ids)):
                    if ids[j] == cur:
                        found_anc = True
                        break
                if found_anc:
                    has_sel_anc = True
                    break
                cur = self.parent_of(cur)
                hops += 1
            if not has_sel_anc:
                top.append(eid)
        return top^

    def selection_gizmo_pivot(self) -> Tuple[Bool, Vec3]:
        """Gizmo pivot: the centre of the selection's bounding box (not the mean of positions, which a
        cluster of objects on one side pulls off-centre), or the primary entity with `PIVOT_ACTIVE`."""
        var ents = self.selected_entities()
        if len(ents) == 0:
            return (False, Vec3())
        if self.pivot_mode == PIVOT_ACTIVE and self.is_alive_id(self.selected_entity_id):
            var pe = self.resolve_entity(self.selected_entity_id)
            var pgt = self.app.world.get_ptr[GlobalTransform](pe)
            if pgt:
                return (True, pgt.value()[unsafe_offset=0].translation)
        var lo = Vec3(Float32(1.0e30), Float32(1.0e30), Float32(1.0e30))
        var hi = Vec3(Float32(-1.0e30), Float32(-1.0e30), Float32(-1.0e30))
        var cnt = 0
        for i in range(len(ents)):
            var p = Vec3()
            var gt_opt = self.app.world.get_ptr[GlobalTransform](ents[i])
            if gt_opt:
                p = gt_opt.value()[unsafe_offset=0].translation
            else:
                var lt_opt = self.app.world.get_ptr[LocalTransform](ents[i])
                if not lt_opt:
                    continue
                p = lt_opt.value()[unsafe_offset=0].translation
            lo = Vec3(min(lo.x, p.x), min(lo.y, p.y), min(lo.z, p.z))
            hi = Vec3(max(hi.x, p.x), max(hi.y, p.y), max(hi.z, p.z))
            cnt += 1
        if cnt == 0:
            return (False, Vec3())
        return (True, (lo + hi) * Float32(0.5))

    def toggle_pivot_mode(mut self):
        self.pivot_mode = PIVOT_ACTIVE if self.pivot_mode == PIVOT_BOUNDS_CENTER else PIVOT_BOUNDS_CENTER
        self.push_toast("Pivot: Active Entity" if self.pivot_mode == PIVOT_ACTIVE else "Pivot: Bounds Centre", 0, 1.8)

    # ---- Editor UX Helpers (Dirty, Toasts, Space, Clipboard, NavBake, Spawn) ----

    def _top_tx_id(self) -> UInt64:
        return self.undo_stack[len(self.undo_stack) - 1].tx_id if len(self.undo_stack) > 0 else UInt64(0)

    def _refresh_dirty_from_history(mut self):
        """After undo / redo the scene is clean exactly when history is back at the last save or load
        (undoing your edits back to the saved state no longer leaves a bogus unsaved-changes mark)."""
        var clean = self._top_tx_id() == self._saved_tx_id
        var keep_saved = self._saved_tx_id
        self.mark_dirty(not clean)
        self._saved_tx_id = keep_saved

    def mark_dirty(mut self, dirty_val: Bool = True):
        self.dirty = dirty_val
        self._autosave_pending = dirty_val
        if not dirty_val:
            self._saved_tx_id = self._top_tx_id()
            self._autosave_accum_sec = Float32(0.0)
        var base_title = "FLINT STUDIO v5 — AAA VISUAL EDITOR"
        var full_title = base_title + " *" if dirty_val else base_title
        self.app.config.title = full_title
        var win_res = self.app.resources.get_ptr_mut[WindowStateResource]()
        if win_res:
            win_res.value()[unsafe_offset=0].title = full_title
            for wi in range(len(win_res.value()[unsafe_offset=0].windows)):
                win_res.value()[unsafe_offset=0].windows[wi].set_title(full_title)

    def push_toast(mut self, message: String, severity: Int = 0, ttl_sec: Float32 = 3.0):
        var tag = String("[error] ") if severity == 2 else (String("[warn] ") if severity == 1 else String(""))
        self.console_log.append(tag + message)
        while len(self.console_log) > STUDIO_CONSOLE_CAP:
            _ = self.console_log.pop(0)
        self.toasts.append(StudioToast(message, severity, ttl_sec))
        while len(self.toasts) > 5:
            _ = self.toasts.pop(0)
        var sev_v2 = TOAST_ERROR if severity == 2 else (TOAST_WARN if severity == 1 else TOAST_INFO)
        _ = self.toast_mgr.push(sev_v2, message, "", ttl_sec=ttl_sec)

    def tick_toasts(mut self, dt: Float32):
        var i = len(self.toasts) - 1
        while i >= 0:
            self.toasts[i].ttl_sec -= dt
            if self.toasts[i].ttl_sec <= Float32(0.0):
                _ = self.toasts.pop(i)
            i -= 1
        var safe_dt = Float32(0.0) if (not isfinite(dt) or dt < Float32(0.0)) else dt
        self.toast_mgr.tick(safe_dt)
        self.key_chord_hud.tick(safe_dt)

    # ---- Studio v2 Theme, Animation Mode, Workspaces, Command Palette & Agent Studio ----

    def set_studio_theme(mut self, theme_id: Int):
        var tid = theme_id % 4
        if tid < 0:
            tid += 4
        self.studio_theme_idx = tid
        self.studio_theme = StudioTheme.by_id(tid)
        self.ui_ctx.set_studio_theme(self.studio_theme.copy())

    def set_anim_mode(mut self, mode: Int):
        self.anim_mode = mode
        self.ui_ctx.set_anim_mode(mode)
        self.agent_panel.anim_mode = mode
        if mode == UI_ANIM_INSTANT:
            self.ui_time_sec = Float32(0.0)

    def apply_workspace_preset(
        mut self,
        preset_id: Int,
        screen_w: Float32 = 0.0,
        screen_h: Float32 = 0.0,
    ) -> Bool:
        var sw = screen_w if screen_w > Float32(100.0) else self._last_screen_w
        var sh = screen_h if screen_h > Float32(100.0) else self._last_screen_h
        var dock_r = RectF(Float32(0.0), STUDIO_HEADER_BAR_H, sw, max(Float32(64.0), sh - STUDIO_HEADER_BAR_H - STUDIO_STATUS_BAR_H))
        var ok = self.workspace_mgr.apply_preset(preset_id, self.dock, dock_r)
        if ok:
            self.ui_ctx.cached_rects.clear()
            self.ui_ctx.cached_scroll_rects.clear()
            self.ui_ctx.cached_scroll_root_w.clear()
            self.ui_ctx.cached_rect_epochs.clear()
        return ok

    def wants_keyboard(self) -> Bool:
        return (
            self.confirm_modal_open
            or self.ui_ctx.modal_depth > 0
            or self.ui_ctx.had_modal_prev_frame
            or self.command_palette.is_open
            or self.agent_panel.wants_keyboard()
            or self.code_drawer.has_keyboard_focus
            or self.ui_ctx.wants_keyboard()
            or self.menu.bar.group >= 0
        )

    def wants_mouse(self) -> Bool:
        return (
            self.confirm_modal_open
            or self.ui_ctx.modal_depth > 0
            or self.ui_ctx.had_modal_prev_frame
            or self.command_palette.is_open
            or self.ui_ctx.wants_mouse()
            or self.menu.bar.group >= 0
            or (self.pie.mode != PIE_STOPPED and self.pie_tweaks.dragging >= 0)
        )

    def wants_mouse_at(self, mx: Float32, my: Float32) -> Bool:
        if self.wants_mouse():
            return True
        var s = self.effective_ui_scale()
        var lmx = mx / s
        var lmy = my / s
        if self.header_bar.contains_point(lmx, lmy):
            return True
        if self.viewport_hud.contains_point(lmx, lmy):
            return True
        if self.pie.mode != PIE_STOPPED and self.pie_tweaks.visible:
            if self.pie_tweaks.dragging >= 0 or self.pie_tweaks.contains(Int(lmx), Int(lmy)):
                return True
        for i in range(len(self._last_theatre_hits)):
            if self._last_theatre_hits[i].contains(lmx, lmy):
                return True
        return False

    def _classify_entity_kind(self, entity_id: Int) -> Int:
        var e = self.resolve_entity(entity_id)
        if not e.valid():
            return ENTITY_KIND_EMPTY
        if self.app.world.has[SpotLightComponent](e):
            return ENTITY_KIND_LIGHT_SPOT
        if self.app.world.has[PointLightComponent](e):
            return ENTITY_KIND_LIGHT_POINT
        if self.app.world.has[CameraComponent](e):
            return ENTITY_KIND_CAMERA
        if self.app.world.has[AudioEmitterComponent](e):
            return ENTITY_KIND_AUDIO
        if self.app.world.has[PrefabInstanceComponent](e):
            return ENTITY_KIND_PREFAB
        var low = FlintStudioState._ascii_lower(
            self.entities[entity_id].name if entity_id < len(self.entities) else String("")
        )
        if low.find("foliage") >= 0 or low.find("canopy") >= 0 or low.find("tree") >= 0:
            return ENTITY_KIND_FOLIAGE
        if self.app.world.has[MeshRendererComponent](e):
            return ENTITY_KIND_MESH
        if self.app.world.has[ColliderComponent](e):
            return ENTITY_KIND_COLLIDER
        return ENTITY_KIND_EMPTY

    def _aggregate_agent_status(self) -> Int:
        if self.agent_bus.pending_approval_count() > 0:
            return AGENT_STATE_WAITING_APPROVAL
        var best = AGENT_STATE_IDLE
        for i in range(len(self.agent_bus.sessions)):
            var st = self.agent_bus.sessions[i].status
            if st == AGENT_STATUS_WAITING_APPROVAL:
                return AGENT_STATE_WAITING_APPROVAL
            if st == AGENT_STATUS_ERROR:
                best = AGENT_STATE_ERROR
            elif st == AGENT_STATUS_EDITING_SCENE:
                if best == AGENT_STATE_IDLE or best == AGENT_STATE_THINKING:
                    best = AGENT_STATE_EDITING_SCENE
            elif st == AGENT_STATUS_WRITING_CODE or st == AGENT_STATUS_BUILDING:
                if best == AGENT_STATE_IDLE or best == AGENT_STATE_THINKING:
                    best = AGENT_STATE_WRITING_CODE
            elif st == AGENT_STATUS_TESTING_PIE:
                if best == AGENT_STATE_IDLE or best == AGENT_STATE_THINKING:
                    best = AGENT_STATE_TESTING_PIE
            elif st == AGENT_STATUS_THINKING or st == AGENT_STATUS_PLANNING:
                if best == AGENT_STATE_IDLE:
                    best = AGENT_STATE_THINKING
        return best

    def _hero_entity_id_and_pos(self) -> Tuple[Int, Vec3, Vec3]:
        var eid = self.selected_entity_id
        if not self.is_alive_id(eid):
            for i in range(len(self.entities)):
                if self.entities[i].alive and self.entities[i].name == "SubD_MaterialOrb":
                    eid = i
                    break
        if not self.is_alive_id(eid):
            for i in range(len(self.entities)):
                if self.entities[i].alive:
                    eid = i
                    break
        if eid >= 0 and self.is_alive_id(eid):
            var p = self.entities[eid].translation
            return (eid, p, p + Vec3(Float32(-1.35), Float32(0.85), Float32(-1.15)))
        return (0, Vec3(0.0, 0.92, 0.0), Vec3(-1.35, 1.77, -1.15))

    def refresh_command_palette(mut self):
        var ent_names = List[String]()
        var ent_ids = List[Int]()
        for i in range(len(self.entities)):
            if self.entities[i].alive:
                ent_names.append(self.entities[i].name)
                ent_ids.append(i)
        var has_proj = self.menu.has_project or (
            self.project_root.byte_length() > 0 and file_size(self.project_root + "/flint.toml") >= 0
        )
        populate_studio_palette(
            self.command_palette,
            ent_names,
            ent_ids,
            self.asset_browser_entries,
            pie_active=self.pie.mode != PIE_STOPPED,
            can_undo=len(self.undo_stack) > 0,
            can_redo=len(self.redo_stack) > 0,
            has_selection=self.selected_count() > 0,
            has_project=has_proj,
            gizmo_local=self.gizmo_local_space,
            snap_enabled=self.snap_enabled,
            show_navmesh=self.show_navmesh_overlay,
            show_colliders=self.show_collider_overlay,
            follow_agent_cam=self.agent_bus.follow_agent_camera,
            show_agent_overlays=self.agent_bus.theatre_overlays_enabled,
        )

    def open_command_palette(mut self, mode: Int = PALETTE_ALL, initial_query: String = ""):
        self.pie_tweaks.dragging = -1
        self.pie_tweaks.hot_row = -1
        self.pie_tweaks.hot_button = -1
        self.refresh_command_palette()
        # `open()` defaults would reset the PIE gate set by `refresh_command_palette` and pin the
        # frecency clock to 0 (no decay), so pass both explicitly.
        self.command_palette.open(
            mode, initial_query, pie_active=self.pie.mode != PIE_STOPPED, now_sec=unix_time_sec()
        )

    def _snap_camera_direction(mut self, view_fwd: Vec3):
        var fwd = view_fwd.normalized()
        var dist = max(Float32(2.0), self.camera_rig.spring_arm.target_length)
        var tgt = self.cam_target
        var eye = tgt - fwd * dist
        self.look_at(eye, tgt)

    def execute_palette_action(mut self, res: PaletteActionResult) -> Bool:
        if not res.executed:
            return False
        # `accept_index` just recorded this use; persist it so frecency survives a crash or kill.
        if res.frecency_key.byte_length() > 0:
            _ = self.command_palette.frecency.save_file(_studio_palette_frecency_path())
        if res.kind == PALETTE_ITEM_ENTITY:
            if self.is_alive_id(res.action_id):
                self.select_entity(res.action_id)
                if res.secondary:
                    self.frame_selection()
                return True
            return False
        if res.kind == PALETTE_ITEM_ASSET:
            if res.action_id >= 0 and res.action_id < len(self.asset_browser_entries):
                var entry_name = self.asset_browser_entries[res.action_id]
                var e_low = FlintStudioState._ascii_lower(entry_name)
                if e_low.endswith(".mojo") or e_low.endswith(".toml") or e_low.endswith(".json"):
                    var disk_p = self._resolve_asset_disk_path(entry_name)
                    _ = self.code_drawer.open_file(disk_p)
                    _ = WorkspacePresetManager.ensure_panel_visible(self.dock, PANEL_CODE_DRAWER)
                    return True
                var tgt = self.selected_entity_id if (e_low.endswith(".flmat") or e_low.endswith(".flrig") or e_low.endswith(".flanim")) else -1
                return self.activate_asset_entry(entry_name, target_entity_id=tgt, from_drop=False) >= 0
            return False
        return self.execute_palette_command(res.action_id)

    def execute_palette_command(mut self, cmd_id: Int, entity_id: Int = -1) -> Bool:
        var in_play = self.pie.mode != PIE_STOPPED

        if cmd_id == PAL_CMD_OPEN_PALETTE:
            self.open_command_palette(PALETTE_ALL)
            return True
        if cmd_id == PAL_CMD_OPEN_QUICK_SPAWN:
            self.open_command_palette(PALETTE_SPAWN)
            return True
        if cmd_id == PAL_CMD_SAVE_SCENE and not in_play:
            return self.save_scene_file()  # `save_scene_file` shows its own success / failure toast
        if cmd_id == PAL_CMD_LOAD_SCENE and not in_play:
            self.open_file_modal(False)  # "Open Scene..." (Ctrl+O); "Revert Scene to Saved" reloads
            return True
        if cmd_id == PAL_CMD_NEW_SCENE and not in_play:
            return self.new_scene(force=False)
        if cmd_id == PAL_CMD_RELOAD_SCENE and not in_play:
            return self.request_load_scene()
        if cmd_id == PAL_CMD_RECOVER_AUTOSAVE and not in_play:
            return self.recover_autosave()
        if cmd_id == PAL_CMD_UNDO and not in_play:
            return self.undo()
        if cmd_id == PAL_CMD_REDO and not in_play:
            return self.redo()
        if cmd_id == PAL_CMD_DUPLICATE and not in_play:
            if len(self.selected_entity_ids) > 1:
                return len(self.duplicate_selected(record_undo=True)) > 0
            if self.selected_entity_id >= 0:
                return self.duplicate_entity(self.selected_entity_id, record_undo=True) >= 0
            return False
        if cmd_id == PAL_CMD_DELETE and not in_play:
            if len(self.selected_entity_ids) > 1:
                return self.despawn_selected(record_undo=True) > 0
            if self.selected_entity_id >= 0:
                return self.despawn_entity(self.selected_entity_id, record_undo=True)
            return False
        if cmd_id == PAL_CMD_RENAME:
            return self.begin_rename_selected()
        if cmd_id == PAL_CMD_COPY:
            return self.copy_selected() > 0
        if cmd_id == PAL_CMD_PASTE and not in_play:
            return len(self.paste_clipboard(record_undo=True)) > 0
        if cmd_id == PAL_CMD_SELECT_ALL:
            self.select_all_entities()
            return True
        if cmd_id == PAL_CMD_CLEAR_SELECTION:
            self.selected_entity_ids.clear()
            self.selected_entity_id = -1
            self.selection_anchor_id = -1
            return True
        if cmd_id == PAL_CMD_UNPARENT and not in_play:
            return self.reparent_selected_to(-1, preserve_world_transform=True, record_undo=True) > 0
        if cmd_id == PAL_CMD_PARENT_TO_PRIMARY and not in_play:
            if self.selected_count() >= 2 and self.selected_entity_id >= 0:
                return self.reparent_selected_to(self.selected_entity_id, preserve_world_transform=True, record_undo=True) > 0
            return False

        if cmd_id == PAL_CMD_TOOL_SELECT:
            self.gizmo_mode = GIZMO_MODE_SELECT
            self.active_gizmo_handle = GIZMO_AXIS_NONE
            return True
        if cmd_id == PAL_CMD_TOOL_MOVE:
            self.gizmo_mode = GIZMO_MODE_TRANSLATE
            return True
        if cmd_id == PAL_CMD_TOOL_ROTATE:
            self.gizmo_mode = GIZMO_MODE_ROTATE
            return True
        if cmd_id == PAL_CMD_TOOL_SCALE:
            self.gizmo_mode = GIZMO_MODE_SCALE
            return True
        if cmd_id == PAL_CMD_TOGGLE_GIZMO_SPACE:
            self.toggle_gizmo_space()
            return True
        if cmd_id == PAL_CMD_TOGGLE_SNAP:
            self.snap_enabled = not self.snap_enabled
            return True
        if cmd_id == PAL_CMD_FRAME_SELECTION:
            self.frame_selection()
            return True
        if cmd_id == PAL_CMD_RESET_TRANSFORM and not in_play:
            var eid = entity_id if self.is_alive_id(entity_id) else self.selected_entity_id
            if self.is_alive_id(eid):
                var cur = self.entities[eid].copy()
                cur.translation = Vec3(0.0, 0.0, 0.0)
                cur.rotation = Quat.identity()
                cur.scale = Vec3(1.0, 1.0, 1.0)
                return self.commit_node_edit(eid, cur^, "Reset Transform")
            return False

        if cmd_id == PAL_CMD_PIE_PLAY:
            return self.pie_play()
        if cmd_id == PAL_CMD_PIE_PAUSE:
            if self.pie.mode == PIE_PAUSED:
                return self.pie_play()
            return self.pie_pause()
        if cmd_id == PAL_CMD_PIE_STEP:
            return self.pie_step(1, Float32(1.0 / 60.0)) > 0
        if cmd_id == PAL_CMD_PIE_STOP:
            try:
                return self.pie_stop()
            except:
                self._abort_pie_session()
                return True
        if cmd_id == PAL_CMD_PIE_EJECT_CAMERA:
            self.pie_camera_ejected = not self.pie_camera_ejected
            var rps_e = self.app.resources.get_ptr_mut[RenderPluginStateResource]()
            if rps_e:
                rps_e.value()[unsafe_offset=0].editor_camera_override = self.pie_camera_ejected
            return True
        if cmd_id == PAL_CMD_PIE_TWEAKS and in_play:
            self.pie_tweaks.visible = not self.pie_tweaks.visible
            self.pie_tweaks.dragging = -1
            self.pie_tweaks.hot_row = -1
            self.pie_tweaks.hot_button = -1
            return True

        if cmd_id == PAL_CMD_WORKSPACE_EDIT:
            return self.apply_workspace_preset(WORKSPACE_EDIT)
        if cmd_id == PAL_CMD_WORKSPACE_AGENT_STUDIO:
            return self.apply_workspace_preset(WORKSPACE_AGENT_STUDIO)
        if cmd_id == PAL_CMD_WORKSPACE_CODE_SCENE:
            return self.apply_workspace_preset(WORKSPACE_CODE_SCENE)
        if cmd_id == PAL_CMD_WORKSPACE_LOOKDEV:
            return self.apply_workspace_preset(WORKSPACE_LOOKDEV)
        if cmd_id == PAL_CMD_WORKSPACE_PLAY:
            return self.apply_workspace_preset(WORKSPACE_PLAY)

        if cmd_id == PAL_CMD_THEME_OBSIDIAN:
            self.set_studio_theme(THEME_FLINT_OBSIDIAN)
            return True
        if cmd_id == PAL_CMD_THEME_MIDNIGHT:
            self.set_studio_theme(THEME_MIDNIGHT_STUDIO)
            return True
        if cmd_id == PAL_CMD_THEME_OKABE_ITO:
            self.set_studio_theme(THEME_OKABE_ITO)
            return True
        if cmd_id == PAL_CMD_THEME_PAPER_LIGHT:
            self.set_studio_theme(THEME_PAPER_LIGHT)
            return True
        if cmd_id == PAL_CMD_THEME_CYCLE:
            self.set_studio_theme((self.studio_theme_idx + 1) % 4)
            return True

        if cmd_id == PAL_CMD_TOGGLE_CODE_DRAWER:
            _ = self.toggle_dock_panel(PANEL_CODE_DRAWER)
            return True
        if cmd_id == PAL_CMD_OPEN_SOURCE_EDITOR:
            _ = WorkspacePresetManager.ensure_panel_visible(self.dock, PANEL_CODE_DRAWER)
            _ = self.source_editor.start_docked_shell(80, 18)
            return True
        if cmd_id == PAL_CMD_BUILD_HOT_RELOAD:
            return self.start_code_build()
        if cmd_id == PAL_CMD_SHOW_DIAGNOSTICS:
            self.code_drawer.problems_open = True
            _ = WorkspacePresetManager.ensure_panel_visible(self.dock, PANEL_CODE_DRAWER)
            return True
        if cmd_id == PAL_CMD_BAKE_NAVMESH and not in_play:
            var pc = self.bake_navmesh()
            self.push_toast("NavMesh baked (" + String(pc) + " polys)", 0, 2.5)
            return pc > 0
        if cmd_id == PAL_CMD_PACKAGE_PROJECT and not in_play:
            var pr = self.package_project()
            self.push_toast(pr[1], 0 if pr[0] else 2, 3.2)
            return pr[0]
        if cmd_id == PAL_CMD_PACKAGE_PROFILES and not in_play:
            return self.package_project_with_profiles()
        if cmd_id == PAL_CMD_TOGGLE_NAVMESH_OVERLAY:
            self.show_navmesh_overlay = not self.show_navmesh_overlay
            var nav_res = self.app.resources.get_ptr_mut[NavPluginStateResource]()
            if nav_res:
                nav_res.value()[unsafe_offset=0].draw_debug = self.show_navmesh_overlay
            return True
        if cmd_id == PAL_CMD_TOGGLE_COLLIDER_OVERLAY:
            self.show_collider_overlay = not self.show_collider_overlay
            return True
        if cmd_id == PAL_CMD_TOGGLE_GRID_OVERLAY:
            self.show_grid_overlay = not self.show_grid_overlay
            return True
        if cmd_id == PAL_CMD_TOGGLE_ORTHO_CAMERA:
            self.toggle_ortho_camera()
            return True
        if cmd_id == PAL_CMD_TOGGLE_PERF_SPARKLINE:
            self.viewport_hud.perf_expanded = not self.viewport_hud.perf_expanded
            return True
        if cmd_id == PAL_CMD_RESET_CAMERA:
            self.look_at(Vec3(-5.6, 3.75, -7.4), Vec3(0.15, 0.95, 1.1))
            return True
        if cmd_id == PAL_CMD_SNAP_VIEW_FRONT:
            self._snap_camera_direction(Vec3(0.0, 0.0, 1.0))
            return True
        if cmd_id == PAL_CMD_SNAP_VIEW_RIGHT:
            self._snap_camera_direction(Vec3(-1.0, 0.0, 0.0))
            return True
        if cmd_id == PAL_CMD_SNAP_VIEW_TOP:
            self._snap_camera_direction(Vec3(0.0, -0.999, 0.01))
            return True
        if cmd_id == PAL_CMD_RESCAN_ASSETS:
            _ = self.scan_asset_browser()
            return True

        if not in_play:
            if cmd_id == PAL_CMD_SPAWN_EMPTY:
                return self.spawn_card_entity(0) >= 0
            if cmd_id == PAL_CMD_SPAWN_CUBE:
                return self.spawn_card_entity(SPAWN_CARD_CUBE) >= 0
            if cmd_id == PAL_CMD_SPAWN_SPHERE:
                return self.spawn_card_entity(SPAWN_CARD_SPHERE) >= 0
            if cmd_id == PAL_CMD_SPAWN_PLANE:
                return self.spawn_card_entity(SPAWN_CARD_PLANE) >= 0
            if cmd_id == PAL_CMD_SPAWN_POINT_LIGHT:
                return self.spawn_card_entity(SPAWN_CARD_POINT_LIGHT) >= 0
            if cmd_id == PAL_CMD_SPAWN_SUN_LIGHT:
                return self.spawn_card_entity(SPAWN_CARD_SUN) >= 0
            if cmd_id == PAL_CMD_SPAWN_SPOT_LIGHT:
                return self.spawn_card_entity(3) >= 0
            if cmd_id == PAL_CMD_SPAWN_CAMERA:
                return self.spawn_card_entity(4) >= 0
            if cmd_id == PAL_CMD_SPAWN_AUDIO:
                return self.spawn_card_entity(5) >= 0
            if cmd_id == PAL_CMD_SPAWN_PHYSICS_BOX:
                return self.spawn_entity("PhysBox_" + String(self.live_entity_count() + 1), position=Vec3(0.0, 2.0, 0.0), collider_kind=COLLIDER_BOX, mass=5.0) >= 0
            if cmd_id == PAL_CMD_SPAWN_TRIGGER:
                var tid = self.spawn_entity("Trigger_" + String(self.live_entity_count() + 1), position=Vec3(0.0, 1.0, 0.0), collider_kind=COLLIDER_BOX, mass=0.0, mesh_id=-1)
                if tid >= 0:
                    var te = self.resolve_entity(tid)
                    var c_opt = self.app.world.get_ptr_mut[ColliderComponent](te)
                    if c_opt:
                        c_opt.value()[unsafe_offset=0].is_trigger = True
                    self._sync_compat_view()
                return tid >= 0
            if cmd_id == PAL_CMD_SPAWN_PREFAB:
                return self.spawn_prefab_from_palette()

        if cmd_id == PAL_CMD_AGENT_SCENE_BUILDER:
            _ = self.apply_workspace_preset(WORKSPACE_AGENT_STUDIO)
            var a = AgentPanelAction(PANEL_ACT_SELECT_OR_SPAWN_ROLE)
            a.role = ROLE_SCENE_BUILDER
            self.apply_agent_panel_action(a)
            return True
        if cmd_id == PAL_CMD_AGENT_GAMEPLAY_CODER:
            _ = self.apply_workspace_preset(WORKSPACE_AGENT_STUDIO)
            var a = AgentPanelAction(PANEL_ACT_SELECT_OR_SPAWN_ROLE)
            a.role = ROLE_GAMEPLAY_CODER
            self.apply_agent_panel_action(a)
            return True
        if cmd_id == PAL_CMD_AGENT_LOOKDEV_ARTIST:
            _ = self.apply_workspace_preset(WORKSPACE_AGENT_STUDIO)
            var a = AgentPanelAction(PANEL_ACT_SELECT_OR_SPAWN_ROLE)
            a.role = ROLE_LOOKDEV_ARTIST
            self.apply_agent_panel_action(a)
            return True
        if cmd_id == PAL_CMD_AGENT_QA_PLAYTESTER:
            _ = self.apply_workspace_preset(WORKSPACE_AGENT_STUDIO)
            var a = AgentPanelAction(PANEL_ACT_SELECT_OR_SPAWN_ROLE)
            a.role = ROLE_QA_PLAYTESTER
            self.apply_agent_panel_action(a)
            return True
        if cmd_id == PAL_CMD_AGENT_TOGGLE_PANEL:
            if self.workspace_mgr.active_preset == WORKSPACE_AGENT_STUDIO:
                _ = self.apply_workspace_preset(WORKSPACE_EDIT)
            else:
                _ = self.toggle_dock_panel(PANEL_AGENTS)
            return True
        if cmd_id == PAL_CMD_AGENT_TOGGLE_FOLLOW_CAM:
            self.agent_bus.follow_agent_camera = not self.agent_bus.follow_agent_camera
            if self.agent_bus.follow_agent_camera:
                self.agent_bus.resume_follow_camera()
            return True
        if cmd_id == PAL_CMD_AGENT_TOGGLE_THEATRE_3D:
            self.agent_bus.theatre_overlays_enabled = not self.agent_bus.theatre_overlays_enabled
            return True
        if cmd_id == PAL_CMD_AGENT_WATCH_DEMO:
            _ = self.apply_workspace_preset(WORKSPACE_AGENT_STUDIO)
            var hero = self._hero_entity_id_and_pos()
            self.agent_runtime.start_scripted_demo(
                self.agent_bus,
                self.code_drawer,
                self.toast_mgr,
                hero[0],
                hero[1],
                hero[2],
            )
            return True
        if cmd_id == PAL_CMD_AGENT_APPROVE_STEP:
            if len(self.agent_bus.pending_approvals) > 0:
                var a = AgentPanelAction(PANEL_ACT_APPROVE)
                a.approval_id = self.agent_bus.pending_approvals[0].approval_id
                self.apply_agent_panel_action(a)
                return True
            return False
        if cmd_id == PAL_CMD_AGENT_REJECT_STEP:
            if len(self.agent_bus.pending_approvals) > 0:
                var a = AgentPanelAction(PANEL_ACT_REJECT)
                a.approval_id = self.agent_bus.pending_approvals[0].approval_id
                self.apply_agent_panel_action(a)
                return True
            return False
        if cmd_id == PAL_CMD_AGENT_PAUSE_RESUME:
            var si = self.agent_bus.find_session_index(self.agent_bus.selected_agent_id)
            if si >= 0:
                self.agent_bus.set_session_paused(self.agent_bus.selected_agent_id, not self.agent_bus.sessions[si].paused)
                return True
            return False
        if cmd_id == PAL_CMD_AGENT_REVERT_LAST_STEP:
            var si = self.agent_bus.find_session_index(self.agent_bus.selected_agent_id)
            if si >= 0 and len(self.agent_bus.sessions[si].steps) > 0:
                var last_st = self.agent_bus.sessions[si].steps[len(self.agent_bus.sessions[si].steps) - 1].step_id
                var a = AgentPanelAction(PANEL_ACT_REVERT_STEP)
                a.agent_id = self.agent_bus.selected_agent_id
                a.step_id = last_st
                self.apply_agent_panel_action(a)
                return True
            return False
        if cmd_id == PAL_CMD_AGENT_EXIT_TIME_TRAVEL:
            var a = AgentPanelAction(PANEL_ACT_TIME_TRAVEL_EXIT)
            self.apply_agent_panel_action(a)
            return True
        if cmd_id == PAL_CMD_MOCAP_OPEN:
            return self.open_dock_panel(PANEL_MOCAP)
        if cmd_id == PAL_CMD_MOCAP_LOAD_DEMO:
            self.ensure_mocap_initialized()
            self.mocap.load_demo_take()
            _ = self.open_dock_panel(PANEL_MOCAP)
            self.push_toast("Loaded 90f SOMA-77 RGBMocap demo take", 0, 2.5)
            return True
        if cmd_id == PAL_CMD_MOCAP_EXPORT_BVH:
            return self._export_mocap_take(False)
        if cmd_id == PAL_CMD_AGENT_TRUST_WORKSPACE:
            if self.agent_runtime.trust_project_agent():
                self.push_toast("Trusted workspace flint.toml [agent] command", 0, 3.0)
                return True
            self.push_toast("No untrusted flint.toml [agent] command pending", 1, 2.5)
            return False
        if cmd_id == PAL_CMD_SHARE_HUB:
            self.share_modal_open = not self.share_modal_open
            return True
        if cmd_id == PAL_CMD_CAPTURE_TURNTABLE_GIF:
            return self.capture_studio_turntable_gif()
        if cmd_id == PAL_CMD_PUBLISH_WEB:
            return self.prepare_studio_web_publish()
        if cmd_id == PAL_CMD_LOOKDEV_STYLIZED_PRESET:
            return self.cycle_stylized_lookdev_preset()
        if cmd_id == PAL_CMD_SPAWN_SDF_SCULPT:
            return self.spawn_default_sdf_sculpt() >= 0
        if cmd_id == PAL_CMD_BIOME_SCATTER:
            return self.run_default_biome_scatter() > 0
        if cmd_id == PAL_CMD_FIT_MATERIAL_PHOTO:
            return self.fit_selected_entity_material_swatch()
        if cmd_id == PAL_CMD_SCENE_SEMANTIC_AUDIT:
            return self.run_quick_semantic_audit()
        if cmd_id == PAL_CMD_OPEN_HERO_LIBRARY:
            self.asset_browser_state.source_tab = 1
            _ = WorkspacePresetManager.ensure_panel_visible(self.dock, PANEL_ASSET_BROWSER)
            return True

        return False

    @no_inline
    def cycle_stylized_lookdev_preset(mut self) -> Bool:
        """Cycles `self.stylized_lookdev` across Off -> Ghibli Pastel -> Moebius Ink -> Comic Halftone."""
        self._stylized_preset_cycle = (self._stylized_preset_cycle + 1) % 4
        var cfg = StylizedLookdevConfig()
        var label = String("Standard PBR (Off)")
        if self._stylized_preset_cycle == 1:
            cfg.flags = STYLIZED_FX_LUT3D | STYLIZED_FX_KUWAHARA
            cfg.lut_preset = String("anime_pastel")
            cfg.lut_intensity = Float32(0.85)
            cfg.kuwahara_radius_px = 3
            cfg.kuwahara_strength = Float32(0.75)
            label = String("Ghibli Pastel (3D LUT + Kuwahara)")
        elif self._stylized_preset_cycle == 2:
            cfg.flags = STYLIZED_FX_CREASE_INK | STYLIZED_FX_CROSS_HATCH | STYLIZED_FX_LUT3D
            cfg.lut_preset = String("warm_filmic")
            cfg.lut_intensity = Float32(0.65)
            cfg.ink_thickness_px = Float32(1.4)
            cfg.ink_strength = Float32(0.90)
            cfg.hatch_density = Float32(0.60)
            cfg.hatch_strength = Float32(0.45)
            label = String("Moebius Linework (Crease Ink + Hatch)")
        elif self._stylized_preset_cycle == 3:
            cfg.flags = STYLIZED_FX_CREASE_INK | STYLIZED_FX_HALFTONE | STYLIZED_FX_LUT3D
            cfg.lut_preset = String("teal_orange")
            cfg.lut_intensity = Float32(0.80)
            cfg.ink_thickness_px = Float32(1.8)
            cfg.ink_strength = Float32(0.95)
            cfg.halftone_dot_scale = Float32(6.0)
            cfg.halftone_strength = Float32(0.55)
            label = String("Comic Halftone (Ink + Ben-Day + LUT)")
        self.stylized_lookdev = cfg^
        self.art_env.mood_name = self.stylized_lookdev.lut_preset
        self.art_env.has_override = True
        var rend_post_opt = self.app.resources.get_ptr_mut[ScalableRenderer]()
        if rend_post_opt:
            ref rpost = rend_post_opt.value()[unsafe_offset=0]
            if not self.stylized_lookdev.has_flag(STYLIZED_FX_LUT3D):
                rpost.clear_lut3d()
                self.stylized_lookdev.lut_slot = -1
            rpost.set_stylized_lookdev(self.stylized_lookdev)
        if not self._applying_remote_coop:
            self.broadcast_art_env_coop()
        self.invalidate_capture_cache()
        self.push_toast("Lookdev Post: " + label, 0, 2.5)
        return True

    @no_inline
    def spawn_default_sdf_sculpt(mut self) -> Int:
        """Contours a weathered SDF CSG arch/monolith via `sdf.mojo` + `weathering.mojo` and spawns it."""
        var g = SdfGraph()
        var base = g.round_box(Vec3(0.7, 0.8, 0.4), Float32(0.08), Vec3(0.0, 0.8, 0.0))
        var cut = g.cylinder(Float32(0.36), Float32(0.9), Vec3(0.0, 0.55, 0.0))
        var cut_rot = g.rotate(cut, Quat.from_axis_angle(Vec3(1.0, 0.0, 0.0), Float32(1.5707963)))
        var arch = g.smooth_subtract(base, cut_rot, Float32(0.10))
        g.set_root(arch)
        var mesh = contour_sdf(g, SdfDcConfig.default(resolution=14, bounds_min=Vec3(-1.1, -0.2, -0.8), bounds_max=Vec3(1.1, 1.9, 0.8)))
        if mesh.vertex_count() == 0:
            self.push_toast("SDF sculpt produced empty mesh", 1, 2.5)
            return -1
        _ = bake_weathering_masks(mesh, WeatheringConfig.default())
        var rend_opt = self.app.resources.get_ptr_mut[ScalableRenderer]()
        var mesh_id = 0
        var mat_id = 0
        if rend_opt:
            ref ren = rend_opt.value()[unsafe_offset=0]
            mat_id = ren.register_material(MaterialAsset(base_color=Vec3(0.72, 0.68, 0.62), roughness=0.72, metallic=0.04))
            mesh_id = ren.register_mesh(mesh, mat_id, build_lods=False)
        var eid = self.spawn_entity(
            name="SdfArchSculpt",
            position=Vec3(0.0, 0.0, 0.0),
            collider_half_extents=Vec3(0.75, 0.85, 0.45),
            base_color=Vec3(0.72, 0.68, 0.62),
            roughness=Float32(0.72),
            metallic=Float32(0.04),
            mesh_id=mesh_id,
        )
        if eid >= 0:
            self.select_entity(eid)
            self.push_toast("Spawned weathered SDF CSG sculpt (#" + String(eid) + ")", 0, 2.5)
        return eid

    @no_inline
    def run_default_biome_scatter(mut self) -> Int:
        """Evaluates a deterministic `BiomeScatterGraph` layer over a terrain patch and spawns props."""
        var mb = MeshBuilder()
        mb.add_beveled_box(Vec3(0.0, -0.1, 0.0), Vec3(8.0, 0.1, 8.0), bevel=Float32(0.0))
        var surf = mb^.finish()
        var bg = BiomeScatterGraph(seed=42)
        var rule = BiomeLayerRule.make("boulders", 1, target_count=12, exclusion_radius=Float32(1.8))
        rule.min_slope_deg = Float32(0.0)
        rule.max_slope_deg = Float32(40.0)
        rule.scale_min = Float32(0.45)
        rule.scale_max = Float32(0.95)
        _ = bg.add_layer(rule^)
        var res = bg.evaluate(surf)
        var cap = min(12, res.total_count())
        for i in range(cap):
            ref inst = res.instances[i]
            var sc = inst.scale
            _ = self.spawn_entity(
                name="BiomeProp_" + String(i + 1),
                position=inst.pos + Vec3(0.0, sc.y * Float32(0.35), 0.0),
                rotation=inst.rot,
                scale=sc,
                collider_half_extents=Vec3(0.4, 0.4, 0.4),
                base_color=Vec3(0.44, 0.56, 0.36),
                roughness=Float32(0.82),
                metallic=Float32(0.0),
                mesh_id=1,
            )
        self.push_toast("Biome scatter placed " + String(cap) + " props", 0, 2.5)
        return cap

    def extract_scene_sh9(
        self,
    ) -> Tuple[StaticTuple[Float32, 9], StaticTuple[Float32, 9], StaticTuple[Float32, 9]]:
        """Extracts 9-band diffuse IBL SH coefficients from live Vulkan `sh9_irradiance` or `art_env` (`#085`)."""
        var sr = StaticTuple[Float32, 9](fill=Float32(0.0))
        var sg = StaticTuple[Float32, 9](fill=Float32(0.0))
        var sb = StaticTuple[Float32, 9](fill=Float32(0.0))
        var rend_opt = self.app.resources.get_ptr[ScalableRenderer]()
        if rend_opt and rend_opt.value()[unsafe_offset=0].uses_vulkan():
            ref gsh = rend_opt.value()[unsafe_offset=0].gpu_slot[0].sh9_irradiance
            if len(gsh) >= 9:
                var energy = Float32(0.0)
                comptime for k in range(9):
                    sr[k] = gsh[k].x
                    sg[k] = gsh[k].y
                    sb[k] = gsh[k].z
                    energy += abs(gsh[k].x) + abs(gsh[k].y) + abs(gsh[k].z)
                if energy > Float32(1.0e-5):
                    return (sr, sg, sb)
        var ibl = max(Float32(0.05), self.art_env.ibl_intensity)
        var sky_hi = self.art_env.sky_zenith_rgb if self.art_env.use_custom_sky_dome else Vec3(0.32, 0.48, 0.78)
        var sky_mid = self.art_env.sky_horizon_rgb if self.art_env.use_custom_sky_dome else Vec3(0.62, 0.72, 0.86)
        var sky_lo = self.art_env.sky_ground_rgb if self.art_env.use_custom_sky_dome else Vec3(0.18, 0.16, 0.14)
        var amb = (sky_hi * Float32(0.35) + sky_mid * Float32(0.45) + sky_lo * Float32(0.20)) * ibl
        var grad_y = (sky_hi - sky_lo) * (Float32(0.35) * ibl)
        var ld = self.art_env.sun_dir.normalized()
        var sun = self.art_env.sun_radiance * Float32(0.18)
        sr[0] = amb.x + sun.x * Float32(0.282095)
        sg[0] = amb.y + sun.y * Float32(0.282095)
        sb[0] = amb.z + sun.z * Float32(0.282095)
        sr[1] = grad_y.x + sun.x * Float32(0.488603) * ld.y
        sg[1] = grad_y.y + sun.y * Float32(0.488603) * ld.y
        sb[1] = grad_y.z + sun.z * Float32(0.488603) * ld.y
        sr[2] = sun.x * Float32(0.488603) * ld.z
        sg[2] = sun.y * Float32(0.488603) * ld.z
        sb[2] = sun.z * Float32(0.488603) * ld.z
        sr[3] = sun.x * Float32(0.488603) * ld.x
        sg[3] = sun.y * Float32(0.488603) * ld.x
        sb[3] = sun.z * Float32(0.488603) * ld.x
        return (sr, sg, sb)

    @no_inline
    def fit_selected_entity_material_swatch(mut self) -> Bool:
        """Runs GPU-default `diff_material.fit_material_from_rgb` with scene SH9 + UV atlas mask on the selected entity."""
        var eid = self.selected_entity_id
        if not self.is_alive_id(eid):
            self.push_toast("Select an entity first to fit a procedural PBR material", 1, 2.5)
            return False
        var col = self.entities[eid].base_color
        var w = 64
        var h = 64
        var rgb = List[Float32](capacity=w * h * 3)
        for py in range(h):
            for px in range(w):
                var wave = Float32(0.94) + Float32(0.06) * sin(Float32(px + py) * Float32(0.35))
                rgb.append(max(Float32(0.0), min(Float32(1.0), col.x * wave)))
                rgb.append(max(Float32(0.0), min(Float32(1.0), col.y * wave)))
                rgb.append(max(Float32(0.0), min(Float32(1.0), col.z * wave)))
        var fit_cfg = MaterialFitConfig(num_starts=8, steps=16, use_gpu=True)
        var sh9 = self.extract_scene_sh9()
        fit_cfg.set_scene_sh9(sh9[0], sh9[1], sh9[2], Float32(0.5))
        var uv_mask = List[Float32]()
        var rend_peek = self.app.resources.get_ptr[ScalableRenderer]()
        var mid = self.entities[eid].mesh_id
        if rend_peek and mid >= 0 and mid < len(rend_peek.value()[unsafe_offset=0].cpu_meshes):
            uv_mask = rasterize_uv_atlas_mask(rend_peek.value()[unsafe_offset=0].cpu_meshes[mid], w, h)
        var fit = fit_material_from_rgb(
            rgb, w, h, fit_cfg, self.entities[eid].name, uv_mask=uv_mask
        )
        var ma = fit.recipe.to_material_asset()
        var baked = fit.recipe.bake_to_canvas(64, 64)
        var new_mat_id = self.entities[eid].material_id
        var rend_opt = self.app.resources.get_ptr_mut[ScalableRenderer]()
        if rend_opt:
            ref ren = rend_opt.value()[unsafe_offset=0]
            var alb_slot = ren.upload_procedural_texture(baked.albedo.pixels, baked.albedo.width, baked.albedo.height, 0, srgb=True, generate_mips=True)
            if alb_slot >= 0:
                ma.set_albedo_slot(alb_slot)
            var nrm_slot = ren.upload_procedural_texture(baked.normal.pixels, baked.normal.width, baked.normal.height, 1, srgb=False, generate_mips=True)
            if nrm_slot >= 0:
                ma.set_normal_slot(nrm_slot)
            var orm_slot = ren.upload_procedural_texture(baked.orm.pixels, baked.orm.width, baked.orm.height, 2, srgb=False, generate_mips=True)
            if orm_slot >= 0:
                ma.set_orm_slot(orm_slot)
            new_mat_id = ren.register_material(ma)
        _ = fit.recipe.register_tweaks(self.pie_tweaks, prefix=self.entities[eid].name)
        var cur = self.entities[eid].copy()
        cur.base_color = ma.base_color
        cur.roughness = ma.roughness
        cur.metallic = ma.metallic
        cur.clearcoat = ma.clearcoat
        cur.material_id = new_mat_id
        _ = self.commit_node_edit(eid, cur^, "Fit Procedural PBR Material")
        var mem_opt = self.app.resources.get_ptr_mut[AgentMemoryStore]()
        if mem_opt:
            mem_opt.value()[unsafe_offset=0].save_material_recipe(
                self.entities[eid].name, fit.recipe.to_json(), "", "diff_material,fitted"
            )
        var backend_lbl = "GPU" if fit.used_gpu else "CPU"
        self.push_toast("Fitted " + backend_lbl + " PBR recipe (" + String(fit.recipe.to_json().byte_length()) + " B) + maps", 0, 3.0)
        return True

    @no_inline
    def capture_studio_turntable_gif(mut self, out_path: String = "build/studio_turntable.gif") -> Bool:
        """Captures an 8-frame turntable animated GIF89a via `stage_capture.mojo` without mutating camera."""
        var saved_pos = self.cam_pos
        var saved_tgt = self.cam_target
        var saved_fov = self.fov_y_deg
        var cfg = TurntableConfig.default(frame_count=8, fps=10, target=self.cam_target, radius=max(Float32(2.5), (self.cam_pos - self.cam_target).length()))
        var frames = List[List[UInt32]](capacity=cfg.frame_count)
        var tw = 240
        var th = 135
        for fi in range(cfg.frame_count):
            var eye = compute_turntable_eye(cfg, fi)
            self.fov_y_deg = cfg.fov_deg
            self.look_at(eye, cfg.target)
            self._sync_art_camera_to_render_plugin()
            self.invalidate_capture_cache()
            var cap = self.render_viewport_capture(tw, th, suppress_stdio=True)
            frames.append(cap[2].copy())
        self.fov_y_deg = saved_fov
        self.look_at(saved_pos, saved_tgt)
        self._sync_art_camera_to_render_plugin()
        self.invalidate_capture_cache()
        var target_p = out_path
        if self.project_root.byte_length() > 0 and not target_p.startswith("/"):
            target_p = self.project_root + "/" + target_p
        var ok = write_animated_gif(target_p, frames, tw, th, cfg.fps)
        var status_msg = ("Saved GIF: " + target_p) if ok else String("Turntable GIF write failed")
        self.last_share_status = status_msg
        self.push_toast(status_msg, 0 if ok else 2, 3.5)
        return ok

    @no_inline
    def prepare_studio_web_publish(mut self) -> Bool:
        """Prepares a `<flint-stage>` single-file web embed snippet & `#remix=` URL for sharing."""
        var slug = self.scene_file_path if self.scene_file_path.byte_length() > 0 else String("flint-scene")
        var snippet = '<flint-stage src="dist/web/' + slug + '.html" remix="#lut=' + self.stylized_lookdev.lut_preset + '"></flint-stage>'
        self.last_share_embed_html = snippet
        self.last_share_status = "Ready: python3 tools/flint_cli.py publish web --out dist/web"
        self.share_modal_open = True
        self.push_toast("Prepared <flint-stage> web embed snippet", 0, 3.0)
        return True

    @no_inline
    def run_quick_semantic_audit(mut self) -> Bool:
        """Quickly audits scene grounding & overlap health and reports a summary toast."""
        var floating = 0
        var alive_n = 0
        for i in range(len(self.entities)):
            ref e = self.entities[i]
            if not e.alive or not e.enabled or e.is_trigger:
                continue
            alive_n += 1
            var bottom_y = e.translation.y - e.collider_half_extents.y * abs(e.scale.y)
            if self.has_ground_plane and bottom_y > self.ground_plane_y + Float32(0.05):
                floating += 1
        var msg = "Semantic Audit: " + String(alive_n) + " entities, " + String(floating) + " floating"
        self.push_toast(msg, 1 if floating > 0 else 0, 3.5)
        return True

    def ensure_mocap_initialized(mut self):
        """Lazily initializes `self.mocap` (probes commercial-safe model caches + deterministic demo take)."""
        if not self._mocap_initialized:
            self._mocap_initialized = True
            self.mocap.init_default()

    def open_dock_panel(mut self, panel_name: String) -> Bool:
        """Activates a dock panel by canonical ID or friendly CLI alias (e.g. `'mocap'`, `'agents'`)."""
        var low = FlintStudioState._ascii_lower(String(panel_name.strip()))
        var canon = String(panel_name.strip())
        if low == "mocap" or low == "rgbmocap":
            canon = PANEL_MOCAP
        elif low == "rig":
            canon = PANEL_RIG
        elif low == "inspector":
            canon = PANEL_INSPECTOR
        elif low == "agents" or low == "agent":
            canon = PANEL_AGENTS
        elif low == "hierarchy" or low == "outliner":
            canon = PANEL_HIERARCHY
        elif low == "creative" or low == "creative studio":
            self.creative.visible = True
            self.creative.refresh(self.project_root)
            if self.creative.runs:
                self.creative.inspect(self.project_root, self.creative.runs[self.creative.selected].copy())
            self.dock = build_creative_dockspace()
            self.dock.solve_layout(RectF(0,STUDIO_HEADER_BAR_H,self._last_screen_w,max(Float32(64),self._last_screen_h-STUDIO_HEADER_BAR_H-STUDIO_STATUS_BAR_H)))
            self.ui_ctx.cached_rects.clear()
            self.ui_ctx.cached_scroll_rects.clear()
            self.ui_ctx.cached_rect_epochs.clear()
            canon = "Creative"
        elif low == "assets" or low == "assetbrowser":
            self.creative.visible = False
            canon = PANEL_ASSET_BROWSER
        elif low == "code" or low == "codedrawer":
            canon = PANEL_CODE_DRAWER
        elif low == "input" or low == "inputmap":
            canon = PANEL_INPUT_MAP
        elif low == "profiler" or low == "flamegraph":
            canon = PANEL_PROFILER
        elif low == "timeline" or low == "sequencer":
            canon = PANEL_TIMELINE
        if canon == PANEL_MOCAP:
            self.ensure_mocap_initialized()
            _ensure_dock_panel_tab(self.dock, PANEL_MOCAP, PANEL_INSPECTOR)
        elif canon == PANEL_RIG:
            _ensure_dock_panel_tab(self.dock, PANEL_RIG, PANEL_INSPECTOR)
        return WorkspacePresetManager.ensure_panel_visible(self.dock, canon)

    def resolve_mocap_frame_limit(self, override_max_frames: Int = -1) -> Int:
        """Resolves configurable RGBMocap capture frame limit (`#053`):
        explicit `override_max_frames` > `FLINT_MOCAP_MAX_FRAMES` env > `self.mocap.max_frames`
        (when > 0) > `self.mocap_max_frames` (default `600`, `0` maps to `-1` unlimited)."""
        if override_max_frames == 0:
            return -1
        if override_max_frames > 0:
            return override_max_frames
        var env_lim = String(env_value("FLINT_MOCAP_MAX_FRAMES").strip())
        if env_lim.byte_length() > 0:
            try:
                var parsed = Int(env_lim)
                if parsed <= 0:
                    return -1
                return parsed
            except:
                pass
        if self.mocap.max_frames > 0:
            return self.mocap.max_frames
        if self.mocap_max_frames <= 0:
            return -1
        return self.mocap_max_frames

    def _trigger_mocap_capture(mut self, max_frames: Int = -1, prefer_gpu: Bool = True):
        """Triggers RGBMocap capture off-thread via `app.pool` (`#053`) without blocking Studio's UI loop."""
        self.ensure_mocap_initialized()
        var eff_limit = self.resolve_mocap_frame_limit(max_frames)
        var t = ai_submit_mocap_capture_async(
            self.app.pool,
            self._mocap_job_box,
            self._mocap_job_handle,
            self.mocap,
            self.job_tracker,
            eff_limit,
            prefer_gpu,
            self._last_mocap_used_cpu_fallback,
            self._last_mocap_frame_limit,
        )
        self.push_toast(t[1], t[2], t[3])

    def poll_mocap_capture(mut self) -> Bool:
        """Non-blocking per-frame poll for background RGBMocap capture (`#053`)."""
        var polled = ai_poll_mocap_capture(
            self.app.pool,
            self._mocap_job_box,
            self._mocap_job_handle,
            self.mocap,
            self.job_tracker,
            self._last_mocap_used_cpu_fallback,
        )
        if polled[0]:
            self.push_toast(polled[1], polled[2], polled[3])
            return True
        return False

    def _apply_mocap_to_selected_entity(mut self) -> Bool:
        self.ensure_mocap_initialized()
        if not self.mocap.has_take or self.mocap.clean_take.num_frames() <= 0:
            self.push_toast("No MoCap take loaded", 1, 2.5)
            return False
        var target_id = self.selected_entity_id
        var has_ent = target_id >= 0 and self.is_alive_id(target_id)
        var before = self._capture_world_blob() if has_ent else List[UInt8]()
        var target_e = self.resolve_entity(target_id) if has_ent else Entity()
        var ename = self.entities[target_id].name if (has_ent and target_id < len(self.entities)) else ("Entity #" + String(target_id))
        var res = ai_apply_mocap_to_entity(self.app, self.mocap, target_id, target_e, ename)
        if res[0] and has_ent:
            _ = self.commit_ecs_edit(target_id, res[1], before^)
        self.push_toast(res[2], res[3], res[4])
        return True

    def _export_mocap_take(mut self, as_glb: Bool) -> Bool:
        self.ensure_mocap_initialized()
        var res = ai_export_mocap_take(self.mocap, as_glb)
        self.push_toast(res[1], res[2], res[3])
        return res[0]

    def record_agent_step_checkpoint(
        mut self,
        tx_id: UInt64,
        agent_id: Int,
        turn_id: Int,
        step_id: Int,
        pre_world_raw: List[UInt8],
        post_world_raw: List[UInt8],
        label: String = "",
    ) -> Int:
        return self.agent_checkpoints.record_step_raw(
            tx_id,
            agent_id,
            turn_id,
            step_id,
            pre_world_raw,
            post_world_raw,
            label,
        )

    def _run_agent_prompt(mut self, act: AgentPanelAction) -> Int:
        if act.text.byte_length() == 0:
            return -1
        var aid = act.agent_id
        if self.agent_bus.find_session_index(aid) < 0:
            aid = self.agent_bus.create_session(act.role, "", act.policy)
        self.agent_bus.selected_agent_id = aid
        var pre_raw = self._capture_world_blob()
        var pre_hash = self.state_hash()
        var turn_id = self.agent_bus.begin_turn(aid, act.text, pre_raw, pre_hash, Float64(self.ui_time_sec))
        if self.agent_runtime.agent_configured():
            var role = act.role
            var sidx = self.agent_bus.find_session_index(aid)
            if sidx >= 0:
                role = self.agent_bus.sessions[sidx].role
            var prompt = self.compose_agent_prompt(act.text, self._agent_steering)
            var rc = self.agent_runtime.submit_prompt(
                self.agent_bus,
                aid,
                role,
                prompt,
                self.toast_mgr,
                Float64(self.ui_time_sec),
                queue_if_busy=self._agent_steering,
            )
            if rc >= 0:
                self._agent_turn_tx_mark = self._next_tx_id
                self._agent_turn_history_mark = self._user_history_seq
            return rc
        var hero = self._hero_entity_id_and_pos()
        var st_id = self.agent_bus.begin_mcp_tool_step(
            aid,
            "agent.prompt",
            act.text,
            "{}",
            entity_id=hero[0],
            world_pos=hero[1],
            has_world_pos=True,
            pre_world_lz4=pre_raw,
            pre_hash=pre_hash,
            now_sec=Float64(self.ui_time_sec),
        )
        _ = self.record_agent_step_checkpoint(
            UInt64(0), Int(aid), Int(turn_id), Int(st_id), pre_raw, pre_raw, act.text
        )
        _ = self.toast_mgr.push(
            TOAST_WARN,
            "No AI agent connected",
            "Install claude-agent-acp, or set [agent] command in flint.toml or FLINT_AGENT, then restart Studio",
            own_job=True,
        )
        return -1

    def apply_agent_panel_action(mut self, act: AgentPanelAction):
        if act.kind == PANEL_ACT_SELECT_OR_SPAWN_ROLE:
            var found_id = UInt32(0)
            for i in range(len(self.agent_bus.sessions)):
                if self.agent_bus.sessions[i].role == act.role:
                    found_id = self.agent_bus.sessions[i].agent_id
                    break
            if found_id == 0:
                var pol = APPROVAL_STEP if act.role == ROLE_SCENE_BUILDER else APPROVAL_EDITS
                found_id = self.agent_bus.create_session(act.role, "", pol)
            self.agent_bus.selected_agent_id = found_id
            self.agent_runtime.switch_role(act.role)

        elif act.kind == PANEL_ACT_TRUST_PROJECT_AGENT:
            if self.agent_runtime.trust_project_agent():
                _ = self.toast_mgr.push(
                    TOAST_SUCCESS,
                    "Workspace Agent Trusted",
                    self.agent_runtime.acp_command,
                )
            else:
                _ = self.toast_mgr.push(
                    TOAST_WARN,
                    "Could not trust workspace agent",
                    "No pending untrusted flint.toml [agent] command",
                )

        elif act.kind == PANEL_ACT_DISMISS_UNTRUSTED_AGENT:
            self.agent_runtime.dismiss_untrusted_project_agent()
            _ = self.toast_mgr.push(TOAST_INFO, "Dismissed untrusted workspace agent", "")

        elif act.kind == PANEL_ACT_SET_POLICY:
            self.agent_bus.set_session_policy(act.agent_id, act.policy)

        elif act.kind == PANEL_ACT_RUN_PROMPT:
            _ = self._run_agent_prompt(act)

        elif act.kind == PANEL_ACT_CANCEL_TURN:
            self.agent_runtime.cancel_active_turn(self.agent_bus, act.agent_id, Float64(self.ui_time_sec))

        elif act.kind == PANEL_ACT_STEER:
            if act.text.byte_length() == 0:
                return
            # Stop the running turn where it is and redirect: the new prompt waits for the agent to
            # wind down, then goes out with what the user changed by hand in the meantime.
            self.agent_runtime.steer_cancel(self.agent_bus, act.agent_id, Float64(self.ui_time_sec))
            var run = AgentPanelAction(PANEL_ACT_RUN_PROMPT)
            run.agent_id = act.agent_id
            run.role = act.role
            run.policy = act.policy
            run.text = act.text
            self._agent_steering = True
            var rc = self._run_agent_prompt(run)
            self._agent_steering = False
            if rc >= 0:
                var label = self.agent_runtime.agent_label if self.agent_runtime.agent_label.byte_length() > 0 else String("Agent")
                _ = self.toast_mgr.push(TOAST_AGENT, "Steering " + label, act.text)

        elif act.kind == PANEL_ACT_QUEUE_PROMPT:
            if act.text.byte_length() > 0:
                self.agent_runtime.queue_followup(act.agent_id, act.role, act.text)
                _ = self.toast_mgr.push(
                    TOAST_AGENT,
                    "Queued (" + String(self.agent_runtime.followup_count()) + ")",
                    act.text,
                )

        elif act.kind == PANEL_ACT_REMOVE_QUEUED_PROMPT:
            _ = self.agent_runtime.remove_followup(act.step_index)

        elif act.kind == PANEL_ACT_CLEAR_QUEUED_PROMPTS:
            self.agent_runtime.clear_followups()

        elif act.kind == PANEL_ACT_TOGGLE_FOLLOW_CAMERA:
            self.agent_bus.follow_agent_camera = not self.agent_bus.follow_agent_camera
            if self.agent_bus.follow_agent_camera:
                self.agent_bus.resume_follow_camera()

        elif act.kind == PANEL_ACT_TOGGLE_THEATRE:
            self.agent_bus.theatre_overlays_enabled = not self.agent_bus.theatre_overlays_enabled

        elif act.kind == PANEL_ACT_APPROVE or act.kind == PANEL_ACT_APPROVE_TURN or act.kind == PANEL_ACT_REJECT:
            var approved = act.kind != PANEL_ACT_REJECT
            var allow_turn = act.kind == PANEL_ACT_APPROVE_TURN
            var res = self.agent_bus.resolve_approval(act.approval_id, approved, allow_turn)
            if res[0]:
                var pa = res[1].copy()
                if pa.source == APPROVAL_SRC_MCP_TOOL:
                    # Approving runs the agent's exact call (same tool, same arguments, same client),
                    # re-targeted through the stable editor id at the entity the user saw. Nothing is
                    # granted by tool name, so the approval can never wave through a different call.
                    var target_eid = pa.ghost.editor_id if pa.ghost.editor_id != 0 else pa.target_editor_id
                    if approved and target_eid != 0 and self.slot_for_editor_id(target_eid) < 0:
                        self.push_toast("Approval target no longer exists", 1, 3.0)
                        _ = self.agent_bus.complete_mcp_tool_step(
                            pa.agent_id, pa.step_id, False, '{"ok":false,"error":"approval target no longer exists"}', Float32(0.0)
                        )
                    elif approved and pa.tool_name.byte_length() > 0 and pa.raw_payload_json.byte_length() > 0:
                        self.queue_mcp_replay(
                            pa.mcp_client_key,
                            pa.tool_name,
                            pa.raw_payload_json,
                            pa.step_id,
                            target_eid,
                        )
                    elif approved and pa.ghost.kind == GHOST_TRANSFORM:
                        # A preview-only approval (no tool call to replay): apply both previewed position & rotation.
                        var ghost_slot = self.slot_for_editor_id(target_eid) if target_eid != 0 else pa.ghost.entity_id
                        if ghost_slot >= 0 and self.is_alive_id(ghost_slot):
                            var cur = self.entities[ghost_slot].copy()
                            var pre_raw = self._capture_world_blob()
                            cur.translation = pa.ghost.target_pos
                            cur.rotation = pa.ghost.target_rot
                            var prev_origin = self._active_tx_agent_id
                            self._active_tx_agent_id = Int(pa.agent_id)
                            var committed = self.commit_node_edit(ghost_slot, cur^, "Agent: " + pa.title)
                            self._active_tx_agent_id = prev_origin
                            if committed:
                                var post_raw = self._capture_world_blob()
                                var tx_id = self.undo_stack[len(self.undo_stack) - 1].tx_id if len(self.undo_stack) > 0 else UInt64(0)
                                _ = self.record_agent_step_checkpoint(
                                    tx_id, Int(pa.agent_id), 1, Int(pa.step_id), pre_raw, post_raw, pa.title
                                )
                                _ = self.agent_bus.complete_mcp_tool_step(
                                    pa.agent_id,
                                    pa.step_id,
                                    True,
                                    '{"ok":true,"approved":true}',
                                    Float32(1.0),
                                    tx_id,
                                    entity_id=ghost_slot,
                                    world_pos=pa.ghost.target_pos,
                                    has_world_pos=True,
                                    post_world_lz4=post_raw,
                                    post_hash=self.state_hash(),
                                )
                    _ = self.toast_mgr.push(
                        TOAST_SUCCESS if approved else TOAST_INFO,
                        ("Approved: " if approved else "Rejected: ") + pa.title,
                        "",
                    )
                else:
                    _ = self.agent_runtime.answer_acp_approval(
                        self.agent_bus, pa, approved, allow_turn, Float64(self.ui_time_sec)
                    )
                # Record user approval/rejection taste into persistent `.flint/memory/decisions.json`
                self.ensure_memory_loaded()
                var mem_opt = self.app.resources.get_ptr_mut[AgentMemoryStore]()
                if mem_opt:
                    var dec_key = pa.tool_name if pa.tool_name.byte_length() > 0 else pa.title
                    var dec_detail = pa.title + (": " + pa.summary if pa.summary.byte_length() > 0 else String(""))
                    var dec_role = ROLE_EXTERNAL_MCP
                    var s_idx = self.agent_bus.find_session_index(pa.agent_id)
                    if s_idx >= 0:
                        dec_role = self.agent_bus.sessions[s_idx].role
                    _ = mem_opt.value()[unsafe_offset=0].record_approval_decision(
                        approved, dec_key, dec_detail, dec_role
                    )
                    if mem_opt.value()[unsafe_offset=0].workspace_root.byte_length() > 0:
                        _ = mem_opt.value()[unsafe_offset=0].save_to_disk()
                    self.agent_runtime.memory_digest = mem_opt.value()[unsafe_offset=0].render_digest()

        elif act.kind == PANEL_ACT_DIRECTOR_START:
            var goal = act.text if act.text.byte_length() > 0 else String("Polish current 3D scene")
            var trusted = self.agent_runtime.agent_configured()
            var g = DirectorGraph.brief_to_playable(goal, workspace_trusted=trusted)
            self.app.insert_resource(g^)
            if self.dispatch_director_ready_stages() == 0:
                _ = self.toast_mgr.push(TOAST_INFO, "Director DAG planned", "Enable workspace trust or connect an ACP agent to run")

        elif act.kind == PANEL_ACT_DIRECTOR_NEXT:
            if self.dispatch_director_ready_stages() == 0:
                _ = self.toast_mgr.push(TOAST_INFO, "Director DAG", "No pending ready stage")

        elif act.kind == PANEL_ACT_DIRECTOR_ROLLBACK:
            var rb_tx = UInt64(0)
            var rb_step = -1
            var d_opt = self.app.resources.get_ptr_mut[DirectorGraph]()
            if d_opt:
                ref dg = d_opt.value()[unsafe_offset=0]
                var sid = dg.active_running_stage()
                if sid < 0:
                    sid = dg.active_stage
                if sid >= 0:
                    var cp = dg.stage_checkpoint(sid)
                    rb_tx = cp[0]
                    rb_step = cp[1]
                var cancelled_aids = self.agent_runtime.cancel_and_purge_sibling_slots(
                    dg, True, -1, UInt32(0)
                )
                for ci in range(len(cancelled_aids)):
                    self.agent_bus.end_turn(cancelled_aids[ci], "cancelled_rollback", Float64(self.ui_time_sec))
            var rolled = self.rollback_to_checkpoint(rb_tx, rb_step)
            _ = self.toast_mgr.push(
                TOAST_SUCCESS if rolled > 0 else TOAST_INFO,
                "Director Rollback (" + String(rolled) + " step(s))",
                "",
            )

        elif act.kind == PANEL_ACT_RUN_CRITIC:
            var ok = self.run_live_critic_check(auto_rollback=False)
            _ = self.toast_mgr.push(
                TOAST_SUCCESS if ok else TOAST_WARN,
                "Quality Gate: GREEN" if ok else "Quality Gate: FAILED",
                "",
            )

        elif act.kind == PANEL_ACT_MEMORY_SAVE:
            self.ensure_memory_loaded()
            var mem_opt = self.app.resources.get_ptr_mut[AgentMemoryStore]()
            if mem_opt:
                var saved = mem_opt.value()[unsafe_offset=0].save_to_disk()
                _ = self.toast_mgr.push(
                    TOAST_SUCCESS if saved else TOAST_WARN,
                    "Saved .flint/memory/" if saved else "Could not persist .flint/memory/",
                    "",
                )

        elif act.kind == PANEL_ACT_FOCUS_ENTITY:
            if self.is_alive_id(act.entity_id):
                self.select_entity(act.entity_id)
                self.frame_selection()

        elif act.kind == PANEL_ACT_OPEN_FILE_DIFF:
            if act.text.byte_length() > 0:
                if self.code_drawer.find_tab(act.text) >= 0:
                    self.code_drawer.active_tab = self.code_drawer.find_tab(act.text)
                    self.code_drawer.view_mode = CODE_MODE_DIFF_UNIFIED
                else:
                    var disk_p = self._resolve_asset_disk_path(act.text)
                    _ = self.code_drawer.open_file(disk_p)
                _ = WorkspacePresetManager.ensure_panel_visible(self.dock, PANEL_CODE_DRAWER)

        elif act.kind == PANEL_ACT_TIME_TRAVEL_SCRUB:
            _ = self.time_travel_scrub(act.agent_id, act.step_index)

        elif act.kind == PANEL_ACT_TIME_TRAVEL_EXIT:
            self.exit_time_travel()

        elif act.kind == PANEL_ACT_REVERT_STEP or act.kind == PANEL_ACT_REVERT_TURN:
            var plan = (
                self.agent_bus.plan_revert_step(act.agent_id, act.step_id)
                if act.kind == PANEL_ACT_REVERT_STEP
                else self.agent_bus.plan_revert_turn(act.agent_id, act.turn_id)
            )
            var later_user_edits = self.user_edits_after_agent_steps(act.agent_id, plan.reverted_step_ids) if plan.valid else 0
            if plan.valid and later_user_edits > 0:
                # A revert restores a whole-world checkpoint; doing it now would silently throw away
                # edits the user made after the agent acted. Refuse and say why instead.
                _ = self.toast_mgr.push(
                    TOAST_WARN,
                    "Revert blocked",
                    "It would discard " + String(later_user_edits) + " of your later edits. Undo those first.",
                )
            elif plan.valid:
                # The revert is one undoable edit of the live world (never of a time-travel view).
                self.exit_time_travel()
                var rv_before = self._capture_world_blob()
                var rv_prev_ids = self.selected_entity_ids.copy()
                var rv_prev_primary = self.selected_entity_id
                var rv_prev_anchor = self.selection_anchor_id
                var restored_world = False
                if act.kind == PANEL_ACT_REVERT_STEP:
                    var cp = self.agent_checkpoints.get_step_pre_bytes(Int(act.step_id))
                    if cp[0] and len(cp[1]) > 0:
                        restored_world = self._restore_world_blob(cp[1])
                else:
                    var cp_t = self.agent_checkpoints.get_turn_pre_bytes(Int(act.turn_id))
                    if cp_t[0] and len(cp_t[1]) > 0:
                        restored_world = self._restore_world_blob(cp_t[1])
                if not restored_world and len(plan.restore_world_lz4) > 0:
                    restored_world = self._restore_world_blob(plan.restore_world_lz4)
                if restored_world:
                    # Tagged with the agent, so the revert never counts as a later *user* edit that
                    # would block reverting the rest of the agent's work.
                    var keep_agent = self._active_tx_agent_id
                    self._active_tx_agent_id = Int(act.agent_id)
                    self._record_world_tx(
                        TX_BATCH_EDIT, -1, List[Int](), rv_before^, rv_prev_ids, rv_prev_primary, rv_prev_anchor,
                        "Revert Agent Step" if act.kind == PANEL_ACT_REVERT_STEP else "Revert Agent Turn",
                    )
                    self._active_tx_agent_id = keep_agent
                    self.mark_dirty(True)
                for fi in range(len(plan.file_paths)):
                    if plan.file_existed[fi]:
                        var fr = self._revert_agent_file(
                            plan.file_paths[fi], plan.file_old_texts[fi], plan.file_post_hashes[fi]
                        )
                        if not fr[0]:
                            _ = self.toast_mgr.push(TOAST_WARN, "File revert refused", fr[1])
                self.agent_bus.commit_revert_plan(plan)
                _ = self.toast_mgr.push(
                    TOAST_SUCCESS,
                    "Reverted Agent Step" if act.kind == PANEL_ACT_REVERT_STEP else "Reverted Agent Turn",
                    "",
                )

    def time_travel_scrub(mut self, agent_id: UInt32, step_index: Int) -> Bool:
        """Shows an agent step's checkpoint. Scrubbing is read-only: while it is active saves,
        autosaves, undo / redo and edits are refused (`_time_travel_blocks_edit`), and the live world
        comes back on `exit_time_travel`."""
        var first = not self.agent_bus.time_travel_active
        if first:
            _ = self.commit_pending_flmat_edit()  # a half-typed material edit belongs to the live scene
        var live_raw = self._capture_world_blob() if first else List[UInt8]()
        if first and len(live_raw) == 0:
            self.push_toast("Time travel unavailable: could not snapshot the scene", 2, 3.5)
            return False
        var live_hash = self.state_hash()
        if first:
            _ = self.agent_checkpoints.save_live_snapshot(live_raw)
        var tt = self.agent_bus.enter_time_travel(agent_id, step_index, live_raw, live_hash)
        var si = self.agent_bus.find_session_index(agent_id)
        var shown = False
        if si >= 0 and step_index >= 0 and step_index < len(self.agent_bus.sessions[si].steps):
            var sid = Int(self.agent_bus.sessions[si].steps[step_index].step_id)
            var cp = self.agent_checkpoints.get_step_post_bytes(sid)
            if cp[0] and len(cp[1]) > 0:
                shown = self._restore_world_blob(cp[1])
            elif tt[0] and len(tt[1]) > 0:
                shown = self._restore_world_blob(tt[1])
        if shown:
            self._time_travel_view_blob = self._capture_world_blob()
        return shown

    def exit_time_travel(mut self):
        """Leaves time travel and puts the live world back (no-op when not time travelling)."""
        if not self.agent_bus.time_travel_active:
            return
        var ex = self.agent_bus.exit_time_travel()
        var live_cp = self.agent_checkpoints.restore_live_snapshot(clear_after=True)
        if live_cp[0] and len(live_cp[1]) > 0:
            _ = self._restore_world_blob(live_cp[1])
        elif ex[0] and len(ex[1]) > 0:
            _ = self._restore_world_blob(ex[1])
        self._time_travel_view_blob = List[UInt8]()

    def _time_travel_blocks_edit(mut self) -> Bool:
        """True (with a toast) while time travel is showing an agent checkpoint."""
        if not self.agent_bus.time_travel_active:
            return False
        self.push_toast("Time travel is read-only: exit it to edit", 1, 2.5)
        return True

    def _revert_agent_file(self, path: String, old_text: String, post_hash: UInt64) -> Tuple[Bool, String]:
        """Puts an agent-edited file back to `old_text`, but only while the disk still holds exactly
        what the agent's approved write left there (`post_hash`); a file someone changed since is
        never clobbered. The path is confined to the agent workspace and written durably."""
        var cp: ConfinedPath
        try:
            cp = resolve_confined_path(self.agent_runtime.workspace_root, path)
        except e:
            return (False, path + ": " + String(e))
        if post_hash == 0:
            return (False, path + ": no record of what the agent wrote")
        var cur = read_confined_regular(cp)
        if cur[0] != SAFE_FS_OK:
            return (False, path + (": file is gone" if cur[0] == SAFE_FS_MISSING else ": not a regular file"))
        if text_hash64(String(unsafe_from_utf8=cur[1])) != post_hash:
            return (False, path + " changed after the agent wrote it")
        var w = write_confined_durable(cp, old_text)
        if not w[0]:
            return (False, w[1])
        return (True, String(""))

    def queue_mcp_replay(
        mut self,
        client_key: Int,
        tool_name: String,
        args_json: String,
        step_id: UInt64,
        target_editor_id: UInt64 = 0,
    ):
        var ev = McpToolEvent(tool_name=tool_name, params_json=args_json)
        ev.client_key = client_key
        ev.mcp_client_key = client_key
        ev.replay_step_id = step_id
        ev.target_editor_id = target_editor_id
        self.mcp_replay_queue.append(ev^)

    def clear_mcp_replays(mut self):
        self.mcp_replay_queue.clear()

    def take_mcp_replays(mut self) -> List[McpToolEvent]:
        var out = List[McpToolEvent]()
        swap(out, self.mcp_replay_queue)
        return out^

    def ingest_mcp_events(mut self, var events: List[McpToolEvent]) -> Int:
        for i in range(len(events)):
            if not events[i].has_world_pos and len(events[i].affected_entities) > 0:
                var eid = events[i].affected_entities[0]
                if self.is_alive_id(eid):
                    events[i].world_pos = self.entities[eid].translation
                    events[i].has_world_pos = True
                    events[i].half_extents = self.entities[eid].collider_half_extents
        var n = self.agent_runtime.drain_mcp_events(
            self.agent_bus, events, self.toast_mgr, Float64(self.ui_time_sec)
        )
        self._stamp_approval_editor_ids()
        return n

    def user_edits_after_agent_steps(self, agent_id: UInt32, step_ids: List[UInt64]) -> Int:
        """How many of the user's own undo entries (origin 0) come after the earliest transaction of
        these agent steps. Those edits would be lost by a whole-world checkpoint revert."""
        var si = self.agent_bus.find_session_index(agent_id)
        if si < 0:
            return 0
        var first_tx = UInt64(0)
        var agent_txs = List[UInt64]()
        for k in range(len(self.agent_bus.sessions[si].steps)):
            ref st = self.agent_bus.sessions[si].steps[k]
            if st.tx_id == UInt64(0):
                continue
            agent_txs.append(st.tx_id)  # the agent's own steps are never "user edits"
            if st.step_id not in step_ids:
                continue
            if first_tx == UInt64(0) or st.tx_id < first_tx:
                first_tx = st.tx_id
        if first_tx == UInt64(0):
            # Ordinary MCP / ACP steps do not record their transaction. Fall back to the undo history's
            # origin tags: the agent's earliest entry still on the stack bounds where its work starts.
            # This can only over-count (block a revert that was safe), never miss a user edit.
            for i in range(len(self.undo_stack)):
                ref tx = self.undo_stack[i]
                if tx.agent_id == Int(agent_id) and (first_tx == UInt64(0) or tx.tx_id < first_tx):
                    first_tx = tx.tx_id
        if first_tx == UInt64(0):
            return 0
        var n = 0
        for i in range(len(self.undo_stack)):
            ref tx = self.undo_stack[i]
            if tx.tx_id > first_tx and tx.agent_id == 0 and tx.tx_id not in agent_txs:
                n += 1
        return n

    def begin_edit_interaction(mut self):
        """Called by a panel when one of its fields changed. Starts a new undo step only when a new
        interaction starts: a mouse drag is one interaction (the seq also moves on press/release), and
        so is a typing session in one focused text field, so typing a name is one undo step, not one
        per keystroke."""
        if self.ui_ctx.mouse_down_l:
            return
        var f = self.ui_ctx.focused_id
        if f != 0 and f == self._edit_focus_id:
            return
        self._edit_focus_id = f
        self.ui_edit_seq += 1

    def agent_for_mcp_client(mut self, client_key: Int, client_name: String, from_acp_agent: Bool = False) -> UInt32:
        """The agent session that owns an MCP connection. A connection adopts the Studio-launched ACP
        agent only when the host proved it comes from that agent's process tree (`from_acp_agent`, via
        `SO_PEERCRED`); any other connection gets its own session, so approvals, gate policy and theatre
        attribution never leak between agents. A new session starts with the approval policy of the
        agent selected in the Agents panel (Edits when none is), never with no gate at all."""
        var known = self.mcp_client_agents.get(client_key, UInt32(0))
        if known != 0 and self.agent_bus.find_session_index(known) >= 0:
            return known
        var aid = UInt32(0)
        var acp = self.agent_runtime.acp_agent_id
        if from_acp_agent and acp != 0 and self.agent_bus.find_session_index(acp) >= 0:
            var claimed = False
            for item in self.mcp_client_agents.items():
                if item.value == acp and item.key != client_key:
                    claimed = True
            if not claimed:
                aid = acp
        if aid == 0:
            var nm = client_name if client_name.byte_length() > 0 and client_name != "unknown-mcp-client" else (
                "MCP client " + String(client_key)
            )
            var policy = APPROVAL_EDITS
            var sel = self.agent_bus.find_session_index(self.agent_bus.selected_agent_id)
            if sel >= 0:
                policy = self.agent_bus.sessions[sel].approval_policy
            aid = self.agent_bus.create_session(ROLE_EXTERNAL_MCP, nm, policy)
        self.mcp_client_agents[client_key] = aid
        return aid

    def release_mcp_client(mut self, client_key: Int):
        """A connection closed: its pending approvals are rejected (there is nobody to answer), its key
        stops claiming an agent (so Studio's ACP agent is adopted again when it reconnects), and its
        session is removed from the Agents panel if it never did anything."""
        var aid = self.mcp_client_agents.get(client_key, UInt32(0))
        try:
            if client_key in self.mcp_client_agents:
                _ = self.mcp_client_agents.pop(client_key)
        except:
            pass
        var i = len(self.agent_bus.pending_approvals) - 1
        while i >= 0:
            ref pa = self.agent_bus.pending_approvals[i]
            if pa.source == APPROVAL_SRC_MCP_TOOL and pa.mcp_client_key == client_key and not pa.resolved:
                _ = self.agent_bus.resolve_approval(pa.approval_id, False, False, "Agent disconnected")
            i -= 1
        if aid == 0 or aid == self.agent_runtime.acp_agent_id:
            return
        var si = self.agent_bus.find_session_index(aid)
        if si >= 0 and len(self.agent_bus.sessions[si].steps) == 0:
            _ = self.agent_bus.sessions.pop(si)
            if self.agent_bus.selected_agent_id == aid:
                self.agent_bus.selected_agent_id = self.agent_bus.sessions[0].agent_id if len(self.agent_bus.sessions) > 0 else UInt32(0)

    def reject_all_mcp_approvals(mut self, reason: String):
        """Rejects every queued MCP approval (used when the scene they were made against is replaced)."""
        var i = len(self.agent_bus.pending_approvals) - 1
        while i >= 0:
            ref pa = self.agent_bus.pending_approvals[i]
            if pa.source == APPROVAL_SRC_MCP_TOOL and not pa.resolved:
                _ = self.agent_bus.resolve_approval(pa.approval_id, False, False, reason)
            i -= 1
        self.clear_mcp_replays()

    def _stamp_approval_editor_ids(mut self):
        """Pins each newly queued approval ghost to its entity's stable `editor_id`, so approving it
        later cannot act on a different entity that reused the slot in the meantime."""
        for i in range(len(self.agent_bus.pending_approvals)):
            ref pa = self.agent_bus.pending_approvals[i]
            if pa.ghost.editor_id == 0 and pa.ghost.entity_id >= 0:
                pa.ghost.editor_id = self.editor_id_of(pa.ghost.entity_id)
            if pa.target_editor_id == 0 and pa.source == APPROVAL_SRC_MCP_TOOL and pa.raw_payload_json.byte_length() > 0:
                # Non-ghost calls aimed at an entity are pinned too (an explicit editor_id is kept as is).
                var raw = List[UInt8](capacity=pa.raw_payload_json.byte_length())
                for b in pa.raw_payload_json.as_bytes():
                    raw.append(b)
                var d = parse_json(raw)
                if d.valid and d.object_get(d.root, "editor_id") < 0:
                    var e = d.integer(d.object_get(d.root, "entity_id"), -1)
                    if e >= 0 and self.is_alive_id(e):
                        pa.target_editor_id = self.editor_id_of(e)

    def update_follow_agent_camera(mut self, dt: Float32):
        if not self.agent_bus.should_follow_camera():
            return
        var safe_dt = Float32(0.0) if (not isfinite(dt) or dt < Float32(0.0)) else min(dt, Float32(0.1))
        var alpha = Float32(1.0) if self.anim_mode == UI_ANIM_INSTANT else min(Float32(1.0), safe_dt * Float32(6.0))
        self.cam_target = self.cam_target + (self.agent_bus.focus_target_pos - self.cam_target) * alpha
        # Offscreen panel-scoped viewports center directly on the pane rect (zero shoulder_offset workaround).
        self.camera_rig.shoulder_offset = Vec3()
        self.camera_rig.update(self._cam_dummy_world, self.cam_target, safe_dt)
        self._sync_from_camera_rig()

    def ensure_memory_loaded(mut self, root_override: String = ""):
        """Ensures `AgentMemoryStore` (including persisted `baseline_snap` & `last_diff`) and `AgentCritic`
        ratchet baselines + last verdict are loaded from `.flint/memory/` (`#090`)."""
        var eff_root = root_override if root_override.byte_length() > 0 else self.project_root
        if eff_root.byte_length() == 0:
            eff_root = self.agent_runtime.workspace_root
        var mem_dir = String("")
        if not self.app.resources.has[AgentMemoryStore]():
            var store = AgentMemoryStore(eff_root)
            _ = store.load_from_disk(eff_root)
            mem_dir = store.memory_dir(eff_root)
            if mem_dir.byte_length() > 0:
                _ = load_memory_scene_state(store, mem_dir)
            if self.agent_runtime.memory_digest.byte_length() == 0:
                self.agent_runtime.memory_digest = store.render_digest_preserving_query()
            self.app.insert_resource(store^)
        else:
            var mem_opt = self.app.resources.get_ptr_mut[AgentMemoryStore]()
            if mem_opt:
                ref st = mem_opt.value()[unsafe_offset=0]
                if not st.loaded:
                    _ = st.load_from_disk(eff_root)
                mem_dir = st.memory_dir(eff_root)
                if mem_dir.byte_length() > 0 and not st.has_baseline_snap:
                    _ = load_memory_scene_state(st, mem_dir)
                if self.agent_runtime.memory_digest.byte_length() == 0:
                    self.agent_runtime.memory_digest = st.render_digest_preserving_query()
        if not self.app.resources.has[AgentCritic]():
            var critic = AgentCritic()
            if mem_dir.byte_length() > 0:
                _ = critic.load_baselines(mem_dir)
                _ = load_critic_verdict_state(
                    critic, self.last_web_preview_source, self.last_web_parity_flip, mem_dir
                )
            self.app.insert_resource(critic^)
        elif mem_dir.byte_length() > 0:
            var c_opt = self.app.resources.get_ptr_mut[AgentCritic]()
            if c_opt and not c_opt.value()[unsafe_offset=0].has_baseline:
                _ = c_opt.value()[unsafe_offset=0].load_baselines(mem_dir)
                _ = load_critic_verdict_state(
                    c_opt.value()[unsafe_offset=0],
                    self.last_web_preview_source,
                    self.last_web_parity_flip,
                    mem_dir,
                )

    def _capture_director_checkpoint(mut self, label: String) -> Tuple[UInt64, Int]:
        """Snapshots the live world into `agent_checkpoints` for multi-step Director/Critic rollback."""
        var tx_id = max(UInt64(1), self._next_tx_id)
        self._critic_checkpoint_seq += 1
        var step_id = self._critic_checkpoint_seq
        var raw = self._capture_world_blob()
        _ = self.record_agent_step_checkpoint(tx_id, -1, 0, step_id, raw, raw, label)
        return (tx_id, step_id)

    def rollback_to_checkpoint(mut self, target_tx_id: UInt64, target_step_id: Int = -1) -> Int:
        """Multi-step rollback via `AgentCheckpointLog` and `undo_stack` back to `(target_tx_id, target_step_id)`."""
        var rolled = 0
        var restored_blob = False
        if target_step_id >= 0:
            var cp = self.agent_checkpoints.get_step_pre_bytes(target_step_id)
            if cp[0] and len(cp[1]) > 0:
                restored_blob = self._restore_world_blob(cp[1])
                if restored_blob:
                    rolled += 1
        if not restored_blob and target_tx_id != UInt64(0):
            var ci = self.agent_checkpoints.find_by_tx(target_tx_id)
            if ci >= 0:
                var sid = self.agent_checkpoints.entries[ci].step_id
                var cp = self.agent_checkpoints.get_step_pre_bytes(sid)
                if cp[0] and len(cp[1]) > 0:
                    restored_blob = self._restore_world_blob(cp[1])
                    if restored_blob:
                        rolled += 1

        if restored_blob:
            # Trim undo transactions recorded at or after `target_tx_id` so undo history matches restored world
            if target_tx_id != UInt64(0):
                while len(self.undo_stack) > 0 and self.undo_stack[len(self.undo_stack) - 1].tx_id >= target_tx_id:
                    _ = self.undo_stack.pop()
                    rolled += 1
            self.mark_dirty(True)
            self.invalidate_capture_cache()
            return rolled

        # Fallback when checkpoint blob wasn't recorded: pop EVERY transaction back to `target_tx_id`!
        if target_tx_id != UInt64(0):
            while len(self.undo_stack) > 0 and self.undo_stack[len(self.undo_stack) - 1].tx_id >= target_tx_id:
                if not self.undo():
                    break
                rolled += 1
        elif len(self.undo_stack) > 0:
            if self.undo():
                rolled += 1
        if rolled > 0:
            self.invalidate_capture_cache()
        return rolled

    def capture_scene_snapshot_digest(
        self,
        label: String = "live",
        floating_count: Int = 0,
        penetration_count: Int = 0,
    ) -> SceneSnapshotDigest:
        """Captures a lightweight semantic `SceneSnapshotDigest` of the live Studio scene."""
        var snap = SceneSnapshotDigest(label)
        snap.mood_name = self.art_env.mood_name
        snap.exposure = self.art_env.exposure
        snap.fog_density = self.art_env.fog_density
        snap.floating_count = floating_count
        snap.penetration_count = penetration_count
        snap.state_hash = self.state_hash()
        for i in range(len(self.entities)):
            ref e = self.entities[i]
            if not e.alive:
                continue
            snap.entities.append(
                SceneEntitySnap(
                    self.editor_id_of(i),
                    e.name,
                    e.translation,
                    e.scale,
                    e.material_id,
                    e.visible,
                    e.enabled,
                )
            )
        return snap^

    @staticmethod
    def _parse_u64_hash_str(raw: String) -> UInt64:
        var s = String(raw.strip())
        if s.byte_length() == 0:
            return UInt64(0)
        var b = s.as_bytes()
        var is_hex = len(b) > 2 and b[0] == 48 and (b[1] == 120 or b[1] == 88)
        var start = 2 if is_hex else 0
        if not is_hex:
            for i in range(len(b)):
                var c = b[i]
                if (c >= 97 and c <= 102) or (c >= 65 and c <= 70):
                    is_hex = True
                    break
        var acc = UInt64(0)
        for i in range(start, len(b)):
            var c = b[i]
            if is_hex:
                var d: UInt64
                if c >= 48 and c <= 57:
                    d = UInt64(c - 48)
                elif c >= 97 and c <= 102:
                    d = UInt64(10 + (c - 97))
                elif c >= 65 and c <= 70:
                    d = UInt64(10 + (c - 65))
                else:
                    return UInt64(0)
                acc = (acc << UInt64(4)) | d
            else:
                if c < 48 or c > 57:
                    return UInt64(0)
                acc = acc * UInt64(10) + UInt64(c - 48)
        return acc

    def dispatch_director_stage(mut self, stage_id: Int) -> Bool:
        """Checkpoints the scene, switches ACP role to `stage_id`'s specialist, and dispatches a live ACP turn."""
        if not self.app.resources.has[DirectorGraph]():
            return False
        self.ensure_memory_loaded()
        var stage_goal = String("")
        var d_peek = self.app.resources.get_ptr[DirectorGraph]()
        if d_peek and stage_id >= 0 and stage_id < len(d_peek.value()[unsafe_offset=0].nodes):
            stage_goal = (
                d_peek.value()[unsafe_offset=0].nodes[stage_id].name
                + " "
                + d_peek.value()[unsafe_offset=0].nodes[stage_id].prompt_template
            )
        var pre_snap = self.capture_scene_snapshot_digest("stage_" + String(stage_id) + "_start")
        var m_opt = self.app.resources.get_ptr_mut[AgentMemoryStore]()
        if m_opt:
            m_opt.value()[unsafe_offset=0].set_baseline_snapshot(pre_snap^)
            m_opt.value()[unsafe_offset=0].set_active_query(stage_goal)
            self.agent_runtime.memory_digest = m_opt.value()[unsafe_offset=0].build_preamble_digest(
                1400, stage_goal
            )
        var cp = self._capture_director_checkpoint("Director stage " + String(stage_id))
        var extra = self.compose_agent_prompt(stage_goal, False)
        var d_opt = self.app.resources.get_ptr_mut[DirectorGraph]()
        if not d_opt:
            return False
        var rc = self.agent_runtime.submit_director_stage(
            d_opt.value()[unsafe_offset=0],
            stage_id,
            cp[0],
            cp[1],
            self.agent_bus,
            self.toast_mgr,
            Float64(self.ui_time_sec),
            extra_context=extra,
            defer_start=True,
        )
        if rc >= 0:
            # Wire pooled `acp_pool[idx]` (`PooledAcpSlot`) with `FLINT_MCP_HMAC_SECRET_FD` + `SO_PEERCRED` PID binding
            var idx = self.agent_runtime.active_pool_idx
            if idx >= 0 and idx < len(self.agent_runtime.acp_pool):
                var sid = self.agent_runtime.acp_pool[idx].session_id
                var s_fd = provision_hmac_secret_fd(self.agent_runtime.acp_pool[idx].auth)
                if s_fd >= 0:
                    self._director_secret_fds.append(s_fd)
                    self.agent_runtime.acp_pool[idx].secret_fd = s_fd
                var exe_p = self.agent_runtime.flint_bin_path
                var sock_p = self.agent_runtime.mcp_socket_path
                var peer_auth = self.agent_runtime.acp_pool[idx].auth.clone_peer()
                self.agent_runtime.acp_pool[idx].client.configure_studio_mcp_socket_auth(
                    exe_p,
                    sock_p,
                    peer_auth^,
                )
                self.agent_runtime.acp_pool[idx].client.mcp_servers_json = format_mcp_servers_with_secret_fd(
                    exe_p, sock_p, s_fd, sid
                )
                _ = self.agent_runtime.start_pooled_slot(
                    idx,
                    self.agent_bus,
                    self.toast_mgr,
                    Float64(self.ui_time_sec),
                )
                var child_pid = Int(self.agent_runtime.acp_pool[idx].client.proc.pid)
                _ = d_opt.value()[unsafe_offset=0].bind_session_peer_pid(sid, child_pid, s_fd)
            self._agent_turn_tx_mark = self._next_tx_id
            self._agent_turn_history_mark = self._user_history_seq
            return True
        return False

    def dispatch_director_ready_stages(mut self) -> Int:
        """Launches ALL ready, domain-compatible `DirectorGraph` stages concurrently across `acp_pool` slots (`#089`).

        Uses `DirectorGraph.ready_stages()` and re-checks `can_start_stage(sid)` before each launch
        so disjoint-domain stages fan out in parallel while conflicting domains wait cleanly.
        Returns the number of stages dispatched.
        """
        if not self.app.resources.has[DirectorGraph]():
            return 0
        var ready = List[Int]()
        var d_peek = self.app.resources.get_ptr[DirectorGraph]()
        if d_peek:
            ready = d_peek.value()[unsafe_offset=0].ready_stages()
        var launched = 0
        for ri in range(len(ready)):
            var sid = ready[ri]
            var can_go = False
            var d_chk = self.app.resources.get_ptr[DirectorGraph]()
            if d_chk:
                can_go = d_chk.value()[unsafe_offset=0].can_start_stage(sid)[0]
            if not can_go:
                continue
            if self.dispatch_director_stage(sid):
                launched += 1
        return launched

    def match_pool_slot_for_peer_pid(self, peer_pid: Int) -> Int:
        """Matches a `SO_PEERCRED` socket peer PID strictly against live `acp_pool[idx]` process trees."""
        if peer_pid <= 0:
            return -1
        for i in range(len(self.agent_runtime.acp_pool)):
            var ppid = Int(self.agent_runtime.acp_pool[i].client.proc.pid)
            if ppid > 0 and (peer_pid == ppid or pid_is_descendant_of(peer_pid, ppid)):
                return i
        return -1

    def close_director_secret_fds(mut self):
        """Closes all provisioned `FLINT_MCP_HMAC_SECRET_FD` pipe descriptors cleanly."""
        for i in range(len(self._director_secret_fds)):
            close_hmac_secret_fd(self._director_secret_fds[i])
        self._director_secret_fds.clear()
        for i in range(len(self.agent_runtime.acp_pool)):
            self.agent_runtime.acp_pool[i].secret_fd = -1

    def _sync_coop_entity_bindings(mut self):
        """Binds every live Studio entity's ECS handle to its persistent `editor_id` inside `StudioCoopBridge`
        so `EDLT` v2 ops and `FLAD` v1 incremental autosave deltas survive crash recovery and peer sync."""
        self._ensure_editor_ids()
        for i in range(len(self.entities)):
            if not self.is_alive_id(i):
                continue
            var eh = self.resolve_entity(i)
            var ed_id = self.editor_id_of(i)
            if eh.valid() and ed_id != UInt64(0):
                self.coop_bridge.bind_entity(eh, ed_id)

    def _apply_coop_component_patch_to_entity(
        mut self, e: Entity, comp_name: String, patch_json: String
    ) -> Bool:
        return ecs_apply_coop_component_patch(self.app.world, e, comp_name, patch_json)

    def _stamp_diffed_bcmp_on_top_or_new[
        C: SerializableComponent
    ](mut self, entity_id: Int, eh: Entity, comp: C, now_ms: UInt64, label: String) -> Bool:
        """Emits a diffed binary `BCMP` patch for `comp`, attaching it to the top undo transaction
        on `entity_id` (preserving initial `before_edlt_v2_op` + multi-op batches, `#101`) or pushing a new tx."""
        var n_undo = len(self.undo_stack)
        if (
            n_undo > 0
            and self.undo_stack[n_undo - 1].entity_id == entity_id
            and self.undo_stack[n_undo - 1].op == TX_PATCH_ENTITY
        ):
            return self.coop_bridge.stamp_existing_tx_diffed_binary_component[C](
                eh, comp, now_ms, self.undo_stack[n_undo - 1]
            )
        var tx = EditorTransaction(TX_PATCH_ENTITY, entity_id, label if label.byte_length() > 0 else String("Coop BCMP"))
        tx.tx_id = self._next_tx_id
        if self.coop_bridge.stamp_existing_tx_diffed_binary_component[C](eh, comp, now_ms, tx):
            self._next_tx_id += UInt64(1)
            self.undo_stack.append(tx^)
            self.redo_stack.clear()
            self._enforce_undo_budget()
            return True
        return False

    def _broadcast_entity_components_coop(mut self, entity_id: Int, label: String = ""):
        """Broadcasts ONLY changed live ECS component edits on `entity_id` via diffed binary `BCMP`
        `EDLT_OP_PATCH_COMPONENT` patches (zero JSON builders, zero unchanged-component traffic, `#101`)."""
        if self._applying_remote_coop or not self.is_alive_id(entity_id):
            return
        self._sync_coop_entity_bindings()
        var eh = self.resolve_entity(entity_id)
        if not eh.valid():
            return
        var now_ms = UInt64(max(1, Int(self.ui_time_sec * Float32(1000.0))))
        var lp = self.app.world.get_ptr[PointLightComponent](eh)
        if lp:
            _ = self._stamp_diffed_bcmp_on_top_or_new[PointLightComponent](
                entity_id, eh, lp.value()[unsafe_offset=0].copy(), now_ms, label
            )
        var slp = self.app.world.get_ptr[SpotLightComponent](eh)
        if slp:
            _ = self._stamp_diffed_bcmp_on_top_or_new[SpotLightComponent](
                entity_id, eh, slp.value()[unsafe_offset=0].copy(), now_ms, label
            )
        var cp = self.app.world.get_ptr[CameraComponent](eh)
        if cp:
            _ = self._stamp_diffed_bcmp_on_top_or_new[CameraComponent](
                entity_id, eh, cp.value()[unsafe_offset=0].copy(), now_ms, label
            )
        var sp = self.app.world.get_ptr[StudioStyleComponent](eh)
        if sp:
            _ = self._stamp_diffed_bcmp_on_top_or_new[StudioStyleComponent](
                entity_id, eh, sp.value()[unsafe_offset=0].copy(), now_ms, label
            )
        var rbp = self.app.world.get_ptr[RigidBodyComponent](eh)
        if rbp:
            _ = self._stamp_diffed_bcmp_on_top_or_new[RigidBodyComponent](
                entity_id, eh, rbp.value()[unsafe_offset=0].copy(), now_ms, label
            )
        var col_p = self.app.world.get_ptr[ColliderComponent](eh)
        if col_p:
            _ = self._stamp_diffed_bcmp_on_top_or_new[ColliderComponent](
                entity_id, eh, col_p.value()[unsafe_offset=0].copy(), now_ms, label
            )
        var env_p = self.app.world.get_ptr[EnvironmentComponent](eh)
        if env_p:
            _ = self._stamp_diffed_bcmp_on_top_or_new[EnvironmentComponent](
                entity_id, eh, env_p.value()[unsafe_offset=0].copy(), now_ms, label
            )

    def _apply_coop_post_ingest(mut self):
        """Propagates remote entity meta names, inbound `EDLT_OP_PATCH_COMPONENT` patches,
        `StudioArtEnvState` patches, and F6 tweaks into Studio's live ECS world."""
        self._applying_remote_coop = True
        for i in range(len(self.entities)):
            if not self.is_alive_id(i):
                continue
            var eh = self.resolve_entity(i)
            if eh.valid():
                var cid_opt = self.coop_bridge.entity_to_coop.get(eh.to_bits())
                if cid_opt:
                    var nm_opt = self.coop_bridge.entity_meta_names.get(cid_opt.value())
                    if nm_opt and nm_opt.value().byte_length() > 0:
                        self.entities[i].name = nm_opt.value()
                        var mp = self.app.world.get_ptr_mut[StudioEntityMetaComponent](eh)
                        if mp:
                            mp.value()[unsafe_offset=0].name = nm_opt.value()
        # Drain and apply inbound remote `EDLT_OP_PATCH_COMPONENT` JSON edits directly onto ECS components
        var pending_comps = self.coop_bridge.pending_component_applies.copy()
        self.coop_bridge.pending_component_applies.clear()
        for ci in range(len(pending_comps)):
            var cid = pending_comps[ci][0]
            var cname = pending_comps[ci][1]
            var pjson = pending_comps[ci][2]
            var bits_opt = self.coop_bridge.coop_to_entity.get(cid)
            if bits_opt:
                _ = self._apply_coop_component_patch_to_entity(Entity.from_bits(bits_opt.value()), cname, pjson)
            else:
                var slot = self.editor_id_slots.get(cid)
                if slot and self.is_alive_id(slot.value()):
                    _ = self._apply_coop_component_patch_to_entity(self.resolve_entity(slot.value()), cname, pjson)
        # Drain inbound generic binary `BCMP` component patches for core Studio/ECS `SerializableComponent`s (#101)
        if len(self.coop_bridge.pending_binary_component_applies) > 0:
            _ = self.coop_bridge.drain_binary_component_applies[LocalTransform](self.app.world)
            _ = self.coop_bridge.drain_binary_component_applies[MaterialOverrideComponent](self.app.world)
            _ = self.coop_bridge.drain_binary_component_applies[StudioEntityMetaComponent](self.app.world)
            _ = self.coop_bridge.drain_binary_component_applies[StudioStyleComponent](self.app.world)
            _ = self.coop_bridge.drain_binary_component_applies[RigidBodyComponent](self.app.world)
            _ = self.coop_bridge.drain_binary_component_applies[ColliderComponent](self.app.world)
            _ = self.coop_bridge.drain_binary_component_applies[PointLightComponent](self.app.world)
            _ = self.coop_bridge.drain_binary_component_applies[SpotLightComponent](self.app.world)
            _ = self.coop_bridge.drain_binary_component_applies[CameraComponent](self.app.world)
            _ = self.coop_bridge.drain_binary_component_applies[EnvironmentComponent](self.app.world)
        var synced = apply_coop_env_and_tweaks(self.coop_bridge, self.art_env, self.pie_tweaks)
        if synced[0]:
            self.apply_art_env_to_renderer()
        self._applying_remote_coop = False
        self._sync_compat_view()
        self.invalidate_capture_cache()

    def start_coop_udp(mut self, port: Int = 0, loopback_only: Bool = True) -> Bool:
        """Starts the non-blocking `StudioCoopTransport` UDP socket for live multi-user replication."""
        return self.coop_transport.bind_local(port, loopback_only)

    def connect_coop_peer_ipv4(mut self, a: Int, b: Int, c: Int, d: Int, port: Int):
        """Registers a remote peer UDP endpoint for `EDLT` v2 op & 20 Hz presence replication."""
        self.coop_transport.add_peer_ipv4(a, b, c, d, port)

    @staticmethod
    def _parse_int_or_default(s: String, fallback: Int) -> Int:
        var t = String(s.strip())
        if t.byte_length() == 0:
            return fallback
        try:
            return Int(t)
        except:
            return fallback

    def configure_coop_from_args(mut self, args: List[String]) -> Bool:
        """Parses Studio CLI co-op arguments (`--coop-ed-seed <hex64>`, `--coop-ed-pin <hex64>`,
        `--coop-host <port>`, `--coop-port <port>`, `--coop-peer <a.b.c.d:port>`).
        Identity/pin flags are applied in pass 1 before binding/connecting in pass 2 (`#094`)."""
        var did = False
        # Pass 1: Ed25519 identity seed & remote pubkey pin (fail-closed Noise-PFS)
        var i = 0
        while i < len(args):
            var arg = args[i]
            if arg == "--coop-ed-seed" and i + 1 < len(args):
                if self.coop_transport.set_ed25519_seed_hex(args[i + 1]):
                    did = True
                i += 2
                continue
            elif arg == "--coop-ed-pin" and i + 1 < len(args):
                if self.coop_transport.set_expected_peer_ed_pub_hex(args[i + 1]):
                    did = True
                i += 2
                continue
            i += 1
        # Pass 2: Bind local Noise-PFS NetHub and connect peers
        i = 0
        while i < len(args):
            var arg = args[i]
            if (arg == "--coop-host" or arg == "--coop-port") and i + 1 < len(args):
                var port = Self._parse_int_or_default(args[i + 1], 0)
                if self.start_coop_udp(port, loopback_only=(arg == "--coop-port")):
                    if arg == "--coop-host":
                        self.coop_transport.is_authoritative_host = True
                    did = True
                i += 2
                continue
            elif arg == "--coop-peer" and i + 1 < len(args):
                var spec = args[i + 1]
                var colon = spec.rfind(":")
                if colon > 0 and colon + 1 < spec.byte_length():
                    var host_s = String(spec[byte=:colon])
                    var port = Self._parse_int_or_default(String(spec[byte=colon + 1 :]), 0)
                    var parts = host_s.split(".")
                    if len(parts) == 4 and port > 0:
                        var a = Self._parse_int_or_default(String(parts[0]), -1)
                        var b = Self._parse_int_or_default(String(parts[1]), -1)
                        var c = Self._parse_int_or_default(String(parts[2]), -1)
                        var d = Self._parse_int_or_default(String(parts[3]), -1)
                        if a >= 0 and b >= 0 and c >= 0 and d >= 0:
                            if not self.coop_transport.bound:
                                _ = self.start_coop_udp(0, loopback_only=(a == 127))
                            self.connect_coop_peer_ipv4(a, b, c, d, port)
                            self.coop_peer_input = spec
                            did = True
                i += 2
                continue
            i += 1
        return did

    def broadcast_component_patch_coop(mut self, eid: Int, comp_kind: String, patch_json: String) -> Bool:
        """Emits an `EDLT_OP_PATCH_COMPONENT` into `StudioCoopBridge` and stamps/coalesces
        `self.undo_stack.last()` (never discarding a dummy transaction)."""
        if self._applying_remote_coop or not self.is_alive_id(eid):
            return False
        self._sync_coop_entity_bindings()
        var eh = self.resolve_entity(eid)
        if not eh.valid():
            return False
        var now_ms = UInt64(max(1, Int(self.ui_time_sec * Float32(1000.0))))
        var cid = self.editor_id_of(eid)
        var map_key = String(cid) + ":" + comp_kind
        var prev_opt = self.coop_bridge.component_patches.get(map_key)
        var prev_j = prev_opt.value() if prev_opt else String("{}")
        var lbl = "Coop Component " + comp_kind
        var n_undo = len(self.undo_stack)
        if n_undo > 0 and self.undo_stack[n_undo - 1].entity_id == eid and self.undo_stack[n_undo - 1].op == TX_PATCH_ENTITY:
            var last_i = n_undo - 1
            var preserve_before = (
                self.undo_stack[last_i].hlc_ms != UInt64(0)
                and len(self.undo_stack[last_i].before_edlt_v2_op) > 0
                and self.undo_stack[last_i].label == lbl
            )
            var saved_before = self.undo_stack[last_i].before_edlt_v2_op.copy() if preserve_before else List[UInt8]()
            var ok = self.coop_bridge.stamp_existing_tx_component_patch(
                eh, comp_kind, prev_j, patch_json, now_ms, self.undo_stack[last_i]
            )
            if ok and preserve_before:
                self.undo_stack[last_i].before_edlt_v2_op = saved_before^
            return ok
        var tx = EditorTransaction(TX_PATCH_ENTITY, eid, lbl)
        tx.tx_id = self._next_tx_id
        self._next_tx_id += UInt64(1)
        var ok = self.coop_bridge.stamp_existing_tx_component_patch(
            eh, comp_kind, prev_j, patch_json, now_ms, tx
        )
        if ok:
            self.undo_stack.append(tx^)
            self.redo_stack.clear()
            self._enforce_undo_budget()
        return ok

    def broadcast_art_env_coop(mut self):
        """Emits an `EDLT_OP_ENV_PATCH` capturing `self.art_env` into `StudioCoopBridge` and
        stamps/coalesces `self.undo_stack.last()` (never pushes undo while `_suppress_undo_record`)."""
        if self._applying_remote_coop or self._suppress_undo_record:
            return
        var now_ms = UInt64(max(1, Int(self.ui_time_sec * Float32(1000.0))))
        var prev = self.coop_bridge.latest_env_patch
        var next_j = encode_studio_art_env_patch(self.art_env)
        if next_j != prev:
            var lbl = String("Coop Env")
            var n_undo = len(self.undo_stack)
            if n_undo > 0 and self.undo_stack[n_undo - 1].label == lbl and self.undo_stack[n_undo - 1].entity_id == 0:
                var last_i = n_undo - 1
                var saved_before = self.undo_stack[last_i].before_edlt_v2_op.copy()
                if self.coop_bridge.stamp_existing_tx_env_patch(prev, next_j, now_ms, self.undo_stack[last_i]):
                    if len(saved_before) > 0:
                        self.undo_stack[last_i].before_edlt_v2_op = saved_before^
                return
            var tx = EditorTransaction(TX_PATCH_ENTITY, 0, lbl)
            tx.tx_id = self._next_tx_id
            self._next_tx_id += UInt64(1)
            if self.coop_bridge.stamp_existing_tx_env_patch(prev, next_j, now_ms, tx):
                self.undo_stack.append(tx^)
                self.redo_stack.clear()
                self._enforce_undo_budget()

    def broadcast_tweak_coop(mut self, key: String, val: Float32):
        """Emits an `EDLT_OP_TWEAK_SET` for a live F6 tweak mutation into `StudioCoopBridge` and
        stamps/coalesces `self.undo_stack.last()`."""
        if self._applying_remote_coop:
            return
        var now_ms = UInt64(max(1, Int(self.ui_time_sec * Float32(1000.0))))
        var prev_opt = self.coop_bridge.synced_tweaks.get(key)
        var prev_v = prev_opt.value() if prev_opt else Float32(0.0)
        var lbl = "Coop Tweak " + key
        var n_undo = len(self.undo_stack)
        if n_undo > 0 and self.undo_stack[n_undo - 1].label == lbl and self.undo_stack[n_undo - 1].entity_id == 0:
            var last_i = n_undo - 1
            var saved_before = self.undo_stack[last_i].before_edlt_v2_op.copy()
            if self.coop_bridge.stamp_existing_tx_tweak_set(key, prev_v, val, now_ms, self.undo_stack[last_i]):
                if len(saved_before) > 0:
                    self.undo_stack[last_i].before_edlt_v2_op = saved_before^
            return
        var tx = EditorTransaction(TX_PATCH_ENTITY, 0, lbl)
        tx.tx_id = self._next_tx_id
        self._next_tx_id += UInt64(1)
        if self.coop_bridge.stamp_existing_tx_tweak_set(key, prev_v, val, now_ms, tx):
            self.undo_stack.append(tx^)
            self.redo_stack.clear()
            self._enforce_undo_budget()

    def set_coop_authoritative_host(mut self, enabled: Bool = True):
        """Marks this Studio instance as the authoritative co-op snapshot host for late-join/reconnect catch-up (`#101`)."""
        self.coop_transport.is_authoritative_host = enabled
        if enabled:
            self.refresh_coop_authoritative_snapshot()

    def refresh_coop_authoritative_snapshot(mut self):
        """Captures an authoritative `.flscnb` snapshot + `SART` metadata onto `self.coop_transport` (`#101`)."""
        self._sync_coop_entity_bindings()
        var base_b = self.scene.save_flscnb_bytes(self.app.world, self.registry)
        var comp_b = self._compose_flscnb_with_art_meta(base_b)
        var ep = self.scene_version if self.scene_version > UInt64(0) else UInt64(1)
        if comp_b[0]:
            self.coop_transport.set_authoritative_snapshot(ep, comp_b[1])
        else:
            self.coop_transport.set_authoritative_snapshot(ep, base_b)

    def _apply_pending_coop_snapshot(mut self) -> Bool:
        """Applies a reassembled late-join/reconnect `.flscnb` snapshot + ID map + tail ops (`#101`)."""
        var pend = self.coop_transport.take_pending_snapshot_apply()
        if not pend[0]:
            return False
        self._applying_remote_coop = True
        if len(pend[2]) > 0:
            try:
                _ = self.scene.load_flscnb_bytes(self.app.world, self.registry, pend[2], clear_existing=True)
            except:
                pass
            self._load_art_meta_from_flscnb(pend[2])
            self._sync_compat_view()
            self._sync_coop_entity_bindings()
        for bi in range(len(pend[3])):
            var bcid = pend[3][bi][0]
            if bcid != UInt64(0) and not (bcid in self.coop_bridge.coop_to_entity):
                self.coop_bridge.coop_to_entity[bcid] = pend[3][bi][1]
                self.coop_bridge.entity_to_coop[pend[3][bi][1]] = bcid
        for ti in range(len(pend[4])):
            _ = self.coop_bridge.apply_verified_remote_op(self.app.world, pend[4][ti])
        self._applying_remote_coop = False
        self._apply_coop_post_ingest()
        self.scene_version = max(self.scene_version, pend[1])
        return True

    def pump_coop_transport(mut self, dt: Float32) -> Tuple[Int, Int, Int]:
        """Ticks the live multi-peer `StudioCoopTransport` UDP send/recv pump, catch-up sync, & 20 Hz presence."""
        if not self.coop_transport.bound:
            return (0, 0, 0)
        self._sync_coop_entity_bindings()
        if self.coop_transport.is_authoritative_host and (
            self.scene_version > self.coop_transport.authoritative_epoch
            or (len(self.coop_transport.authoritative_snapshot_flscnb) == 0 and self.live_entity_count() > 0)
        ):
            self.refresh_coop_authoritative_snapshot()
        var now_ms = UInt64(max(1, Int(self.ui_time_sec * Float32(1000.0))))
        var pres = CoopPeerPresence()
        pres.peer_id = self.coop_bridge.oplog.peer_id
        pres.actor_kind = ACTOR_HUMAN
        pres.cam_eye = self.cam_pos
        pres.cam_target = self.cam_target
        pres.fov_y_deg = self.fov_y_deg
        if self.selected_entity_id >= 0 and self.is_alive_id(self.selected_entity_id):
            pres.selected_entity_id = self.editor_id_of(self.selected_entity_id)
            pres.gizmo_pos = self.entities[self.selected_entity_id].translation
        var res = self.coop_transport.pump_frame(
            self.coop_bridge, self.app.world, dt, now_ms, pres
        )
        var applied_snap = self._apply_pending_coop_snapshot()
        if res[1] > 0 and not applied_snap:
            self._apply_coop_post_ingest()
        return res

    def ingest_coop_batch(mut self, batch_bytes: List[UInt8]) -> Int:
        """Applies a remote causal `EDLT` v2 co-op batch directly into Studio's live ECS world,
        entity metadata views, `StudioArtEnvState`, and F6 tweak values."""
        self._sync_coop_entity_bindings()
        var now_ms = UInt64(max(0, Int(self.ui_time_sec * Float32(1000.0))))
        var applied = self.coop_bridge.ingest_remote_batch(self.app.world, batch_bytes, now_ms)
        if applied > 0:
            self._apply_coop_post_ingest()
        return applied

    def ingest_recovery_delta_batch(mut self, batch_bytes: List[UInt8]) -> Int:
        """Replays a local CRC32-verified plaintext `FLAD` crash-recovery delta batch into Studio's
        live ECS world even while Noise-PFS AEAD is active on network co-op (`#094`/`#101`)."""
        self._sync_coop_entity_bindings()
        var now_ms = UInt64(max(0, Int(self.ui_time_sec * Float32(1000.0))))
        var applied = self.coop_bridge.ingest_local_recovery_batch(self.app.world, batch_bytes, now_ms)
        if applied > 0:
            self._apply_coop_post_ingest()
        return applied

    def drain_coop_outbound_batches(mut self, mtu_bytes: Int = 1180) -> List[List[UInt8]]:
        """Drains pending local `EDLT` v2 co-op edit batches ready for UDP peer replication."""
        return self.coop_bridge.drain_outbound_batches(mtu_bytes)

    def install_coop_noise_pfs_session(
        mut self,
        tx_key: AeadKey,
        rx_key: AeadKey,
        remote_peer_id: UInt16,
        remote_auth_client_id: UInt64,
        caps: UInt32 = OP_CAP_DEFAULT_NON_ADMIN,
        enforce_ownership: Bool = True,
    ):
        """Installs a fail-closed Noise-PFS AEAD session on Studio's live co-op bridge & transport
        with non-admin default capabilities (`OP_CAP_ALL & ~OP_CAP_ADMIN_ANY_ENTITY`, `#094`)."""
        self.coop_transport.install_noise_pfs_session(
            self.coop_bridge,
            tx_key,
            rx_key,
            remote_peer_id,
            remote_auth_client_id,
            caps,
            enforce_ownership,
        )

    def pump_nethub_coop[
        T: NetTransport & Deinitable
    ](
        mut self,
        mut hub: NetHub[T],
        enforce_ownership: Bool = True,
        mtu_bytes: Int = 1180,
    ) -> Tuple[Int, Int, Int]:
        """Pumps live Studio co-op strictly through `pump_nethub_coop_authenticated` (Noise-PFS
        authenticated `NetHub` session path, `#094`) and applies inbound ECS/BCMP/meta/env/tweak ops."""
        self._sync_coop_entity_bindings()
        var now_ms = UInt64(max(1, Int(self.ui_time_sec * Float32(1000.0))))
        var res = pump_nethub_coop_authenticated(
            hub,
            self.coop_bridge,
            self.app.world,
            now_ms,
            enforce_ownership,
            mtu_bytes,
        )
        if res[1] > 0:
            self._apply_coop_post_ingest()
        return res

    def record_binary_component_patch_coop[
        C: SerializableComponent
    ](
        mut self,
        eid: Int,
        prev_comp: C,
        next_comp: C,
        label: String = "Coop Binary Component",
    ) -> Bool:
        """Applies `next_comp` to `eid` and records a generic binary `BCMP` component patch on
        `self.coop_bridge` + `self.undo_stack` for Noise-PFS replication & selective undo (`#101`)."""
        if self._applying_remote_coop or not self.is_alive_id(eid):
            return False
        self._sync_coop_entity_bindings()
        var eh = self.resolve_entity(eid)
        if not eh.valid():
            return False
        var now_ms = UInt64(max(1, Int(self.ui_time_sec * Float32(1000.0))))
        _ = self.app.world.insert[C](eh, next_comp.copy())
        var ok = self.coop_bridge.record_binary_component_patch[C](
            eh, prev_comp, next_comp, now_ms, self.undo_stack, label
        )
        if ok:
            var n = len(self.undo_stack)
            if n > 0:
                self.undo_stack[n - 1].entity_id = eid
                self.undo_stack[n - 1].tx_id = self._next_tx_id
                self._next_tx_id += UInt64(1)
            self.redo_stack.clear()
            self._enforce_undo_budget()
            self._sync_compat_view_entity(eid)
            self.invalidate_capture_cache()
            self.mark_dirty(True)
        return ok

    def drain_binary_component_applies_coop[C: SerializableComponent](mut self) -> Int:
        """Drains pending `BCMP` binary component ops for `C` into `self.app.world` and syncs Studio view (`#101`)."""
        self._sync_coop_entity_bindings()
        var n = self.coop_bridge.drain_binary_component_applies[C](self.app.world)
        if n > 0:
            self._sync_compat_view()
            self.invalidate_capture_cache()
        return n

    def broadcast_meta_rename_coop(mut self, eid: Int, prev_name: String, new_name: String) -> Bool:
        """Records an `EDLT_OP_PATCH_META` rename op on `self.coop_bridge` + `self.undo_stack` (`#101`)."""
        if self._applying_remote_coop or not self.is_alive_id(eid) or prev_name == new_name:
            return False
        self._sync_coop_entity_bindings()
        var eh = self.resolve_entity(eid)
        if not eh.valid():
            return False
        var now_ms = UInt64(max(1, Int(self.ui_time_sec * Float32(1000.0))))
        var mp = self.app.world.get_ptr_mut[StudioEntityMetaComponent](eh)
        if mp:
            mp.value()[unsafe_offset=0].name = new_name
        self.entities[eid].name = new_name
        var rec = self.coop_bridge.record_meta_edit(eh, prev_name, new_name, now_ms, self.undo_stack)
        if rec[0]:
            var n = len(self.undo_stack)
            if n > 0:
                self.undo_stack[n - 1].entity_id = eid
                self.undo_stack[n - 1].tx_id = self._next_tx_id
                self._next_tx_id += UInt64(1)
            self.redo_stack.clear()
            self._enforce_undo_budget()
            self.scene_version += UInt64(1)
            self.mark_dirty(True)
        return rec[0]

    def selective_undo_local_peer(mut self) -> Bool:
        """Unified selective undo: reverts only this local peer's newest `EDLT` v2 transaction
        while pushing it onto `self.redo_stack` so `undo()` and `redo()` remain unified."""
        var now_ms = UInt64(max(1, Int(self.ui_time_sec * Float32(1000.0))))
        var res = self.coop_bridge.selective_undo_local_unified(
            self.app.world, self.undo_stack, self.redo_stack, now_ms
        )
        if res[0]:
            self._apply_coop_post_ingest()
            self.mark_dirty(True)
        return res[0]

    @staticmethod
    def _argb_to_linear_hdr_rgb(pixels: List[UInt32]) -> List[Float32]:
        """Converts packed ARGB8 pixels into exact IEC 61966-2-1 linear-light RGB `List[Float32]` (`#085`)."""
        var n = len(pixels)
        var out = List[Float32](capacity=n * 3)
        for i in range(n):
            var p = pixels[i]
            out.append(srgb_u8_to_linear(Int((p >> UInt32(16)) & UInt32(0xFF))))
            out.append(srgb_u8_to_linear(Int((p >> UInt32(8)) & UInt32(0xFF))))
            out.append(srgb_u8_to_linear(Int(p & UInt32(0xFF))))
        return out^

    def compute_web_preview_state_hash(self, w: Int = 0, h: Int = 0) -> UInt64:
        """Computes a deterministic FNV-1a state hash covering scene entities, camera, and
        lighting/mood for `.flint/web_preview.png` cache invalidation (`#090`)."""
        _ = w
        _ = h
        var sh = self.state_hash() ^ UInt64(0x9E3779B97F4A7C15)
        sh = (sh ^ self.scene_version) * UInt64(1099511628211)
        sh = (sh ^ UInt64(bitcast[DType.uint32](self.cam_pos.x))) * UInt64(1099511628211)
        sh = (sh ^ UInt64(bitcast[DType.uint32](self.cam_pos.y))) * UInt64(1099511628211)
        sh = (sh ^ UInt64(bitcast[DType.uint32](self.cam_pos.z))) * UInt64(1099511628211)
        sh = (sh ^ UInt64(bitcast[DType.uint32](self.cam_target.x))) * UInt64(1099511628211)
        sh = (sh ^ UInt64(bitcast[DType.uint32](self.cam_target.y))) * UInt64(1099511628211)
        sh = (sh ^ UInt64(bitcast[DType.uint32](self.cam_target.z))) * UInt64(1099511628211)
        sh = (sh ^ UInt64(bitcast[DType.uint32](self.fov_y_deg))) * UInt64(1099511628211)
        sh = (sh ^ UInt64(bitcast[DType.uint32](self.art_env.exposure))) * UInt64(1099511628211)
        sh = (sh ^ UInt64(bitcast[DType.uint32](self.art_env.ibl_intensity))) * UInt64(1099511628211)
        sh = (sh ^ UInt64(bitcast[DType.uint32](self.art_env.fog_density))) * UInt64(1099511628211)
        sh = (sh ^ UInt64(bitcast[DType.uint32](self.art_env.bloom_intensity))) * UInt64(1099511628211)
        var mb = self.art_env.mood_name.as_bytes()
        for i in range(len(mb)):
            sh = (sh ^ UInt64(mb[i])) * UInt64(1099511628211)
        return sh if sh != UInt64(0) else UInt64(1)

    @staticmethod
    def read_web_preview_hash(hash_path: String) -> UInt64:
        if hash_path.byte_length() == 0 or file_size(hash_path) <= 0:
            return UInt64(0)
        var raw = read_bytes(hash_path)
        var v = UInt64(0)
        var saw = False
        for i in range(len(raw)):
            var b = raw[i]
            if b >= UInt8(48) and b <= UInt8(57):
                v = v * UInt64(10) + UInt64(b - UInt8(48))
                saw = True
        return v if saw else UInt64(0)

    @staticmethod
    def write_web_preview_hash(hash_path: String, state_hash: UInt64) -> Bool:
        if hash_path.byte_length() == 0:
            return False
        var pdir = parent_directory(hash_path)
        if pdir.byte_length() > 0:
            _ = make_dirs(pdir)
        var s = String(state_hash)
        var sb = s.as_bytes()
        var out = List[UInt8](capacity=len(sb))
        for i in range(len(sb)):
            out.append(sb[i])
        return write_bytes(hash_path, out)

    @staticmethod
    def write_web_preview_meta(
        meta_path: String, source: String, state_hash: UInt64, w: Int, h: Int
    ) -> Bool:
        """Writes `.flint/web_preview.meta` provenance tag (`source="webgpu"` vs `"software_fallback"`, `#089`)."""
        if meta_path.byte_length() == 0 or source.byte_length() == 0:
            return False
        var pdir = parent_directory(meta_path)
        if pdir.byte_length() > 0 and pdir != ".":
            _ = make_dirs(pdir)
        var body = (
            '{"source":' + json_quote(source)
            + ',"state_hash":"' + String(state_hash) + '"'
            + ',"width":' + String(w)
            + ',"height":' + String(h) + "}\n"
        )
        var sb = body.as_bytes()
        var out = List[UInt8](capacity=len(sb))
        for i in range(len(sb)):
            out.append(sb[i])
        return write_bytes(meta_path, out)

    @staticmethod
    def read_web_preview_source(meta_path: String) -> String:
        """Reads the provenance `source` tag (`"webgpu"` | `"software_fallback"` | `""`) from `.flint/web_preview.meta` (`#089`)."""
        if meta_path.byte_length() == 0 or file_size(meta_path) <= 0:
            return String("")
        var raw = read_bytes(meta_path)
        if len(raw) == 0:
            return String("")
        var doc = parse_json(raw)
        if not doc.valid or doc.root < 0:
            return String("")
        return String(doc.text(doc.object_get(doc.root, "source"), "").strip()).lower()

    @staticmethod
    def read_web_preview_meta_state_hash(meta_path: String) -> UInt64:
        """Reads the provenance `state_hash` recorded in `.flint/web_preview.meta` (`#089`/`#090`)."""
        if meta_path.byte_length() == 0 or file_size(meta_path) <= 0:
            return UInt64(0)
        var raw = read_bytes(meta_path)
        if len(raw) == 0:
            return UInt64(0)
        var doc = parse_json(raw)
        if not doc.valid or doc.root < 0:
            return UInt64(0)
        var sh_n = doc.object_get(doc.root, "state_hash")
        if sh_n < 0:
            return UInt64(0)
        if doc.nodes[sh_n].kind == 3:
            return Self._parse_u64_hash_str(doc.text(sh_n, "0"))
        var iv = doc.integer(sh_n, 0)
        return UInt64(iv) if iv > 0 else UInt64(0)

    @staticmethod
    def verify_webgpu_capture_meta(
        meta_path: String, expected_state_hash: UInt64, hash_sidecar_path: String = ""
    ) -> Bool:
        """Fail-closed check: requires `source == "webgpu"` in `meta_path` AND matching `expected_state_hash` (`#089`/`#090`)."""
        if Self.read_web_preview_source(meta_path) != "webgpu":
            return False
        if expected_state_hash == UInt64(0):
            return True
        var meta_h = Self.read_web_preview_meta_state_hash(meta_path)
        var side_h = (
            Self.read_web_preview_hash(hash_sidecar_path)
            if hash_sidecar_path.byte_length() > 0
            else UInt64(0)
        )
        if meta_h != UInt64(0) and meta_h != expected_state_hash:
            return False
        if side_h != UInt64(0) and side_h != expected_state_hash:
            return False
        return meta_h == expected_state_hash or side_h == expected_state_hash

    @staticmethod
    def has_real_webgpu_preview(root: String, expected_state_hash: UInt64 = UInt64(0)) -> Bool:
        """Returns True ONLY when `.flint/web_preview.png` exists AND `.flint/web_preview.meta`
        carries `source="webgpu"` AND matching state hash when `expected_state_hash != 0` (`#089`/`#090`)."""
        if root.byte_length() == 0:
            return False
        var png_path = root + "/.flint/web_preview.png"
        if file_size(png_path) <= 0:
            return False
        return Self.verify_webgpu_capture_meta(
            root + "/.flint/web_preview.meta",
            expected_state_hash,
            root + "/.flint/web_preview.hash",
        )

    def record_webgpu_preview_capture(
        mut self,
        pixels: List[UInt32],
        w: Int,
        h: Int,
        workspace_root: String = "",
    ) -> Bool:
        """Persists a real WebGPU preview capture to `.flint/web_preview.png` with `.flint/web_preview.hash`
        and `.flint/web_preview.meta` (`source="webgpu"`), unlocking `AgentCritic` `web_status` & web publish gate (`#089`)."""
        if w <= 0 or h <= 0 or len(pixels) < w * h:
            return False
        var root = (
            workspace_root
            if workspace_root.byte_length() > 0
            else (self.project_root if self.project_root.byte_length() > 0 else self.agent_runtime.workspace_root)
        )
        var cur_hash = self.compute_web_preview_state_hash(w, h)
        if root.byte_length() > 0:
            var png_path = root + "/.flint/web_preview.png"
            var hash_path = root + "/.flint/web_preview.hash"
            var meta_path = root + "/.flint/web_preview.meta"
            if not cache_web_preview_png(png_path, pixels, w, h):
                return False
            _ = Self.write_web_preview_hash(hash_path, cur_hash)
            _ = Self.write_web_preview_meta(meta_path, "webgpu", cur_hash, w, h)
        self.set_web_preview_pixels(pixels, w, h, cur_hash, is_webgpu=True)
        return True

    def set_web_preview_pixels(
        mut self,
        pixels: List[UInt32],
        w: Int,
        h: Int,
        state_hash: UInt64 = UInt64(0),
        is_webgpu: Bool = True,
    ):
        """Caches rendered web/WebGPU preview pixels (`is_webgpu=True` required for `AgentCritic` `web_status="green"`, `#089`)."""
        if w > 0 and h > 0 and len(pixels) >= w * h:
            self.last_web_preview_pixels = pixels.copy()
            self.last_web_preview_w = w
            self.last_web_preview_h = h
            self.last_web_preview_state_hash = (
                state_hash if state_hash != UInt64(0) else self.compute_web_preview_state_hash(w, h)
            )
            self.last_web_preview_is_webgpu = is_webgpu
            self.last_web_preview_source = String("webgpu") if is_webgpu else String("software_fallback")
        else:
            self.last_web_preview_pixels.clear()
            self.last_web_preview_w = 0
            self.last_web_preview_h = 0
            self.last_web_preview_state_hash = UInt64(0)
            self.last_web_preview_is_webgpu = False
            self.last_web_preview_source = String("missing")
            self.last_web_parity_flip = Float64(0.0)
            self.last_web_preview_has_parity = False

    def load_web_preview_from_png(
        mut self,
        png_path: String,
        expected_state_hash: UInt64 = UInt64(0),
        hash_sidecar_path: String = "",
        meta_sidecar_path: String = "",
        require_webgpu_tag: Bool = False,
    ) -> Bool:
        """Decodes a rendered web/WebGPU preview PNG and caches it via `set_web_preview_pixels`.
        When `expected_state_hash != 0` and `hash_sidecar_path` is provided, rejects stale caches.
        When `require_webgpu_tag=True`, rejects untagged or `software_fallback` captures (`#089`)."""
        if png_path.byte_length() == 0 or file_size(png_path) <= 0:
            return False
        var src_tag = Self.read_web_preview_source(meta_sidecar_path) if meta_sidecar_path.byte_length() > 0 else String("")
        if require_webgpu_tag:
            if not Self.verify_webgpu_capture_meta(meta_sidecar_path, expected_state_hash, hash_sidecar_path):
                return False
        elif expected_state_hash != UInt64(0) and hash_sidecar_path.byte_length() > 0:
            if Self.read_web_preview_hash(hash_sidecar_path) != expected_state_hash:
                return False
        var raw = read_bytes(png_path)
        if len(raw) == 0:
            return False
        var img = decode_png(raw, 1024)
        if not img.valid or img.width <= 0 or img.height <= 0 or len(img.pixels) < img.width * img.height:
            return False
        var is_wg = (src_tag == "webgpu") if meta_sidecar_path.byte_length() > 0 else (not require_webgpu_tag)
        self.set_web_preview_pixels(img.pixels, img.width, img.height, expected_state_hash, is_webgpu=is_wg)
        return True

    def _auto_populate_web_preview_if_rendered(mut self, w: Int = 160, h: Int = 90) -> Bool:
        """Loads a real tagged WebGPU preview capture into `last_web_preview_pixels` if present and fresh.
        When absent or stale, caches a `software_fallback` preview (tagged in `.flint/web_preview.meta`)
        for inspection WITHOUT marking `last_web_preview_is_webgpu=True`, so `AgentCritic` never falsely
        reports `web_status="green"` from a software self-compare (`#089`)."""
        var cur_hash = self.compute_web_preview_state_hash(w, h)
        if (
            self.last_web_preview_is_webgpu
            and len(self.last_web_preview_pixels) >= self.last_web_preview_w * self.last_web_preview_h
            and self.last_web_preview_w > 0
            and self.last_web_preview_h > 0
            and self.last_web_preview_state_hash == cur_hash
        ):
            return True
        var root = self.project_root if self.project_root.byte_length() > 0 else self.agent_runtime.workspace_root
        if root.byte_length() == 0:
            return False
        if self.creative.reviewed_id.byte_length() > 0:
            var run_dir = root + "/creative/runs/" + self.creative.reviewed_id
            if self.load_web_preview_from_png(
                run_dir + "/web_preview.png", cur_hash, "", run_dir + "/web_preview.meta", require_webgpu_tag=True
            ):
                return True
            if self.load_web_preview_from_png(
                run_dir + "/preview_web.png", cur_hash, "", run_dir + "/preview_web.meta", require_webgpu_tag=True
            ):
                return True
        var cached_path = root + "/.flint/web_preview.png"
        var hash_path = root + "/.flint/web_preview.hash"
        var meta_path = root + "/.flint/web_preview.meta"
        if self.load_web_preview_from_png(
            cached_path, cur_hash, hash_path, meta_path, require_webgpu_tag=True
        ):
            return True
        # Write tagged `software_fallback` preview for inspection/hash invalidation, but do NOT pass as WebGPU!
        var prev_lazy = self.allow_lazy_headless_vulkan
        self.allow_lazy_headless_vulkan = False
        var cap = self.render_viewport_capture(w, h, suppress_stdio=True)
        self.allow_lazy_headless_vulkan = prev_lazy
        var wrote_sw = False
        if cap[0] > 0 and cap[1] > 0 and len(cap[2]) >= cap[0] * cap[1]:
            wrote_sw = cache_web_preview_png(cached_path, cap[2], cap[0], cap[1])
            _ = Self.write_web_preview_hash(hash_path, cur_hash)
            _ = Self.write_web_preview_meta(meta_path, "software_fallback", cur_hash, cap[0], cap[1])
        self.last_web_preview_is_webgpu = False
        self.last_web_preview_source = String("software_fallback") if wrote_sw else String("missing")
        self.last_web_parity_flip = Float64(0.0)
        self.last_web_preview_has_parity = False
        return False

    def run_live_critic_check(
        mut self,
        auto_rollback: Bool = True,
        web_pixels: List[UInt32] = List[UInt32](),
        web_w: Int = 0,
        web_h: Int = 0,
    ) -> Bool:
        """Runs live `AgentCritic.evaluate()` via the unified `StudioCriticRunner` (HDR-FLIP + strict
        WebGPU `source == "webgpu"` validation with `GATE_STATUS_AMBER` on `software_fallback`),
        persisting ratchet baselines, `last_diff`, `baseline_snap`, and `last_verdict` to `.flint/memory/` (`#089`/`#090`)."""
        self.ensure_memory_loaded()
        var mem_root = self.project_root if self.project_root.byte_length() > 0 else self.agent_runtime.workspace_root
        var mem_dir = (mem_root + "/.flint/memory") if mem_root.byte_length() > 0 else String("")
        var stage_query = String("")
        var has_dir = self.app.resources.has[DirectorGraph]()
        var tmp_dir = DirectorGraph()
        if has_dir:
            var d_ptr = self.app.resources.get_ptr[DirectorGraph]()
            if d_ptr:
                tmp_dir = d_ptr.value()[unsafe_offset=0].copy()
                var act_sid = tmp_dir.active_running_stage()
                if act_sid >= 0 and act_sid < len(tmp_dir.nodes):
                    stage_query = tmp_dir.nodes[act_sid].name + " " + tmp_dir.nodes[act_sid].prompt_template

        var web_src_hint = String("webgpu") if (len(web_pixels) >= web_w * web_h and web_w > 0 and web_h > 0) else String("")
        var prep = StudioCriticRunner.prepare(
            self,
            workspace_root=mem_root,
            web_pixels_in=web_pixels,
            web_w_in=web_w,
            web_h_in=web_h,
            web_source_in=web_src_hint,
        )
        var c_opt = self.app.resources.get_ptr_mut[AgentCritic]()
        if not c_opt:
            return False
        var res = self.agent_runtime.evaluate_post_turn_critic(
            c_opt.value()[unsafe_offset=0],
            prep.metrics,
            prep.cap_pixels,
            prep.cap_w,
            prep.cap_h,
            tmp_dir,
            has_dir,
            self.toast_mgr,
        )
        if has_dir:
            var d_mut = self.app.resources.get_ptr_mut[DirectorGraph]()
            if d_mut:
                d_mut.value()[unsafe_offset=0] = tmp_dir^
        var verdict = res[0].copy()
        var next_stage = res[1]
        var rb_tx = res[2]
        var rb_step = res[3]

        var c_fin = self.app.resources.get_ptr_mut[AgentCritic]()
        if c_fin:
            self.last_web_preview_source = prep.web_preview_source
            self.last_web_parity_flip = prep.metrics.web_parity_flip
            self.last_web_preview_has_parity = prep.metrics.has_web_parity

        # Compute & persist deterministic SemanticSceneDiff + baseline_snap and advance TTL memory (`#090`)
        var live_snap = self.capture_scene_snapshot_digest(
            "critic_turn", prep.health.floating_count, prep.health.penetration_count
        )
        var mem_diff_opt = self.app.resources.get_ptr_mut[AgentMemoryStore]()
        if mem_diff_opt:
            _ = mem_diff_opt.value()[unsafe_offset=0].compute_and_store_diff(
                live_snap, flip_delta=verdict.flip_mean
            )
            _ = mem_diff_opt.value()[unsafe_offset=0].advance_turn_ttl(1)
            self.agent_runtime.memory_digest = mem_diff_opt.value()[unsafe_offset=0].build_preamble_digest(
                1400, stage_query
            )
            if mem_dir.byte_length() > 0:
                _ = save_memory_scene_state(mem_diff_opt.value()[unsafe_offset=0], mem_dir)
                _ = mem_diff_opt.value()[unsafe_offset=0].save_to_disk(mem_root)
            elif mem_diff_opt.value()[unsafe_offset=0].workspace_root.byte_length() > 0:
                _ = mem_diff_opt.value()[unsafe_offset=0].save_to_disk()

        if verdict.passed:
            var cp = self._capture_director_checkpoint("Critic ratchet pass")
            var c_upd = self.app.resources.get_ptr_mut[AgentCritic]()
            if c_upd:
                c_upd.value()[unsafe_offset=0].baseline_tx_id = cp[0]
                c_upd.value()[unsafe_offset=0].baseline_step_id = cp[1]
                if mem_dir.byte_length() > 0:
                    _ = c_upd.value()[unsafe_offset=0].save_baselines(mem_dir)
                    _ = save_critic_verdict_state(
                        c_upd.value()[unsafe_offset=0],
                        self.last_web_preview_source,
                        self.last_web_parity_flip,
                        mem_dir,
                    )
            if has_dir and self.agent_runtime.agent_configured():
                _ = self.dispatch_director_ready_stages()
            return True

        # End telemetry turns for any sibling ACP slots cancelled during critic rollback (`#089`)
        for ci in range(len(self.agent_runtime.last_rollback_cancelled_agents)):
            self.agent_bus.end_turn(
                self.agent_runtime.last_rollback_cancelled_agents[ci],
                "cancelled_rollback",
                Float64(self.ui_time_sec),
            )

        if auto_rollback and verdict.should_rollback:
            # Ensure all sibling running acp_pool slots & queued critic targets are purged before rollback
            if len(self.agent_runtime.pending_critic_agent_ids) > 0:
                var dummy_dir = DirectorGraph()
                var extra_c = self.agent_runtime.cancel_and_purge_sibling_slots(
                    dummy_dir, False, -1, UInt32(0)
                )
                for ei in range(len(extra_c)):
                    self.agent_bus.end_turn(extra_c[ei], "cancelled_rollback", Float64(self.ui_time_sec))
            var rolled = self.rollback_to_checkpoint(rb_tx, rb_step)
            if rolled > 0:
                var c_upd = self.app.resources.get_ptr_mut[AgentCritic]()
                if c_upd:
                    c_upd.value()[unsafe_offset=0].last_verdict.rolled_back = True
            self.ensure_memory_loaded()
            var mem_opt = self.app.resources.get_ptr_mut[AgentMemoryStore]()
            if mem_opt:
                var rem = String("")
                for ri in range(len(verdict.remediation)):
                    if ri > 0:
                        rem += "; "
                    rem += verdict.remediation[ri]
                if rem.byte_length() == 0:
                    rem = String("critic regression")
                _ = mem_opt.value()[unsafe_offset=0].record_approval_decision(False, "critic.ratchet", rem)
                if mem_opt.value()[unsafe_offset=0].workspace_root.byte_length() > 0:
                    _ = mem_opt.value()[unsafe_offset=0].save_to_disk()
                if mem_dir.byte_length() > 0:
                    _ = save_memory_scene_state(mem_opt.value()[unsafe_offset=0], mem_dir)
                self.agent_runtime.memory_digest = mem_opt.value()[unsafe_offset=0].build_preamble_digest(
                    1400, stage_query + " " + rem
                )
        if mem_dir.byte_length() > 0:
            var c_save = self.app.resources.get_ptr[AgentCritic]()
            if c_save:
                _ = save_critic_verdict_state(
                    c_save.value()[unsafe_offset=0],
                    self.last_web_preview_source,
                    self.last_web_parity_flip,
                    mem_dir,
                )
        if has_dir and next_stage >= 0 and self.agent_runtime.agent_configured():
            _ = self.dispatch_director_ready_stages()
        return False

    def is_brush_active(self) -> Bool:
        var b_opt = self.app.resources.get_ptr[BrushToolState]()
        return Bool(b_opt) and b_opt.value()[unsafe_offset=0].active

    def flush_brush_strokes_to_scene(mut self) -> Tuple[Int, Int, Int]:
        """Sinks uncommitted `BrushToolState` strokes into live foliage/decal/`SdfGraph` Studio entities."""
        var b_opt = self.app.resources.get_ptr_mut[BrushToolState]()
        if not b_opt:
            return (0, 0, 0)
        if not b_opt.value()[unsafe_offset=0].has_pending_commits():
            return (0, 0, 0)

        # Copy uncommitted slices first to avoid aliasing `self.app.resources` during entity spawns
        var new_fol = List[Vec3]()
        var new_decals = List[Vec3]()
        var new_decal_norms = List[Vec3]()
        var new_decal_rads = List[Float32]()
        var new_decal_rots = List[Float32]()
        var has_new_sdf = False
        var prev_sdf_count = 0
        var sdf_target = -1
        var sdf_graph_copy = SdfGraph()
        var sdf_bmin = Vec3(1.0e9, 1.0e9, 1.0e9)
        var sdf_bmax = Vec3(-1.0e9, -1.0e9, -1.0e9)
        var has_new_csg = False
        var csg_level_copy = BrushLevel("studio_whitebox")
        var old_csg_eids = List[Int]()
        var total_fol = 0
        var total_dec = 0
        var total_sdf = 0

        if b_opt:
            ref bs = b_opt.value()[unsafe_offset=0]
            total_fol = len(bs.foliage_instances)
            for i in range(bs.committed_foliage_count, total_fol):
                new_fol.append(bs.foliage_instances[i])
            total_dec = len(bs.decal_stamps)
            for i in range(bs.committed_decal_count, total_dec):
                new_decals.append(bs.decal_stamps[i].pos)
                new_decal_norms.append(bs.decal_stamps[i].normal)
                new_decal_rads.append(bs.decal_stamps[i].radius)
                new_decal_rots.append(bs.decal_stamps[i].rotation_deg)
            total_sdf = len(bs.sdf_ops)
            if total_sdf > bs.committed_sdf_count:
                has_new_sdf = True
                prev_sdf_count = bs.committed_sdf_count
                sdf_target = bs.sdf_target_entity_id
                bs.sdf_graph = SdfGraph()
                _ = bs.apply_sdf_ops_to_graph(bs.sdf_graph)
                sdf_graph_copy = bs.sdf_graph.copy()
                for i in range(total_sdf):
                    var p = bs.sdf_ops[i].pos
                    var r = bs.sdf_ops[i].radius + Float32(0.5)
                    sdf_bmin = Vec3(min(sdf_bmin.x, p.x - r), min(sdf_bmin.y, p.y - r), min(sdf_bmin.z, p.z - r))
                    sdf_bmax = Vec3(max(sdf_bmax.x, p.x + r), max(sdf_bmax.y, p.y + r), max(sdf_bmax.z, p.z + r))
            if bs.csg_revision != bs.committed_csg_revision:
                has_new_csg = True
                csg_level_copy = bs.csg_level.copy()
                old_csg_eids = bs.csg_entity_ids.copy()
                bs.committed_csg_revision = bs.csg_revision
            bs.committed_foliage_count = total_fol
            bs.committed_decal_count = total_dec
            bs.committed_sdf_count = total_sdf

        var fol_spawned = 0
        for i in range(len(new_fol)):
            var p = new_fol[i]
            var eid = self.spawn_entity(
                name="BrushFoliage_" + String(total_fol - len(new_fol) + i + 1),
                position=p,
                scale=Vec3(0.45, 0.65, 0.45),
                collider_half_extents=Vec3(0.22, 0.32, 0.22),
                base_color=Vec3(0.24, 0.56, 0.26),
                roughness=Float32(0.84),
                metallic=Float32(0.0),
                mesh_id=1,
                record_undo=True,
            )
            if eid >= 0:
                fol_spawned += 1

        var dec_spawned = 0
        for i in range(len(new_decals)):
            var p = new_decals[i]
            var rad = max(Float32(0.2), new_decal_rads[i])
            var rot = Quat.from_axis_angle(Vec3(0.0, 1.0, 0.0), new_decal_rots[i] * Float32(3.14159265 / 180.0))
            var eid = self.spawn_entity(
                name="BrushDecal_" + String(total_dec - len(new_decals) + i + 1),
                position=p + new_decal_norms[i] * Float32(0.02),
                rotation=rot,
                scale=Vec3(rad, Float32(0.06), rad),
                collider_half_extents=Vec3(rad * Float32(0.5), Float32(0.03), rad * Float32(0.5)),
                base_color=Vec3(0.76, 0.54, 0.28),
                roughness=Float32(0.65),
                metallic=Float32(0.0),
                mesh_id=0,
                record_undo=True,
            )
            if eid >= 0:
                dec_spawned += 1
            var r_opt = self.app.resources.get_ptr_mut[ScalableRenderer]()
            if r_opt and r_opt.value()[unsafe_offset=0].uses_vulkan():
                var dvol = GpuDecalVolume(p, Vec3(rad, Float32(0.35), rad), rot, opacity=Float32(0.85))
                r_opt.value()[unsafe_offset=0].gpu_slot[0].add_decal(dvol)

        var sdf_remeshed = 0
        if has_new_sdf and sdf_graph_copy.root >= 0:
            var mesh = NativeMesh()
            var used_persistent_gpu_sdf = False
            var mctx = try_create_max_context()
            if mctx:
                try:
                    var vk_ptr: Optional[Pointer[VulkanGpu, MutAnyOrigin]] = None
                    var r_vk = self.app.resources.get_ptr_mut[ScalableRenderer]()
                    if r_vk and r_vk.value()[unsafe_offset=0].uses_vulkan():
                        vk_ptr = Pointer[VulkanGpu, MutAnyOrigin](
                            unsafe_from_address=Int(Pointer(to=r_vk.value()[unsafe_offset=0].gpu_slot[0].vk))
                        )
                    var b_sdf = self.app.resources.get_ptr_mut[BrushToolState]()
                    if b_sdf:
                        var desc = b_sdf.value()[unsafe_offset=0].apply_persistent_gpu_sdf_strokes(
                            mctx.value(), prev_sdf_count, sdf_bmin, sdf_bmax, vk_ptr
                        )
                        if desc.zero_readback_ready:
                            used_persistent_gpu_sdf = True
                            sdf_remeshed = 1
                except:
                    used_persistent_gpu_sdf = False
            if used_persistent_gpu_sdf:
                _ = self.sync_brush_sdf_zero_readback_slots()
            if not used_persistent_gpu_sdf:
                mesh = contour_sdf(
                    sdf_graph_copy,
                    SdfDcConfig.default(resolution=14, bounds_min=sdf_bmin, bounds_max=sdf_bmax),
                )
            if used_persistent_gpu_sdf or (mesh.vertex_count() > 0 and mesh.triangle_count() > 0):
                var mesh_id = 0
                if mesh.vertex_count() > 0 and mesh.triangle_count() > 0:
                    var r_opt = self.app.resources.get_ptr_mut[ScalableRenderer]()
                    if r_opt:
                        ref ren = r_opt.value()[unsafe_offset=0]
                        var mat_id = ren.register_material(MaterialAsset(base_color=Vec3(0.68, 0.64, 0.60), roughness=0.75, metallic=0.04))
                        mesh_id = ren.register_mesh(mesh, mat_id, build_lods=False)
                if sdf_target >= 0 and self.is_alive_id(sdf_target):
                    if mesh_id != 0:
                        var cur = self.entities[sdf_target].copy()
                        cur.mesh_id = mesh_id
                        if self.commit_node_edit(sdf_target, cur^, "Brush SDF Sculpt"):
                            sdf_remeshed = 1
                else:
                    var center = (sdf_bmin + sdf_bmax) * Float32(0.5)
                    var eid = self.spawn_entity(
                        name="BrushSdfSculpt",
                        position=Vec3(0.0, 0.0, 0.0),
                        collider_half_extents=(sdf_bmax - sdf_bmin) * Float32(0.35),
                        base_color=Vec3(0.68, 0.64, 0.60),
                        roughness=Float32(0.75),
                        metallic=Float32(0.04),
                        mesh_id=mesh_id,
                        record_undo=True,
                    )
                    if eid >= 0:
                        sdf_remeshed = 1
                        var b_upd = self.app.resources.get_ptr_mut[BrushToolState]()
                        if b_upd:
                            b_upd.value()[unsafe_offset=0].sdf_target_entity_id = eid
                    _ = center

        # Materialize `BRUSH_MODE_CSG` per-material submeshes & colliders via `compile_level_meshes_by_material`
        if has_new_csg:
            for oi in range(len(old_csg_eids)):
                if self.is_alive_id(old_csg_eids[oi]):
                    _ = self.despawn_entity(old_csg_eids[oi], record_undo=False)
            var mat_buckets = compile_level_meshes_by_material(csg_level_copy)
            var new_csg_eids = List[Int]()
            var bounds = csg_level_copy.compute_bounds()
            var csg_he = (bounds[1] - bounds[0]) * Float32(0.5)
            csg_he = Vec3(max(Float32(0.25), csg_he.x), max(Float32(0.25), csg_he.y), max(Float32(0.25), csg_he.z))
            for mi in range(len(mat_buckets)):
                var mname = (
                    mat_buckets[mi][0] if mat_buckets[mi][0].byte_length() > 0 else String("stone")
                )
                ref bmesh = mat_buckets[mi][1]
                if bmesh.triangle_count() <= 0:
                    continue
                var col = Vec3(0.64, 0.62, 0.58)
                var mlow = Self._ascii_lower(mname)
                if mlow.find("wood") >= 0 or mlow.find("crate") >= 0:
                    col = Vec3(0.58, 0.42, 0.26)
                elif mlow.find("metal") >= 0 or mlow.find("steel") >= 0:
                    col = Vec3(0.52, 0.56, 0.62)
                elif mlow.find("brick") >= 0:
                    col = Vec3(0.68, 0.34, 0.26)
                var mesh_id = 0
                var r_opt = self.app.resources.get_ptr_mut[ScalableRenderer]()
                if r_opt:
                    ref ren = r_opt.value()[unsafe_offset=0]
                    var mat_id = ren.register_material(MaterialAsset(base_color=col, roughness=0.78, metallic=0.05))
                    mesh_id = ren.register_mesh(bmesh, mat_id, build_lods=False)
                var eid = self.spawn_entity(
                    name="BrushCSG_" + mname,
                    position=Vec3(0.0, 0.0, 0.0),
                    collider_half_extents=csg_he,
                    base_color=col,
                    roughness=Float32(0.78),
                    metallic=Float32(0.05),
                    mesh_id=mesh_id,
                    record_undo=True,
                )
                if eid >= 0:
                    var nv = len(bmesh.positions) // 3
                    var cverts = List[Vec3](capacity=nv)
                    for vi in range(nv):
                        cverts.append(
                            Vec3(
                                bmesh.positions[vi * 3 + 0],
                                bmesh.positions[vi * 3 + 1],
                                bmesh.positions[vi * 3 + 2],
                            )
                        )
                    var cidxs = List[Int32](capacity=len(bmesh.indices))
                    for ii in range(len(bmesh.indices)):
                        cidxs.append(Int32(bmesh.indices[ii]))
                    var bvh = Bvh8MeshCollider.build(cverts, cidxs)
                    self.attach_static_bvh_collider(eid, bvh^)
                    new_csg_eids.append(eid)
                    sdf_remeshed += 1
            var b_upd2 = self.app.resources.get_ptr_mut[BrushToolState]()
            if b_upd2:
                b_upd2.value()[unsafe_offset=0].csg_entity_ids = new_csg_eids^

        if fol_spawned > 0 or dec_spawned > 0 or sdf_remeshed > 0:
            self.invalidate_capture_cache()
        return (fol_spawned, dec_spawned, sdf_remeshed)

    def sync_brush_sdf_zero_readback_slots(mut self) -> Int:
        """Registers `BrushToolState`'s `SdfZeroReadbackDescriptor` with
        `FlintAaaVulkanRenderer.register_sdf_zero_readback_slot` during Studio frame sync when GPU SDF sculpting is active."""
        var r_opt = self.app.resources.get_ptr_mut[ScalableRenderer]()
        if not r_opt or len(r_opt.value()[unsafe_offset=0].gpu_slot) == 0:
            return 0
        ref gpu = r_opt.value()[unsafe_offset=0].gpu_slot[0]
        gpu.clear_sdf_zero_readback_slots()
        var b_opt = self.app.resources.get_ptr[BrushToolState]()
        if not b_opt:
            return 0
        ref brush = b_opt.value()[unsafe_offset=0]
        var has_chunk_ind = brush.gpu_sdf_chunk_indirect.vk_buffer.vk_buffer != 0
        if not brush.gpu_sdf_desc.zero_readback_ready or (
            brush.gpu_sdf_desc.indirect_cmd_bytes < 20 and not has_chunk_ind
        ):
            return 0
        var chunk_cnt = (
            brush.gpu_sdf_desc.active_indirect_chunks
            if brush.gpu_sdf_desc.active_indirect_chunks > 0
            else brush.gpu_sdf_desc.max_indirect_chunks
        )
        var slot = gpu.register_sdf_zero_readback_slot(
            brush.gpu_sdf_desc,
            brush.gpu_sdf_indices.vk_buffer,
            brush.gpu_sdf_indirect_cmd.vk_buffer,
            0,
            0,
            brush.gpu_sdf_verts.vk_buffer,
            chunk_indirect_buf=brush.gpu_sdf_chunk_indirect.vk_buffer,
            chunk_indirect_count=chunk_cnt if has_chunk_ind else 0,
            chunk_count_buf=brush.gpu_sdf_chunk_count.vk_buffer,
        )
        return len(gpu.sdf_zero_readback_slots) if slot >= 0 else 0

    def rewind_pie_to_timeline_frame(mut self, target_frame: Int) -> Bool:
        """Cleanly rewinds PIE world to the nearest saved timeline snapshot `<= target_frame` (never steps forward on backward scrub)."""
        var tl_opt = self.app.resources.get_ptr[TimelinePanelState]()
        if not tl_opt:
            return False
        var snap = tl_opt.value()[unsafe_offset=0].find_pie_snapshot_at_or_before(target_frame)
        if snap[0] and len(snap[2]) > 0:
            return self._restore_world_blob(snap[2])
        return False

    def poll_agent_runtime(mut self, dt: Float32):
        var safe_dt = Float32(0.0) if (not isfinite(dt) or dt < Float32(0.0)) else min(dt, Float32(0.1))
        # Preserve query-scoped BM25 memory digests across ticks; only populate when empty
        if self.agent_runtime.memory_digest.byte_length() == 0:
            var mem_opt = self.app.resources.get_ptr[AgentMemoryStore]()
            if mem_opt:
                self.agent_runtime.memory_digest = mem_opt.value()[unsafe_offset=0].render_digest_preserving_query()
        # Handle in-process Kimodo menu requests asynchronously without blocking the UI thread (`#054`)
        var kim_req = self.menu.take_kimodo_request()
        if kim_req[0]:
            var km_dir = self.menu.kimodo_model_dir
            _ = self.run_kimodo_generation(kim_req[1], kim_req[2], kim_req[3], km_dir, async_mode=True)
        _ = self.poll_kimodo_generation()
        _ = self.poll_mocap_capture()
        self.agent_runtime.poll_runtime(
            self.agent_bus,
            self.code_drawer,
            self.toast_mgr,
            Float64(self.ui_time_sec),
            safe_dt,
        )
        # Pump live multi-user co-op UDP transport & 20 Hz presence heartbeat
        if self.coop_transport.bound:
            _ = self.pump_coop_transport(safe_dt)
        # Pump live MotionBricks neural inbetweening worker every Studio tick
        var mb_opt = self.app.resources.get_ptr_mut[MotionBricksBridgeResource]()
        if mb_opt:
            _ = mb_opt.value()[unsafe_offset=0].pump_world(self.app.world, self.app.pool, sync_fallback=True)
        # Automatic post-turn AgentCritic + DirectorGraph progression on AE_DONE (FIFO queue `#089`)
        var critic_budget = 16
        while self.agent_runtime.has_pending_critic() and critic_budget > 0:
            critic_budget -= 1
            var has_critic = self.app.resources.has[AgentCritic]()
            var has_dir = self.app.resources.has[DirectorGraph]()
            if has_critic or has_dir:
                _ = self.run_live_critic_check(auto_rollback=True)
            else:
                _ = self.agent_runtime.pop_next_critic_target()
        self.update_follow_agent_camera(safe_dt)
        var next = self.agent_runtime.take_ready_followup(self.agent_bus)
        if next[2].byte_length() > 0:
            var run = AgentPanelAction(PANEL_ACT_RUN_PROMPT)
            run.agent_id = next[0]
            run.role = next[1]
            run.text = next[2]
            self.apply_agent_panel_action(run)

    def _entity_name_if_alive(self, entity_id: Int) -> String:
        if entity_id >= 0 and entity_id < len(self.entities) and self.entities[entity_id].alive:
            return self.entities[entity_id].name
        return String()

    def _record_user_undo_redo_note(mut self, verb: String, tx_label: String, ename: String):
        var lbl = tx_label if tx_label.byte_length() > 0 else String("Edit")
        var note = verb + " agent edit: " + lbl
        if ename.byte_length() > 0:
            note += " (" + ename + ")"
        self._user_history_seq += UInt64(1)
        self._undo_redo_tx_marks.append(self._next_tx_id)
        self._undo_redo_seqs.append(self._user_history_seq)
        self._undo_redo_labels.append(note^)
        while len(self._undo_redo_tx_marks) > MAX_UNDO_STACK:
            _ = self._undo_redo_tx_marks.pop(0)
            _ = self._undo_redo_seqs.pop(0)
            _ = self._undo_redo_labels.pop(0)

    def user_edits_since(self, mark: UInt64, limit: Int = 12) -> List[String]:
        return ai_user_edits_since(
            self.undo_stack,
            self.entities,
            self._undo_redo_tx_marks,
            self._undo_redo_seqs,
            self._undo_redo_labels,
            self._agent_turn_tx_mark,
            self._agent_turn_history_mark,
            mark,
            limit,
        )

    def compose_agent_prompt(self, text: String, steering: Bool) -> String:
        var edits = self.user_edits_since(self._agent_turn_tx_mark)
        return ai_compose_agent_prompt(self.app.resources, edits, text, steering)

    def configure_gallery_shot(mut self, shot_idx: Int, width: Int = 1280, height: Int = 720):
        """Deterministically configures Studio state for any of the 6 `--gallery` showcase shots."""
        self.set_anim_mode(UI_ANIM_INSTANT)
        self.set_studio_theme(THEME_FLINT_OBSIDIAN)
        self.command_palette.close()
        self.key_chord_hud.cancel()
        self.confirm_modal_open = False
        self.gallery_play_hud_active = False
        self.menu.bar.group = -1
        if self.pie.mode != PIE_STOPPED:
            try:
                _ = self.pie_stop()
            except:
                self._abort_pie_session()
        self.workspace_mgr = WorkspacePresetManager()
        self.header_bar = StudioHeaderBar()
        self.viewport_hud = ViewportHud()
        self.toast_mgr = ToastManager()
        self.toasts.clear()
        self.job_tracker = JobProgressTracker()
        self.outliner_state = OutlinerPanelState()
        self.inspector_state = InspectorPanelState()
        self.asset_browser_state = AssetBrowserPanelState()
        self.code_drawer = CodeDrawer()
        self.agent_panel = AgentMissionControlPanel()
        self.agent_panel.anim_mode = UI_ANIM_INSTANT
        self.agent_bus = AgentTelemetryBus()
        self.agent_bus.follow_agent_camera = False
        self.agent_bus.theatre_overlays_enabled = True
        self.ui_ctx.animator.time_sec = Float32(0.0)
        self.ui_ctx.animator.snap_all()
        self.ui_time_sec = Float32(0.0)
        self._last_screen_w = Float32(max(320, width))
        self._last_screen_h = Float32(max(240, height))

        var sw = Float32(max(320, width))
        var sh = Float32(max(240, height))

        if shot_idx == 0:
            # 01_edit_default: Obsidian Edit workspace with hero SubD_MaterialOrb selected
            _ = self.apply_workspace_preset(WORKSPACE_EDIT, sw, sh)
        elif shot_idx == 1:
            # 02_command_palette: Frosted-glass Ctrl+K Command Palette open filtering "agent"
            _ = self.apply_workspace_preset(WORKSPACE_EDIT, sw, sh)
            self.open_command_palette(PALETTE_ALL, "agent")
        elif shot_idx == 2:
            # 03_agent_theatre: Agent Studio workspace with seeded multi-step Scene Builder + 3D Theatre
            _ = self.apply_workspace_preset(WORKSPACE_AGENT_STUDIO, sw, sh)
            var hero = self._hero_entity_id_and_pos()
            self.agent_runtime.seed_demo_agent_showcase(
                self.agent_bus, self.code_drawer, hero[0], hero[1], hero[2]
            )
            self.agent_bus.follow_agent_camera = False
            self.ui_time_sec = Float32(1.45)
            _ = WorkspacePresetManager.ensure_panel_visible(self.dock, PANEL_AGENTS)
        elif shot_idx == 3:
            # 04_code_scene_split: Code + Scene split workspace with Mojo syntax diff & Problems diagnostics
            _ = self.apply_workspace_preset(WORKSPACE_CODE_SCENE, sw, sh)
            var hero = self._hero_entity_id_and_pos()
            self.agent_runtime.seed_demo_agent_showcase(
                self.agent_bus, self.code_drawer, hero[0], hero[1], hero[2]
            )
            self.agent_bus.follow_agent_camera = False
            self.agent_bus.theatre_overlays_enabled = False
            self.code_drawer.view_mode = CODE_MODE_DIFF_UNIFIED
            self.code_drawer.problems_open = True
            _ = WorkspacePresetManager.ensure_panel_visible(self.dock, PANEL_CODE_DRAWER)
        elif shot_idx == 4:
            # 05_pie_running: Live PIE running with emerald viewport border & active Pause/Step/Stop pill
            _ = self.apply_workspace_preset(WORKSPACE_EDIT, sw, sh)
            _ = self.pie_play()
            self.pie_camera_ejected = False
            self.toast_mgr = ToastManager()
            self.toasts.clear()
        elif shot_idx == 5:
            # 06_play_hud: Maximized Play workspace with active PIE & gameplay HUD inside viewport
            _ = self.apply_workspace_preset(WORKSPACE_PLAY, sw, sh)
            _ = self.pie_play()
            self.pie_camera_ejected = False
            self.toast_mgr = ToastManager()
            self.toasts.clear()
            self.gallery_play_hud_active = True

    def text_input_request(self) -> Tuple[Bool, RectF]:
        """Whether a Studio text field holds the keyboard (UI text fields, the CodeDrawer editor,
        the command palette, the agent prompt, the docked PTY terminal) and its real caret rect."""
        if self.source_editor.visible or (self.source_editor.docked_mode and self.source_editor.terminal_focused):
            return (True, self.source_editor.caret_rect)
        if self.command_palette.is_open:
            return (True, self.command_palette.caret_rect)
        if self.code_drawer.has_keyboard_focus:
            return (True, self.code_drawer.caret_rect)
        if self.ui_ctx.wants_text_input():
            return (True, self.ui_ctx.text_caret_rect)
        if self.agent_panel.wants_keyboard():
            return (True, RectF(Float32(0.0), Float32(0.0), Float32(2.0), Float32(18.0)))
        return (False, RectF())

    def publish_text_input_request(mut self, ui_scale: Float32):
        """Hands `text_input_request` to the window (framebuffer pixels), which enables or disables the
        compositor IME on its next poll."""
        var req = self.text_input_request()
        var s = ui_scale if (isfinite(ui_scale) and ui_scale > Float32(0.0)) else Float32(1.0)
        var win_res = self.app.resources.get_ptr_mut[WindowStateResource]()
        if win_res:
            win_res.value()[unsafe_offset=0].set_text_input(
                req[0], req[1].x * s, req[1].y * s, max(Float32(1.0), req[1].w * s), max(Float32(1.0), req[1].h * s)
            )

    def publish_window_cursor_and_ime(mut self, ui_scale: Float32):
        """Publishes contextual `wp_cursor_shape_device_v1` cursor shape and `zwp_text_input_v3`
        surrounding text & semantic content type onto `WindowStateResource` every frame."""
        var win_res = self.app.resources.get_ptr_mut[WindowStateResource]()
        if not win_res:
            return
        ref wr = win_res.value()[unsafe_offset=0]
        var req = self.text_input_request()

        # 1. Contextual cursor shape from Studio drag / dock splitter / brush / gizmo / generic UiContext
        var shape = self.ui_ctx.requested_cursor_shape()
        if self.viewport_ctrl.gizmo.dragging or self._rmb_fly_active:
            shape = CURSOR_SHAPE_GRABBING
        elif self.dock.dragging_node >= 0 or self.dock.hovered_splitter_node >= 0:
            var sn = self.dock.dragging_node if self.dock.dragging_node >= 0 else self.dock.hovered_splitter_node
            if sn >= 0 and sn < len(self.dock.nodes):
                shape = CURSOR_SHAPE_EW_RESIZE if self.dock.nodes[sn].kind == 0 else CURSOR_SHAPE_NS_RESIZE
            else:
                shape = CURSOR_SHAPE_EW_RESIZE
        elif req[0]:
            shape = CURSOR_SHAPE_TEXT
        elif self.marquee_active or (self.is_brush_active() and self.viewport_hovered):
            shape = CURSOR_SHAPE_CROSSHAIR
        elif self.viewport_ctrl.gizmo.hovered_handle != GIZMO_AXIS_NONE:
            shape = CURSOR_SHAPE_MOVE
        wr.set_cursor_shape(shape)

        # 2. IME surrounding text & semantic content type whenever a text input owns focus
        if req[0]:
            var surr = String("")
            var cbyte = 0
            var abyte = 0
            var cause = TI3_CHANGE_CAUSE_OTHER
            var hint = TI3_CONTENT_HINT_NONE
            var purpose = TI3_CONTENT_PURPOSE_NORMAL
            if self.command_palette.is_open:
                surr = self.command_palette.raw_query
                cbyte = surr.byte_length()
                abyte = cbyte
            elif self.code_drawer.has_keyboard_focus and self.code_drawer.active_tab >= 0:
                if self.code_drawer.active_tab < len(self.code_drawer.tabs):
                    var cl = self.code_drawer.tabs[self.code_drawer.active_tab].cursor_line
                    if cl >= 0 and cl < len(self.code_drawer.tabs[self.code_drawer.active_tab].lines):
                        surr = self.code_drawer.tabs[self.code_drawer.active_tab].lines[cl]
                        cbyte = surr.byte_length()
                        abyte = cbyte
            elif self.agent_panel.wants_keyboard():
                surr = self.agent_panel.prompt_text
                cbyte = surr.byte_length()
                abyte = cbyte
            elif self._int_edit_wid != 0:
                surr = self._int_edit_buf
                cbyte = surr.byte_length()
                abyte = cbyte
                purpose = TI3_CONTENT_PURPOSE_NUMBER
            elif self.ui_ctx.ime_surrounding_updated:
                var ust = self.ui_ctx.ime_surrounding_state()
                var uct = self.ui_ctx.ime_content_type_state()
                surr = ust[0]
                cbyte = ust[1]
                abyte = ust[2]
                cause = ust[3]
                hint = uct[0]
                purpose = uct[1]
            wr.set_text_input_surrounding(surr, cbyte, abyte, cause)
            wr.set_text_input_content_type(hint, purpose)
        else:
            wr.set_text_input_surrounding(String(""), 0, 0, TI3_CHANGE_CAUSE_OTHER)
            wr.set_text_input_content_type(TI3_CONTENT_HINT_NONE, TI3_CONTENT_PURPOSE_NORMAL)
        _ = ui_scale

    def release_pointer_lock(mut self):
        var win_res = self.app.resources.get_ptr_mut[WindowStateResource]()
        if win_res:
            for wi in range(len(win_res.value()[unsafe_offset=0].windows)):
                win_res.value()[unsafe_offset=0].windows[wi].set_pointer_lock(False)

    def selection_gizmo_rotation(self) -> Quat:
        """Gizmo axes for the current mode. Scale always uses the primary entity's own axes: a world-axis
        scale of a rotated object is a shear the transform cannot hold, so it would scale the wrong way."""
        if not self.gizmo_local_space and self.gizmo_mode != GIZMO_MODE_SCALE:
            return Quat.identity()
        return self._primary_world_rotation()

    def _primary_world_rotation(self) -> Quat:
        var eid = self.selected_entity_id
        if not self.is_alive_id(eid) and len(self.selected_entity_ids) > 0:
            for i in range(len(self.selected_entity_ids)):
                if self.is_alive_id(self.selected_entity_ids[i]):
                    eid = self.selected_entity_ids[i]
                    break
        var e = self.resolve_entity(eid)
        if not e.valid():
            return Quat.identity()
        var q = Quat.identity()
        var gt_opt = self.app.world.get_ptr[GlobalTransform](e)
        if gt_opt:
            q = gt_opt.value()[unsafe_offset=0].rotation
        else:
            var lt_opt = self.app.world.get_ptr[LocalTransform](e)
            if lt_opt:
                q = lt_opt.value()[unsafe_offset=0].rotation
        var lsq = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w
        if isfinite(lsq) and lsq > Float32(1.0e-8):
            return q.normalized()
        return Quat.identity()

    def toggle_gizmo_space(mut self):
        self.gizmo_local_space = not self.gizmo_local_space
        self.push_toast("Gizmo: Local Space" if self.gizmo_local_space else "Gizmo: World Space", 0, 1.8)

    def frame_selection(mut self):
        """Frames the selection's bounds so it fills the viewport panel and sits at the panel's centre.
        The renderer's projection is centred on the whole window, so the camera is offset to put the
        selection on the ray through the panel centre, at the distance that fits its bounding sphere."""
        var b = self.selection_bounds()
        if not b[0]:
            return
        var center = (b[1] + b[2]) * Float32(0.5)
        var radius = max(Float32(0.3), (b[2] - b[1]).length() * Float32(0.5))
        var fwd = self.cam_fwd
        var flen = fwd.length()
        if not isfinite(flen) or flen < Float32(1.0e-4):
            fwd = Vec3(Float32(0.6), Float32(-0.37), Float32(0.71))
        fwd = fwd.normalized()
        # The renderer / `CameraRig` basis (right = up x fwd); `fwd x up` mirrored the panel offset.
        var right = Vec3(0.0, 1.0, 0.0).cross(fwd)
        if right.length_squared() < Float32(1.0e-6):
            right = Vec3(1.0, 0.0, 0.0).cross(fwd)
        right = right.normalized()
        var up = fwd.cross(right).normalized()
        var vx = self.viewport_xf
        var tan_y = tan(self.fov_y_deg * Float32(3.14159265 / 360.0))
        var tan_x = tan_y * (vx.target_w / max(Float32(1.0), vx.target_h))
        # Fit the sphere inside the panel's share of the frustum (the panel may be much smaller than
        # the window the projection covers).
        var pan_tan_y = tan_y * (vx.panel.h / max(Float32(1.0), vx.target_h))
        var pan_tan_x = tan_x * (vx.panel.w / max(Float32(1.0), vx.target_w))
        var fit_tan = max(Float32(0.02), min(pan_tan_x, pan_tan_y))
        var dist = max(Float32(1.0), min(Float32(500.0), radius * Float32(1.15) / fit_tan + radius))
        var ndc_x = ((vx.panel.x + vx.panel.w * Float32(0.5)) / max(Float32(1.0), vx.target_w)) * Float32(2.0) - Float32(1.0)
        var ndc_y = Float32(1.0) - ((vx.panel.y + vx.panel.h * Float32(0.5)) / max(Float32(1.0), vx.target_h)) * Float32(2.0)
        var ray_dir = (fwd + right * (ndc_x * tan_x) + up * (ndc_y * tan_y)).normalized()
        var eye = center - ray_dir * dist
        # Orbit pivot = the selection centre. The panel offset (the panel centre is off the window's
        # optical axis) lives separately in the rig's camera-local `shoulder_offset`, so orbiting turns
        # about the selection and keeps it under the panel centre.
        var arm = max(Float32(0.35), dist * ray_dir.dot(fwd))
        self.look_at(center - fwd * arm, center)
        var off = eye - (center - fwd * arm)
        self.camera_rig.shoulder_offset = Vec3(off.dot(self.cam_right), off.dot(self.cam_up), Float32(0.0))
        self.camera_rig.update(self._cam_dummy_world, center, Float32(0.0))
        self._sync_from_camera_rig()
        var rps_opt = self.app.resources.get_ptr_mut[RenderPluginStateResource]()
        if rps_opt:
            ref rps = rps_opt.value()[unsafe_offset=0]
            rps.editor_camera_override = True
            rps.editor_camera = RenderCameraPacket(
                self.cam_pos,
                self.cam_pos + self.cam_fwd * Float32(10.0),
                Vec3(0.0, 1.0, 0.0),
                self.fov_y_deg,
                self.near_z,
                Float32(1000.0),
                Float32(1.08),
            )
            rps.has_editor_camera = True

    def copy_selected(mut self) -> Int:
        """Copies the selection by stable `editor_id`, so a paste after a delete / undo / reload never
        duplicates whatever entity reused the old slot."""
        self._normalize_selection_from_primary()
        self._ensure_editor_ids()
        self.clipboard_editor_ids.clear()
        for i in range(len(self.selected_entity_ids)):
            if self.is_alive_id(self.selected_entity_ids[i]):
                var eid = self.editor_id_of(self.selected_entity_ids[i])
                if eid != 0:
                    self.clipboard_editor_ids.append(eid)
        if len(self.clipboard_editor_ids) == 0 and self.is_alive_id(self.selected_entity_id):
            var eid0 = self.editor_id_of(self.selected_entity_id)
            if eid0 != 0:
                self.clipboard_editor_ids.append(eid0)
        if len(self.clipboard_editor_ids) > 0:
            self.push_toast("Copied " + String(len(self.clipboard_editor_ids)) + " entity(s)", 0, 1.8)
        return len(self.clipboard_editor_ids)

    def clipboard_slots(self) -> List[Int]:
        """Current slots of the copied entities that still exist."""
        var out = List[Int]()
        for i in range(len(self.clipboard_editor_ids)):
            var slot = self.slot_for_editor_id(self.clipboard_editor_ids[i])
            if slot >= 0 and self.is_alive_id(slot):
                out.append(slot)
        return out^

    def paste_clipboard(mut self, record_undo: Bool = True) -> List[Int]:
        if self._time_travel_blocks_edit():
            return List[Int]()
        var srcs = self._subtree_roots(self.clipboard_slots())
        var created = List[Int]()
        if len(srcs) == 0:
            return created^

        var before_blob = self._capture_world_blob() if record_undo else List[UInt8]()
        var prev_ids = self.selected_entity_ids.copy()
        var prev_primary = self.selected_entity_id
        var prev_anchor = self.selection_anchor_id

        for i in range(len(srcs)):
            var nid = self._duplicate_entity_raw(srcs[i])
            if nid >= 0:
                created.append(nid)
        if len(created) == 0:
            return created^

        self.selected_entity_ids = created.copy()
        self.selected_entity_id = created[len(created) - 1]
        self.selection_anchor_id = created[0]
        self._sync_ecs_and_physics()

        if record_undo:
            var aff = created.copy()
            self._record_world_tx(
                TX_BATCH_EDIT,
                self.selected_entity_id,
                aff^,
                before_blob^,
                prev_ids,
                prev_primary,
                prev_anchor,
                "Paste " + String(len(created)) + " Entities",
            )
        self.push_toast("Pasted " + String(len(created)) + " entity(s)", 0, 1.8)
        return created^

    def _clear_render_and_resolver_scene_caches(mut self):
        var rps_opt = self.app.resources.get_ptr_mut[RenderPluginStateResource]()
        if rps_opt:
            ref rps = rps_opt.value()[unsafe_offset=0]
            for item in rps.override_slots.items():
                if item.value.slot_id >= 0:
                    rps.free_override_slots.append(item.value.slot_id)
            rps.override_slots.clear()
            rps.studio_override_mat_ids.clear()
            rps.entity_smear_scales.clear()
            var renderer = self.app.resources.get_ptr_mut[ScalableRenderer]()
            if renderer:
                var keys = List[UInt64]()
                for key in rps.skinned_parts.keys():
                    keys.append(key)
                for key in keys:
                    release_scene_skin(rps, renderer.value()[], key)
            rps.skinned_parts.clear()
            rps.preview_skeletons.clear()
            rps.skinned_entries.clear()
            rps.skinned_model_ids.clear()
            rps.skinned_invalidated.clear()
            rps.preview_bone_palettes.clear()
            rps.preview_prev_bone_palettes.clear()
            rps.preview_world_transforms.clear()
        var res_opt = self.app.resources.get_ptr_mut[SceneAssetResolver]()
        if res_opt:
            res_opt.value()[unsafe_offset=0].skel_entity_rig_keys.clear()
            res_opt.value()[unsafe_offset=0].mesh_default_mat_ids.clear()
        var sync_style_opt = self.app.resources.get_ptr_mut[StudioFlmatStyleSyncResource]()
        if sync_style_opt:
            sync_style_opt.value()[unsafe_offset=0].synced_entity_epochs.clear()
            sync_style_opt.value()[unsafe_offset=0].known_internal_mat_epochs.clear()
            sync_style_opt.value()[unsafe_offset=0].external_mat_reload_epochs.clear()

    def commit_flmat_asset_edit(
        mut self, path: String, ref_path: String, eid: Int, asset: FlmatAsset
    ) -> Bool:
        """Persists an `.flmat` edit to disk and guarantees an undo/redo step is recorded."""
        if path.byte_length() == 0:
            return False
        var before_blob = self._capture_world_blob()
        var saved = save_flmat_file(path, asset)
        if not saved:
            return False
        if eid >= 0 and self.is_alive_id(eid):
            _ = self._assign_flmat_to_entity(eid, ref_path)
        else:
            _ = self.commit_ecs_edit(
                -1, "Edit Material " + Self._basename(ref_path), before_blob^
            )
        return True

    def commit_pending_flmat_edit(mut self) -> Bool:
        """Saves a buffered .flmat text edit (one disk write and one undo step for the whole edit)."""
        if self.flmat_pending_path.byte_length() == 0:
            return False
        var path = self.flmat_pending_path
        var ref_path = self.flmat_pending_ref
        var eid = (
            self.slot_for_editor_id(self.flmat_pending_editor_id) if self.flmat_pending_editor_id != 0 else self.flmat_pending_eid
        )
        var asset = self.flmat_pending.copy()
        var stamp = self.flmat_pending_stamp
        self.flmat_pending_path = String("")
        self.flmat_pending_ref = String("")
        self.flmat_pending_eid = -1
        self.flmat_pending_editor_id = UInt64(0)
        self.flmat_pending_stamp = (-1, 0)
        var now_stamp = file_stamp(path)
        if stamp[0] >= 0 and (now_stamp[0] != stamp[0] or now_stamp[1] != stamp[1]):
            self.push_toast("Material changed on disk; your unsaved edit to it was not written", 1, 4.0)
            return False
        return self.commit_flmat_asset_edit(path, ref_path, eid, asset)

    def flush_stale_flmat_edit(mut self):
        """Saves a pending material edit the Inspector no longer shows (deselected, collapsed, closed)."""
        if self.flmat_pending_path.byte_length() > 0 and self.ui_time_sec - self.flmat_pending_touch_sec > Float32(0.3):
            _ = self.commit_pending_flmat_edit()

    def request_load_scene(mut self, path: String = "", force: Bool = False) -> Bool:
        """Interactive scene load: asks Save / Discard / Cancel first when the current scene is dirty,
        because `load_scene_file` replaces the world (the load itself is one undo step)."""
        if not force and self.dirty:
            self.pending_load_path = path
            self.confirm_modal_open = True
            self.confirm_modal_action = 3
            return False
        return self.load_scene_file(path)

    def new_scene(mut self, force: Bool = False) -> Bool:
        """Empties the world into an *untitled* scene (the first save asks where, so it can never
        overwrite the level that was open). New is one undoable step, like a load: undo brings the old
        scene, its file path and its saved / unsaved state back."""
        _ = self.commit_pending_flmat_edit()
        if not force and self.dirty:
            self.confirm_modal_open = True
            self.confirm_modal_action = 2
            return False
        self.exit_time_travel()
        if self.pie.mode != PIE_STOPPED:
            self._abort_pie_session()
        var before_blob = self._capture_world_blob()
        if len(before_blob) == 0:
            self.push_toast("New scene refused: the current scene could not be snapshotted for undo", 2, 4.0)
            return False
        var prev_ids = self.selected_entity_ids.copy()
        var prev_primary = self.selected_entity_id
        var prev_anchor = self.selection_anchor_id
        var prev_scene_path = self.scene_file_path
        var prev_saved = self._saved_tx_id
        if self.dirty:
            self.discard_autosave()  # the user chose Discard for this scene's unsaved work
        for i in range(len(self.app.world.entities)):
            if self.app.world.entities[i].alive:
                var e = Entity(UInt32(i), self.app.world.entities[i].generation)
                _ = self.app.world.despawn(e)
        self.bump_scene_version()
        self.clipboard_editor_ids.clear()
        self.clear_selection()
        self.reject_all_mcp_approvals("Scene changed before approval")
        self.gpu_materials.clear_entity_slots()
        self._pie_frame_updated = False
        self._int_edit_wid = UInt64(0)
        self._int_edit_entity_id = -1
        self._int_edit_buf = ""
        self.preview_anim_time = Float32(0.0)
        self._last_preview_anim_time = Float32(0.0)
        self._clear_render_and_resolver_scene_caches()
        self._reset_physics_world_and_sync()
        self._reset_pie_tweaks_for_scene()
        self.scene_file_path = String("")
        self.discard_autosave()  # a stale untitled autosave must not be offered for this new scene
        var top_before = self._top_tx_id()
        self._record_world_tx(
            TX_BATCH_EDIT, -1, List[Int](), before_blob^, prev_ids, prev_primary, prev_anchor, "New Scene"
        )
        if self._top_tx_id() != top_before:
            ref top = self.undo_stack[len(self.undo_stack) - 1]
            top.changes_scene_path = True
            top.prev_scene_path = prev_scene_path
            top.next_scene_path = String("")
            top.prev_saved_tx_id = prev_saved
            top.load_leaves_clean = True
        self.mark_dirty(False)
        self.push_toast("New scene created", 0, 2.5)
        return True

    def request_quit(mut self) -> Bool:
        """Returns True if quit was deferred by an unsaved-changes modal; False if clean to quit immediately."""
        _ = self.commit_pending_flmat_edit()  # a half-typed material path is still the user's edit
        if self.dirty:
            self.confirm_modal_open = True
            self.confirm_modal_action = 1
            return True
        self.quit_requested = True
        return False

    def bake_navmesh(mut self) -> Int:
        var nav_pw = PhysicsWorld(gravity=Float32(0.0))
        var added = 0
        for i in range(len(self.app.world.entities)):
            if not self.app.world.entities[i].alive:
                continue
            var e = Entity(UInt32(i), self.app.world.entities[i].generation)
            var meta_opt = self.app.world.get_ptr[StudioEntityMetaComponent](e)
            if meta_opt and not meta_opt.value()[unsafe_offset=0].enabled:
                continue
            var col_opt = self.app.world.get_ptr[ColliderComponent](e)
            if not col_opt:
                continue
            ref col = col_opt.value()[unsafe_offset=0]
            if col.is_trigger:
                continue
            var rb_opt = self.app.world.get_ptr[RigidBodyComponent](e)
            if rb_opt and rb_opt.value()[unsafe_offset=0].motion_mode == BODY_MOTION_DYNAMIC:
                continue
            var pos = Vec3()
            var rot = Quat.identity()
            var gt_opt = self.app.world.get_ptr[GlobalTransform](e)
            if gt_opt:
                pos = gt_opt.value()[unsafe_offset=0].translation
                rot = gt_opt.value()[unsafe_offset=0].rotation
            else:
                var lt_opt = self.app.world.get_ptr[LocalTransform](e)
                if lt_opt:
                    pos = lt_opt.value()[unsafe_offset=0].translation
                    rot = lt_opt.value()[unsafe_offset=0].rotation
            var wpos = pos + rot.rotate(col.local_offset)
            var wrot = (rot * col.local_rot).normalized()
            if col.shape == BODY_SHAPE_SPHERE:
                _ = nav_pw.add_sphere(wpos, max(Float32(0.05), col.radius), Float32(0.0), wrot)
            elif col.shape == BODY_SHAPE_CAPSULE:
                _ = nav_pw.add_capsule(wpos, max(Float32(0.05), col.radius), max(Float32(0.05), col.half_height), Float32(0.0), wrot)
            elif col.shape == BODY_SHAPE_CONVEX_HULL and len(col.points) >= 4:
                var hull = ConvexHull.build_quickhull(col.points)
                _ = nav_pw.add_convex_hull(wpos, hull, Float32(0.0), wrot)
            else:
                var he = Vec3(
                    max(Float32(0.05), col.half_extents.x),
                    max(Float32(0.05), col.half_extents.y),
                    max(Float32(0.05), col.half_extents.z),
                )
                _ = nav_pw.add_box(wpos, he, Float32(0.0), wrot)
            added += 1
        if added == 0:
            _ = nav_pw.add_box(Vec3(0.0, -0.25, 0.0), Vec3(12.0, 0.25, 12.0), Float32(0.0))

        var poly_count = 0
        var nav_res = self.app.resources.get_ptr_mut[NavPluginStateResource]()
        if nav_res:
            poly_count = nav_res.value()[unsafe_offset=0].bake_from_physics(nav_pw)
            nav_res.value()[unsafe_offset=0].draw_debug = self.show_navmesh_overlay
        if poly_count > 0:
            self.push_toast("NavMesh baked (" + String(poly_count) + " polys)", 0, 2.5)
        else:
            self.push_toast("NavMesh bake produced 0 polys", 1, 3.0)
        return poly_count

    def spawn_card_entity(mut self, card_idx: Int) -> Int:
        var before_blob = self._capture_world_blob()
        var prev_ids = self.selected_entity_ids.copy()
        var prev_primary = self.selected_entity_id
        var prev_anchor = self.selection_anchor_id

        var label: String
        if card_idx == SPAWN_CARD_CUBE:
            label = "Cube"
        elif card_idx == SPAWN_CARD_POINT_LIGHT:
            label = "PointLight"
        elif card_idx == SPAWN_CARD_SPOT_LIGHT:
            label = "SpotLight"
        elif card_idx == SPAWN_CARD_CAMERA:
            label = "Camera"
        elif card_idx == SPAWN_CARD_AUDIO:
            label = "AudioEmitter"
        elif card_idx == SPAWN_CARD_SPHERE:
            label = "Sphere"
        elif card_idx == SPAWN_CARD_PLANE:
            label = "Plane"
        elif card_idx == SPAWN_CARD_SUN:
            label = "Sun"
        else:
            label = "Empty"

        var e = self.app.world.spawn_empty()
        self.bump_scene_version()
        var eid = Int(e.index)
        var pos = Vec3(0.0, 1.0, 0.0)
        var rot = Quat.identity()
        var scl = Vec3(1.0, 1.0, 1.0)
        var col_kind = COLLIDER_NONE
        var col_he = Vec3(0.5, 0.5, 0.5)
        if card_idx == SPAWN_CARD_CUBE:
            pos = Vec3(0.0, 0.5, 0.0)
            col_kind = COLLIDER_BOX
        elif card_idx == SPAWN_CARD_SPHERE:
            # The shared SubD orb primitive (radius 0.88) scaled to a 0.5 m radius sphere.
            pos = Vec3(0.0, 0.5, 0.0)
            var k = Float32(0.5) / Float32(0.88)
            scl = Vec3(k, k, k)
            col_kind = COLLIDER_SPHERE
        elif card_idx == SPAWN_CARD_PLANE:
            # The reference-grid primitive (36 m span) scaled to a SPAWN_PLANE_SIZE_M square floor.
            pos = Vec3(0.0, 0.0, 0.0)
            var k = SPAWN_PLANE_SIZE_M / Float32(36.0)
            scl = Vec3(k, 1.0, k)
            col_kind = COLLIDER_BOX
            col_he = Vec3(SPAWN_PLANE_SIZE_M * Float32(0.5), Float32(0.02), SPAWN_PLANE_SIZE_M * Float32(0.5))
        elif card_idx == SPAWN_CARD_SUN:
            pos = Vec3(0.0, 6.0, 0.0)
        var lt = LocalTransform(pos, rot, scl)
        var gt = GlobalTransform.from_local(lt)
        _ = self.app.world.insert[LocalTransform](e, lt)
        _ = self.app.world.insert[GlobalTransform](e, gt.copy())
        _ = self.app.world.insert[PrevGlobalTransform](e, PrevGlobalTransform(gt^))
        _ = self.app.world.insert[StudioEntityMetaComponent](
            e,
            StudioEntityMetaComponent(
                name=label + "_" + String(eid),
                collider_kind=col_kind,
                collider_half_extents=col_he,
            ),
        )
        _ = self.app.world.insert[StudioStyleComponent](e, StudioStyleComponent())
        if card_idx == SPAWN_CARD_SPHERE or card_idx == SPAWN_CARD_PLANE:
            var sphere = card_idx == SPAWN_CARD_SPHERE
            # Logical showcase ids (1 = orb, 2 = grid) until the GPU primitives are registered.
            var mesh_id = 1 if sphere else 2
            if self.gpu_materials.uploaded:
                mesh_id = self.gpu_materials.orb_mesh_id if sphere else self.gpu_materials.grid_mesh_id
            _ = self.app.world.insert[MeshRendererComponent](e, MeshRendererComponent(mesh_id, -1, True, True))
            var tint = Vec3(0.82, 0.84, 0.88) if sphere else Vec3(0.42, 0.45, 0.50)
            _ = self.app.world.insert[MaterialOverrideComponent](
                e, MaterialOverrideComponent(-1, tint, Float32(0.38) if sphere else Float32(0.7), Float32(0.10) if sphere else Float32(0.02), Vec3(), True)
            )
            self._apply_collider_and_rb(e, col_kind, col_he, Float32(0.0), Float32(0.32), Float32(0.55), Vec3(), Vec3())
        elif card_idx == SPAWN_CARD_SUN:
            # A directional sun: the render plugin takes the sun from the first enabled EnvironmentComponent.
            _ = self.app.world.insert[EnvironmentComponent](e, EnvironmentComponent())
        if card_idx == SPAWN_CARD_CUBE:
            _ = self.app.world.insert[MeshRendererComponent](e, MeshRendererComponent(self.default_cube_mesh_id(), -1, True, True))
            _ = self.app.world.insert[MaterialOverrideComponent](
                e, MaterialOverrideComponent(-1, Vec3(0.82, 0.84, 0.88), Float32(0.38), Float32(0.10), Vec3(), True)
            )
            self._apply_collider_and_rb(e, COLLIDER_BOX, Vec3(0.5, 0.5, 0.5), Float32(0.0), Float32(0.32), Float32(0.55), Vec3(), Vec3())
        elif card_idx == 2:
            _ = self.app.world.insert[PointLightComponent](
                e, PointLightComponent(radiance=Vec3(12.0, 11.4, 10.56), radius=Float32(14.0), enabled=True)
            )
        elif card_idx == 3:
            _ = self.app.world.insert[SpotLightComponent](
                e,
                SpotLightComponent(
                    radiance=Vec3(16.0, 15.36, 14.4),
                    range=Float32(25.0),
                    inner_deg=Float32(25.0),
                    outer_deg=Float32(42.0),
                    direction=Vec3(0.0, -1.0, 0.0),
                    enabled=True,
                ),
            )
        elif card_idx == 4:
            _ = self.app.world.insert[CameraComponent](
                e, CameraComponent(fov_y_deg=Float32(60.0), near_z=Float32(0.1), far_z=Float32(500.0), active=False)
            )
        elif card_idx == 5:
            _ = self.app.world.insert[AudioEmitterComponent](e, AudioEmitterComponent())

        self.select_entity(eid)
        self._sync_ecs_and_physics()
        var aff = List[Int]()
        aff.append(eid)
        self._record_world_tx(
            TX_SPAWN_ENTITY, eid, aff^, before_blob^, prev_ids, prev_primary, prev_anchor, "Spawn " + label
        )
        self.push_toast("Spawned " + label, 0, 2.0)
        return eid

    def spawn_prefab_from_palette(mut self) -> Bool:
        """Quick Spawn "Prefab": instantiates the last-used `.flprefab`, else opens the asset palette
        filtered to prefabs so the user picks one."""
        if self.last_prefab_entry.byte_length() > 0:
            for i in range(len(self.asset_browser_entries)):
                if self.asset_browser_entries[i] == self.last_prefab_entry:
                    var last = self.last_prefab_entry
                    return self.activate_asset_entry(last) >= 0
        var any_prefab = False
        for i in range(len(self.asset_browser_entries)):
            if Self._ascii_lower(self.asset_browser_entries[i]).endswith(".flprefab"):
                any_prefab = True
                break
        if not any_prefab:
            self.push_toast("No .flprefab assets in this project", 1, 2.5)
            return False
        self.open_command_palette(PALETTE_ALL, "#.flprefab")
        return True

    def launch_art_tool(mut self, action: String):
        var launcher = _resolve_flint_launcher_path()
        var project = self.project_root if self.project_root.byte_length() else env_value("FLINT_STUDIO_PROJECT")
        if launcher.byte_length() == 0 or project.byte_length() == 0:
            self.push_toast("Could not locate the Flint launcher or open project", 2, 3)
            return
        var args: List[String] = ["/bin/bash", launcher]
        if action == "first-art-edit":
            args.append(action)
        else:
            args.append("art-review")
            args.append("ui")
            if action == "contact":
                args.append("--contact")
        if self.art_jobs.start_argv_job(JOB_KIND_TASK, action, args, project) < 0:
            self.push_toast("Could not start the art tool", 2, 3)

    def package_project_with_profiles(mut self) -> Bool:
        """Runs `tools/flint.sh studio --build-profiles` in the project (Build menu and palette)."""
        var launcher = _resolve_flint_launcher_path()
        var proj = self.project_root if self.project_root.byte_length() > 0 else env_value("FLINT_STUDIO_PROJECT")
        if launcher.byte_length() == 0 or proj.byte_length() == 0:
            self.push_toast("Could not locate tools/flint.sh or project", 2, 3.5)
            return False
        _ = make_dirs(proj + "/build")
        var args = List[String]()
        args.append("/bin/bash")
        args.append(launcher)
        args.append("studio")
        args.append("--build-profiles")
        var rc = run_process_redirected(args, cwd=proj, log_path=proj + "/build/package.log")
        var ok = rc == Int32(0)
        self.push_toast("Profile package complete" if ok else "Profile package failed (see build/package.log)", 0 if ok else 2, 3.5)
        return ok

    def dock_panel_shown(self, panel_name: String) -> Bool:
        """True when `panel_name` is the active tab of a non-collapsed dock node."""
        var info = self.dock.find_panel(panel_name)
        if info[0] < 0 or info[0] >= len(self.dock.nodes):
            return False
        return info[2] and not self.dock.is_node_collapsed(info[0])

    def toggle_dock_panel(mut self, panel_name: String) -> Bool:
        """Shows `panel_name`, or hides it when it is already showing (switches its tab group back to
        a sibling tab, or collapses a single-tab group). Returns whether the panel is now shown."""
        if not self.dock_panel_shown(panel_name):
            _ = WorkspacePresetManager.ensure_panel_visible(self.dock, panel_name)
            return self.dock_panel_shown(panel_name)
        var nid = self.dock.find_panel(panel_name)[0]
        if self.dock.nodes[nid].kind != DOCK_TABS:
            return True
        var sibling = String("")
        for t in range(len(self.dock.nodes[nid].tabs)):
            if self.dock.nodes[nid].tabs[t] != panel_name:
                sibling = self.dock.nodes[nid].tabs[t]
                break
        if sibling.byte_length() > 0:
            _ = self.dock.activate_tab(sibling)
        else:
            _ = self.dock.toggle_node_collapsed(nid)
        return False

    # ---- Editor Input ----

    def place_menu_bar(mut self, lw: Float32, lh: Float32) -> Bool:
        """Lays out the menu strip in logical pixels: in the Toolbar panel when it is shown, else just
        below the header bar. Drawing and hit-testing both use this, so the dropdown rows react where
        they are drawn. Returns whether the Toolbar panel holds the strip."""
        var panel = self.dock.find_panel("Toolbar")
        var has_toolbar = panel[0] >= 0 and panel[2]
        ref bar = self.menu.bar
        if has_toolbar:
            bar.x = Int(panel[3].x) + 4
            bar.y = Int(panel[3].y)
            bar.height = min(30, max(1, Int(panel[3].h)))
        else:
            bar.x = 8
            bar.y = Int(STUDIO_HEADER_BAR_H) + 2
            bar.height = 28
        bar.screen_w = Int(lw)
        bar.screen_h = Int(lh)
        return has_toolbar

    def handle_command_menu(mut self, inp: InputState, width: Int, height: Int) -> Bool:
        if self.ui_ctx.modal_depth > 0 or self.ui_ctx.had_modal_prev_frame or self.command_palette.is_open:
            self.menu.bar.group = -1
            self.flush_menu_message()
            return False
        self.menu.poll()
        self.flush_menu_message()  # tool launch / exit status from `SceneMenu.poll`
        # The menu bar is drawn into the scaled `ui_ctx` list, so lay it out and hit-test it in logical pixels.
        var ui_s = self.effective_ui_scale()
        var lw = Float32(width) / ui_s
        var lh = Float32(height) / ui_s
        self.dock.solve_layout(
            RectF(0.0, STUDIO_HEADER_BAR_H, lw, max(Float32(64.0), lh - STUDIO_HEADER_BAR_H - STUDIO_STATUS_BAR_H))
        )
        var has_toolbar = self.place_menu_bar(lw, lh)
        ref bar = self.menu.bar
        var in_play = self.pie.mode != PIE_STOPPED
        bar.groups[0].items[0].enabled = not in_play
        bar.groups[0].items[1].enabled = not in_play
        bar.groups[0].items[2].enabled = not in_play
        # Open, Save As and Recover do nothing during Play: show them disabled.
        for fi in range(3, len(bar.groups[0].items)):
            bar.groups[0].items[fi].enabled = not in_play
        bar.groups[1].items[0].enabled = (not in_play) and Bool(self.undo_stack)
        bar.groups[1].items[1].enabled = (not in_play) and Bool(self.redo_stack)
        bar.groups[1].items[2].enabled = (not in_play) and self.selected_count() > 0
        bar.groups[1].items[3].enabled = (not in_play) and self.selected_count() > 0
        if len(bar.groups[1].items) > 5:
            bar.groups[1].items[4].enabled = not in_play  # Select all
            bar.groups[1].items[5].enabled = (not in_play) and self.selected_count() == 1  # Rename
        bar.groups[2].items[3].title = "Disable grid snapping" if self.snap_enabled else "Enable grid snapping"
        bar.groups[2].items[4].title = "Gizmo: Local Space" if self.gizmo_local_space else "Gizmo: World Space"
        bar.groups[2].items[5].enabled = self.selected_count() > 0
        if len(bar.groups[2].items) > 6:
            bar.groups[2].items[6].title = "Pivot: Active Entity" if self.pivot_mode == PIVOT_ACTIVE else "Pivot: Bounds Centre"
        bar.groups[3].items[0].title = "Resume simulation" if self.pie.mode==PIE_PAUSED else "Play scene"
        bar.groups[3].items[0].enabled = self.pie.mode!=PIE_PLAYING
        bar.groups[3].items[1].enabled = self.pie.mode==PIE_PLAYING
        bar.groups[3].items[2].enabled = self.pie.mode!=PIE_STOPPED
        bar.groups[3].items[3].enabled = self.pie.mode!=PIE_PLAYING
        if len(bar.groups[3].items) > 4:
            bar.groups[3].items[4].enabled = (
                self.gameplay_so_path.byte_length() > 0
                or self.hot_reload_host.is_loaded()
                or self.project_root.byte_length() > 0
            )
        if len(bar.groups[3].items) > 5:
            bar.groups[3].items[5].enabled = in_play
            bar.set_item_checked(scene_menu.TWEAKS, self.pie_tweaks.visible)
        bar.groups[4].items[0].enabled = self.menu.has_project and self.menu.has_launcher and self.menu.library_pid <= 0
        if len(bar.groups) >= 7:
            bar.groups[6].items[1].title = "Hide NavMesh Overlay" if self.show_navmesh_overlay else "Show NavMesh Overlay"
            bar.groups[6].items[2].title = "Hide Collider Overlay" if self.show_collider_overlay else "Show Collider Overlay"
        if len(bar.groups) >= 8:
            var can_pkg = (not in_play) and (
                self.menu.has_project
                or (self.project_root.byte_length() > 0 and file_size(self.project_root + "/flint.toml") >= 0)
            )
            bar.groups[7].items[0].enabled = can_pkg
            bar.groups[7].items[1].enabled = can_pkg
        if not has_toolbar and bar.group < 0:
            return False
        var action = bar.input(inp, Int(inp.last_mouse_x / ui_s), Int(inp.last_mouse_y / ui_s))
        if action==scene_menu.SAVE and not in_play:
            _ = self.save_scene_file()  # toasts its own result
        elif action==scene_menu.LOAD and not in_play:
            # "Revert to saved": load failures toast inside `load_scene_file`.
            if self.request_load_scene():
                self.menu.message = "Reverted to the saved scene"
        elif action==scene_menu.NEW_SCENE and not in_play:
            _ = self.new_scene(force=False)
        elif action==scene_menu.OPEN_SCENE and not in_play:
            self.open_file_modal(False)
        elif action==scene_menu.SAVE_AS and not in_play:
            self.open_file_modal(True)
        elif action==scene_menu.RECOVER_AUTOSAVE and not in_play:
            if self.autosave_available():
                _ = self.recover_autosave()
            else:
                self.push_toast("No autosave newer than the scene file", 0, 2.5)
        elif action==scene_menu.SELECT_ALL and not in_play:
            self.select_all_entities()
        elif action==scene_menu.RENAME and not in_play:
            _ = self.begin_rename_selected()
        elif action==scene_menu.PIVOT_MODE:
            self.toggle_pivot_mode()
        elif action==scene_menu.WINDOW_RESET_LAYOUT:
            self.reset_layout()
        elif action==scene_menu.WINDOW_CONSOLE:
            self.console_open = True
        elif action==scene_menu.HELP_SHORTCUTS:
            self.help_open = True
        elif action==scene_menu.HELP_PALETTE:
            self.open_command_palette(PALETTE_ALL)
        elif action==scene_menu.UNDO and not in_play:
            _ = self.undo()
        elif action==scene_menu.REDO and not in_play:
            _ = self.redo()
        elif action==scene_menu.DUPLICATE and not in_play and self.selected_count()>0:
            if len(self.selected_entity_ids) > 1:
                _ = self.duplicate_selected(record_undo=True)
            elif self.selected_entity_id >= 0:
                _ = self.duplicate_entity(self.selected_entity_id, record_undo=True)
        elif action==scene_menu.DELETE_SEL and not in_play and self.selected_count()>0:
            if len(self.selected_entity_ids) > 1:
                _ = self.despawn_selected(record_undo=True)
            elif self.selected_entity_id >= 0:
                _ = self.despawn_entity(self.selected_entity_id, record_undo=True)
        elif action==scene_menu.MOVE:
            self.gizmo_mode = GIZMO_MODE_TRANSLATE
        elif action==scene_menu.ROTATE:
            self.gizmo_mode = GIZMO_MODE_ROTATE
        elif action==scene_menu.SCALE:
            self.gizmo_mode = GIZMO_MODE_SCALE
        elif action==scene_menu.SNAP:
            self.snap_enabled = not self.snap_enabled
        elif action==scene_menu.GIZMO_SPACE:
            self.toggle_gizmo_space()
        elif action==scene_menu.FRAME_SEL:
            self.frame_selection()
        elif action==scene_menu.PLAY:
            _ = self.pie_play()
        elif action==scene_menu.PAUSE:
            _ = self.pie_pause()
        elif action==scene_menu.STOP:
            try:
                _ = self.pie_stop()
            except err:
                self.menu.message = String(err)
        elif action==scene_menu.STEP:
            _ = self.pie_step(1, Float32(1.0 / 60.0))
        elif action==scene_menu.TWEAKS and in_play:
            self.pie_tweaks.visible = not self.pie_tweaks.visible
            self.pie_tweaks.dragging = -1
            self.pie_tweaks.hot_row = -1
            self.pie_tweaks.hot_button = -1
        elif action==scene_menu.RELOAD_SO:
            var ok = self.reload_gameplay_plugin()
            self.menu.message = "Reloaded gameplay .so" if ok else ("Reload .so failed: " + self.hot_reload_host.last_error)
        elif action==scene_menu.SPAWN_EMPTY:
            _ = self.spawn_card_entity(0)
        elif action==scene_menu.SPAWN_CUBE:
            _ = self.spawn_card_entity(1)
        elif action==scene_menu.SPAWN_POINT_LIGHT:
            _ = self.spawn_card_entity(2)
        elif action==scene_menu.SPAWN_SPOT_LIGHT:
            _ = self.spawn_card_entity(3)
        elif action==scene_menu.SPAWN_CAMERA:
            _ = self.spawn_card_entity(4)
        elif action==scene_menu.SPAWN_AUDIO:
            _ = self.spawn_card_entity(5)
        elif action==scene_menu.BAKE_NAVMESH:
            var pc = self.bake_navmesh()
            self.menu.message = "NavMesh baked (" + String(pc) + " polys)"
        elif action==scene_menu.TOGGLE_NAV_OVERLAY:
            self.show_navmesh_overlay = not self.show_navmesh_overlay
            var nav_res = self.app.resources.get_ptr_mut[NavPluginStateResource]()
            if nav_res:
                nav_res.value()[unsafe_offset=0].draw_debug = self.show_navmesh_overlay
        elif action==scene_menu.TOGGLE_COL_OVERLAY:
            self.show_collider_overlay = not self.show_collider_overlay
        elif action==scene_menu.SOURCE:
            _ = WorkspacePresetManager.ensure_panel_visible(self.dock, PANEL_CODE_DRAWER)
            _ = self.source_editor.start_docked_shell(80, 18)
        elif action==scene_menu.MOTION_TAKES:
            self.menu.open_takes()
        elif action==scene_menu.KIMODO:
            self.menu.open_kimodo()
        elif action==scene_menu.KIMODO_FRAMES_DEC:
            _ = self.menu.step_kimodo_frames(-15)
        elif action==scene_menu.KIMODO_FRAMES_INC:
            _ = self.menu.step_kimodo_frames(15)
        elif action==scene_menu.KIMODO_SEED_PREV:
            _ = self.menu.step_kimodo_seed(-1)
        elif action==scene_menu.KIMODO_SEED_NEXT:
            _ = self.menu.step_kimodo_seed(1)
        elif action==scene_menu.LIBRARY:
            self.menu.open_library()
        elif action == scene_menu.PACKAGE and not in_play:
            var pkg_res = self.package_project()
            if pkg_res[0]:
                self.push_toast("Packaged -> " + pkg_res[1], 0, 3.0)
            else:
                self.push_toast(pkg_res[1], 2, 4.0)
        elif action == scene_menu.PACKAGE_PROFILES and not in_play:
            _ = self.package_project_with_profiles()
        self.flush_menu_message()
        return action>=0

    def flush_menu_message(mut self):
        """Shows `SceneMenu.message` (menu actions, tool launches and exits) as a toast + console line."""
        if self.menu.message.byte_length() == 0:
            return
        var msg = self.menu.message
        self.menu.message = ""
        var low = Self._ascii_lower(msg)
        var sev = 2 if (low.find("could not") >= 0 or low.find("failed") >= 0 or low.find("error") >= 0) else 0
        self.push_toast(msg, sev, 3.0)

    def process_editor_input(mut self, input: InputState, dt: Float32) -> Bool:
        """Evaluates `InputMap` editor hotkeys (`W/E/R/X/F`, `Ctrl+Z`, `Ctrl+Shift+Z`/`Ctrl+Y`, `F5`/`Shift+F6`/`F7`, `Ctrl+Q` quit)
        and `CameraRig` orbit/fly while respecting `UiContext` keyboard/mouse capture barriers and `StudioPlay`."""
        self.tick_toasts(dt)
        self.input_map.update(input, dt)
        var modal_open = self.confirm_modal_open or self.ui_ctx.modal_depth > 0 or self.ui_ctx.had_modal_prev_frame
        var ctrl_down = input.key_down(341) or input.key_down(345)
        var shift_down = input.key_down(340) or input.key_down(344)
        var alt_down = input.key_down(342) or input.key_down(346)

        # Global Studio v2 Command Palette toggle (`Ctrl+K`) & Quick Spawn (`Shift+A`)
        if not modal_open and not self.input_rebind_active:
            if ctrl_down and input.key_pressed(75):  # Ctrl+K
                if self.command_palette.is_open:
                    self.command_palette.close()
                else:
                    self.open_command_palette(PALETTE_ALL)
                return True
            if self.command_palette.is_open:
                self.pie_tweaks.dragging = -1
                self.pie_tweaks.hot_row = -1
                self.pie_tweaks.hot_button = -1
                if input.key_pressed_or_repeat(UI_KEY_BACKSPACE) and self.command_palette.raw_query.byte_length() > 0:
                    var nq = utf8_drop_last_char(self.command_palette.raw_query)
                    self.command_palette.set_query(nq)
                elif input.text_input_utf8.byte_length() > 0:
                    # Any UTF-8 text (accents, AltGr symbols, CJK); only ASCII control bytes are dropped,
                    # which keeps multi-byte sequences whole.
                    var q_bytes = List[UInt8]()
                    for b in input.text_input_utf8.as_bytes():
                        if b >= 32 and b != 127:
                            q_bytes.append(b)
                    if len(q_bytes) > 0:
                        self.command_palette.set_query(self.command_palette.raw_query + String(unsafe_from_utf8=q_bytes))
                if input.ime_commit.byte_length() > 0:
                    var c_bytes = List[UInt8]()
                    for b in input.ime_commit.as_bytes():
                        if b >= 32 and b != 127:
                            c_bytes.append(b)
                    if len(c_bytes) > 0:
                        self.command_palette.set_query(self.command_palette.raw_query + String(unsafe_from_utf8=c_bytes))
                self.command_palette.ime_preedit = input.ime_preedit if input.ime_active else String("")
                var pal_act = self.command_palette.handle_key(
                    key_up=input.key_pressed_or_repeat(UI_KEY_UP),
                    key_down=input.key_pressed_or_repeat(UI_KEY_DOWN),
                    key_tab=input.key_pressed(UI_KEY_TAB),
                    key_shift=shift_down,
                    key_enter=input.key_pressed(UI_KEY_ENTER),
                    key_esc=input.key_pressed(UI_KEY_ESCAPE),
                )
                if pal_act.executed:
                    _ = self.execute_palette_action(pal_act)
                return True

        var kbd_captured = (
            modal_open
            or self.command_palette.is_open
            or self.agent_panel.wants_keyboard()
            or self.code_drawer.has_keyboard_focus
            or (self.source_editor.docked_mode and self.source_editor.terminal_focused)
            or self.ui_ctx.wants_keyboard()
            or self.menu.bar.group >= 0
        )
        var _sc = self.effective_ui_scale()
        var _lmx = input.last_mouse_x / _sc
        var _lmy = input.last_mouse_y / _sc
        var mouse_captured = (
            modal_open
            or self.command_palette.is_open
            or self.ui_ctx.wants_mouse()
            or self.header_bar.contains_point(_lmx, _lmy)
            or self.viewport_hud.contains_point(_lmx, _lmy)
            or self.menu.bar.group >= 0
        )
        var in_play = self.pie.mode != PIE_STOPPED

        # An armed key chord (`Alt+A ...`) owns the next key press: it resolves to a palette command
        # (or cancels on Esc / an unknown key) and is swallowed so it never also fires a hotkey.
        if self.key_chord_hud.active:
            if kbd_captured:
                self.key_chord_hud.cancel()
            else:
                var chord_key = studio_chord_key_label(input)
                if chord_key.byte_length() > 0:
                    var chord_cmd = self.key_chord_hud.resolve_key(chord_key)
                    if chord_cmd >= 0:
                        _ = self.execute_palette_command(chord_cmd)
                    return True

        if in_play and not modal_open and not self.command_palette.is_open and self.menu.bar.group < 0 and not self.input_rebind_active:
            var tw_toggle = (
                TWEAK_KEY_TOGGLE
                if (not kbd_captured and not shift_down and not ctrl_down and not alt_down)
                else -1
            )
            var tw_inp = input.copy()
            var under_pie_tweaks = self.pie_tweaks.visible and self.pie_tweaks.contains(Int(_lmx), Int(_lmy))
            if (
                self.pie_tweaks.dragging < 0
                and (
                    self.ui_ctx.wants_mouse_at(_lmx, _lmy)
                    or self.header_bar.contains_point(_lmx, _lmy)
                    or (self.viewport_hud.contains_point(_lmx, _lmy) and not under_pie_tweaks)
                )
            ):
                tw_inp.has_mouse_position = False
                tw_inp.wheel = Float32(0.0)
            if self.pie_tweaks.handle_input(tw_inp, Float32(1.0) / _sc, toggle_key=tw_toggle):
                mouse_captured = True
            elif self.pie_tweaks.visible and (
                self.pie_tweaks.dragging >= 0 or self.pie_tweaks.contains(Int(_lmx), Int(_lmy))
            ):
                mouse_captured = True
        elif self.pie_tweaks.dragging >= 0 or self.pie_tweaks.hot_row >= 0 or self.pie_tweaks.hot_button >= 0:
            self.pie_tweaks.dragging = -1
            self.pie_tweaks.hot_row = -1
            self.pie_tweaks.hot_button = -1

        if not kbd_captured:
            if alt_down and input.key_pressed(65):  # Alt+A: Toggle Agent Mission Control
                _ = self.execute_palette_command(PAL_CMD_AGENT_TOGGLE_PANEL)
                _ = begin_studio_chord(
                    self.key_chord_hud,
                    "Alt+A",
                    gizmo_local=self.gizmo_local_space,
                    snap_enabled=self.snap_enabled,
                    follow_agent_cam=self.agent_bus.follow_agent_camera,
                    show_agent_overlays=self.agent_bus.theatre_overlays_enabled,
                )
            elif shift_down and not ctrl_down and not alt_down and not in_play and input.key_pressed(65):  # Shift+A: Quick Spawn
                self.open_command_palette(PALETTE_SPAWN)
                return True
            elif ctrl_down and shift_down and not alt_down and input.key_pressed(61):  # Ctrl + '+' (Shift+= on US)
                self.set_ui_scale(self.ui_scale + Float32(0.25))
                self.push_toast("UI Scale: " + String(Int(self.ui_scale * Float32(100.0) + Float32(0.5))) + "%", 0, 1.8)
            elif ctrl_down and not shift_down and not alt_down:
                if input.key_pressed(61) or input.key_pressed(334):  # Ctrl + = / + : UI Zoom In
                    self.set_ui_scale(self.ui_scale + Float32(0.25))
                    self.push_toast("UI Scale: " + String(Int(self.ui_scale * Float32(100.0) + Float32(0.5))) + "%", 0, 1.8)
                elif input.key_pressed(45) or input.key_pressed(333):  # Ctrl + - : UI Zoom Out
                    self.set_ui_scale(self.ui_scale - Float32(0.25))
                    self.push_toast("UI Scale: " + String(Int(self.ui_scale * Float32(100.0) + Float32(0.5))) + "%", 0, 1.8)
                elif input.key_pressed(48):  # Ctrl + 0 : Reset UI Scale 200%
                    self.set_ui_scale(Float32(2.0))
                    self.push_toast("UI Scale: 200%", 0, 1.8)
                elif input.key_pressed(49):
                    _ = self.apply_workspace_preset(WORKSPACE_EDIT)
                elif input.key_pressed(50):
                    _ = self.apply_workspace_preset(WORKSPACE_AGENT_STUDIO)
                elif input.key_pressed(51):
                    _ = self.apply_workspace_preset(WORKSPACE_CODE_SCENE)
                elif input.key_pressed(52):
                    _ = self.apply_workspace_preset(WORKSPACE_LOOKDEV)
                elif input.key_pressed(53):
                    _ = self.apply_workspace_preset(WORKSPACE_PLAY)

        if not kbd_captured:
            if in_play:
                if self.input_map.just_pressed("pie_release_cursor"):
                    self.release_pointer_lock()
                if self.pie.mode == PIE_PLAYING and (
                    self.input_map.just_pressed("pie_toggle_camera")
                    or (self.input_map.is_down("pie_toggle_camera") and input.key_pressed(290))
                ):
                    self.pie_camera_ejected = not self.pie_camera_ejected
                    if self.pie_camera_ejected:
                        self.release_pointer_lock()
                    var rps_tog = self.app.resources.get_ptr_mut[RenderPluginStateResource]()
                    if rps_tog:
                        rps_tog.value()[unsafe_offset=0].editor_camera_override = self.pie_camera_ejected
                    self.push_toast(
                        "PIE Camera: Editor (Shift+F1)" if self.pie_camera_ejected else "PIE Camera: Game (Shift+F1)",
                        0,
                        1.8,
                    )
                if self.input_map.just_pressed("pie_stop"):
                    try:
                        _ = self.pie_stop()
                    except:
                        self._abort_pie_session()
                elif self.input_map.just_pressed("pie_toggle"):
                    try:
                        _ = self.pie_stop()
                    except:
                        self._abort_pie_session()
                if self.input_map.just_pressed("pie_pause"):
                    if self.pie.mode == PIE_PLAYING:
                        _ = self.pie_pause()
                    elif self.pie.mode == PIE_PAUSED:
                        _ = self.pie_play()
                if self.input_map.just_pressed("pie_step"):
                    _ = self.pie_step(1, Float32(1.0 / 60.0))
            else:
                if self.input_map.just_pressed("editor_quit"):
                    return self.request_quit()
                if self.input_map.just_pressed("source_editor"):
                    _ = WorkspacePresetManager.ensure_panel_visible(self.dock, PANEL_CODE_DRAWER)
                    _ = self.source_editor.start_docked_shell(80, 18)
                if self.input_map.just_pressed("editor_undo"):
                    _ = self.undo()
                if ctrl_down and alt_down and input.key_pressed(90):
                    # Ctrl+Alt+Z: explicit local-peer selective undo in Co-op sessions
                    _ = self.selective_undo_local_peer()
                elif self.input_map.just_pressed("editor_redo"):
                    if self.coop_transport.bound and len(self.redo_stack) == 0:
                        # Ctrl+Shift+Z in active Co-op session performs local-peer selective undo when redo stack is empty
                        _ = self.selective_undo_local_peer()
                    else:
                        _ = self.redo()
                if self.input_map.just_pressed("editor_save"):
                    _ = self.save_scene_file()
                if self.input_map.just_pressed("editor_load"):
                    _ = self.request_load_scene()
                if self.input_map.just_pressed("editor_new"):
                    _ = self.new_scene(force=False)
                if self.input_map.just_pressed("editor_save_as"):
                    self.open_file_modal(True)
                if self.input_map.just_pressed("editor_open"):
                    self.open_file_modal(False)
                if self.input_map.just_pressed("editor_help"):
                    self.help_open = True
                if self.input_map.just_pressed("editor_rename"):
                    _ = self.begin_rename_selected()
                if self.input_map.just_pressed("editor_select_all"):
                    self.select_all_entities()
                # Esc in Edit clears the selection, unless it is cancelling a gizmo drag or marquee.
                if (
                    self.input_map.just_pressed("editor_clear_selection")
                    and not self.viewport_ctrl.gizmo.dragging
                    and not self.marquee_active
                    and self.selected_count() > 0
                ):
                    self.clear_selection()
                if self.input_map.just_pressed("build_reload"):
                    var ok_so = self.reload_gameplay_plugin()
                    if ok_so:
                        self.push_toast("Reloaded gameplay .so", 0, 2.0)
                    else:
                        self.push_toast("Reload failed: " + self.hot_reload_host.last_error, 2, 4.0)
                if self.input_map.just_pressed("editor_copy") and self.selected_count() > 0:
                    _ = self.copy_selected()
                if self.input_map.just_pressed("editor_paste") and len(self.clipboard_editor_ids) > 0:
                    _ = self.paste_clipboard(record_undo=True)
                if self.input_map.just_pressed("editor_duplicate") and self.selected_count() > 0:
                    if len(self.selected_entity_ids) > 1:
                        _ = self.duplicate_selected(record_undo=True)
                    elif self.selected_entity_id >= 0:
                        _ = self.duplicate_entity(self.selected_entity_id, record_undo=True)
                if self.input_map.just_pressed("editor_delete") and self.selected_count() > 0:
                    if len(self.selected_entity_ids) > 1:
                        _ = self.despawn_selected(record_undo=True)
                    elif self.selected_entity_id >= 0:
                        _ = self.despawn_entity(self.selected_entity_id, record_undo=True)
                if self.input_map.just_pressed("frame_selection"):
                    self.frame_selection()
                if self.input_map.just_pressed("gizmo_toggle_space"):
                    self.toggle_gizmo_space()
                if self.input_map.just_pressed("pie_toggle"):
                    _ = self.pie_play()
                if self.input_map.just_pressed("pie_pause"):
                    _ = self.pie_pause()
                if self.input_map.just_pressed("pie_step"):
                    _ = self.pie_step(1, Float32(1.0 / 60.0))

        # Arrow keys drive the Hierarchy while the pointer is over it (they orbit the camera elsewhere).
        var hier_hover = False
        if not kbd_captured and not in_play:
            var h_info = self.dock.find_panel("Hierarchy")
            if h_info[0] >= 0 and h_info[2] and h_info[3].contains(_lmx, _lmy):
                hier_hover = True
                _ = self.hierarchy_key_nav(
                    input.key_pressed(UI_KEY_UP),
                    input.key_pressed(UI_KEY_DOWN),
                    input.key_pressed(263),
                    input.key_pressed(262),
                )
        var editor_cam_controllable = (self.pie.mode != PIE_PLAYING) or self.pie_camera_ejected
        if (
            not editor_cam_controllable
            or self.ui_ctx.modal_depth > 0
            or self.ui_ctx.had_modal_prev_frame
            or self.menu.bar.group >= 0
            or not input.mouse_down(1)
        ):
            self._rmb_fly_active = False
        elif not self._rmb_fly_active and input.mouse_pressed(1) and not mouse_captured and not alt_down:
            self._rmb_fly_active = True  # Alt+RMB is dolly, not fly
        var rmb_fly = self._rmb_fly_active
        if not rmb_fly and not kbd_captured and self.gizmo_interactive_allowed():
            if self.input_map.just_pressed("gizmo_translate"):
                self.gizmo_mode = GIZMO_MODE_TRANSLATE
            if self.input_map.just_pressed("gizmo_rotate"):
                self.gizmo_mode = GIZMO_MODE_ROTATE
            if self.input_map.just_pressed("gizmo_scale"):
                self.gizmo_mode = GIZMO_MODE_SCALE
            if self.input_map.just_pressed("tool_select"):
                _ = self.execute_palette_command(PAL_CMD_TOOL_SELECT)  # also drops the active handle
            if self.input_map.just_pressed("toggle_snap"):
                self.snap_enabled = not self.snap_enabled
                self.push_toast("Grid snap on" if self.snap_enabled else "Grid snap off", 0, 1.2)
            # Viewport Brush hotkeys: B (toggle brush), [ / ] (radius), Alt (SDF subtractive)
            if (not in_play) and input.key_pressed(66) and not ctrl_down and not alt_down:
                if not self.app.resources.has[BrushToolState]():
                    self.app.insert_resource(BrushToolState())
                var b_hot = self.app.resources.get_ptr_mut[BrushToolState]()
                if b_hot:
                    b_hot.value()[unsafe_offset=0].active = not b_hot.value()[unsafe_offset=0].active
                    var b_on = b_hot.value()[unsafe_offset=0].active
                    self.push_toast("Viewport Brush ON (B)" if b_on else "Viewport Brush OFF", 0, 1.4)
            var b_rad = self.app.resources.get_ptr_mut[BrushToolState]()
            if b_rad and b_rad.value()[unsafe_offset=0].active:
                if input.key_pressed(91):  # '['
                    b_rad.value()[unsafe_offset=0].adjust_radius(Float32(-0.25))
                if input.key_pressed(93):  # ']'
                    b_rad.value()[unsafe_offset=0].adjust_radius(Float32(0.25))
                b_rad.value()[unsafe_offset=0].sdf_subtractive = alt_down

        if editor_cam_controllable:
            var arrows_free = not (kbd_captured or hier_hover or self.arrows_drive_nudge())
            var orb = self.input_map.axis_2d("cam_orbit") if arrows_free else (Float32(0.0), Float32(0.0))
            var dyaw = orb[0] * Float32(80.0) * dt
            var dpitch = orb[1] * Float32(65.0) * dt
            var fly_move = Vec3()
            if rmb_fly:
                self.camera_rig.mode = CAM_MODE_FREE_FLY
                self.camera_rig.fly_pos = self.cam_pos
                dyaw += input.mouse_delta_x() * Float32(0.18)
                dpitch += input.mouse_delta_y() * Float32(0.18)
                if not kbd_captured:
                    if input.key_down(87): fly_move.z += Float32(1.0)
                    if input.key_down(83): fly_move.z -= Float32(1.0)
                    if input.key_down(68): fly_move.x += Float32(1.0)
                    if input.key_down(65): fly_move.x -= Float32(1.0)
                    if input.key_down(69): fly_move.y += Float32(1.0)
                    if input.key_down(81): fly_move.y -= Float32(1.0)
                self.update_camera(dt, dyaw, dpitch, fly_move_local=fly_move, fly_speed=Float32(8.5))
                self.cam_target = self.cam_pos + self.cam_fwd * self.camera_rig.spring_arm.target_length
                self.camera_rig.pivot_spring.value = self.cam_target
                self.camera_rig.shoulder_offset = Vec3()  # the pivot is re-derived from the eye
            else:
                self.camera_rig.mode = CAM_MODE_ORBIT_FOLLOW
                # Mouse navigation over the viewport: wheel dolly, middle-drag pan, Alt+left orbit,
                # Alt+right dolly (the DCC conventions; right-drag stays fly mode).
                if self.viewport_hovered and not mouse_captured:
                    var arm = max(Float32(0.35), self.camera_rig.spring_arm.target_length)
                    var wheel = input.mouse_wheel()
                    var dolly = Float32(1.0)
                    if wheel != Float32(0.0) and isfinite(wheel):
                        # Smooth (touchpad / hi-res) wheels report fractional notches: 0.88 per notch.
                        dolly = studio_wheel_dolly_factor(wheel)
                    if alt_down and input.mouse_down(1):
                        dolly *= max(Float32(0.5), min(Float32(2.0), Float32(1.0) + input.mouse_delta_y() * Float32(0.01)))
                    if dolly != Float32(1.0):
                        var new_arm = max(Float32(0.35), min(Float32(800.0), arm * dolly))
                        self.camera_rig.spring_arm.target_length = new_arm
                        self.camera_rig.spring_arm.current_length.value = new_arm
                        self.agent_bus.notify_user_camera_input()
                    if input.mouse_down(2):
                        # World units per physical pixel at the pivot, so the pivot tracks the cursor.
                        var k_pan = studio_pan_world_per_px(arm, self.fov_y_deg, self.viewport_xf.proj_phys_h())
                        var pan = (self.cam_right * (-input.mouse_delta_x()) + self.cam_up * input.mouse_delta_y()) * k_pan
                        if isfinite(pan.x) and isfinite(pan.y) and isfinite(pan.z):
                            self.cam_target = self.cam_target + pan
                            self.camera_rig.pivot_spring.value = self.cam_target
                            self.camera_rig.pivot_spring.velocity = Vec3()
                            self.agent_bus.notify_user_camera_input()
                    if alt_down and input.mouse_down(0):
                        dyaw += input.mouse_delta_x() * Float32(0.25)
                        dpitch += input.mouse_delta_y() * Float32(0.25)
                self.update_camera(dt, dyaw, dpitch)
        return True

    # ---- Authoritative Binary Serialization, `.flscn`/`.flscnb` Persistence & `fnv64` Hash ----

    def _collect_entity_runtime_links(self) -> List[Tuple[Int, Int, Int]]:
        var links = List[Tuple[Int, Int, Int]]()
        for i in range(len(self.app.world.entities)):
            if not self.app.world.entities[i].alive:
                continue
            var e = Entity(UInt32(i), self.app.world.entities[i].generation)
            var bid = -1
            var tid = -1
            var rb_opt = self.app.world.get_ptr[RigidBodyComponent](e)
            if rb_opt:
                bid = rb_opt.value()[unsafe_offset=0].body_id
            var col_opt = self.app.world.get_ptr[ColliderComponent](e)
            if col_opt:
                tid = col_opt.value()[unsafe_offset=0].trigger_id
            if bid >= 0 or tid >= 0:
                links.append((i, bid, tid))
        return links^

    def _restore_entity_runtime_links(mut self, links: List[Tuple[Int, Int, Int]]):
        var sync_opt = self.app.resources.get_ptr_mut[PhysicsSyncStateResource]()
        if sync_opt:
            sync_opt.value()[unsafe_offset=0] = PhysicsSyncStateResource()
        for li in range(len(links)):
            var eid = links[li][0]
            var bid = links[li][1]
            var tid = links[li][2]
            var e = self.resolve_entity(eid)
            if not e.valid():
                continue
            if bid >= 0:
                var rb_opt = self.app.world.get_ptr_mut[RigidBodyComponent](e)
                if rb_opt:
                    rb_opt.value()[unsafe_offset=0].body_id = bid
                    if sync_opt:
                        var lt_opt = self.app.world.get_ptr[LocalTransform](e)
                        var p = lt_opt.value()[unsafe_offset=0].translation if lt_opt else Vec3()
                        var r = lt_opt.value()[unsafe_offset=0].rotation if lt_opt else Quat()
                        sync_opt.value()[unsafe_offset=0].record_body(e, bid, p, r)
                        sync_opt.value()[unsafe_offset=0].record_body_collider(e, self.app.world.get_ptr[ColliderComponent](e))
            if tid >= 0:
                var col_opt = self.app.world.get_ptr_mut[ColliderComponent](e)
                if col_opt:
                    col_opt.value()[unsafe_offset=0].trigger_id = tid
                    if sync_opt:
                        sync_opt.value()[unsafe_offset=0].record_trigger(e, tid)

    def serialize(self, mut out: BlobWriter):
        out.begin(STUDIO_CHECKPOINT_FOURCC, 1)
        out.integer(self.selected_entity_id)
        out.u32(UInt32(len(self.selected_entity_ids)))
        for i in range(len(self.selected_entity_ids)):
            out.integer(self.selected_entity_ids[i])
        out.integer(self.selection_anchor_id)
        out.integer(self.sim_tick)
        out.vec3(self.gravity)
        out.f32(self.ground_plane_y)
        out.boolean(self.has_ground_plane)
        out.integer(self._ground_body_id)
        out.f32(self.stepped_clock.raw_time_sec)
        out.f32(self.stepped_clock.stepped_time_sec)
        out.f32(self.stepped_clock.step_hz)
        out.f32(self.stepped_clock.hitstop_remaining_sec)
        out.boolean(self.stepped_clock.pose_changed_this_tick)
        out.f32(self.preview_impact_blend)
        out.boolean(self.preview_impact_invert)
        out.boolean(self.preview_shockwave_active)
        out.f32(self.preview_shockwave_radius)

        var wb = BlobWriter()
        try:
            self.app.world.snapshot_blob(wb)
        except:
            pass
        _write_blob_bytes(out, wb.data)

        var pb = BlobWriter()
        var phys_opt = self.app.resources.get_ptr[PhysicsWorld]()
        if phys_opt:
            phys_opt.value()[unsafe_offset=0].serialize(pb)
        _write_blob_bytes(out, pb.data)

        var links = self._collect_entity_runtime_links()
        out.u32(UInt32(len(links)))
        for i in range(len(links)):
            out.integer(links[i][0])
            out.integer(links[i][1])
            out.integer(links[i][2])
        out.end()

    def deserialize(mut self, mut input: BlobReader) raises:
        # Read and validate the whole checkpoint into locals first; editor state is only assigned once
        # the blob is known to be complete (a truncated blob used to leave selection/clock/gravity from
        # the checkpoint paired with the old world).
        _ = input.enter(STUDIO_CHECKPOINT_FOURCC, 1)
        var sel_primary = input.integer()
        var n_sel = Int(input.u32())
        var rem_sel = max(0, input.limit() - input.offset)
        if input.failed or n_sel < 0 or n_sel > rem_sel // 8:
            input.failed = True
            input.leave()
            raise Error("Failed to read Studio checkpoint blob")
        var sel_ids = List[Int](capacity=n_sel)
        for _ in range(n_sel):
            sel_ids.append(input.integer())
        var sel_anchor = input.integer()
        var r_sim_tick = input.integer()
        var r_gravity = input.vec3()
        var r_ground_y = input.f32()
        var r_has_ground = input.boolean()
        var r_ground_body = input.integer()
        var r_raw_time = input.f32()
        var r_stepped_time = input.f32()
        var r_step_hz = input.f32()
        var r_hitstop = input.f32()
        var r_pose_changed = input.boolean()
        var r_impact_blend = input.f32()
        var r_impact_invert = input.boolean()
        var r_shock_active = input.boolean()
        var r_shock_radius = input.f32()

        var w_bytes = _read_blob_bytes(input)
        var p_bytes = _read_blob_bytes(input)
        var n_links = Int(input.u32())
        var rem_links = max(0, input.limit() - input.offset)
        if input.failed or n_links < 0 or n_links > rem_links // 24:
            input.failed = True
            input.leave()
            raise Error("Failed to read Studio checkpoint blob")
        var links = List[Tuple[Int, Int, Int]](capacity=n_links)
        for _ in range(n_links):
            var eid = input.integer()
            var bid = input.integer()
            var tid = input.integer()
            links.append((eid, bid, tid))
        input.leave()
        if input.failed:
            raise Error("Failed to read Studio checkpoint blob")

        self.selected_entity_id = sel_primary
        self.selected_entity_ids = sel_ids^
        self.selection_anchor_id = sel_anchor
        self.sim_tick = r_sim_tick
        self.gravity = r_gravity
        self.ground_plane_y = r_ground_y
        self.has_ground_plane = r_has_ground
        self._ground_body_id = r_ground_body
        self.stepped_clock.raw_time_sec = r_raw_time
        self.stepped_clock.stepped_time_sec = r_stepped_time
        self.stepped_clock.step_hz = r_step_hz
        self.stepped_clock.hitstop_remaining_sec = r_hitstop
        self.stepped_clock.pose_changed_this_tick = r_pose_changed
        self.preview_impact_blend = r_impact_blend
        self.preview_impact_invert = r_impact_invert
        self.preview_shockwave_active = r_shock_active
        self.preview_shockwave_radius = r_shock_radius

        if len(w_bytes) > 0:
            var wr = BlobReader(w_bytes^)
            self.app.world.restore_blob(wr)
            self.bump_scene_version()
            self.registry.ensure_registered_in_world(self.app.world)

        if len(p_bytes) > 0:
            var phys_opt = self.app.resources.get_ptr_mut[PhysicsWorld]()
            if phys_opt:
                var pr = BlobReader(p_bytes^)
                phys_opt.value()[unsafe_offset=0].deserialize(pr)
                phys_opt.value()[unsafe_offset=0].gravity = -self.gravity.y
            self._restore_entity_runtime_links(links)
            self._propagate_transforms_immediate()
            self._sync_compat_view()
        else:
            self._reset_physics_world_and_sync()
        self._prune_selection()

    def _compute_world_state_hash(
        self,
        world: World,
        sim_tick: Int,
        gravity: Vec3,
        ground_plane_y: Float32,
        has_ground_plane: Bool,
        stepped_clock: SteppedAnimClock,
        preview_impact_blend: Float32,
        preview_impact_invert: Bool,
        preview_shockwave_active: Bool,
        preview_shockwave_radius: Float32,
    ) -> UInt64:
        return ecs_compute_world_state_hash(
            self.registry, world, sim_tick, gravity, ground_plane_y, has_ground_plane, stepped_clock, preview_impact_blend, preview_impact_invert, preview_shockwave_active, preview_shockwave_radius
        )

    def state_hash(self) -> UInt64:
        """Computes bit-exact `fnv64` digest over canonical authored ECS/Scene + Studio sim state
        (strictly invariant to ephemeral `PhysicsWorld` runtime IDs)."""
        return self._compute_world_state_hash(
            self.app.world,
            self.sim_tick,
            self.gravity,
            self.ground_plane_y,
            self.has_ground_plane,
            self.stepped_clock,
            self.preview_impact_blend,
            self.preview_impact_invert,
            self.preview_shockwave_active,
            self.preview_shockwave_radius,
        )

    def has_isolated_pie_world(self) -> Bool:
        """True while PIE is active/paused with an untouched authoring `World` parked outside `self.app.world`."""
        return self.pie.mode != PIE_STOPPED and Bool(self.pie_authoring_world)

    def authoring_world_hash(self) -> UInt64:
        """Computes the canonical `fnv64` state digest of the untouched authoring `World`.
        During PIE, hashes the parked `pie_authoring_world` + authoring metadata without touching runtime PIE state."""
        if self.has_isolated_pie_world():
            return self._compute_world_state_hash(
                self.pie_authoring_world.value(),
                self._pie_authoring_meta.sim_tick,
                self._pie_authoring_meta.gravity,
                self._pie_authoring_meta.ground_plane_y,
                self._pie_authoring_meta.has_ground_plane,
                self._pie_authoring_meta.stepped_clock,
                self._pie_authoring_meta.preview_impact_blend,
                self._pie_authoring_meta.preview_impact_invert,
                self._pie_authoring_meta.preview_shockwave_active,
                self._pie_authoring_meta.preview_shockwave_radius,
            )
        return self.state_hash()

    def _resolve_scene_io_path(self, path: String) -> String:
        return resolve_scene_io_path(path, self.scene_file_path, self.project_root)

    def recent_scenes_path(self) -> String:
        var root = self.project_root if self.project_root.byte_length() > 0 else String(".")
        return root + "/.flint/recent_scenes.txt"

    def load_recent_scenes(mut self):
        """Reads `<project>/.flint/recent_scenes.txt` (one path per line, newest first)."""
        self.recent_scenes.clear()
        var raw = read_bytes(self.recent_scenes_path())
        var line = List[UInt8]()
        for i in range(len(raw) + 1):
            if i == len(raw) or raw[i] == 10:
                if len(line) > 0 and len(self.recent_scenes) < STUDIO_RECENT_SCENES_CAP:
                    self.recent_scenes.append(String(unsafe_from_utf8=line))
                line.clear()
            elif raw[i] != 13:
                line.append(raw[i])

    def note_recent_scene(mut self, path: String):
        """Moves `path` to the front of the recent-scenes list and writes the list back."""
        if path.byte_length() == 0:
            return
        var out_list = List[String]()
        out_list.append(path)
        for i in range(len(self.recent_scenes)):
            if self.recent_scenes[i] != path and len(out_list) < STUDIO_RECENT_SCENES_CAP:
                out_list.append(self.recent_scenes[i])
        self.recent_scenes = out_list^
        if self.project_root.byte_length() == 0:
            return  # no project: keep the list in memory, never write into whatever the cwd is
        var buf = List[UInt8]()
        for i in range(len(self.recent_scenes)):
            for b in self.recent_scenes[i].as_bytes():
                buf.append(b)
            buf.append(10)
        var dst = self.recent_scenes_path()
        _ = make_dirs(parent_directory(dst))
        _ = write_file_durable(dst, buf)

    def open_file_modal(mut self, save_as: Bool):
        self.file_modal_open = True
        self.file_modal_save_as = save_as
        self.file_modal_path = self.scene_file_path
        self.load_recent_scenes()

    def submit_file_modal(mut self) -> Bool:
        """Runs the Open / Save As the file dialog was opened for; keeps the dialog open on failure."""
        var path = self.file_modal_path
        if path.byte_length() == 0:
            self.push_toast("Enter a scene path", 1, 2.5)
            return False
        if self.file_modal_save_as:
            if not (path.endswith(".flscn") or path.endswith(".flscnb") or path.endswith(".flscene")):
                path += ".flscnb"
            var ok = self.save_scene_file(path)
            if ok:
                self.file_modal_open = False
                self.push_toast("Saved " + self.scene_file_path, 0, 2.5)
            return ok
        self.file_modal_open = False
        var ok = self.request_load_scene(path)
        if not ok and not self.confirm_modal_open:
            self.file_modal_open = True  # the load failed: let the user fix the path
        return ok

    def reset_layout(mut self):
        self.workspace_mgr.reset_preset(WORKSPACE_EDIT)
        _ = self.apply_workspace_preset(WORKSPACE_EDIT)
        self.push_toast("Layout reset", 0, 1.8)

    def select_all_entities(mut self):
        self.selected_entity_ids.clear()
        for i in range(len(self.entities)):
            if self.entities[i].alive and not self.is_entity_locked(i):
                self.selected_entity_ids.append(i)
        if len(self.selected_entity_ids) > 0:
            self.selected_entity_id = self.selected_entity_ids[0]
            self.selection_anchor_id = self.selected_entity_id

    def welcome_marker_path(self) -> String:
        var root = self.project_root if self.project_root.byte_length() > 0 else String(".")
        return root + "/.flint/welcome_seen"

    def maybe_show_welcome(mut self):
        """First run in a project shows the Welcome dialog once (interactive sessions only)."""
        if file_size(self.welcome_marker_path()) < 0:
            self.welcome_open = True

    def dismiss_welcome(mut self):
        self.welcome_open = False
        var dst = self.welcome_marker_path()
        _ = make_dirs(parent_directory(dst))
        var one = List[UInt8]()
        one.append(49)
        _ = write_bytes(dst, one)

    def begin_rename_selected(mut self) -> Bool:
        """F2 / Rename: focuses the Inspector name field. Only one entity can be renamed at a time; a
        multi-selection (whose Inspector shows bulk edits, no name field) gets a hint instead of a
        focus request nobody would consume."""
        if self.selected_count() > 1:
            self.rename_focus_requested = False
            self.push_toast("Rename works on one entity: select just one", 1, 2.2)
            return False
        if not self.is_alive_id(self.selected_entity_id):
            self.rename_focus_requested = False
            return False
        _ = WorkspacePresetManager.ensure_panel_visible(self.dock, PANEL_INSPECTOR)
        self.rename_focus_requested = True
        return True

    def autosave_source_path(self) -> String:
        """The full path the autosave belongs to: the resolved scene path, or "" while untitled."""
        if self.scene_file_path.byte_length() == 0:
            return String("")
        return self._resolve_scene_io_path(self.scene_file_path)

    def autosave_path(self) -> String:
        """Where this scene's autosave lives, inside `<project>/.flint/autosave/` (never the user's file).
        A titled scene uses `flint.studio.autosave.snapshot_path` (keyed by the full scene path, so
        `a/level.flscn` and `b/level.flscn` never share one autosave, with an `.origin` sidecar that
        lets `recovery_original` find it from another scene after a crash); an untitled scene uses
        `untitled-<hash>.autosave.flscnb`."""
        var src = self.autosave_source_path()
        if src.byte_length() > 0:
            return snapshot_path(self.project_root, src)
        var key = List[UInt8](capacity=src.byte_length())
        for c in src.as_bytes():
            key.append(c)
        var h = fnv64(key)
        var digits = String("0123456789abcdef").as_bytes()
        var hex = List[UInt8](capacity=16)
        for k in range(16):
            hex.append(digits[Int((h >> UInt64(60 - 4 * k)) & UInt64(15))])
        return recovery_directory(self.project_root) + "/untitled-" + String(unsafe_from_utf8=hex) + ".autosave.flscnb"

    @staticmethod
    def _wrap_autosave(source: String, payload: List[UInt8]) -> List[UInt8]:
        return wrap_autosave_payload(source, payload)

    @staticmethod
    def _unwrap_autosave(raw: List[UInt8]) -> Tuple[Bool, String, List[UInt8]]:
        return unwrap_autosave_payload(raw)

    def autosave_available(self) -> Bool:
        """True when an autosave of *this* scene path, newer than the scene file, exists (offered for
        recovery at startup and after a load)."""
        var p = self.autosave_path()
        var a = file_stamp(p)
        if a[0] <= 0:
            return False
        var un = Self._unwrap_autosave(read_bytes(p))
        if not un[0] or un[1] != self.autosave_source_path():
            return False
        if self.scene_file_path.byte_length() == 0:
            return True
        var f = file_stamp(self.autosave_source_path())
        return f[0] < 0 or a[1] > f[1]

    def discard_autosave(mut self):
        var src = self.autosave_source_path()
        if src.byte_length() > 0:
            discard_snapshot(self.project_root, src)  # the autosave and its `.origin` sidecar
            return
        var p = self.autosave_path()
        if file_size(p) > 0:
            _ = remove_file(p)

    def write_autosave(mut self) -> Bool:
        """Writes an incremental `FLAD` v1 delta journal when a base autosave snapshot already exists
        and pending `EDLT` v2 ops are available (compacting back to a full `.flscnb` snapshot every
        32 delta frames or on first autosave)."""
        if self.prefab_edit_active:
            return False  # Never overwrite main scene autosave with the isolated Prefab Edit Stage world
        var target = self.autosave_path()
        var parent = parent_directory(target)
        if parent.byte_length() > 0 and parent != ".":
            _ = make_dirs(parent)
        var src = self.autosave_source_path()

        # Incremental FLAD v1 delta fast-path: avoid full-world LZ4 snapshots on small transform/meta edits!
        _ = self.coop_bridge.flush_incremental_autosave()
        var live_ent_cnt = self.live_entity_count()
        if (
            src.byte_length() > 0
            and file_size(target) > 0
            and self._autosave_base_entity_count == live_ent_cnt
            and self.coop_bridge.autosave_journal.frame_count() > 0
            and self.coop_bridge.autosave_journal.frame_count() <= 32
        ):
            if write_delta_journal(self.project_root, src, self.coop_bridge.autosave_journal):
                # Do NOT clear `coop_bridge.outbound_ops` here: autosave tracks its own `autosave_journal_cursor`
                # so unsent UDP co-op replication ops are never lost!
                self.last_autosave_path = delta_journal_path(self.project_root, src)
                self._autosave_pending = False
                return True

        var payload = self.scene.save_flscnb_bytes(self.app.world, self.registry)
        if len(payload) == 0:
            return False
        var wrapped = Self._wrap_autosave(src, payload)
        if src.byte_length() > 0:
            # Publishes the `.origin` identity first, then the snapshot (both durable).
            if not write_snapshot(self.project_root, src, wrapped):
                return False
            var jp = delta_journal_path(self.project_root, src)
            if file_size(jp) >= 0:
                _ = remove_file(jp)
        elif not write_file_durable(target, wrapped):
            return False
        self.coop_bridge.autosave_journal.clear(self.state_hash())
        self.coop_bridge.autosave_journal_cursor = len(self.coop_bridge.oplog.log)
        self._autosave_base_entity_count = live_ent_cnt
        self.last_autosave_path = target
        self._autosave_pending = False
        return True

    def tick_autosave(mut self, dt: Float32) -> Bool:
        """Call once per frame. Autosaves after `autosave_interval_sec` of dirty, stopped (not Play) time.
        Play pauses the timer (the world is the Play world then); it does not reset it."""
        self.flush_stale_flmat_edit()
        if self.autosave_interval_sec <= Float32(0.0) or not self.dirty:
            self._autosave_accum_sec = Float32(0.0)
            return False
        if self.pie.mode != PIE_STOPPED or self.agent_bus.time_travel_active or self.prefab_edit_active:
            return False  # Play / time travel / Prefab Edit Stage show a world that is not the user's scene
        if not self._autosave_pending:
            return False  # nothing changed since the last autosave: it is still current
        if isfinite(dt) and dt > Float32(0.0):
            self._autosave_accum_sec += min(dt, Float32(1.0))
        if self._autosave_accum_sec < self.autosave_interval_sec:
            return False
        self._autosave_accum_sec = Float32(0.0)
        return self.write_autosave()

    def recover_autosave(mut self) -> Bool:
        """Brings back the autosave as one undoable step. The scene keeps its own file path and stays
        dirty, so the recovered work is saved to the real scene file (and quitting still prompts).
        Replays local CRC32-verified plaintext `FLAD` crash-recovery journals even when Noise-PFS is enabled (`#094`/`#101`)."""
        if self.pie.mode != PIE_STOPPED:
            return False
        var p = self.autosave_path()
        if file_size(p) > 0:
            var ok = self.load_scene_file(p, recovery=True)
            if ok:
                var src = self.autosave_source_path()
                var dj = read_delta_journal(self.project_root, src)
                if dj[0]:
                    for bi in range(len(dj[1])):
                        _ = self.ingest_recovery_delta_batch(dj[1][bi])
            return ok
        # Nothing for this scene: offer the newest recoverable scene of the project (a crash while
        # editing another level). The work comes back under that scene's own path, still dirty.
        var current = self.autosave_source_path()
        var original = recovery_original(self.project_root, current)
        if original.byte_length() == 0 or original == current:
            self.push_toast("No autosave found", 1, 3.0)
            return False
        if self.dirty and not self.write_autosave():
            self.push_toast("Recover refused: the current scene's unsaved work could not be autosaved", 2, 4.0)
            return False
        var ok = self.load_scene_file(snapshot_path(self.project_root, original), recovered_original=original)
        if ok:
            var dj = read_delta_journal(self.project_root, original)
            if dj[0]:
                for bi in range(len(dj[1])):
                    _ = self.ingest_recovery_delta_batch(dj[1][bi])
        return ok

    def _untitled_save_suggestion(self) -> String:
        return untitled_save_suggestion(self.project_root)

    def _art_camera_json(self) -> String:
        return format_art_camera_json(self.cam_pos, self.cam_target, self.fov_y_deg)

    def _compose_flscn_with_art_json(self, base_bytes: List[UInt8]) -> Tuple[Bool, List[UInt8]]:
        return compose_flscn_with_art_json(base_bytes, self.art_env, self.cam_pos, self.cam_target, self.fov_y_deg)

    def _apply_art_meta_from_json_nodes(mut self, doc: JsonDocument, env_node: Int, cam_node: Int):
        var parsed = parse_art_meta_from_json_nodes(
            doc, env_node, cam_node, self.cam_pos, self.cam_target, self.fov_y_deg
        )
        self.art_env = parsed[0].copy()
        if parsed[1].valid:
            self.fov_y_deg = parsed[1].fov_deg
            self.look_at(parsed[1].eye, parsed[1].target)

    def _compose_flscnb_with_art_meta(self, base_packed: List[UInt8]) -> Tuple[Bool, List[UInt8]]:
        return compose_flscnb_with_art_meta(base_packed, self.art_env, self.cam_pos, self.cam_target, self.fov_y_deg)

    def _load_art_meta_from_flscnb(mut self, packed: List[UInt8]):
        var parsed = parse_art_meta_from_flscnb_bytes(
            packed, self.cam_pos, self.cam_target, self.fov_y_deg
        )
        self.art_env = parsed[0].copy()
        if parsed[1].valid:
            self.fov_y_deg = parsed[1].fov_deg
            self.look_at(parsed[1].eye, parsed[1].target)

    def save_scene_file(mut self, path: String = "") -> Bool:
        """Saves the Studio scene via `.flscnb`/`.flscene` (with embedded `SART` chunk) or structured `.flscn`."""
        _ = self.commit_pending_flmat_edit()
        if self.agent_bus.time_travel_active:
            # The world on screen is an agent checkpoint being scrubbed, not the user's scene.
            self.push_toast("Exit time travel before saving", 1, 3.0)
            return False
        if self.prefab_edit_active:
            # The world on screen is the isolated Prefab Edit Stage, not the main .flscene!
            self.push_toast("Exit Prefab Edit Stage before saving scene (cannot overwrite .flscene from Prefab Stage)", 1, 3.5)
            return False
        if path.byte_length() == 0 and self.scene_file_path.byte_length() == 0:
            # Untitled (File > New): the first save asks where, never overwriting another level.
            self.open_file_modal(True)
            self.file_modal_path = self._untitled_save_suggestion()
            self.push_toast("Choose where to save the new scene", 0, 3.0)
            return False
        var target = self._resolve_scene_io_path(path)
        if target.byte_length() == 0:
            self.push_toast("Save failed: empty path", 2, 3.0)
            return False
        var parent = parent_directory(target)
        if parent.byte_length() > 0 and parent != ".":
            _ = make_dirs(parent)
        var ok: Bool
        if target.endswith(".flscn"):
            try:
                var base_bytes = self.scene.save_flscn_bytes(self.app.world, self.registry)
                var composed = self._compose_flscn_with_art_json(base_bytes)
                if composed[0]:
                    var out_bytes = composed[1].copy()
                    ok = write_file_durable(target, out_bytes)
                else:
                    ok = False
            except:
                ok = False
        else:
            var base_packed = self.scene.save_flscnb_bytes(self.app.world, self.registry)
            var composed_b = self._compose_flscnb_with_art_meta(base_packed)
            if composed_b[0]:
                var out_packed = composed_b[1].copy()
                ok = write_file_durable(target, out_packed)
            else:
                ok = False
        if not ok:
            self.push_toast("Failed to save scene", 2, 3.5)
            return False  # the old file and any autosave are left untouched
        if self.scene_file_path.byte_length() == 0:
            self.discard_autosave()  # an untitled scene's autosave is superseded by its first real file
        self.scene_file_path = target
        self.note_recent_scene(target)
        self.mark_dirty(False)
        self.discard_autosave()  # the real file is now newer than any autosave
        self.push_toast("Saved " + target, 0, 2.5)
        return True

    @staticmethod
    def _is_valid_profile_name(name: String) -> Bool:
        return is_valid_profile_name(name)

    @staticmethod
    def _package_log_tail(log_path: String) -> String:
        return read_package_log_tail(log_path)

    def package_project(
        mut self,
        output_dir: String = "",
        profile: String = "",
        loose_assets: Bool = False,
        target: String = "",
    ) -> Tuple[Bool, String]:
        return ai_package_project(
            self.project_root, _resolve_flint_launcher_path(), output_dir, profile, loose_assets, target
        )

    def _has_default_showcase_entities(self) -> Bool:
        for i in range(len(self.app.world.entities)):
            if not self.app.world.entities[i].alive:
                continue
            var e = Entity(UInt32(i), self.app.world.entities[i].generation)
            var mr_opt = self.app.world.get_ptr[MeshRendererComponent](e)
            if not mr_opt or not mr_opt.value()[unsafe_offset=0].mesh_ref.is_empty():
                continue
            var meta_opt = self.app.world.get_ptr[StudioEntityMetaComponent](e)
            if not meta_opt:
                continue
            var nm = meta_opt.value()[unsafe_offset=0].name
            if (
                nm == "Studio_ReferenceGrid"
                or nm == "SubD_MaterialOrb"
                or nm == "SubD_CatmullTorus"
                or nm == "ArchKit_Colonnade"
                or nm == "Botanical_FoliageSample"
                or nm == "Botanical_FoliageCanopy"
            ):
                return True
        return False

    @staticmethod
    def _raw_starts_with_json_object(raw: List[UInt8]) -> Bool:
        return raw_starts_with_json_object(raw)

    def load_scene_file(mut self, path: String = "", recovery: Bool = False, recovered_original: String = "") -> Bool:
        """Loads a `.flscn`, `.flscnb`, or `.flscene` file into `app.world` and syncs transforms/physics.
        `recovery` (autosave restore) keeps the current scene path and leaves the scene dirty.
        `recovered_original` restores the autosave at `path` that belongs to *another* scene: the
        scene switches to that path (one undoable step) and stays dirty. Opening an autosave file
        directly recovers it under the scene it was taken from."""
        _ = self.commit_pending_flmat_edit()  # before the entity it belongs to is replaced
        var target = path if recovered_original.byte_length() > 0 else self._resolve_scene_io_path(path)
        if (
            not recovery
            and recovered_original.byte_length() == 0
            and target.startswith(recovery_directory(self.project_root) + "/")
            and target.endswith(".autosave.flscnb")
        ):
            var hdr = Self._unwrap_autosave(read_bytes(target))
            if not hdr[0]:
                self.push_toast("Not a Flint Studio autosave: " + target, 2, 3.5)
                return False
            if hdr[1].byte_length() == 0 or hdr[1] == self.autosave_source_path():
                return self.load_scene_file(target, recovery=True)
            return self.load_scene_file(target, recovered_original=hdr[1])
        var is_recovery = recovery or recovered_original.byte_length() > 0
        var expect_src = recovered_original if recovered_original.byte_length() > 0 else self.autosave_source_path()
        if target.byte_length() == 0:
            self.push_toast("Load failed: empty path", 2, 3.0)
            return False
        var raw = read_bytes(target)
        if len(raw) == 0:
            self.push_toast("Load failed: " + target, 2, 3.5)
            return False
        if is_recovery:
            # An autosave carries the scene path it was taken from: never restore another scene's work.
            var un = Self._unwrap_autosave(raw)
            if not un[0] or un[1] != expect_src:
                self.push_toast("Autosave does not belong to this scene", 2, 3.5)
                return False
            raw = un[2].copy()
        # Time travel shows an agent checkpoint; the load (and its undo entry) starts from the live scene.
        self.exit_time_travel()
        var is_json = target.endswith(".flscn") or Self._raw_starts_with_json_object(raw)
        var pie_world_unknown = False
        if self.pie.mode != PIE_STOPPED:
            # A file that does not parse must leave Play running untouched: test-parse it into a
            # scratch world before stopping anything.
            var probe = World()
            self.registry.ensure_registered_in_world(probe)
            try:
                if is_json:
                    _ = self.scene.load_flscn_bytes(probe, self.registry, raw, clear_existing=True)
                else:
                    _ = self.scene.load_flscnb_bytes(probe, self.registry, raw, clear_existing=True)
            except:
                self.push_toast("Failed to parse " + target, 2, 3.5)
                return False
            # Back to the edit world first, so the load (and its undo entry) starts from the scene the
            # user was editing, not from a mid-simulation Play world.
            var restored = True
            try:
                _ = self.pie_stop()
            except:
                # Either a restore-hash mismatch (the edit world is back) or the checkpoint failed to
                # deserialize (mode is still Play, the world may be the Play world).
                restored = self.pie.mode == PIE_STOPPED
            if self.pie.mode != PIE_STOPPED:
                self._abort_pie_session()
            pie_world_unknown = not restored
        # Scene load is an undoable command: the world before the load is kept as its undo state,
        # instead of the old behaviour of wiping the user's whole undo/redo history.
        var before_blob = self._capture_world_blob()
        if len(before_blob) == 0 and not pie_world_unknown:
            # Without a snapshot a failed parse could not put the scene back, and the load could not be undone.
            self.push_toast("Load refused: the current scene could not be snapshotted", 2, 4.0)
            return False
        var prev_ids = self.selected_entity_ids.copy()
        var prev_primary = self.selected_entity_id
        var prev_anchor = self.selection_anchor_id
        var prev_cam_pos = self.cam_pos
        var prev_cam_target = self.cam_target
        var prev_fov = self.fov_y_deg
        var prev_env = self.art_env.copy()
        var was_overridden = self.art_env.has_override
        try:
            if is_json:
                _ = self.scene.load_flscn_bytes(self.app.world, self.registry, raw, clear_existing=True)
            else:
                _ = self.scene.load_flscnb_bytes(self.app.world, self.registry, raw, clear_existing=True)
            self._rebake_saved_models()
        except:
            # `clear_existing` may have emptied the world before the parse failed: put the scene back.
            if len(before_blob) > 0:
                _ = self._restore_world_blob(before_blob)
            self._sync_ecs_and_physics()
            self.push_toast("Failed to parse " + target, 2, 3.5)
            return False
        if is_json:
            var doc = parse_json(raw)
            if doc.valid and doc.root >= 0:
                self._apply_art_meta_from_json_nodes(
                    doc,
                    doc.object_get(doc.root, "art_env"),
                    doc.object_get(doc.root, "art_camera"),
                )
            else:
                self.art_env = StudioArtEnvState()
        else:
            self._load_art_meta_from_flscnb(raw)
        self.clear_selection()
        self.clipboard_editor_ids.clear()  # copied ids belonged to the old scene
        if len(self.app.world.entities) > 0 and self.app.world.entities[0].alive:
            self.select_entity(0)
        var prev_scene_path = self.scene_file_path
        if recovered_original.byte_length() > 0:
            self.scene_file_path = recovered_original  # another scene's crash work: reopen that scene
            self.note_recent_scene(recovered_original)
        elif not is_recovery:
            self.scene_file_path = target
            self.note_recent_scene(target)
        # Approvals were queued against the old scene; its editor ids mean other entities now.
        self.reject_all_mcp_approvals("Scene changed before approval")
        self.gpu_materials.clear_entity_slots()
        self._pie_frame_updated = False
        self._int_edit_wid = UInt64(0)
        self._int_edit_entity_id = -1
        self._int_edit_buf = ""
        self.preview_anim_time = Float32(0.0)
        self._last_preview_anim_time = Float32(0.0)
        self._clear_render_and_resolver_scene_caches()
        for ei in range(len(self.app.world.entities)):
            if not self.app.world.entities[ei].alive:
                continue
            var e = Entity(UInt32(ei), self.app.world.entities[ei].generation)
            var mr_opt = self.app.world.get_ptr_mut[MeshRendererComponent](e)
            if mr_opt:
                ref mr = mr_opt.value()[unsafe_offset=0]
                if (not mr.mesh_ref.is_empty()) or (not mr.material_ref.is_empty()):
                    mr.material_id = -1
        if self._has_default_showcase_entities():
            upload_default_studio_gpu_assets(self)
        self._reset_physics_world_and_sync()
        self._reset_pie_tweaks_for_scene()
        if was_overridden or self.art_env.has_override:
            self.apply_art_env_to_renderer()
        self._sync_art_camera_to_render_plugin()
        self.invalidate_capture_cache()
        if pie_world_unknown:
            # The pre-load world is a broken Play restore, not the user's scene: do not offer it as undo.
            self.push_toast("Play could not be restored; this load cannot be undone", 1, 4.0)
        elif len(before_blob) > 0:
            var top_before = self._top_tx_id()
            var prev_saved = self._saved_tx_id
            self._record_world_tx(
                TX_BATCH_EDIT, -1, List[Int](), before_blob^, prev_ids, prev_primary, prev_anchor,
                ("Recover autosave" if is_recovery else "Load " + target),
            )
            if self._top_tx_id() != top_before:
                ref top = self.undo_stack[len(self.undo_stack) - 1]
                top.changes_scene_path = True
                top.prev_scene_path = prev_scene_path
                top.next_scene_path = self.scene_file_path
                top.prev_saved_tx_id = prev_saved
                top.load_leaves_clean = not is_recovery
                top.changes_art_view = True
                top.prev_cam_pos = prev_cam_pos
                top.prev_cam_target = prev_cam_target
                top.prev_fov_y_deg = prev_fov
                top.next_cam_pos = self.cam_pos
                top.next_cam_target = self.cam_target
                top.next_fov_y_deg = self.fov_y_deg
                top.prev_art_env = prev_env^
                top.next_art_env = self.art_env.copy()
        if is_recovery:
            self.mark_dirty(True)
            self._autosave_pending = False  # the recovered autosave is already the latest snapshot
            self._autosave_base_entity_count = self.live_entity_count()
            if recovered_original.byte_length() > 0:
                self.push_toast("Recovered unsaved edits for " + recovered_original + ". Save to keep them", 0, 4.0)
            else:
                self.push_toast("Recovered autosave. Save to keep it in " + self.scene_file_path, 0, 4.0)
        else:
            self.mark_dirty(False)
            self.push_toast("Loaded " + target, 0, 2.5)
            if self.autosave_available():
                self.push_toast("This scene has a newer autosave: File > Recover Autosave brings it back", 1, 6.0)
        return True

    @staticmethod
    def _is_asset_browser_ext(name: String) -> Bool:
        return (
            name.endswith(".flmat")
            or name.endswith(".flprefab")
            or name.endswith(".flscn")
            or name.endswith(".flscnb")
            or name.endswith(".flscene")
            or name.endswith(".flmodel")
            or name.endswith(".glb")
            or name.endswith(".png")
            or name.endswith(".jpg")
            or name.endswith(".jpeg")
            or name.endswith(".hdr")
            or name.endswith(".exr")
            or name.endswith(".wav")
            or name.endswith(".qoa")
            or name.endswith(".flanim")
            or name.endswith(".flrig")
            or name.endswith(".json")
            or name.endswith(".flpk")
            or name.endswith(".ttf")
            or name.endswith(".otf")
        )

    def scan_asset_browser(mut self, dir_path: String = "", pack_path: String = "") -> Int:
        """Recursively scans a workspace directory (symlink-safe) and/or `.flpk` v3 archive for the Asset Browser."""
        self.asset_browser_entries.clear()
        var target_dir = dir_path if dir_path.byte_length() > 0 else self.asset_browser_dir
        if target_dir.byte_length() == 0 and self.project_root.byte_length() > 0:
            target_dir = self.project_root
        var target_pack = pack_path if pack_path.byte_length() > 0 else self.asset_browser_pack

        if target_pack.byte_length() > 0:
            var arch = FlpkV3MappedArchive.open(target_pack)
            if arch.valid:
                for i in range(arch.entry_count):
                    var rp = arch.entry_path(i)
                    if rp.byte_length() == 0:
                        continue
                    var dup = False
                    for e in self.asset_browser_entries:
                        if e == rp:
                            dup = True
                            break
                    if not dup:
                        self.asset_browser_entries.append(rp)
                arch.close()

        if target_dir.byte_length() > 0 and is_directory(target_dir, follow_symlinks=True):
            var dir_stack = List[String]()
            var rel_stack = List[String]()
            var depth_stack = List[Int]()
            dir_stack.append(target_dir)
            rel_stack.append("")
            depth_stack.append(0)
            while len(dir_stack) > 0:
                var cur_dir = dir_stack.pop()
                var cur_rel = rel_stack.pop()
                var cur_depth = depth_stack.pop()
                var names = list_directory(cur_dir)
                for name in names:
                    if (
                        name == "."
                        or name == ".."
                        or name == ".git"
                        or name == "build"
                        or name == ".pixi"
                        or name == "__pycache__"
                        or name == ".agents"
                        or name == ".claude"
                        or name == ".codex"
                        or name == ".gemini"
                    ):
                        continue
                    var full = cur_dir + "/" + name
                    if is_symlink(full):
                        continue
                    var rel = name if cur_rel.byte_length() == 0 else cur_rel + "/" + name
                    if is_directory(full, follow_symlinks=False):
                        if cur_depth < 16:
                            dir_stack.append(full)
                            rel_stack.append(rel)
                            depth_stack.append(cur_depth + 1)
                    elif Self._is_asset_browser_ext(Self._ascii_lower(name)):
                        var dup = False
                        for e in self.asset_browser_entries:
                            if e == rel:
                                dup = True
                                break
                        if not dup:
                            self.asset_browser_entries.append(rel)

        # Deterministic lexicographic order
        var n_ent = len(self.asset_browser_entries)
        for i in range(1, n_ent):
            var key = self.asset_browser_entries[i]
            var j = i - 1
            while j >= 0 and self.asset_browser_entries[j] > key:
                self.asset_browser_entries[j + 1] = self.asset_browser_entries[j]
                j -= 1
            self.asset_browser_entries[j + 1] = key

        self.asset_browser_scanned = True
        return len(self.asset_browser_entries)

    @staticmethod
    def _ascii_lower(s: String) -> String:
        var b = s.as_bytes()
        var out = List[UInt8](capacity=len(b))
        for i in range(len(b)):
            var c = b[i]
            out.append(c + 32 if (c >= 65 and c <= 90) else c)
        return String(unsafe_from_utf8=out)

    @staticmethod
    def _hash_str_u64(s: String) -> UInt64:
        var h = UInt64(14695981039346656037)
        var b = s.as_bytes()
        for i in range(len(b)):
            h = (h ^ UInt64(b[i])) * UInt64(1099511628211)
        return h if h != 0 else UInt64(1)

    @staticmethod
    def _basename(path: String) -> String:
        var b = path.as_bytes()
        var last_slash = -1
        for i in range(len(b)):
            if b[i] == 47 or b[i] == 92:
                last_slash = i
        return String(path[byte=last_slash + 1 : len(b)])

    def _resolve_asset_disk_path(self, rel_path: String) -> String:
        var norm = normalize_asset_rel_path(rel_path)
        var clean = norm[1] if norm[0] else rel_path
        if self.project_root.byte_length() > 0:
            var cand_proj = self.project_root + "/" + clean
            if file_size(cand_proj) > 0:
                return cand_proj
        if self.asset_browser_dir.byte_length() > 0:
            var cand_ab = self.asset_browser_dir + "/" + clean
            if file_size(cand_ab) > 0:
                return cand_ab
        if self.project_root.byte_length() > 0:
            return self.project_root + "/" + clean
        if self.asset_browser_dir.byte_length() > 0:
            return self.asset_browser_dir + "/" + clean
        return clean

    def _authored_asset_ref(mut self, relative: String, kind: UInt8) -> AssetRef:
        var reference = AssetRef.from_path(relative, kind)
        if reference.is_empty():
            return reference^
        var disk = self._resolve_asset_disk_path(reference.rel_path)
        if file_size(disk) < 0:
            return reference^
        var sidecar = disk + ".flmeta"
        if file_size(sidecar) >= 0:
            var existing = read_flmeta(sidecar)
            if existing[0]:
                reference.uuid = existing[1].uuid
            else:
                self.push_toast("Could not read asset identity: " + sidecar, 2, 3.0)
        else:
            var meta = load_or_init_flmeta(disk, reference.rel_path, kind)
            if not write_flmeta(sidecar, meta):
                self.push_toast("Could not save asset identity: " + sidecar, 2, 3.0)
            reference.uuid = meta.uuid
        return reference^

    def _project_rel_for_entry(self, entry_rel: String) -> String:
        var norm = normalize_asset_rel_path(entry_rel)
        var clean = norm[1] if norm[0] else entry_rel
        if self.asset_browser_dir.byte_length() > 0 and self.project_root.byte_length() > 0:
            if self.asset_browser_dir != self.project_root:
                var prefix = self.project_root + "/"
                var joined = self.asset_browser_dir + "/" + clean
                if joined.startswith(prefix):
                    var sub = String(joined[byte=prefix.byte_length() : joined.byte_length()])
                    var snorm = normalize_asset_rel_path(sub)
                    if snorm[0]:
                        return snorm[1]
        return clean

    @staticmethod
    def _asset_kind_for_ext(lower_path: String) -> UInt8:
        if lower_path.endswith(".glb"):
            return ASSET_KIND_MESH
        if lower_path.endswith(".png") or lower_path.endswith(".jpg") or lower_path.endswith(".jpeg"):
            return ASSET_KIND_TEXTURE
        if lower_path.endswith(".wav") or lower_path.endswith(".qoa"):
            return ASSET_KIND_AUDIO
        return ASSET_KIND_RAW

    @staticmethod
    def _validate_asset_payload(lower_path: String, raw: List[UInt8]) -> Tuple[Bool, String]:
        return ai_validate_asset_payload(lower_path, raw)

    def import_asset_to_project(
        mut self, src_path: String, dest_subdir: String = "assets"
    ) -> Tuple[Bool, AssetRef]:
        """Validates `src_path`, copies into `<project_root>/<dest_subdir>/<filename>`, refreshes AssetServer & browser."""
        var root = self.project_root if self.project_root.byte_length() > 0 else self.asset_browser_dir
        if root.byte_length() == 0 or src_path.byte_length() == 0 or is_symlink(src_path):
            self.push_toast("Import failed: invalid project or source path", 2, 3.0)
            return (False, AssetRef())
        var base = Self._basename(src_path)
        var lower_base = Self._ascii_lower(base)
        if base.byte_length() == 0 or not Self._is_asset_browser_ext(lower_base):
            self.push_toast("Import failed: unsupported asset type", 2, 3.0)
            return (False, AssetRef())
        var raw = read_bytes(src_path)
        var val = Self._validate_asset_payload(lower_base, raw)
        if not val[0]:
            self.push_toast("Import rejected: " + val[1], 2, 3.5)
            return (False, AssetRef())
        var sub_norm = normalize_asset_rel_path(dest_subdir)
        if not sub_norm[0]:
            self.push_toast("Import failed: invalid destination subdir", 2, 3.0)
            return (False, AssetRef())
        var rel_dst = (sub_norm[1] + "/" + base) if sub_norm[1].byte_length() > 0 else base
        var norm_dst = normalize_asset_rel_path(rel_dst)
        if not norm_dst[0] or norm_dst[1].byte_length() == 0:
            return (False, AssetRef())
        var clean_rel = norm_dst[1]
        var abs_dst = root + "/" + clean_rel
        var pdir = parent_directory(abs_dst)
        if pdir.byte_length() > 0 and pdir != ".":
            _ = make_dirs(pdir)
        if not write_bytes(abs_dst, raw):
            self.push_toast("Import failed: could not write " + clean_rel, 2, 3.5)
            return (False, AssetRef())
        var kind = Self._asset_kind_for_ext(lower_base)
        var aref = self._authored_asset_ref(clean_rel, kind)
        var srv_opt = self.app.resources.get_ptr_mut[AssetServer]()
        if srv_opt:
            if srv_opt.value()[].loose_root.byte_length() == 0:
                srv_opt.value()[].loose_root = root
            srv_opt.value()[].index_loose_directory()
        self.asset_browser_scanned = False
        _ = self.scan_asset_browser()
        self.push_toast("Imported " + clean_rel, 0, 2.5)
        return (True, aref^)

    def _compute_viewport_drop_pos(self, px: Float32, py: Float32, vp: RectF) -> Vec3:
        if vp.w > Float32(1.0) and vp.h > Float32(1.0) and vp.contains(px, py):
            var vxf = ViewportTransform.from_logical(vp, self._last_screen_w, self._last_screen_h, Float32(1.0))
            var ray = vxf.ray_logical(px, py, self.cam_pos, self.cam_fwd, self.cam_right, self.cam_up, self.fov_y_deg)
            var hit = self.raycast_scene(ray.origin, ray.dir, Float32(250.0))
            if hit.hit:
                return hit.point
            var gp = ray_plane_hit(ray, Vec3(0.0, self.ground_plane_y, 0.0), Vec3(0.0, 1.0, 0.0))
            if gp[0]:
                return gp[1]
        return self.cam_target

    def _assign_flmat_to_entity(mut self, entity_id: Int, rel_mat: String) -> Bool:
        var e = self.resolve_entity(entity_id)
        if not e.valid():
            return False
        var disk_path = self._resolve_asset_disk_path(rel_mat)
        var raw = read_bytes(disk_path)
        if len(raw) == 0:
            self.push_toast("Material missing: " + rel_mat, 2, 3.0)
            return False
        var flmat: FlmatAsset
        try:
            flmat = load_flmat_bytes(raw)
        except err:
            self.push_toast("Invalid .flmat: " + String(err), 2, 3.5)
            return False
        var before_blob = self._capture_world_blob()
        var mref = self._authored_asset_ref(rel_mat, ASSET_KIND_RAW)
        var mr_opt = self.app.world.get_ptr_mut[MeshRendererComponent](e)
        if mr_opt:
            mr_opt.value()[].material_ref = mref.copy()
        var mo = MaterialOverrideComponent(
            -1,
            flmat.base_color,
            flmat.roughness,
            flmat.metallic,
            flmat.emissive,
            enabled=True,
            opacity=flmat.opacity,
            alpha_cutoff=flmat.alpha_cutoff,
            clearcoat=flmat.clearcoat,
            clearcoat_roughness=flmat.clearcoat_roughness,
            sheen=flmat.sheen,
            subsurface=flmat.subsurface,
            material_ref=mref.copy(),
        )
        _ = self.app.world.insert[MaterialOverrideComponent](e, mo^)
        var st = self.app.world.get[StudioStyleComponent](e) if self.app.world.has[StudioStyleComponent](e) else StudioStyleComponent()
        _apply_flmat_to_studio_style(st, flmat)
        _ = self.app.world.insert[StudioStyleComponent](e, st)
        var srv_opt = self.app.resources.get_ptr_mut[AssetServer]()
        if srv_opt:
            ref srv = srv_opt.value()[unsafe_offset=0]
            if srv.loose_root.byte_length() == 0 and self.project_root.byte_length() > 0:
                srv.loose_root = self.project_root
            _ = srv.reload_raw_from_disk(rel_mat)
            var rh = srv.resolve_raw(mref)
            if srv.raws.is_loaded(rh):
                var cur_ep = srv.raws.reload_epoch(rh)
                var mkey = _studio_mat_ref_key(mref)
                var sync_opt = self.app.resources.get_ptr_mut[StudioFlmatStyleSyncResource]()
                if sync_opt:
                    ref sync = sync_opt.value()[unsafe_offset=0]
                    sync.known_internal_mat_epochs[mkey] = cur_ep
                    sync.synced_entity_epochs[e.to_bits()] = (mkey, cur_ep)
        _ = self.commit_ecs_edit(entity_id, "Assign Material " + Self._basename(rel_mat), before_blob^)
        self.push_toast("Assigned " + rel_mat, 0, 2.0)
        return True

    def _ensure_hero_orb_mesh_id(mut self) -> Int:
        var rend_opt = self.app.resources.get_ptr_mut[ScalableRenderer]()
        if not rend_opt:
            return self.default_cube_mesh_id()
        ref renderer = rend_opt.value()[unsafe_offset=0]
        if self.gpu_materials.hero_orb_mesh_id >= 0 and self.gpu_materials.hero_orb_mesh_id < len(renderer.cpu_meshes):
            return self.gpu_materials.hero_orb_mesh_id
        var mat_id = 0 if len(renderer.materials) > 0 else -1
        var orb_mesh = build_subd_material_orb(Float32(0.88), 2)
        var mid = renderer.register_mesh(orb_mesh, mat_id, build_lods=True)
        if mid < 0:
            return self.default_cube_mesh_id()
        self.gpu_materials.hero_orb_mesh_id = mid
        return mid

    def instantiate_hero_asset(
        mut self,
        id_or_uri: String,
        target_entity_id: Int = -1,
        drop_pos: Vec3 = Vec3(0.0, 0.0, 0.0),
        resolution: Int = 128,
    ) -> Int:
        """Instantiates a curated CC0 Hero Prop, Foliage, or Material entry onto the live Studio scene."""
        var found = find_hero_asset(id_or_uri)
        if not found[0]:
            self.push_toast("Unknown CC0 hero asset: " + id_or_uri, 2, 3.0)
            return -1
        var entry = found[1].copy()

        var rend_opt = self.app.resources.get_ptr_mut[ScalableRenderer]()
        if not rend_opt:
            self.push_toast("No active renderer for CC0 asset: " + entry.name, 2, 3.0)
            return -1
        ref renderer = rend_opt.value()[unsafe_offset=0]

        if entry.category == "material":
            var cache_key = "cc0://material/" + entry.builder_key
            var mat_id = -1
            var cached_opt = self.proc_materials.get(cache_key)
            if cached_opt and cached_opt.value().mat_id >= 0 and cached_opt.value().mat_id < len(renderer.materials):
                mat_id = cached_opt.value().mat_id
                if renderer.uses_vulkan() and not cached_opt.value().textures_uploaded_gpu:
                    self.sync_proc_materials_to_gpu()
            else:
                var mat_data = lib_instantiate_hero_material(entry.builder_key, resolution=resolution)
                var sm = mat_data.stage_mat.copy()
                var tex_uploaded_gpu = False
                if renderer.uses_vulkan():
                    if sm.pending_albedo_w > 0 and sm.pending_albedo_h > 0 and len(sm.pending_albedo_px) >= sm.pending_albedo_w * sm.pending_albedo_h:
                        var s_alb = renderer.upload_procedural_texture(
                            sm.pending_albedo_px, sm.pending_albedo_w, sm.pending_albedo_h, 0, srgb=True, generate_mips=True
                        )
                        if s_alb >= 0:
                            sm.asset.set_albedo_slot(s_alb)
                    if sm.pending_normal_w > 0 and sm.pending_normal_h > 0 and len(sm.pending_normal_px) >= sm.pending_normal_w * sm.pending_normal_h:
                        var s_nrm = renderer.upload_procedural_texture(
                            sm.pending_normal_px, sm.pending_normal_w, sm.pending_normal_h, 1, srgb=False, generate_mips=True
                        )
                        if s_nrm >= 0:
                            sm.asset.set_normal_slot(s_nrm)
                    if sm.pending_orm_w > 0 and sm.pending_orm_h > 0 and len(sm.pending_orm_px) >= sm.pending_orm_w * sm.pending_orm_h:
                        var s_orm = renderer.upload_procedural_texture(
                            sm.pending_orm_px, sm.pending_orm_w, sm.pending_orm_h, 2, srgb=False, generate_mips=True
                        )
                        if s_orm >= 0:
                            sm.asset.set_orm_slot(s_orm)
                    sm.asset.base_color = Vec3(1.0, 1.0, 1.0)
                    sm.asset.roughness = Float32(1.0)
                    sm.asset.metallic = Float32(1.0)
                    tex_uploaded_gpu = True
                else:
                    sm.asset.base_color = mat_data.tier0_color
                    sm.asset.roughness = max(Float32(0.04), min(Float32(1.0), mat_data.tier0_roughness))
                    sm.asset.metallic = max(Float32(0.0), min(Float32(1.0), mat_data.tier0_metallic))
                mat_id = renderer.register_material(sm.asset)
                sm.mat_id = mat_id
                self.proc_materials[cache_key] = StudioCachedProcMaterial(
                    cache_key, entry.builder_key, mat_id, sm, tex_uploaded_gpu
                )

            if mat_id < 0:
                self.push_toast("Failed to register material: " + entry.name, 2, 3.0)
                return -1

            if target_entity_id >= 0 and self.is_alive_id(target_entity_id):
                var te = self.resolve_entity(target_entity_id)
                if self.app.world.has[MeshRendererComponent](te):
                    var before_blob = self._capture_world_blob()
                    var prev_ids = self.selected_entity_ids.copy()
                    var prev_primary = self.selected_entity_id
                    var prev_anchor = self.selection_anchor_id
                    var mr_opt = self.app.world.get_ptr_mut[MeshRendererComponent](te)
                    if mr_opt:
                        mr_opt.value()[unsafe_offset=0].material_id = mat_id
                    var mo_opt = self.app.world.get_ptr_mut[MaterialOverrideComponent](te)
                    if mo_opt:
                        ref mo = mo_opt.value()[unsafe_offset=0]
                        mo.material_id = mat_id
                        mo.base_color = entry.preview_rgb
                        mo.roughness = max(Float32(0.04), min(Float32(1.0), entry.roughness))
                        mo.metallic = max(Float32(0.0), min(Float32(1.0), entry.metallic))
                        mo.emissive = Vec3()
                        mo.opacity = Float32(1.0)
                        mo.clearcoat = Float32(0.0)
                        mo.enabled = False
                    var st_opt = self.app.world.get_ptr_mut[StudioStyleComponent](te)
                    if st_opt:
                        st_opt.value()[unsafe_offset=0].shading_mode = SHADING_PBR
                    self._sync_compat_view()
                    self.invalidate_capture_cache()
                    var aff = List[Int]()
                    aff.append(target_entity_id)
                    self._record_world_tx(
                        TX_PATCH_ENTITY,
                        target_entity_id,
                        aff^,
                        before_blob^,
                        prev_ids,
                        prev_primary,
                        prev_anchor,
                        "Assign CC0 Material " + entry.name,
                    )
                    self.push_toast("Assigned " + entry.name, 0, 2.0)
                    return target_entity_id

            # No alive target with MeshRendererComponent: spawn a SubD preview orb with this material
            var orb_mid = self._ensure_hero_orb_mesh_id()
            var before_blob = self._capture_world_blob()
            var prev_ids = self.selected_entity_ids.copy()
            var prev_primary = self.selected_entity_id
            var prev_anchor = self.selection_anchor_id
            var orb_eid = self.spawn_entity(
                "HeroMat_" + entry.builder_key,
                position=drop_pos,
                collider_kind=COLLIDER_SPHERE,
                collider_half_extents=Vec3(0.88, 0.88, 0.88),
                base_color=entry.preview_rgb,
                roughness=entry.roughness,
                metallic=entry.metallic,
                mesh_id=orb_mid,
                record_undo=False,
            )
            if orb_eid >= 0:
                var oe = self.resolve_entity(orb_eid)
                var mr_orb = self.app.world.get_ptr_mut[MeshRendererComponent](oe)
                if mr_orb:
                    mr_orb.value()[unsafe_offset=0].material_id = mat_id
                var mo_orb = self.app.world.get_ptr_mut[MaterialOverrideComponent](oe)
                if mo_orb:
                    ref mo = mo_orb.value()[unsafe_offset=0]
                    mo.material_id = mat_id
                    mo.base_color = entry.preview_rgb
                    mo.roughness = max(Float32(0.04), min(Float32(1.0), entry.roughness))
                    mo.metallic = max(Float32(0.0), min(Float32(1.0), entry.metallic))
                    mo.enabled = False
                self._sync_compat_view()
                self.invalidate_capture_cache()
                var aff = List[Int]()
                aff.append(orb_eid)
                self._record_world_tx(
                    TX_SPAWN_ENTITY,
                    orb_eid,
                    aff^,
                    before_blob^,
                    prev_ids,
                    prev_primary,
                    prev_anchor,
                    "Spawn CC0 Material " + entry.name,
                )
                self.push_toast("Spawned preview orb: " + entry.name, 0, 2.0)
            return orb_eid

        # Category: "prop" or "foliage"
        var parts = List[Tuple[Int, Int, String, Vec3, Float32, Float32, Vec3, Float32]]()
        try:
            var built = lib_instantiate_hero_asset(entry.uri, seed=7, resolution=resolution)
            if not built.ok or len(built.parts) == 0:
                self.push_toast("Failed to instantiate CC0 asset: " + entry.name, 2, 3.0)
                return -1
            for pi in range(len(built.parts)):
                ref part = built.parts[pi]
                var part_key = entry.id + "#" + String(pi)
                var mesh_id = -1
                var mat_id = -1
                var mc_opt = self.hero_mesh_cache.get(part_key)
                if (
                    mc_opt
                    and mc_opt.value()[0] >= 0
                    and mc_opt.value()[0] < len(renderer.cpu_meshes)
                    and mc_opt.value()[1] >= 0
                    and mc_opt.value()[1] < len(renderer.materials)
                ):
                    mesh_id = mc_opt.value()[0]
                    mat_id = mc_opt.value()[1]
                else:
                    var ma = material_asset_from_native_mesh(part.mesh)
                    if (
                        part.tex_tag.byte_length() > 0
                        and part.tex_width > 0
                        and part.tex_height > 0
                        and len(part.albedo_pixels) >= part.tex_width * part.tex_height
                    ):
                        var alb_slot = -1
                        var nrm_slot = -1
                        var tc_opt = self.hero_tex_cache.get(part.tex_tag)
                        if tc_opt:
                            alb_slot = tc_opt.value()[0]
                            nrm_slot = tc_opt.value()[1]
                        elif renderer.uses_vulkan():
                            alb_slot = renderer.upload_bc7_texture(
                                part.albedo_pixels,
                                part.tex_width,
                                part.tex_height,
                                srgb=True,
                                generate_mips=True,
                            )
                            if len(part.normal_pixels) >= part.tex_width * part.tex_height:
                                nrm_slot = renderer.upload_bc5_normal_texture(
                                    part.normal_pixels,
                                    part.tex_width,
                                    part.tex_height,
                                    generate_mips=True,
                                )
                            if alb_slot >= 0:
                                self.hero_tex_cache[part.tex_tag] = (alb_slot, nrm_slot)
                        if alb_slot >= 0:
                            ma.set_albedo_slot(alb_slot)
                            if part.tex_tag.startswith("billboard_"):
                                ma.set_emissive_slot(alb_slot)
                        if nrm_slot >= 0:
                            ma.set_normal_slot(nrm_slot)
                    mat_id = renderer.register_material(ma)
                    mesh_id = renderer.register_mesh(part.mesh, mat_id, build_lods=True)
                    if mesh_id >= 0 and mat_id >= 0:
                        self.hero_mesh_cache[part_key] = (mesh_id, mat_id)

                var bc = part.mesh.base_color
                var col_rgb = Vec3(
                    srgb_u8_to_linear(Int((bc >> UInt32(16)) & UInt32(0xFF))),
                    srgb_u8_to_linear(Int((bc >> UInt32(8)) & UInt32(0xFF))),
                    srgb_u8_to_linear(Int(bc & UInt32(0xFF))),
                )
                var em = part.mesh.emissive_color * part.mesh.emissive_strength
                var b_rad = part.mesh.bounds_radius if (isfinite(part.mesh.bounds_radius) and part.mesh.bounds_radius > Float32(0.05)) else Float32(1.0)
                parts.append((
                    mesh_id,
                    mat_id,
                    part.name,
                    col_rgb,
                    part.mesh.roughness,
                    part.mesh.metallic,
                    em,
                    b_rad,
                ))
        except err:
            self.push_toast("CC0 asset error (" + entry.name + "): " + String(err), 2, 3.0)
            return -1

        if len(parts) == 0:
            return -1

        var before_blob = self._capture_world_blob()
        var prev_ids = self.selected_entity_ids.copy()
        var prev_primary = self.selected_entity_id
        var prev_anchor = self.selection_anchor_id

        var aff = List[Int]()
        var root_eid = -1
        var root_e = NULL_ENTITY
        for pi in range(len(parts)):
            ref pt = parts[pi]
            var is_root = pi == 0
            var pos = drop_pos if is_root else Vec3(0.0, 0.0, 0.0)
            var lt = LocalTransform(pos, Quat.identity(), Vec3(1.0, 1.0, 1.0))
            var gt = GlobalTransform.from_local(lt)
            var e = self.app.world.spawn_empty()
            self.bump_scene_version()
            var eid = Int(e.index)
            aff.append(eid)
            _ = self.app.world.insert[LocalTransform](e, lt)
            _ = self.app.world.insert[GlobalTransform](e, gt.copy())
            _ = self.app.world.insert[PrevGlobalTransform](e, PrevGlobalTransform(gt^))
            _ = self.app.world.insert[MeshRendererComponent](
                e, MeshRendererComponent(pt[0], pt[1], True, True)
            )
            _ = self.app.world.insert[MaterialOverrideComponent](
                e,
                MaterialOverrideComponent(
                    pt[1], pt[3], pt[4], pt[5], pt[6], enabled=False
                ),
            )
            var ename = entry.name if is_root else (entry.name + "_" + pt[2])
            var he_v = max(Float32(0.25), min(Float32(12.0), pt[7] * Float32(0.65)))
            var col_kind = COLLIDER_BOX if is_root else COLLIDER_NONE
            var he = Vec3(he_v, he_v, he_v)
            _ = self.app.world.insert[StudioEntityMetaComponent](
                e, StudioEntityMetaComponent(name=ename, collider_kind=col_kind, collider_half_extents=he)
            )
            _ = self.app.world.insert[StudioStyleComponent](e, StudioStyleComponent())
            if is_root:
                self._apply_collider_and_rb(
                    e, col_kind, he, Float32(0.0), Float32(0.32), Float32(0.55), Vec3(), Vec3()
                )
                root_eid = eid
                root_e = e
            elif root_e.valid():
                _ = set_parent(self.app.world, e, root_e)

        self.select_entity(root_eid)
        self._sync_ecs_and_physics()
        self.invalidate_capture_cache()
        self._record_world_tx(
            TX_SPAWN_ENTITY,
            root_eid,
            aff^,
            before_blob^,
            prev_ids,
            prev_primary,
            prev_anchor,
            "Spawn CC0 " + entry.name,
        )
        self.push_toast("Spawned " + entry.name, 0, 2.0)
        return root_eid

    def place_creative_result(
        mut self, target: Int = -1, enforce_critic: Bool = True
    ) raises -> Int:
        var asset = self.creative.artifact
        if not self.creative.reviewed_id or not asset:
            raise Error("Choose a completed run or production step")
        if not (asset.endswith(".glb") or asset.endswith(".flmat") or asset.endswith(".wav")):
            raise Error("Choose a mesh, material or WAV result")
        var entity = target if target >= 0 else self.selected_entity_id
        if asset.endswith(".flmat") and entity < 0:
            raise Error("Select a mesh before applying its material")
        self.ensure_memory_loaded()
        var pre_health = compute_studio_semantic_health(self)
        var pre_snap = self.capture_scene_snapshot_digest(
            "pre_creative", pre_health.floating_count, pre_health.penetration_count
        )
        var path = "creative/runs/" + self.creative.reviewed_id + "/" + asset

        # 1. Pre-placement geometry certification for `.glb` assets via `certify_asset` (`#017`)
        if enforce_critic and asset.endswith(".glb"):
            var full_glb = self._resolve_asset_disk_path(path)
            var mdl = load_native_glb(full_glb)
            if len(mdl.meshes) > 0:
                var merged_mesh = merge_native_model_meshes(mdl)
                var cert = certify_asset(merged_mesh, asset, nbv_budget=4, min_coverage=Float32(0.45))
                if not cert.qa_passed and (cert.non_manifold_edges > 0 or cert.volume_m3 <= 1.0e-6):
                    var creason = (
                        "certify_asset failed: non_manifold=" + String(cert.non_manifold_edges)
                        + ", volume_m3=" + String(cert.volume_m3)
                    )
                    self.creative.status = "Blocked by certify_asset: " + creason
                    raise Error("Creative placement rejected by certify_asset: " + creason)

        var placed = self.activate_asset_entry(path, target_entity_id=entity, from_drop=True, project_relative=True)
        if placed < 0:
            raise Error("Could not use result on the current selection")

        # 2. Gate placement through unified `StudioCriticRunner` (HDR-FLIP + strict WebGPU validation, `#089`/`#090`)
        var mem_root = self.project_root if self.project_root.byte_length() > 0 else self.agent_runtime.workspace_root
        var mem_dir = (mem_root + "/.flint/memory") if mem_root.byte_length() > 0 else String("")
        var run_res = StudioCriticRunner.evaluate(self, workspace_root=mem_root)
        var post_health = run_res.health.copy()
        var new_floating = post_health.floating_count - pre_health.floating_count
        var new_pen = post_health.penetration_count - pre_health.penetration_count
        var critic_ok = True
        var critic_reason = String("")
        ref verdict = run_res.verdict
        if not verdict.passed and (
            new_floating > 0
            or new_pen > 0
            or verdict.visual_status == GATE_STATUS_RED
            or verdict.gameplay_status == GATE_STATUS_RED
        ):
            critic_ok = False
            for ri in range(len(verdict.remediation)):
                if ri > 0:
                    critic_reason += "; "
                critic_reason += verdict.remediation[ri]
            if critic_reason.byte_length() == 0:
                critic_reason = "visual or spatial critic regression"
        if enforce_critic and not critic_ok:
            _ = self.undo()
            var mem_opt = self.app.resources.get_ptr_mut[AgentMemoryStore]()
            if mem_opt:
                _ = mem_opt.value()[unsafe_offset=0].record_approval_decision(
                    False, "creative.place:" + asset, critic_reason
                )
                if mem_dir.byte_length() > 0:
                    _ = save_memory_scene_state(mem_opt.value()[unsafe_offset=0], mem_dir)
            self.creative.status = "Blocked by AgentCritic: " + critic_reason
            raise Error("Creative placement rejected by AgentCritic: " + critic_reason)

        # Record & persist semantic diff + baseline_snap, update AssetIndex & register approved asset
        var post_snap = self.capture_scene_snapshot_digest(
            "post_creative", post_health.floating_count, post_health.penetration_count
        )
        var mem_opt = self.app.resources.get_ptr_mut[AgentMemoryStore]()
        if mem_opt:
            mem_opt.value()[unsafe_offset=0].set_baseline_snapshot(pre_snap^)
            _ = mem_opt.value()[unsafe_offset=0].compute_and_store_diff(post_snap, flip_delta=verdict.flip_mean)
            if asset.endswith(".flmat"):
                mem_opt.value()[unsafe_offset=0].save_material_recipe(
                    asset, '{"path":' + '"' + path + '"}', "", "creative,material"
                )
            else:
                _ = mem_opt.value()[unsafe_offset=0].upsert_decision(
                    key="creative:placed:" + asset,
                    value=path,
                    category="creative",
                    rationale="Verified via AgentCritic on placement",
                    author_role="Studio",
                    pinned=False,
                    tags="creative,asset," + asset,
                )
            if mem_dir.byte_length() > 0:
                _ = save_memory_scene_state(mem_opt.value()[unsafe_offset=0], mem_dir)
        self.creative_approved_assets.append(path)
        self.creative_asset_index_dirty = True
        if ai_index_creative_asset_siglip(self.project_root, asset):
            self.creative_asset_index_dirty = False
        self.creative.status = "Used " + path
        return placed

    def activate_asset_entry(
        mut self,
        entry_rel: String,
        target_entity_id: Int = -1,
        drop_pos: Vec3 = Vec3(0.0, 0.0, 0.0),
        from_drop: Bool = False,
        project_relative: Bool = False,
    ) -> Int:
        """Handles Asset Browser click or Viewport/Inspector drop for `cc0://`, `.flscn`, `.glb`, `.flprefab`, `.flmat`, `.png`/`.jpg`, `.wav`/`.qoa`, `.flrig`, `.flanim`."""
        var entry_low = Self._ascii_lower(String(entry_rel.strip()))
        if entry_low.startswith("cc0://"):
            return self.instantiate_hero_asset(
                String(entry_rel.strip()),
                target_entity_id=target_entity_id,
                drop_pos=drop_pos,
            )

        var rel_path = entry_rel if project_relative else self._project_rel_for_entry(entry_rel)
        var lower = Self._ascii_lower(rel_path)
        var full_path = self._resolve_asset_disk_path(entry_rel)
        var base_name = Self._basename(rel_path)

        if lower.endswith(".flmodel"):
            if not from_drop:
                var tab = self.code_drawer.open_file(full_path)
                if tab >= 0:
                    _ = WorkspacePresetManager.ensure_panel_visible(self.dock, PANEL_CODE_DRAWER)
                return tab
            if self.pie.mode != PIE_STOPPED or self.agent_bus.time_travel_active:
                self.push_toast("Exit Play or time travel to apply a model", 2, 3.0)
                return -1
            var owner = self.model_root(target_entity_id)
            if target_entity_id >= 0 and owner < 0:
                self.push_toast("Select a model placement to replace its recipe", 2, 3.0)
                return -1
            var project = self.project_root if self.project_root else self.asset_browser_dir
            var file = read_agent_file(project, rel_path, 1024 * 1024)
            if file[0] != SAFE_FS_OK:
                self.push_toast(file[2], 2, 3.0)
                return -1
            try:
                var source = String(from_utf8=file[1].copy())
                var resolution = 32
                if owner >= 0:
                    resolution = self.app.world.get_ptr[StudioModelSource](self.resolve_entity(owner)).value()[].resolution
                var assembly = evaluate_model_source(source, resolution, 40)
                return self.apply_model_source(assembly.model, source, resolution, rel_path, owner, drop_pos, base_name)
            except e:
                self.push_toast(String(e), 2, 3.0)
                return -1

        if lower.endswith(".flscn") or lower.endswith(".flscnb") or lower.endswith(".flscene"):
            if not from_drop:
                _ = self.request_load_scene(full_path)
            return -1

        if lower.endswith(".glb"):
            var raw = read_bytes(full_path)
            if len(raw) < 12 or raw[0] != 0x67 or raw[1] != 0x6C or raw[2] != 0x54 or raw[3] != 0x46:
                self.push_toast("Cannot spawn invalid GLB: " + base_name, 2, 3.0)
                return -1
            var mdl = parse_native_glb(raw)
            if not mdl.loaded() or len(mdl.meshes) == 0:
                self.push_toast("Empty or corrupt GLB: " + base_name, 2, 3.0)
                return -1
            var has_skin = len(mdl.skins) > 0
            var up_mesh_id = 0
            var up_mat_id = -1
            var rend_opt = self.app.resources.get_ptr_mut[ScalableRenderer]()
            if rend_opt:
                var up = rend_opt.value()[unsafe_offset=0].upload_native_model(
                    mdl, build_lods=True, upload_skinned=has_skin
                )
                if len(up.mesh_entries) > 0:
                    up_mesh_id = up.mesh_entries[0].mesh_id
                if len(up.material_ids) > 0:
                    up_mat_id = up.material_ids[0]
            var mref = self._authored_asset_ref(rel_path, ASSET_KIND_MESH)
            var before_blob = self._capture_world_blob()
            var prev_ids = self.selected_entity_ids.copy()
            var prev_primary = self.selected_entity_id
            var prev_anchor = self.selection_anchor_id

            var e = self.app.world.spawn_empty()
            self.bump_scene_version()
            var eid = Int(e.index)
            var lt = LocalTransform(drop_pos, Quat.identity(), Vec3(1.0, 1.0, 1.0))
            var gt = GlobalTransform.from_local(lt)
            _ = self.app.world.insert[LocalTransform](e, lt)
            _ = self.app.world.insert[GlobalTransform](e, gt.copy())
            _ = self.app.world.insert[PrevGlobalTransform](e, PrevGlobalTransform(gt^))
            _ = self.app.world.insert[MeshRendererComponent](
                e, MeshRendererComponent(up_mesh_id, up_mat_id, True, True, mref.copy(), AssetRef())
            )
            _ = self.app.world.insert[MaterialOverrideComponent](
                e, MaterialOverrideComponent(-1, Vec3(0.82, 0.84, 0.88), Float32(0.38), Float32(0.10), Vec3(), enabled=False)
            )
            _ = self.app.world.insert[StudioEntityMetaComponent](
                e, StudioEntityMetaComponent(name=base_name, collider_kind=COLLIDER_BOX)
            )
            _ = self.app.world.insert[StudioStyleComponent](e, StudioStyleComponent())
            self._apply_collider_and_rb(e, COLLIDER_BOX, Vec3(0.5, 0.5, 0.5), Float32(0.0), Float32(0.32), Float32(0.55), Vec3(), Vec3())

            if has_skin or len(mdl.animations) > 0:
                var mid_u64 = Self._hash_str_u64(rel_path)
                var skel = SkeletonInstance(len(mdl.nodes))
                skel.ensure_topology(mdl)
                for ni in range(len(mdl.nodes)):
                    skel.pose.t[ni] = mdl.nodes[ni].translation
                    skel.pose.r[ni] = mdl.nodes[ni].rotation
                    skel.pose.s[ni] = mdl.nodes[ni].scale
                var sib_rig_ref = AssetRef()
                if rel_path.byte_length() > 4:
                    var cand_rig = String(rel_path[byte=0 : rel_path.byte_length() - 4]) + ".flrig"
                    if file_size(self._resolve_asset_disk_path(cand_rig)) > 0:
                        sib_rig_ref = self._authored_asset_ref(cand_rig, ASSET_KIND_RAW)
                _ = self.app.world.insert[SkeletonComponent](
                    e, SkeletonComponent(mid_u64, skel^, True, sib_rig_ref.copy())
                )
                if not sib_rig_ref.is_empty():
                    _ = self.app.world.insert[RigComponent](e, RigComponent(sib_rig_ref.copy()))
                var clip0 = mdl.animations[0].name if len(mdl.animations) > 0 else String()
                _ = self.app.world.insert[AnimatorComponent](
                    e, AnimatorComponent(0, clip_index=0 if len(mdl.animations) > 0 else -1, clip_name=clip0, playing=True, loop=True)
                )
                var anim_cache_opt = self.app.resources.get_ptr_mut[AnimAssetCache]()
                if anim_cache_opt:
                    anim_cache_opt.value()[unsafe_offset=0].register_model(mid_u64, mdl^)

            self.select_entity(eid)
            self._sync_ecs_and_physics()
            var aff = List[Int]()
            aff.append(eid)
            self._record_world_tx(
                TX_SPAWN_ENTITY, eid, aff^, before_blob^, prev_ids, prev_primary, prev_anchor, "Spawn GLB " + base_name
            )
            self.push_toast("Spawned " + base_name, 0, 2.0)
            return eid

        if lower.endswith(".flprefab"):
            var pf: Prefab
            try:
                pf = load_flprefab_file(full_path)
            except err:
                self.push_toast("Invalid .flprefab: " + String(err), 2, 3.0)
                return -1
            if len(pf.nodes) == 0:
                self.push_toast("Empty .flprefab: " + base_name, 2, 3.0)
                return -1
            var before_blob = self._capture_world_blob()
            var prev_ids = self.selected_entity_ids.copy()
            var prev_primary = self.selected_entity_id
            var prev_anchor = self.selection_anchor_id
            var spawned: List[Entity]
            try:
                spawned = pf.instantiate(self.app.world, self.registry)
            except err:
                self.push_toast("Prefab spawn failed: " + String(err), 2, 3.0)
                return -1
            if len(spawned) == 0:
                return -1
            var pf_ref = self._authored_asset_ref(rel_path, ASSET_KIND_RAW)
            var aff = List[Int]()
            for si in range(len(spawned)):
                var se = spawned[si]
                aff.append(Int(se.index))
                var nname = pf.nodes[si].name if si < len(pf.nodes) else (pf.name + "_" + String(si))
                if not self.app.world.has[StudioEntityMetaComponent](se):
                    _ = self.app.world.insert[StudioEntityMetaComponent](se, StudioEntityMetaComponent(name=nname))
                if not self.app.world.has[StudioStyleComponent](se):
                    _ = self.app.world.insert[StudioStyleComponent](se, StudioStyleComponent())
                if si < len(pf.nodes) and pf.nodes[si].parent_slot < 0:
                    var lt_opt = self.app.world.get_ptr_mut[LocalTransform](se)
                    if lt_opt:
                        lt_opt.value()[unsafe_offset=0].translation = lt_opt.value()[unsafe_offset=0].translation + drop_pos
                    else:
                        _ = self.app.world.insert[LocalTransform](se, LocalTransform(drop_pos, Quat.identity(), Vec3(1.0, 1.0, 1.0)))
                var lt_cur = self.app.world.get[LocalTransform](se) if self.app.world.has[LocalTransform](se) else LocalTransform()
                var gt_cur = GlobalTransform.from_local(lt_cur)
                if not self.app.world.has[GlobalTransform](se):
                    _ = self.app.world.insert[GlobalTransform](se, gt_cur.copy())
                if not self.app.world.has[PrevGlobalTransform](se):
                    _ = self.app.world.insert[PrevGlobalTransform](se, PrevGlobalTransform(gt_cur^))
                if si == 0:
                    var pf_cur = self.app.world.get_ptr_mut[PrefabInstanceComponent](se)
                    if pf_cur:
                        pf_cur.value()[unsafe_offset=0].prefab_ref = pf_ref.copy()
                    else:
                        _ = self.app.world.insert[PrefabInstanceComponent](se, PrefabInstanceComponent(pf.name, pf_ref.copy(), 0))
            var root_eid = Int(spawned[0].index)
            self.last_prefab_entry = entry_rel
            self.select_entity(root_eid)
            self._sync_ecs_and_physics()
            self._record_world_tx(
                TX_SPAWN_ENTITY, root_eid, aff^, before_blob^, prev_ids, prev_primary, prev_anchor, "Spawn Prefab " + pf.name
            )
            self.push_toast("Spawned Prefab " + pf.name, 0, 2.0)
            return root_eid

        if lower.endswith(".flmat"):
            if target_entity_id >= 0 and self.is_alive_id(target_entity_id):
                if self._assign_flmat_to_entity(target_entity_id, rel_path):
                    return target_entity_id
                return -1
            var raw = read_bytes(full_path)
            var flmat: FlmatAsset
            try:
                flmat = load_flmat_bytes(raw)
            except err:
                self.push_toast("Invalid .flmat: " + String(err), 2, 3.0)
                return -1
            var eid = self.spawn_entity(
                base_name,
                position=drop_pos,
                collider_kind=COLLIDER_SPHERE,
                base_color=flmat.base_color,
                roughness=flmat.roughness,
                metallic=flmat.metallic,
                mesh_id=1,
                record_undo=True,
            )
            if eid >= 0:
                _ = self._assign_flmat_to_entity(eid, rel_path)
            return eid

        if lower.endswith(".png") or lower.endswith(".jpg") or lower.endswith(".jpeg"):
            var raw = read_bytes(full_path)
            var img = decode_image_auto(raw, 4096)
            if not img.valid:
                self.push_toast("Invalid image: " + base_name, 2, 3.0)
                return -1
            var tex_ref = self._authored_asset_ref(rel_path, ASSET_KIND_TEXTURE)
            if target_entity_id >= 0 and self.is_alive_id(target_entity_id):
                var te = self.resolve_entity(target_entity_id)
                var mo_p = self.app.world.get_ptr[MaterialOverrideComponent](te)
                var mr_p = self.app.world.get_ptr[MeshRendererComponent](te)
                var mat_rel = String()
                if mo_p and not mo_p.value()[].material_ref.is_empty():
                    mat_rel = mo_p.value()[].material_ref.rel_path
                elif mr_p and not mr_p.value()[].material_ref.is_empty():
                    mat_rel = mr_p.value()[].material_ref.rel_path
                if mat_rel.byte_length() > 0:
                    var mat_disk = self._resolve_asset_disk_path(mat_rel)
                    try:
                        var flm = load_flmat_file(mat_disk)
                        flm.albedo_tex = tex_ref.copy()
                        _ = save_flmat_file(mat_disk, flm)
                        self.push_toast("Bound " + base_name + " -> " + mat_rel, 0, 2.2)
                        return target_entity_id
                    except:
                        pass
            self.push_toast("Texture ready: " + rel_path + " (drop on .flmat albedo slot)", 0, 2.2)
            return -1

        if lower.endswith(".wav") or lower.endswith(".qoa"):
            var raw = read_bytes(full_path)
            var audio_ok = decode_wav(raw).valid if lower.endswith(".wav") else decode_qoa(raw).valid
            if not audio_ok:
                self.push_toast("Invalid audio file: " + base_name, 2, 3.0)
                return -1
            var aref = self._authored_asset_ref(rel_path, ASSET_KIND_AUDIO)
            if target_entity_id >= 0 and self.is_alive_id(target_entity_id):
                var te = self.resolve_entity(target_entity_id)
                if self.app.world.has[AudioEmitterComponent](te):
                    var before_blob = self._capture_world_blob()
                    var au_p = self.app.world.get_ptr_mut[AudioEmitterComponent](te)
                    if au_p:
                        au_p.value()[].audio_ref = aref.copy()
                        au_p.value()[].asset_path = rel_path
                        au_p.value()[].asset_id = -1
                        au_p.value()[].playing = True
                        au_p.value()[].auto_play_pending = True
                    _ = self.commit_ecs_edit(target_entity_id, "Assign Audio " + base_name, before_blob^)
                    return target_entity_id
            var top_before_spawn = self._top_tx_id()
            var eid = self.spawn_card_entity(5)
            var e = self.resolve_entity(eid)
            if e.valid():
                var lt_p = self.app.world.get_ptr_mut[LocalTransform](e)
                if lt_p:
                    lt_p.value()[].translation = drop_pos
                var au_p = self.app.world.get_ptr_mut[AudioEmitterComponent](e)
                if au_p:
                    au_p.value()[].audio_ref = aref.copy()
                    au_p.value()[].asset_path = rel_path
                    au_p.value()[].playing = True
                    au_p.value()[].auto_play_pending = True
                self._sync_ecs_and_physics()
                # Fold the emitter setup into the spawn's own undo entry, and only if the spawn made one
                # (during Play it does not, and the top entry is then an unrelated user edit).
                if self._top_tx_id() != top_before_spawn and len(self.undo_stack) > 0:
                    self.undo_stack[len(self.undo_stack) - 1].after_world_blob = Self._pack_undo_blob(self._capture_world_blob())
            return eid

        if lower.endswith(".flrig"):
            var raw = read_bytes(full_path)
            try:
                var slab = decode_cooked_rig_slab(raw)
                var rig_def = load_flrig_bytes(slab[1]) if (slab[0] and len(slab[1]) > 0) else load_flrig_bytes(raw)
                var nj = len(rig_def.joints)
                var si = SkeletonInstance(nj)
                for ji in range(nj):
                    si.parents[ji] = rig_def.joints[ji].parent_index
                    si.pose.t[ji] = rig_def.joints[ji].translation
                    si.pose.r[ji] = rig_def.joints[ji].rotation
                    si.pose.s[ji] = rig_def.joints[ji].scale
                _compute_skeleton_topo_order(si)
                var rref = self._authored_asset_ref(rel_path, ASSET_KIND_RAW)
                var tid = target_entity_id if (target_entity_id >= 0 and self.is_alive_id(target_entity_id)) else self.selected_entity_id
                if tid >= 0 and self.is_alive_id(tid):
                    var te = self.resolve_entity(tid)
                    var before_blob = self._capture_world_blob()
                    _ = self.app.world.insert[RigComponent](te, RigComponent(rref.copy(), True, nj))
                    if not self.app.world.has[SkeletonComponent](te):
                        _ = self.app.world.insert[SkeletonComponent](te, SkeletonComponent(0, si^, False, rref.copy()))
                    else:
                        var sk_p = self.app.world.get_ptr_mut[SkeletonComponent](te)
                        if sk_p:
                            sk_p.value()[].rig_ref = rref.copy()
                            sk_p.value()[].skeleton = si^
                            sk_p.value()[].dirty_topology = False
                    _ = self.commit_ecs_edit(tid, "Assign Rig " + base_name, before_blob^)
                    self.push_toast("Assigned rig " + base_name, 0, 2.0)
                    return tid
                var before_blob = self._capture_world_blob()
                var prev_ids = self.selected_entity_ids.copy()
                var prev_primary = self.selected_entity_id
                var prev_anchor = self.selection_anchor_id
                var e = self.app.world.spawn_empty()
                self.bump_scene_version()
                var eid = Int(e.index)
                var lt = LocalTransform(drop_pos, Quat.identity(), Vec3(1.0, 1.0, 1.0))
                var gt = GlobalTransform.from_local(lt)
                _ = self.app.world.insert[LocalTransform](e, lt)
                _ = self.app.world.insert[GlobalTransform](e, gt.copy())
                _ = self.app.world.insert[PrevGlobalTransform](e, PrevGlobalTransform(gt^))
                _ = self.app.world.insert[StudioEntityMetaComponent](e, StudioEntityMetaComponent(name=base_name))
                _ = self.app.world.insert[StudioStyleComponent](e, StudioStyleComponent())
                _ = self.app.world.insert[RigComponent](e, RigComponent(rref.copy(), True, nj))
                _ = self.app.world.insert[SkeletonComponent](e, SkeletonComponent(0, si^, False, rref.copy()))
                self.select_entity(eid)
                self._sync_ecs_and_physics()
                var aff = List[Int]()
                aff.append(eid)
                self._record_world_tx(
                    TX_SPAWN_ENTITY, eid, aff^, before_blob^, prev_ids, prev_primary, prev_anchor, "Spawn Rig " + base_name
                )
                self.push_toast("Spawned rig " + base_name, 0, 2.0)
                return eid
            except err:
                self.push_toast("Invalid .flrig: " + String(err), 2, 3.0)
                return -1

        if lower.endswith(".flanim"):
            var raw = read_bytes(full_path)
            try:
                _ = load_flanim_bytes(raw)
                var tid = target_entity_id if (target_entity_id >= 0 and self.is_alive_id(target_entity_id)) else self.selected_entity_id
                if tid >= 0 and self.is_alive_id(tid):
                    var te = self.resolve_entity(tid)
                    var before_blob = self._capture_world_blob()
                    var gref = self._authored_asset_ref(rel_path, ASSET_KIND_RAW)
                    var ac_p = self.app.world.get_ptr_mut[AnimatorComponent](te)
                    if ac_p:
                        ac_p.value()[].graph_ref = gref.copy()
                        ac_p.value()[].graph_id = 0
                        ac_p.value()[].bound = False
                    else:
                        _ = self.app.world.insert[AnimatorComponent](te, AnimatorComponent(0, graph_ref=gref.copy()))
                    _ = self.commit_ecs_edit(tid, "Assign AnimGraph " + base_name, before_blob^)
                    self.push_toast("Assigned graph " + base_name, 0, 2.0)
                    return tid
                self.push_toast("Select or drop onto an entity to assign graph: " + base_name, 1, 2.5)
            except err:
                self.push_toast("Invalid .flanim: " + String(err), 2, 3.0)
                return -1
            return -1

        return -1

    def live_entity_count(self) -> Int:
        return self.app.world.entity_count()

    def world_matrix(self, entity_id: Int) -> Mat4:
        var e = self.resolve_entity(entity_id)
        if not e.valid():
            return Mat4()
        var gt_opt = self.app.world.get_ptr[GlobalTransform](e)
        if gt_opt:
            return gt_opt.value()[unsafe_offset=0].matrix.copy()
        var lt_opt = self.app.world.get_ptr[LocalTransform](e)
        if lt_opt:
            return lt_opt.value()[unsafe_offset=0].to_mat4()
        return Mat4()

    # ---- Reversible Coalesced Transaction Stack ----

    @staticmethod
    def _pack_undo_blob(var raw: List[UInt8]) -> List[UInt8]:
        return pack_undo_blob(raw^)

    def _push_undo(mut self, var tx: EditorTransaction):
        if not tx.is_entity_delta:
            tx.before_world_blob = Self._pack_undo_blob(tx.before_world_blob^)
            tx.after_world_blob = Self._pack_undo_blob(tx.after_world_blob^)
        if tx.tx_id == UInt64(0):
            tx.tx_id = self._next_tx_id
            self._next_tx_id += UInt64(1)
        if tx.agent_id == 0 and self._active_tx_agent_id != 0:
            tx.agent_id = self._active_tx_agent_id
        if tx.step_id == UInt64(0) and self._active_tx_step_id != UInt64(0):
            tx.step_id = self._active_tx_step_id
        self.undo_stack.append(tx^)
        self._enforce_undo_budget()

    def undo_history_bytes(self) -> Int:
        return undo_history_bytes_of(self.undo_stack, self.redo_stack)

    @staticmethod
    def _drop_front(mut stack: List[EditorTransaction], n: Int):
        drop_undo_front(stack, n)

    def set_undo_byte_budget(mut self, budget_bytes: Int):
        """Sets the undo + redo byte cap (default `MAX_UNDO_BLOB_BYTES`) and enforces it right away."""
        self.undo_byte_budget = max(0, budget_bytes)
        self._enforce_undo_budget()

    def _enforce_undo_budget(mut self):
        enforce_undo_budget(self.undo_stack, self.redo_stack, self.undo_byte_budget, self._saved_tx_id)

    def _can_use_entity_delta(self, entity_id: Int, updated: StudioEntityView) -> Bool:
        """True when a single-entity view edit only touches non-structural fields (transform, name,
        visibility, material/style) so it can record a lightweight `EDLT` delta instead of 2 full world blobs."""
        if entity_id < 0 or entity_id >= len(self.entities) or not self.is_alive_id(entity_id):
            return False
        if updated.parent_id != self.parent_of(entity_id):
            return False
        ref cur = self.entities[entity_id]
        if updated.enabled != cur.enabled:
            return False
        if updated.collider_kind != cur.collider_kind:
            return False
        if (
            updated.collider_half_extents.x != cur.collider_half_extents.x
            or updated.collider_half_extents.y != cur.collider_half_extents.y
            or updated.collider_half_extents.z != cur.collider_half_extents.z
        ):
            return False
        if (
            updated.mass != cur.mass
            or updated.restitution != cur.restitution
            or updated.friction != cur.friction
            or updated.is_trigger != cur.is_trigger
        ):
            return False
        if (
            updated.linear_velocity.x != cur.linear_velocity.x
            or updated.linear_velocity.y != cur.linear_velocity.y
            or updated.linear_velocity.z != cur.linear_velocity.z
            or updated.angular_velocity.x != cur.angular_velocity.x
            or updated.angular_velocity.y != cur.angular_velocity.y
            or updated.angular_velocity.z != cur.angular_velocity.z
        ):
            return False
        return True

    def _capture_entity_delta_blob(self, entity_id: Int) -> List[UInt8]:
        if self.fail_world_capture_for_test:
            return List[UInt8]()
        var e = self.resolve_entity(entity_id)
        if not e.valid():
            return List[UInt8]()
        return capture_entity_delta_blob[StudioEntityMetaComponent, StudioStyleComponent](self.app.world, e)

    def _restore_entity_delta_blob(
        mut self,
        entity_id: Int,
        data: List[UInt8],
        tx_ext_epochs: Dict[String, UInt64] = Dict[String, UInt64](),
    ) -> Bool:
        var e = self.resolve_entity(entity_id)
        if not e.valid() or len(data) == 0:
            return False
        if not restore_entity_delta_blob[StudioEntityMetaComponent, StudioStyleComponent](self.app.world, e, data):
            return False
        self.gpu_materials.invalidate_entity(entity_id)
        var res_opt = self.app.resources.get_ptr_mut[SceneAssetResolver]()
        var sync_opt = self.app.resources.get_ptr_mut[StudioFlmatStyleSyncResource]()
        if res_opt and sync_opt:
            ref res = res_opt.value()[unsafe_offset=0]
            ref sync = sync_opt.value()[unsafe_offset=0]
            var mkey = String()
            var mo_p = self.app.world.get_ptr[MaterialOverrideComponent](e)
            if mo_p and not mo_p.value()[].material_ref.is_empty():
                mkey = _studio_mat_ref_key(mo_p.value()[].material_ref)
            if mkey.byte_length() == 0:
                var mr_p = self.app.world.get_ptr[MeshRendererComponent](e)
                if mr_p and not mr_p.value()[].material_ref.is_empty():
                    mkey = _studio_mat_ref_key(mr_p.value()[].material_ref)
            if mkey.byte_length() > 0:
                var cur_ext = sync.external_mat_reload_epochs.get(mkey, UInt64(0))
                var tx_ext = tx_ext_epochs.get(mkey, UInt64(0))
                if cur_ext != tx_ext:
                    res.mat_epochs[mkey] = UInt64(0)
                    try:
                        if e.to_bits() in sync.synced_entity_epochs:
                            _ = sync.synced_entity_epochs.pop(e.to_bits())
                    except:
                        pass
                else:
                    var ep_opt = res.mat_epochs.get(mkey)
                    if ep_opt and ep_opt.value() > 0 and self.app.world.has[StudioStyleComponent](e):
                        sync.synced_entity_epochs[e.to_bits()] = (mkey, ep_opt.value())
        self._sync_ecs_and_physics_entity(entity_id)
        return True

    def rig_isolating(self) -> Bool:
        return self.rig.loaded and self.rig.isolate

    def record_file_edit(
        mut self,
        path: String,
        var before: List[UInt8],
        var after: List[UInt8],
        existed: Bool,
        label: String = "File Edit",
    ) -> Bool:
        """Writes `after` to `path` and pushes a reversible `TX_FILE_EDIT` onto the Studio undo stack."""
        if not write_bytes(path, after):
            return False
        var tx = EditorTransaction(TX_FILE_EDIT, -1, label)
        tx.file_path = path
        tx.file_before = before^
        tx.file_after = after^
        tx.file_existed = existed
        tx.prev_selected_id = self.selected_entity_id
        tx.next_selected_id = self.selected_entity_id
        self.undo_stack.append(tx^)
        self.redo_stack.clear()
        self.rig_revision += 1
        self.last_file_edit_path = path
        return True

    def show_model(mut self, path: String):
        """Requests the Studio host to (re)load and display the GLB at `path`."""
        self.viewport_model_path = path
        self.viewport_model_revision += 1

    def record_timeline_edit_tx(
        mut self,
        before_json: String,
        after_json: String,
        label: String = "Timeline Edit",
    ) -> Bool:
        """Records a unified `TX_TIMELINE_EDIT` delta command on `StudioApp.undo_stack` (Ctrl+Z / Ctrl+Y)."""
        if self._suppress_undo_record or self.pie.mode != PIE_STOPPED:
            return False
        if before_json.byte_length() == 0 or after_json.byte_length() == 0 or before_json == after_json:
            return False
        var tx = EditorTransaction(TX_TIMELINE_EDIT, -1, label)
        tx.timeline_before_json = before_json
        tx.timeline_after_json = after_json
        tx.prev_selected_id = self.selected_entity_id
        tx.next_selected_id = self.selected_entity_id
        tx.prev_selected_ids = self.selected_entity_ids.copy()
        tx.next_selected_ids = self.selected_entity_ids.copy()
        tx.prev_anchor_id = self.selection_anchor_id
        tx.next_anchor_id = self.selection_anchor_id
        self._push_undo(tx^)
        self.redo_stack.clear()
        self.mark_dirty(True)
        return True

    def _restore_tx_state(mut self, tx: EditorTransaction, use_after: Bool) -> Bool:
        if tx.op == TX_TIMELINE_EDIT:
            if not self.app.resources.has[TimelinePanelState]():
                self.app.insert_resource(TimelinePanelState())
            var tl_opt = self.app.resources.get_ptr_mut[TimelinePanelState]()
            if not tl_opt:
                return False
            var target_json = tx.timeline_after_json if use_after else tx.timeline_before_json
            return tl_opt.value()[unsafe_offset=0].load_flseq_json(target_json)
        if tx.op == TX_FILE_EDIT:
            if use_after:
                var buf_after = tx.file_after.copy()
                _ = write_bytes(tx.file_path, buf_after)
            elif tx.file_existed:
                var buf_before = tx.file_before.copy()
                _ = write_bytes(tx.file_path, buf_before)
            else:
                _ = remove_file(tx.file_path)
            self.rig_revision += 1
            self.last_file_edit_path = tx.file_path
            return True
        if tx.is_entity_delta:
            return self._restore_entity_delta_blob(
                tx.entity_id,
                tx.after_delta_blob if use_after else tx.before_delta_blob,
                tx.external_mat_reload_epochs,
            )
        return self._restore_world_blob(
            tx.after_world_blob if use_after else tx.before_world_blob,
            tx.external_mat_reload_epochs,
        )

    def _record_entity_delta_tx(
        mut self,
        op: Int,
        entity_id: Int,
        var before_delta: List[UInt8],
        prev_ids: List[Int],
        prev_primary: Int,
        prev_anchor: Int,
        label: String,
        coalesce_key: UInt64 = 0,
        stamp_coop_transform: Bool = True,
    ):
        self.invalidate_capture_cache()
        if self._suppress_undo_record:
            return
        if self.pie.mode != PIE_STOPPED:
            return
        if self.agent_bus.time_travel_active:
            if len(before_delta) > 0:
                _ = self._restore_entity_delta_blob(entity_id, before_delta)
            elif len(self._time_travel_view_blob) > 0:
                var view = self._time_travel_view_blob.copy()
                _ = self._restore_world_blob(view)
            self.push_toast("Time travel is read-only: exit it to edit", 1, 2.5)
            return
        var after_delta = self._capture_entity_delta_blob(entity_id)
        var sync_tx_opt = self.app.resources.get_ptr[StudioFlmatStyleSyncResource]()
        var ext_snap = (
            _copy_str_u64_dict(sync_tx_opt.value()[unsafe_offset=0].external_mat_reload_epochs)
            if sync_tx_opt
            else Dict[String, UInt64]()
        )
        if coalesce_key != 0 and len(self.undo_stack) > 0 and len(self.redo_stack) == 0:
            var top_i = len(self.undo_stack) - 1
            if (
                self.undo_stack[top_i].is_entity_delta
                and self.undo_stack[top_i].op == op
                and self.undo_stack[top_i].entity_id == entity_id
                and self.undo_stack[top_i].coalesce_key == coalesce_key
                and len(after_delta) > 0
            ):
                self.undo_stack[top_i].after_delta_blob = after_delta^
                self.undo_stack[top_i].next_selected_id = self.selected_entity_id
                self.undo_stack[top_i].next_selected_ids = self.selected_entity_ids.copy()
                self.undo_stack[top_i].next_anchor_id = self.selection_anchor_id
                self.undo_stack[top_i].external_mat_reload_epochs = ext_snap^
                # Preserve initial `before_edlt_v2_op` while advancing `after_edlt_v2_op` & co-op log (`#101`)
                # Skip when caller (`commit_node_edit`) stamps changed channels directly to avoid double-stamping!
                if stamp_coop_transform and not self._applying_remote_coop and (op == TX_PATCH_ENTITY or op == TX_BATCH_EDIT) and entity_id >= 0 and self.is_alive_id(entity_id):
                    var eh_c = self.resolve_entity(entity_id)
                    var ed_c = self.editor_id_of(entity_id)
                    if eh_c.valid() and ed_c != UInt64(0):
                        self.coop_bridge.bind_entity(eh_c, ed_c)
                        var now_ms_c = UInt64(max(1, Int(self.ui_time_sec * Float32(1000.0))))
                        var pre_tr_c = decode_entity_delta_transform(before_delta)
                        var bp = pre_tr_c[1] if pre_tr_c[0] else self.entities[entity_id].translation
                        var br = pre_tr_c[2] if pre_tr_c[0] else self.entities[entity_id].rotation
                        var bs = pre_tr_c[3] if pre_tr_c[0] else self.entities[entity_id].scale
                        _ = self.coop_bridge.stamp_existing_tx_transform_edit(
                            self.app.world, eh_c, bp, br, bs, now_ms_c, self.undo_stack[top_i]
                        )
                if self.undo_stack[top_i].tx_id == self._saved_tx_id:
                    self._saved_tx_id = UInt64(0xFFFFFFFFFFFFFFFF)
                self._enforce_undo_budget()
                self.mark_dirty(True)
                return

        if len(before_delta) == 0 or len(after_delta) == 0:
            if len(before_delta) > 0:
                _ = self._restore_entity_delta_blob(entity_id, before_delta)
                self.push_toast(label + " refused: entity could not be snapshotted for undo", 2, 4.0)
            else:
                self.push_toast(label + " cannot be undone: entity could not be snapshotted", 2, 4.0)
                self.mark_dirty(True)
            return

        var aff = List[Int]()
        aff.append(entity_id)
        var tx = EditorTransaction(op, entity_id, label)
        tx.affected_ids = aff^
        tx.is_entity_delta = True
        tx.before_delta_blob = before_delta^
        tx.after_delta_blob = after_delta^
        tx.prev_selected_id = prev_primary
        tx.next_selected_id = self.selected_entity_id
        tx.prev_selected_ids = prev_ids.copy()
        tx.next_selected_ids = self.selected_entity_ids.copy()
        tx.prev_anchor_id = prev_anchor
        tx.next_anchor_id = self.selection_anchor_id
        tx.coalesce_key = coalesce_key
        tx.external_mat_reload_epochs = ext_snap^
        self._push_undo(tx^)
        self.redo_stack.clear()
        self.mark_dirty(True)

    def _record_world_tx(
        mut self,
        op: Int,
        primary_id: Int,
        var affected: List[Int],
        var before_blob: List[UInt8],
        prev_ids: List[Int],
        prev_primary: Int,
        prev_anchor: Int,
        label: String,
        coalesce_key: UInt64 = 0,
        before_delta_opt: List[UInt8] = List[UInt8](),
        before_parent_coop_id: UInt64 = 0,
        before_entity_coop_id: UInt64 = 0,
    ):
        self._ensure_editor_ids()  # new entities get their id before the after-blob is captured
        self.invalidate_capture_cache()
        if self._suppress_undo_record:
            return
        if self.pie.mode != PIE_STOPPED:
            # Play-In-Editor edits are thrown away by `pie_stop` (it restores the pre-play world), so
            # they must not enter undo/redo: an entry here would replay a mid-simulation world after Stop.
            return
        if self.agent_bus.time_travel_active:
            # Time travel is read-only: roll the attempted edit back to the checkpoint being shown.
            if len(before_blob) > 0:
                _ = self._restore_world_blob(before_blob)
            elif len(self._time_travel_view_blob) > 0:
                var view = self._time_travel_view_blob.copy()
                _ = self._restore_world_blob(view)
            self.push_toast("Time travel is read-only: exit it to edit", 1, 2.5)
            return
        var after_blob = self._capture_world_blob()
        var sync_tx_opt = self.app.resources.get_ptr[StudioFlmatStyleSyncResource]()
        var ext_snap = (
            _copy_str_u64_dict(sync_tx_opt.value()[unsafe_offset=0].external_mat_reload_epochs)
            if sync_tx_opt
            else Dict[String, UInt64]()
        )
        if coalesce_key != 0 and len(self.undo_stack) > 0 and len(self.redo_stack) == 0:
            var top_i = len(self.undo_stack) - 1
            if (
                (not self.undo_stack[top_i].is_entity_delta)
                and self.undo_stack[top_i].op == op
                and self.undo_stack[top_i].entity_id == primary_id
                and self.undo_stack[top_i].coalesce_key == coalesce_key
                and len(after_blob) > 0
            ):
                self.undo_stack[top_i].after_world_blob = Self._pack_undo_blob(after_blob^)
                if len(before_delta_opt) > 0 and primary_id >= 0 and self.is_alive_id(primary_id):
                    self.undo_stack[top_i].after_delta_blob = self._capture_entity_delta_blob(primary_id)
                self.undo_stack[top_i].next_selected_id = self.selected_entity_id
                self.undo_stack[top_i].next_selected_ids = self.selected_entity_ids.copy()
                self.undo_stack[top_i].next_anchor_id = self.selection_anchor_id
                self.undo_stack[top_i].external_mat_reload_epochs = ext_snap^
                # Preserve initial `before_edlt_v2_op` while advancing `after_edlt_v2_op` & co-op log (`#101`)
                if not self._applying_remote_coop and op == TX_PATCH_ENTITY and primary_id >= 0 and self.is_alive_id(primary_id):
                    var eh_c = self.resolve_entity(primary_id)
                    var ed_c = self.editor_id_of(primary_id)
                    if eh_c.valid() and ed_c != UInt64(0):
                        self.coop_bridge.bind_entity(eh_c, ed_c)
                        var now_ms_c = UInt64(max(1, Int(self.ui_time_sec * Float32(1000.0))))
                        var pre_tr_c = decode_entity_delta_transform(before_delta_opt)
                        var bp = pre_tr_c[1] if pre_tr_c[0] else self.entities[primary_id].translation
                        var br = pre_tr_c[2] if pre_tr_c[0] else self.entities[primary_id].rotation
                        var bs = pre_tr_c[3] if pre_tr_c[0] else self.entities[primary_id].scale
                        _ = self.coop_bridge.stamp_existing_tx_transform_edit(
                            self.app.world, eh_c, bp, br, bs, now_ms_c, self.undo_stack[top_i]
                        )
                if self.undo_stack[top_i].tx_id == self._saved_tx_id:
                    self._saved_tx_id = UInt64(0xFFFFFFFFFFFFFFFF)  # the saved entry now holds newer edits
                self._enforce_undo_budget()  # the replaced after-blob can be larger than the old one
                self.mark_dirty(True)
                return

        if len(before_blob) == 0 or len(after_blob) == 0:
            # Never record an entry that cannot be restored: undo would fail on it forever.
            if len(before_blob) > 0:
                _ = self._restore_world_blob(before_blob)  # refuse the edit: put the scene back
                self.push_toast(label + " refused: the scene could not be snapshotted for undo", 2, 4.0)
            else:
                self.push_toast(label + " cannot be undone: the scene could not be snapshotted", 2, 4.0)
                self.mark_dirty(True)
            return

        var tx = EditorTransaction(op, primary_id, label)
        tx.affected_ids = affected^
        tx.before_world_blob = before_blob^
        tx.after_world_blob = after_blob^
        if len(before_delta_opt) > 0:
            tx.before_delta_blob = before_delta_opt.copy()
            if primary_id >= 0 and self.is_alive_id(primary_id):
                tx.after_delta_blob = self._capture_entity_delta_blob(primary_id)
        tx.prev_selected_id = prev_primary
        tx.next_selected_id = self.selected_entity_id
        tx.prev_selected_ids = prev_ids.copy()
        tx.next_selected_ids = self.selected_entity_ids.copy()
        tx.prev_anchor_id = prev_anchor
        tx.next_anchor_id = self.selection_anchor_id
        tx.coalesce_key = coalesce_key
        tx.external_mat_reload_epochs = ext_snap^
        # Stamp `EDLT` v2 co-op replication op using PRE-EDIT `SCHEMA_FOURCC` payload captured BEFORE `_sync_ecs_and_physics()`
        var now_ms = UInt64(max(1, Int(self.ui_time_sec * Float32(1000.0))))
        var pre_tr = decode_entity_delta_transform(before_delta_opt)
        var b_pos = pre_tr[1] if pre_tr[0] else (self.entities[primary_id].translation if (primary_id >= 0 and primary_id < len(self.entities)) else Vec3())
        var b_rot = pre_tr[2] if pre_tr[0] else (self.entities[primary_id].rotation if (primary_id >= 0 and primary_id < len(self.entities)) else Quat.identity())
        var b_scl = pre_tr[3] if pre_tr[0] else (self.entities[primary_id].scale if (primary_id >= 0 and primary_id < len(self.entities)) else Vec3(1.0, 1.0, 1.0))
        if primary_id >= 0 and primary_id < len(self.entities):
            var eh = self.resolve_entity(primary_id)
            var ed_id = self.editor_id_of(primary_id)
            if ed_id == UInt64(0):
                ed_id = before_entity_coop_id
            if eh.valid() and ed_id != UInt64(0):
                self.coop_bridge.bind_entity(eh, ed_id)
            if op == TX_SPAWN_ENTITY and eh.valid() and self.app.world.is_alive(eh):
                _ = self.coop_bridge.stamp_existing_tx_spawn_edit(self.app.world, eh, now_ms, tx)
            elif op == TX_DESPAWN_ENTITY:
                if eh.valid():
                    _ = self.coop_bridge.stamp_existing_tx_despawn_edit(eh, b_pos, b_rot, b_scl, now_ms, tx)
                elif ed_id != UInt64(0):
                    _ = self.coop_bridge.stamp_existing_tx_despawn_by_coop_id(ed_id, b_pos, b_rot, b_scl, now_ms, tx)
            elif op == TX_REPARENT_ENTITY and eh.valid():
                var new_p_coop = UInt64(0)
                var pid = self.entities[primary_id].parent_id
                if pid >= 0 and self.is_alive_id(pid):
                    new_p_coop = self.editor_id_of(pid)
                _ = self.coop_bridge.stamp_existing_tx_reparent_edit(
                    eh, before_parent_coop_id, new_p_coop, now_ms, tx
                )
            elif op == TX_PATCH_ENTITY and eh.valid() and self.app.world.is_alive(eh):
                _ = self.coop_bridge.stamp_existing_tx_transform_edit(
                    self.app.world,
                    eh,
                    b_pos,
                    b_rot,
                    b_scl,
                    now_ms,
                    tx,
                )
        self._push_undo(tx^)
        self.redo_stack.clear()
        self.mark_dirty(True)

    def _apply_collider_and_rb(
        mut self,
        e: Entity,
        collider_kind: Int,
        collider_half_extents: Vec3,
        mass: Float32,
        restitution: Float32,
        friction: Float32,
        lin_vel: Vec3,
        ang_vel: Vec3,
        update_trigger: Bool = False,
        is_trigger: Bool = False,
    ):
        ecs_apply_collider_and_rb(
            self.app.world, e, collider_kind, collider_half_extents, mass, restitution, friction, lin_vel, ang_vel, update_trigger, is_trigger
        )

    def default_cube_mesh_id(mut self) -> Int:
        """The renderer id of the unit cube used for spawned boxes, registered on first use.
        Mesh 0 is the reference grid once the showcase meshes are uploaded, so boxes must not
        default to it (a "Cube" used to render as a flat 36 m grid, or as nothing on Tier 0)."""
        if self.gpu_materials.cube_mesh_id >= 0:
            return self.gpu_materials.cube_mesh_id
        var rend_opt = self.app.resources.get_ptr_mut[ScalableRenderer]()
        if not rend_opt:
            return 0
        ref renderer = rend_opt.value()[unsafe_offset=0]
        # Spawned boxes always carry a MaterialOverride, so the mesh's own material is only a
        # fallback: reuse material 0 when there is one, never allocate another slot.
        var mat_id = 0 if len(renderer.materials) > 0 else -1  # -1: renderer default material
        var mid = renderer.register_mesh(build_studio_unit_cube_mesh(), mat_id, build_lods=False)
        if mid < 0:
            return 0
        self.gpu_materials.cube_mesh_id = mid
        return mid

    def model_root(self, entity_id: Int) -> Int:
        var slot = entity_id
        # An explicit owner survives a drag into another model's hierarchy. Older scenes
        # only have parent links. Bound that fallback walk when reading a malformed scene.
        for _ in range(len(self.app.world.entities) + 1):
            if not self.is_alive_id(slot):
                break
            var marker = self.app.world.get_ptr[StudioModelSource](self.resolve_entity(slot))
            if marker:
                if marker.value()[].source.byte_length() > 0:
                    return slot
                var key = marker.value()[].owner_editor_id
                if key != 0:
                    var owner = self.slot_for_editor_id(key)
                    if self.is_alive_id(owner):
                        var saved = self.app.world.get_ptr[StudioModelSource](self.resolve_entity(owner))
                        if saved and saved.value()[].source.byte_length() > 0:
                            return owner
                    return -1
            slot = self.parent_of(slot)
        return -1

    def _spawn_model_node(mut self, name: String, lt: LocalTransform) -> Int:
        var e = self.app.world.spawn_empty()
        var gt = GlobalTransform.from_local(lt)
        _ = self.app.world.insert[LocalTransform](e, lt)
        _ = self.app.world.insert[GlobalTransform](e, gt.copy())
        _ = self.app.world.insert[PrevGlobalTransform](e, PrevGlobalTransform(gt^))
        _ = self.app.world.insert[StudioEntityMetaComponent](e, StudioEntityMetaComponent(name=name, collider_kind=COLLIDER_NONE))
        return Int(e.index)

    def apply_model_source(
        mut self, model: NativeModel, source: String, resolution: Int, source_path: String,
        target: Int, position: Vec3, name: String, record_undo: Bool = True,
    ) raises -> Int:
        """Apply validated geometry as one editor transaction for both the viewport and MCP."""
        var before = self._capture_world_blob()
        if len(before) == 0:
            raise Error("could not snapshot the scene")
        var prev_ids = self.selected_entity_ids.copy()
        var prev_primary = self.selected_entity_id
        var prev_anchor = self.selection_anchor_id
        var root = target
        if root < 0:
            root = self._spawn_model_node(name,
                                            LocalTransform(position, Quat.identity(), Vec3(1, 1, 1)))
        var entity = self.resolve_entity(root)
        _ = self.app.world.insert[StudioModelSource](entity, StudioModelSource(source.copy(), resolution, "", "", 0, source_path.copy(), 0, ""))
        try:
            self._install_model_nodes(root, model)
        except e:
            _ = self._restore_world_blob(before)
            raise Error(String(e))
        self._ensure_editor_ids()
        self._sync_ecs_and_physics()
        if target < 0:
            self.select_entity(root)
        if record_undo:
            var aff = self._subtree_slots(root)
            self._record_world_tx(TX_SPAWN_ENTITY if target < 0 else TX_PATCH_ENTITY, root, aff^,
                                    before^, prev_ids, prev_primary, prev_anchor, "Apply Model Recipe")
        self.invalidate_capture_cache()
        return root

    def validate_agent_model_update(self, root: Int, candidate: NativeModel) raises:
        # A source revision cannot detect a viewport-only transform override.
        var stamps = Dict[String, UInt64]()
        for n in candidate.nodes:
            var stamp = BlobWriter()
            LocalTransform(n.translation, n.rotation, n.scale).write_bin(stamp)
            stamps[n.name] = fnv64(stamp.data)
        var primary = Dict[String, UInt64]()
        for slot in self.entity_ids():
            var marker = self.app.world.get_ptr[StudioModelSource](self.resolve_entity(slot))
            if marker and marker.value()[].key and self.model_root(slot) == root:
                ref key = marker.value()[].key
                var id = self.editor_id_of(slot)
                primary[key] = min(primary.get(key, id), id)
        for slot in self.entity_ids():
            var entity = self.resolve_entity(slot)
            var marker = self.app.world.get_ptr[StudioModelSource](entity)
            if not marker or not marker.value()[].key or self.model_root(slot) != root:
                continue
            ref stored = marker.value()[]
            if stored.key in stamps and primary[stored.key] != self.editor_id_of(slot):
                continue
            if stamps.get(stored.key, UInt64(0)) == stored.authored_transform:
                continue
            var live = self.app.world.get_ptr[LocalTransform](entity)
            var stamp = BlobWriter()
            if live:
                live.value()[].write_bin(stamp)
            if not live or fnv64(stamp.data) != stored.authored_transform:
                raise Error("scene transform override conflicts with source edit: " + stored.key)
            if stored.key not in stamps:
                var meta = self.app.world.get_ptr[StudioEntityMetaComponent](entity)
                if meta and meta.value()[].name != stored.authored_label:
                    raise Error("removed placement has a scene label override: " + stored.key)

    def _bind_model_mesh(mut self, e: Entity, mesh_id: Int, material_id: Int):
        if mesh_id < 0:
            _ = self.app.world.remove[MeshRendererComponent](e)
            return
        var mesh = self.app.world.get_ptr_mut[MeshRendererComponent](e)
        if mesh:
            mesh.value()[].mesh_id = mesh_id
            mesh.value()[].material_id = material_id
        else:
            _ = self.app.world.insert[MeshRendererComponent](e, MeshRendererComponent(mesh_id, material_id, True, True))

    def _install_model_nodes(mut self, root: Int, model: NativeModel) raises:
        # Match by placement keys. The display name, Studio ID and unrelated entity components
        # belong to the artist. Only a changed authored transform/parent replaces their edit.
        var old = Dict[String, Int]()
        var linked_copies = List[Int]()
        self._ensure_editor_ids()
        var owner_id = self.editor_id_of(root)
        for id in self.entity_ids():
            var marker = self.app.world.get_ptr[StudioModelSource](self.resolve_entity(id))
            if marker and marker.value()[].key.byte_length() > 0 and self.model_root(id) == root:
                var key = marker.value()[].key.copy()
                var earlier = old.get(key, -1)
                if earlier < 0:
                    old[key] = id
                elif self.editor_id_of(earlier) <= self.editor_id_of(id):
                    linked_copies.append(id)
                else:
                    linked_copies.append(earlier)
                    old[key] = id
        var bindings = Dict[String, Tuple[Int, Int]]()
        var parents = List[Int]()
        var slots = List[Int]()
        var change_parent = List[Bool]()
        var meshes = List[Int]()
        var materials = List[Int]()
        for _ in range(len(model.nodes)):
            parents.append(-1)
        for ni in range(len(model.nodes)):
            for ci in model.nodes[ni].children:
                parents[ci] = ni
        var ren = self.app.resources.get_ptr_mut[ScalableRenderer]()
        if not ren:
            raise Error("Studio has no renderer to register model geometry")
        for mi in range(len(model.meshes)):
            ref renderer = ren.value()[]
            var fingerprint = model_part_fingerprint(model, mi)
            var cached = renderer.authored_model_parts.get(fingerprint)
            var mat_id: Int
            var mesh_id: Int
            if cached:
                mesh_id = cached.value()[0]
                mat_id = cached.value()[1]
            else:
                var mat = renderer.build_native_mesh_material(model.meshes[mi], model)
                mat_id = renderer.register_material(mat)
                mesh_id = renderer.register_mesh(model.meshes[mi], mat_id)
                if mesh_id < 0 or mat_id < 0:
                    raise Error("Studio could not register model geometry")
                renderer.authored_model_parts[fingerprint] = (mesh_id, mat_id)
            meshes.append(mesh_id)
            materials.append(mat_id)
        for ni in range(len(model.nodes)):
            ref node = model.nodes[ni]
            var lt = LocalTransform(node.translation, node.rotation, node.scale)
            var stamp = BlobWriter()
            lt.write_bin(stamp)
            var authored = fnv64(stamp.data)
            var par = parents[ni]
            var parent_key = model.nodes[par].name.copy() if par >= 0 else String("")
            var existing = old.pop(node.name, -1)
            var label = node.display_name.copy() if node.display_name.byte_length() > 0 else node.name.copy()
            var slot = existing if existing >= 0 else self._spawn_model_node(label, lt)
            var e = self.resolve_entity(slot)
            var marker = self.app.world.get_ptr[StudioModelSource](e)
            var reparent = not marker or marker.value()[].parent_key != parent_key
            var update_transform = not marker or marker.value()[].authored_transform != authored or reparent
            if marker and marker.value()[].authored_label != label:
                var meta = self.app.world.get_ptr_mut[StudioEntityMetaComponent](e)
                if meta and meta.value()[].name == marker.value()[].authored_label:
                    meta.value()[].name = label.copy()
            if reparent and self.parent_of(slot) >= 0:
                _ = clear_parent(self.app.world, e)
            if update_transform:
                _ = self.app.world.insert[LocalTransform](e, lt)
            _ = self.app.world.insert[StudioModelSource](e, StudioModelSource("", 0, node.name.copy(), parent_key^, authored, "", owner_id, label^))
            var mesh_id = meshes[node.mesh] if node.mesh >= 0 else -1
            var mat_id = materials[node.mesh] if node.mesh >= 0 else -1
            self._bind_model_mesh(e, mesh_id, mat_id)
            if len(linked_copies) > 0:
                bindings[node.name] = (mesh_id, mat_id)
            slots.append(slot)
            change_parent.append(reparent)
        for ni in range(len(model.nodes)):
            if change_parent[ni]:
                var parent = slots[parents[ni]] if parents[ni] >= 0 else root
                if not set_parent(self.app.world, self.resolve_entity(slots[ni]), self.resolve_entity(parent)):
                    raise Error("Could not parent model placement " + model.nodes[ni].name)
        # Duplicating an individual placement makes another use of its authored geometry.
        # Keep the artist's independent name, parent and transform when refreshing that copy.
        for id in linked_copies:
            var e = self.resolve_entity(id)
            var marker = self.app.world.get_ptr[StudioModelSource](e)
            var binding = bindings.get(marker.value()[].key)
            if binding:
                self._bind_model_mesh(e, binding.value()[0], binding.value()[1])
            else:
                _ = self._despawn_entity_raw(id)
        for stale in old.values():
            _ = self._despawn_entity_raw(stale)
        self._prune_selection()
        self.bump_scene_version()

    def _rebake_saved_models(mut self) raises:
        var ids = self.entity_ids()
        for id in ids:
            var src = self.app.world.get_ptr[StudioModelSource](self.resolve_entity(id))
            if src and src.value()[].source.byte_length() > 0:
                var result = evaluate_model_source(src.value()[].source, src.value()[].resolution, 40)
                self._install_model_nodes(id, result.model)

    def spawn_entity(
        mut self,
        name: String,
        position: Vec3 = Vec3(),
        rotation: Quat = Quat(0.0, 0.0, 0.0, 1.0),
        scale: Vec3 = Vec3(1.0, 1.0, 1.0),
        collider_kind: Int = COLLIDER_BOX,
        collider_half_extents: Vec3 = Vec3(0.5, 0.5, 0.5),
        mass: Float32 = 0.0,
        base_color: Vec3 = Vec3(0.82, 0.84, 0.88),
        roughness: Float32 = 0.38,
        metallic: Float32 = 0.10,
        mesh_id: Int = STUDIO_MESH_DEFAULT_CUBE,
        parent_id: Int = -1,
        record_undo: Bool = True,
    ) -> Int:
        var resolved_mesh = self.default_cube_mesh_id() if mesh_id == STUDIO_MESH_DEFAULT_CUBE else mesh_id
        var before_blob = self._capture_world_blob() if record_undo else List[UInt8]()
        var prev_ids = self.selected_entity_ids.copy()
        var prev_primary = self.selected_entity_id
        var prev_anchor = self.selection_anchor_id

        var e = self.app.world.spawn_empty()
        self.bump_scene_version()
        var eid = Int(e.index)
        var safe_pos = Vec3(
            position.x if isfinite(position.x) else Float32(0.0),
            position.y if isfinite(position.y) else Float32(0.0),
            position.z if isfinite(position.z) else Float32(0.0),
        )
        var q = Quat.identity()
        if isfinite(rotation.x) and isfinite(rotation.y) and isfinite(rotation.z) and isfinite(rotation.w):
            var qn = rotation.normalized()
            if isfinite(qn.x) and isfinite(qn.y) and isfinite(qn.z) and isfinite(qn.w):
                q = qn
        var safe_scl = Vec3(
            scale.x if isfinite(scale.x) else Float32(1.0),
            scale.y if isfinite(scale.y) else Float32(1.0),
            scale.z if isfinite(scale.z) else Float32(1.0),
        )
        var lt = LocalTransform(safe_pos, q, safe_scl)
        var gt = GlobalTransform.from_local(lt)
        _ = self.app.world.insert[LocalTransform](e, lt)
        _ = self.app.world.insert[GlobalTransform](e, gt.copy())
        _ = self.app.world.insert[PrevGlobalTransform](e, PrevGlobalTransform(gt^))
        _ = self.app.world.insert[MeshRendererComponent](e, MeshRendererComponent(resolved_mesh, -1, True, True))
        var safe_r = roughness if isfinite(roughness) else Float32(0.38)
        var safe_m = metallic if isfinite(metallic) else Float32(0.10)
        var clamp_r = max(Float32(0.04), min(Float32(1.0), safe_r))
        var clamp_m = max(Float32(0.0), min(Float32(1.0), safe_m))
        var safe_col = Vec3(
            base_color.x if isfinite(base_color.x) else Float32(0.82),
            base_color.y if isfinite(base_color.y) else Float32(0.84),
            base_color.z if isfinite(base_color.z) else Float32(0.88),
        )
        _ = self.app.world.insert[MaterialOverrideComponent](
            e, MaterialOverrideComponent(-1, safe_col, clamp_r, clamp_m, Vec3(), True)
        )
        _ = self.app.world.insert[StudioEntityMetaComponent](
            e,
            StudioEntityMetaComponent(
                name=name,
                collider_kind=collider_kind,
                collider_half_extents=collider_half_extents,
            ),
        )
        _ = self.app.world.insert[StudioStyleComponent](e, StudioStyleComponent())
        self._apply_collider_and_rb(
            e, collider_kind, collider_half_extents, mass, Float32(0.32), Float32(0.55), Vec3(), Vec3()
        )

        if parent_id >= 0:
            var pe = self.resolve_entity(parent_id)
            if pe.valid():
                _ = set_parent(self.app.world, e, pe)

        self.select_entity(eid)
        self._sync_ecs_and_physics()

        if record_undo:
            var aff = List[Int]()
            aff.append(eid)
            self._record_world_tx(
                TX_SPAWN_ENTITY, eid, aff^, before_blob^, prev_ids, prev_primary, prev_anchor, "Spawn " + name
            )
        return eid

    def _subtree_slots(self, root_id: Int) -> List[Int]:
        """`root_id` and all its live descendants, parents before children."""
        var out = List[Int]()
        if not self.is_alive_id(root_id):
            return out^
        out.append(root_id)
        var k = 0
        while k < len(out) and len(out) <= len(self.app.world.entities):
            var ch = self.children_of(out[k])
            for ci in range(len(ch)):
                if self.is_alive_id(ch[ci]) and ch[ci] not in out:
                    out.append(ch[ci])
            k += 1
        return out^

    def _subtree_roots(self, ids: List[Int]) -> List[Int]:
        """The entries of `ids` none of whose ancestors are also in `ids` (each duplicates its own subtree,
        so a selected child of a selected parent is copied once, with its parent)."""
        var out = List[Int]()
        for i in range(len(ids)):
            var id = ids[i]
            if not self.is_alive_id(id) or id in out:
                continue
            var covered = False
            var p = self.parent_of(id)
            var guard = 0
            while p >= 0 and guard <= len(self.app.world.entities):
                if p in ids:
                    covered = True
                    break
                p = self.parent_of(p)
                guard += 1
            if not covered:
                out.append(id)
        return out^

    def _duplicate_entity_raw(mut self, src_id: Int) -> Int:
        """Duplicates `src_id` and its whole subtree with every registered component (the registry's
        binary codecs, so new component types need no change here) plus unknown components. Parent
        links and entity references inside the subtree point at the copies; runtime handles (physics
        bodies, trigger ids, BVH slots, playing sounds, editor ids) are reset. Returns the copy's slot."""
        var slots = self._subtree_slots(src_id)
        if len(slots) == 0:
            return -1
        var srcs = List[Entity](capacity=len(slots))
        for i in range(len(slots)):
            srcs.append(self.resolve_entity(slots[i]))
        var copies = duplicate_entities(self.app.world, self.registry, srcs)
        if len(copies) != len(srcs):
            self.push_toast("Duplicate failed: a component could not be copied", 2, 3.5)
            return -1
        for k in range(len(copies)):
            var ce = copies[k]
            _ = self.app.world.remove[StudioEditorIdComponent](ce)  # a fresh id below, never the source's
            var meta_opt = self.app.world.get_ptr_mut[StudioEntityMetaComponent](ce)
            if meta_opt:
                meta_opt.value()[unsafe_offset=0].bvh_slot = -1
                if k == 0:
                    meta_opt.value()[unsafe_offset=0].name = meta_opt.value()[unsafe_offset=0].name + "_Copy"
            var col_opt = self.app.world.get_ptr_mut[ColliderComponent](ce)
            if col_opt:
                col_opt.value()[unsafe_offset=0].trigger_id = -1
            var rb_opt = self.app.world.get_ptr_mut[RigidBodyComponent](ce)
            if rb_opt:
                rb_opt.value()[unsafe_offset=0].body_id = -1
            var ae_opt = self.app.world.get_ptr_mut[AudioEmitterComponent](ce)
            if ae_opt:
                ae_opt.value()[unsafe_offset=0].handle = SoundHandle()
        var root = copies[0]
        var lt_opt = self.app.world.get_ptr_mut[LocalTransform](root)
        if lt_opt:
            lt_opt.value()[unsafe_offset=0].translation = (
                lt_opt.value()[unsafe_offset=0].translation + Vec3(Float32(0.5), Float32(0.0), Float32(0.0))
            )
        else:
            var lt = LocalTransform()
            lt.translation = Vec3(Float32(0.5), Float32(0.0), Float32(0.0))
            _ = self.app.world.insert[LocalTransform](root, lt)
        self._ensure_editor_ids()
        var new_owners = Dict[UInt64, UInt64]()
        for k in range(len(copies)):
            var saved = self.app.world.get_ptr[StudioModelSource](copies[k])
            if saved and saved.value()[].source.byte_length() > 0:
                new_owners[self.editor_id_of(slots[k])] = self.editor_id_of(Int(copies[k].index))
        for k in range(len(copies)):
            var saved = self.app.world.get_ptr_mut[StudioModelSource](copies[k])
            if saved and saved.value()[].owner_editor_id != 0:
                var owner = new_owners.get(saved.value()[].owner_editor_id)
                if owner:
                    saved.value()[].owner_editor_id = owner.value()
        return Int(root.index)

    def duplicate_entity(mut self, entity_id: Int, record_undo: Bool = True) -> Int:
        """Duplicates an existing live entity as a single Undo/Redo transaction."""
        if not self.is_alive_id(entity_id):
            return -1
        var before_blob = self._capture_world_blob() if record_undo else List[UInt8]()
        var prev_ids = self.selected_entity_ids.copy()
        var prev_primary = self.selected_entity_id
        var prev_anchor = self.selection_anchor_id

        var new_id = self._duplicate_entity_raw(entity_id)
        if new_id < 0:
            return -1
        self.select_entity(new_id)
        self._sync_ecs_and_physics()

        if record_undo:
            var aff = List[Int]()
            aff.append(new_id)
            var nm = self.entities[new_id].name if new_id < len(self.entities) else "Entity"
            self._record_world_tx(
                TX_SPAWN_ENTITY, new_id, aff^, before_blob^, prev_ids, prev_primary, prev_anchor, "Duplicate " + nm
            )
        return new_id

    def duplicate_selected(mut self, record_undo: Bool = True) -> List[Int]:
        """Duplicates all currently selected entities in a single atomic transaction."""
        self._normalize_selection_from_primary()
        if self._time_travel_blocks_edit():
            return List[Int]()
        var srcs = self._subtree_roots(self.selected_entity_ids)
        var created = List[Int]()
        if len(srcs) == 0:
            return created^

        var before_blob = self._capture_world_blob() if record_undo else List[UInt8]()
        var prev_ids = self.selected_entity_ids.copy()
        var prev_primary = self.selected_entity_id
        var prev_anchor = self.selection_anchor_id

        for i in range(len(srcs)):
            var nid = self._duplicate_entity_raw(srcs[i])
            if nid >= 0:
                created.append(nid)

        if len(created) == 0:
            return created^

        self.selected_entity_ids = created.copy()
        self.selected_entity_id = created[len(created) - 1]
        self.selection_anchor_id = created[0]
        self._sync_ecs_and_physics()

        if record_undo:
            var aff = created.copy()
            self._record_world_tx(
                TX_BATCH_EDIT,
                self.selected_entity_id,
                aff^,
                before_blob^,
                prev_ids,
                prev_primary,
                prev_anchor,
                "Duplicate " + String(len(created)) + " Entities",
            )
        return created^

    def _despawn_entity_raw(mut self, entity_id: Int) -> Bool:
        var e = self.resolve_entity(entity_id)
        if not e.valid():
            return False
        # Detach live children and parent BEFORE World.despawn(e) so no dangling Children/Parent links remain.
        # Children move up to the deleted entity's parent and keep their world transform (they used to
        # snap to their parent-relative LocalTransform interpreted as world space).
        var grand_parent = self.parent_of(entity_id)
        var ch = self.children_of(entity_id)
        for ci in range(len(ch)):
            var ce = self.resolve_entity(ch[ci])
            if ce.valid():
                if not self._reparent_entity_raw(ch[ci], grand_parent, True):
                    _ = clear_parent(self.app.world, ce)
        _ = clear_parent(self.app.world, e)
        _ = self.app.world.despawn(e)
        self.bump_scene_version()
        self.gpu_materials.invalidate_entity(entity_id)
        return True

    def despawn_entity(mut self, entity_id: Int, record_undo: Bool = True) -> Bool:
        if not self.is_alive_id(entity_id):
            return False
        var before_blob = self._capture_world_blob() if record_undo else List[UInt8]()
        var before_delta = self._capture_entity_delta_blob(entity_id) if record_undo else List[UInt8]()
        var before_coop_id = self.editor_id_of(entity_id)
        var prev_ids = self.selected_entity_ids.copy()
        var prev_primary = self.selected_entity_id
        var prev_anchor = self.selection_anchor_id
        var nm = self.entities[entity_id].name if entity_id < len(self.entities) else "Entity"

        if not self._despawn_entity_raw(entity_id):
            return False

        self._prune_selection()
        if self.selected_entity_id < 0:
            for i in range(len(self.app.world.entities)):
                if self.app.world.entities[i].alive:
                    self.select_entity(i)
                    break

        self._sync_ecs_and_physics()
        if record_undo:
            var aff = List[Int]()
            aff.append(entity_id)
            self._record_world_tx(
                TX_DESPAWN_ENTITY,
                entity_id,
                aff^,
                before_blob^,
                prev_ids,
                prev_primary,
                prev_anchor,
                "Despawn " + nm,
                before_delta_opt=before_delta,
                before_entity_coop_id=before_coop_id,
            )
        return True

    def despawn_selected(mut self, record_undo: Bool = True) -> Int:
        self._normalize_selection_from_primary()
        var targets = List[Int]()
        for i in range(len(self.selected_entity_ids)):
            if self.is_alive_id(self.selected_entity_ids[i]):
                targets.append(self.selected_entity_ids[i])
        if len(targets) == 0:
            return 0

        var before_blob = self._capture_world_blob() if record_undo else List[UInt8]()
        var prev_ids = self.selected_entity_ids.copy()
        var prev_primary = self.selected_entity_id
        var prev_anchor = self.selection_anchor_id

        var count = 0
        for i in range(len(targets)):
            if self._despawn_entity_raw(targets[i]):
                count += 1

        self.clear_selection()
        self._sync_ecs_and_physics()
        if record_undo and count > 0:
            self._record_world_tx(
                TX_BATCH_EDIT,
                targets[0],
                targets^,
                before_blob^,
                prev_ids,
                prev_primary,
                prev_anchor,
                "Delete " + String(count) + " Entities",
            )
        return count

    def _is_ancestor(self, candidate_anc_id: Int, node_id: Int) -> Bool:
        var cur = node_id
        var hops = 0
        while cur >= 0 and hops < 64:
            if cur == candidate_anc_id:
                return True
            cur = self.parent_of(cur)
            hops += 1
        return False

    def _reparent_entity_raw(
        mut self,
        child_id: Int,
        new_parent_id: Int,
        preserve_world_transform: Bool,
    ) -> Bool:
        var child_e = self.resolve_entity(child_id)
        if not child_e.valid() or child_id == new_parent_id:
            return False
        if new_parent_id >= 0:
            if not self.is_alive_id(new_parent_id):
                return False
            if self._is_ancestor(child_id, new_parent_id):
                return False

        var pre_w_pos = Vec3()
        var pre_w_rot = Quat()
        var pre_w_scl = Vec3(1.0, 1.0, 1.0)
        if preserve_world_transform:
            var gt_opt = self.app.world.get_ptr[GlobalTransform](child_e)
            if gt_opt:
                ref gt = gt_opt.value()[unsafe_offset=0]
                pre_w_pos = gt.translation
                pre_w_rot = gt.rotation
                pre_w_scl = gt.scale
            else:
                var lt_opt = self.app.world.get_ptr[LocalTransform](child_e)
                if lt_opt:
                    ref lt = lt_opt.value()[unsafe_offset=0]
                    pre_w_pos = lt.translation
                    pre_w_rot = lt.rotation
                    pre_w_scl = lt.scale

        var ok: Bool
        if new_parent_id < 0:
            var had_parent = self.parent_of(child_id) >= 0
            ok = clear_parent(self.app.world, child_e) if had_parent else True
        else:
            var parent_e = self.resolve_entity(new_parent_id)
            ok = set_parent(self.app.world, child_e, parent_e)
        self.bump_scene_version()
        if not ok:
            return False

        if preserve_world_transform:
            var new_lt: LocalTransform
            if new_parent_id < 0:
                new_lt = LocalTransform(pre_w_pos, pre_w_rot.normalized(), pre_w_scl)
            else:
                var parent_e = self.resolve_entity(new_parent_id)
                var pgt_opt = self.app.world.get_ptr[GlobalTransform](parent_e)
                if pgt_opt:
                    ref pgt = pgt_opt.value()[unsafe_offset=0]
                    var inv_q = pgt.rotation.conjugate()
                    var rel_p = inv_q.rotate(pre_w_pos - pgt.translation)
                    var sx = pgt.scale.x if abs(pgt.scale.x) > Float32(1.0e-6) else Float32(1.0)
                    var sy = pgt.scale.y if abs(pgt.scale.y) > Float32(1.0e-6) else Float32(1.0)
                    var sz = pgt.scale.z if abs(pgt.scale.z) > Float32(1.0e-6) else Float32(1.0)
                    new_lt = LocalTransform(
                        Vec3(rel_p.x / sx, rel_p.y / sy, rel_p.z / sz),
                        (inv_q * pre_w_rot).normalized(),
                        Vec3(pre_w_scl.x / sx, pre_w_scl.y / sy, pre_w_scl.z / sz),
                    )
                else:
                    new_lt = LocalTransform(pre_w_pos, pre_w_rot.normalized(), pre_w_scl)
            _ = self.app.world.insert[LocalTransform](child_e, new_lt)
        return True

    def reparent_entity(
        mut self,
        child_id: Int,
        new_parent_id: Int,
        preserve_world_transform: Bool = False,
        record_undo: Bool = True,
    ) -> Bool:
        if not self.is_alive_id(child_id) or child_id == new_parent_id:
            return False
        if new_parent_id >= 0:
            if not self.is_alive_id(new_parent_id) or self._is_ancestor(child_id, new_parent_id):
                return False
        if self.parent_of(child_id) == new_parent_id:
            return True

        var before_blob = self._capture_world_blob() if record_undo else List[UInt8]()
        var prev_pid = self.parent_of(child_id)
        var prev_parent_coop = self.editor_id_of(prev_pid) if (prev_pid >= 0 and self.is_alive_id(prev_pid)) else UInt64(0)
        var prev_ids = self.selected_entity_ids.copy()
        var prev_primary = self.selected_entity_id
        var prev_anchor = self.selection_anchor_id

        if not self._reparent_entity_raw(child_id, new_parent_id, preserve_world_transform):
            return False

        self._sync_ecs_and_physics()
        if record_undo:
            var aff = List[Int]()
            aff.append(child_id)
            if new_parent_id >= 0:
                aff.append(new_parent_id)
            self._record_world_tx(
                TX_REPARENT_ENTITY,
                child_id,
                aff^,
                before_blob^,
                prev_ids,
                prev_primary,
                prev_anchor,
                "Reparent #" + String(child_id),
                before_parent_coop_id=prev_parent_coop,
            )
        return True

    def reparent_selected_to(
        mut self,
        target_parent_id: Int,
        preserve_world_transform: Bool = False,
        record_undo: Bool = True,
    ) -> Int:
        self._normalize_selection_from_primary()
        if target_parent_id >= 0 and not self.is_alive_id(target_parent_id):
            return 0

        var eligible = List[Int]()
        for i in range(len(self.selected_entity_ids)):
            var eid = self.selected_entity_ids[i]
            if not self.is_alive_id(eid) or eid == target_parent_id:
                continue
            if self.parent_of(eid) == target_parent_id:
                continue
            if target_parent_id >= 0 and self._is_ancestor(eid, target_parent_id):
                continue
            eligible.append(eid)

        if len(eligible) == 0:
            return 0

        var before_blob = self._capture_world_blob() if record_undo else List[UInt8]()
        var prev_ids = self.selected_entity_ids.copy()
        var prev_primary = self.selected_entity_id
        var prev_anchor = self.selection_anchor_id
        var before_par_eid = self.parent_of(eligible[0])
        var before_par_coop = self.editor_id_of(before_par_eid) if before_par_eid >= 0 else UInt64(0)

        var moved = 0
        for i in range(len(eligible)):
            if self._reparent_entity_raw(eligible[i], target_parent_id, preserve_world_transform):
                moved += 1

        if moved > 0:
            self._sync_ecs_and_physics()
            if record_undo:
                self._record_world_tx(
                    TX_REPARENT_ENTITY,
                    eligible[0],
                    eligible^,
                    before_blob^,
                    prev_ids,
                    prev_primary,
                    prev_anchor,
                    "Reparent Selected (" + String(moved) + ")",
                    before_parent_coop_id=before_par_coop,
                )
        return moved

    def _apply_view_to_world(
        mut self,
        entity_id: Int,
        updated: StudioEntityView,
        skip_collider_rb: Bool = False,
    ) -> Bool:
        var e = self.resolve_entity(entity_id)
        if not e.valid():
            return False
        self.bump_scene_version()
        var cur_par = self.parent_of(entity_id)
        var target_pe = self.resolve_entity(updated.parent_id) if updated.parent_id >= 0 else Entity()
        var has_prev = entity_id >= 0 and entity_id < len(self.entities)
        var prev_v = self.entities[entity_id].copy() if has_prev else StudioEntityView()
        return ecs_apply_view_to_world(
            self.app.world, e, cur_par, target_pe, updated, prev_v, has_prev, skip_collider_rb
        )

    def commit_node_edit(
        mut self,
        entity_id: Int,
        var updated_view: StudioEntityView,
        label: String = "Edit Entity",
        coalesce_key: UInt64 = 0,
    ) -> Bool:
        if not self.is_alive_id(entity_id):
            return False

        var prev_ids = self.selected_entity_ids.copy()
        var prev_primary = self.selected_entity_id
        var prev_anchor = self.selection_anchor_id

        if self._can_use_entity_delta(entity_id, updated_view):
            var can_coalesce_delta = (
                coalesce_key != 0
                and len(self.undo_stack) > 0
                and len(self.redo_stack) == 0
                and self.undo_stack[len(self.undo_stack) - 1].is_entity_delta
                and self.undo_stack[len(self.undo_stack) - 1].op == TX_PATCH_ENTITY
                and self.undo_stack[len(self.undo_stack) - 1].entity_id == entity_id
                and self.undo_stack[len(self.undo_stack) - 1].coalesce_key == coalesce_key
            )
            var before_pos = self.entities[entity_id].translation
            var before_rot = self.entities[entity_id].rotation
            var before_scale = self.entities[entity_id].scale
            var before_name = self.entities[entity_id].name
            var after_name = updated_view.name
            var before_col = self.entities[entity_id].base_color
            var before_rough = self.entities[entity_id].roughness
            var before_metal = self.entities[entity_id].metallic
            var before_emiss = self.entities[entity_id].emissive
            var before_opac = self.entities[entity_id].opacity
            var mat_changed = (
                updated_view.base_color.x != before_col.x
                or updated_view.base_color.y != before_col.y
                or updated_view.base_color.z != before_col.z
                or updated_view.roughness != before_rough
                or updated_view.metallic != before_metal
                or updated_view.emissive.x != before_emiss.x
                or updated_view.emissive.y != before_emiss.y
                or updated_view.emissive.z != before_emiss.z
                or updated_view.opacity != before_opac
            )
            var transform_changed = (
                updated_view.translation.x != before_pos.x
                or updated_view.translation.y != before_pos.y
                or updated_view.translation.z != before_pos.z
                or updated_view.rotation.x != before_rot.x
                or updated_view.rotation.y != before_rot.y
                or updated_view.rotation.z != before_rot.z
                or updated_view.rotation.w != before_rot.w
                or updated_view.scale.x != before_scale.x
                or updated_view.scale.y != before_scale.y
                or updated_view.scale.z != before_scale.z
            )
            var name_changed = after_name != before_name
            var before_delta = List[UInt8]() if can_coalesce_delta else self._capture_entity_delta_blob(entity_id)
            if not self._apply_view_to_world(entity_id, updated_view, skip_collider_rb=True):
                return False
            self._sync_ecs_and_physics_entity(entity_id)
            self._record_entity_delta_tx(
                TX_PATCH_ENTITY,
                entity_id,
                before_delta^,
                prev_ids,
                prev_primary,
                prev_anchor,
                label,
                coalesce_key=coalesce_key,
                stamp_coop_transform=False,
            )
            var eh = self.resolve_entity(entity_id)
            if (
                not self._applying_remote_coop
                and not self._suppress_undo_record
                and self.pie.mode == PIE_STOPPED
                and eh.valid()
                and len(self.undo_stack) > 0
            ):
                var ed_id = self.editor_id_of(entity_id)
                if ed_id != UInt64(0):
                    self.coop_bridge.bind_entity(eh, ed_id)
                var now_ms = UInt64(max(1, Int(self.ui_time_sec * Float32(1000.0))))
                var last_i = len(self.undo_stack) - 1
                # Stamp ALL changed channels independently (never `if/elif/else` dropping simultaneous edits, `#101`)!
                if name_changed:
                    _ = self.coop_bridge.stamp_existing_tx_meta_edit(
                        eh, before_name, after_name, now_ms, self.undo_stack[last_i]
                    )
                if mat_changed:
                    _ = self.coop_bridge.stamp_existing_tx_material_edit(
                        self.app.world,
                        eh,
                        before_col,
                        before_rough,
                        before_metal,
                        before_emiss,
                        before_opac,
                        now_ms,
                        self.undo_stack[last_i],
                    )
                if transform_changed or (not name_changed and not mat_changed):
                    _ = self.coop_bridge.stamp_existing_tx_transform_edit(
                        self.app.world, eh, before_pos, before_rot, before_scale, now_ms, self.undo_stack[last_i]
                    )
            return True

        var can_coalesce = (
            coalesce_key != 0
            and len(self.undo_stack) > 0
            and len(self.redo_stack) == 0
            and (not self.undo_stack[len(self.undo_stack) - 1].is_entity_delta)
            and self.undo_stack[len(self.undo_stack) - 1].op == TX_PATCH_ENTITY
            and self.undo_stack[len(self.undo_stack) - 1].entity_id == entity_id
            and self.undo_stack[len(self.undo_stack) - 1].coalesce_key == coalesce_key
        )
        var before_blob = List[UInt8]() if can_coalesce else self._capture_world_blob()
        var before_delta = List[UInt8]() if can_coalesce else self._capture_entity_delta_blob(entity_id)

        if not self._apply_view_to_world(entity_id, updated_view):
            return False

        self._sync_ecs_and_physics()
        var aff = List[Int]()
        aff.append(entity_id)
        self._record_world_tx(
            TX_PATCH_ENTITY,
            entity_id,
            aff^,
            before_blob^,
            prev_ids,
            prev_primary,
            prev_anchor,
            label,
            coalesce_key=coalesce_key,
            before_delta_opt=before_delta,
        )
        self._broadcast_entity_components_coop(entity_id, label)
        return True

    def commit_ecs_edit(
        mut self,
        entity_id: Int,
        label: String,
        var before_blob: List[UInt8],
        coalesce_key: UInt64 = 0,
    ) -> Bool:
        """Commits direct ECS component edits on `entity_id` with full Undo/Redo, co-op broadcast, and physics/compat sync."""
        if not self.is_alive_id(entity_id):
            return False
        var prev_ids = self.selected_entity_ids.copy()
        var prev_primary = self.selected_entity_id
        var prev_anchor = self.selection_anchor_id
        # Capture pre-sync `LocalTransform` (`SCHEMA_FOURCC`) BEFORE `_sync_ecs_and_physics()` overwrites `self.entities`
        var pre_delta = (
            encode_transform_delta_blob(
                self.entities[entity_id].translation,
                self.entities[entity_id].rotation,
                self.entities[entity_id].scale,
            )
            if entity_id >= 0 and entity_id < len(self.entities)
            else List[UInt8]()
        )
        self._sync_ecs_and_physics()
        var aff = List[Int]()
        aff.append(entity_id)
        self._record_world_tx(
            TX_PATCH_ENTITY,
            entity_id,
            aff^,
            before_blob^,
            prev_ids,
            prev_primary,
            prev_anchor,
            label,
            coalesce_key=coalesce_key,
            before_delta_opt=pre_delta,
        )
        self._broadcast_entity_components_coop(entity_id, label)
        return True

    def register_pod_schema(mut self, schema: PodComponentSchema) -> Bool:
        if not self.registry.register_pod_schema(schema):
            return False
        var tid = self.app.world.register_pod_component(
            schema.component_hash, schema.byte_size, schema.alignment, schema.storage_mode
        )
        if tid < 0:
            return False
        if not self.app.resources.has[PodSchemaRegistryResource]():
            self.app.resources.insert(PodSchemaRegistryResource())
        var ps_opt = self.app.resources.get_ptr_mut[PodSchemaRegistryResource]()
        if ps_opt:
            _ = ps_opt.value()[unsafe_offset=0].register_schema(schema)
            self._synced_pod_schema_epoch = ps_opt.value()[unsafe_offset=0].epoch
        return True

    def export_selected_plate_gate(mut self) -> Bool:
        if self.selected_count() != 2 or len(self.selected_entity_ids) != 2:
            return False
        var gate = self.selected_entity_id
        var plate = self.selected_entity_ids[0]
        if plate == gate:
            plate = self.selected_entity_ids[1]
        if not self.is_alive_id(plate) or not self.is_alive_id(gate):
            return False
        var root = parent_directory(parent_directory(_resolve_flint_launcher_path()))
        var project = self.project_root if self.project_root.byte_length() else String(".")
        try:
            var path = export_plate_gate(
                root + "/examples/sketches/learn/plate_gate", project,
                self.world_matrix(plate).transform_point(Vec3()), self.world_matrix(gate).transform_point(Vec3()),
            )
            self.push_toast("Exported plate and gate to " + path, 0, 6.0)
            return True
        except e:
            self.push_toast("Plate and gate export failed: " + String(e), 2, 4.0)
            return False

    def add_component_by_name(mut self, entity_id: Int, comp_name: String, record_undo: Bool = True) -> Bool:
        var e = self.resolve_entity(entity_id)
        if not e.valid():
            return False
        var cidx = self.registry.find_by_name(comp_name)
        if cidx < 0:
            return False
        if self.registry.has_on_entity(cidx, self.app.world, e):
            return False
        var before_blob = self._capture_world_blob() if record_undo else List[UInt8]()
        if not self.registry.insert_default_on_entity(self.app.world, e, comp_name):
            return False
        if comp_name == "ColliderComponent":
            var meta_opt = self.app.world.get_ptr_mut[StudioEntityMetaComponent](e)
            if meta_opt and meta_opt.value()[unsafe_offset=0].collider_kind == COLLIDER_NONE:
                meta_opt.value()[unsafe_offset=0].collider_kind = COLLIDER_BOX
        if record_undo:
            return self.commit_ecs_edit(entity_id, "Add " + comp_name, before_blob^)
        self._sync_ecs_and_physics()
        return True

    def remove_component_by_name(mut self, entity_id: Int, comp_name: String, record_undo: Bool = True) -> Bool:
        var e = self.resolve_entity(entity_id)
        if not e.valid():
            return False
        var cidx = self.registry.find_by_name(comp_name)
        if cidx < 0:
            return False
        if not self.registry.has_on_entity(cidx, self.app.world, e):
            return False
        var before_blob = self._capture_world_blob() if record_undo else List[UInt8]()
        if not self.registry.remove_from_entity(self.app.world, e, comp_name):
            return False
        if comp_name == "ColliderComponent":
            var meta_opt = self.app.world.get_ptr_mut[StudioEntityMetaComponent](e)
            if meta_opt:
                meta_opt.value()[unsafe_offset=0].collider_kind = COLLIDER_NONE
        if record_undo:
            return self.commit_ecs_edit(entity_id, "Remove " + comp_name, before_blob^)
        self._sync_ecs_and_physics()
        return True

    def open_input_map_panel(mut self):
        _ensure_dock_panel_tab(self.dock, "InputMap", "AssetBrowser")
        _ = self.dock.activate_tab("InputMap")

    def cancel_input_rebind(mut self):
        self.input_rebind_active = False
        self.input_rebind_context = ""
        self.input_rebind_action = ""
        self.ui_ctx.set_keyboard_capture(False)

    def begin_input_rebind(mut self, context_name: String, action_name: String) -> Bool:
        var ci = self.input_map._context_index(context_name)
        if ci < 0 or action_name.byte_length() == 0:
            return False
        var known = self.input_map._action_index(action_name) >= 0
        if not known:
            for bi in range(len(self.input_map.contexts[ci].bindings)):
                if self.input_map.contexts[ci].bindings[bi].action_name == action_name:
                    known = True
                    break
        if not known:
            return False
        self.input_rebind_active = True
        self.input_rebind_context = context_name
        self.input_rebind_action = action_name
        self.ui_ctx.set_keyboard_capture(True)
        return True

    def _resolve_input_map_path(self, path: String = "") -> String:
        if path.byte_length() > 0:
            return path
        if self.project_root.byte_length() > 0:
            var root = self.project_root
            while root.byte_length() > 1 and root.endswith("/"):
                var trimmed = String(root[byte=0 : root.byte_length() - 1])
                root = trimmed^
            return root + "/config/input_map.json"
        return state_directory("flint") + "/input_map.json"

    def save_input_map_file(mut self, path: String = "") -> Bool:
        var target = self._resolve_input_map_path(path)
        var pdir = parent_directory(target)
        if pdir.byte_length() > 0:
            _ = make_dirs(pdir)
        var json_text = self.input_map.save_json()
        var sb = json_text.as_bytes()
        var out = List[UInt8](capacity=len(sb))
        for i in range(len(sb)):
            out.append(sb[i])
        var ok = write_file_durable(target, out)
        if ok:
            self.push_toast("Saved InputMap", 0, 2.0)
        else:
            self.push_toast("Failed saving InputMap", 2, 2.5)
        return ok

    def load_input_map_file(mut self, path: String = "") -> Bool:
        var target = self._resolve_input_map_path(path)
        if file_size(target) <= 0:
            self.push_toast("InputMap file not found", 1, 2.0)
            return False
        var raw = read_bytes(target)
        if len(raw) == 0:
            self.push_toast("InputMap file empty", 2, 2.0)
            return False
        var json_text = String(unsafe_from_utf8=raw)
        var ok = self.input_map.load_json(json_text)
        if ok:
            # Files saved before `strict_modifiers` existed load as lenient; the editor layer is always strict.
            for ci in range(len(self.input_map.contexts)):
                if self.input_map.contexts[ci].name == "StudioEditor":
                    self.input_map.contexts[ci].strict_modifiers = True
            self.cancel_input_rebind()
            self.push_toast("Loaded InputMap", 0, 2.0)
        else:
            self.push_toast("Invalid InputMap JSON", 2, 2.5)
        return ok

    def set_entity_transform(
        mut self,
        entity_id: Int,
        position: Vec3,
        rotation: Quat,
        scale: Vec3,
        coalesce_key: UInt64 = 0,
    ) -> Bool:
        if not self.is_alive_id(entity_id):
            return False
        var v = self.entities[entity_id].copy()
        v.translation = position
        v.rotation = rotation.normalized()
        v.scale = scale
        return self.commit_node_edit(entity_id, v^, "Transform", coalesce_key)

    def patch_entity_field(
        mut self,
        entity_id: Int,
        field_name: String,
        new_val: InspectedField,
        coalesce_key: UInt64 = 0,
    ) -> Bool:
        if not self.is_alive_id(entity_id):
            return False
        var v = self.entities[entity_id].copy()
        var vis = FieldVisitor.for_patch(field_name, new_val)
        v.inspect_fields(vis)
        if not vis.mutated:
            return False
        if field_name == "parent_id":
            if v.parent_id >= 0 and (not self.is_alive_id(v.parent_id) or v.parent_id == entity_id or self._is_ancestor(entity_id, v.parent_id)):
                return False
        return self.commit_node_edit(entity_id, v^, "Patch " + field_name, coalesce_key)

    # ---- Viewport gizmo drag controller (host feeds mouse in physical pixels) ----

    def gizmo_interactive_allowed(self) -> Bool:
        """True when 3D viewport gizmo manipulation is permitted: edit mode, PIE paused, or PIE camera ejected."""
        return (self.pie.mode != PIE_PLAYING) or self.pie_camera_ejected

    def gizmo_pick(self, mx: Float32, my: Float32) -> Int:
        """The gizmo handle under the mouse, delegated to `viewport_ctrl.gizmo`."""
        var piv = self.selection_gizmo_pivot()
        if not piv[0] or (not self.gizmo_interactive_allowed()) or self.gizmo_mode == GIZMO_MODE_SELECT:
            return GIZMO_AXIS_NONE
        var cam = StudioCameraState(
            self.cam_pos,
            self.cam_fwd,
            self.cam_right,
            self.cam_up,
            self.cam_target,
            self.fov_y_deg,
            self.near_z,
            Float32(1000.0),
            self.cam_ortho,
            self.cam_ortho_half_height,
        )
        return self.viewport_ctrl.gizmo.pick_handle(
            mx,
            my,
            piv[1],
            self.gizmo_mode,
            self.selection_gizmo_rotation(),
            self.viewport_xf,
            cam,
        )

    def gizmo_try_begin(mut self, mx: Float32, my: Float32) -> Bool:
        """Starts a gizmo drag on `viewport_ctrl.gizmo` if the press hit a handle."""
        var h = self.gizmo_pick(mx, my)
        if h == GIZMO_AXIS_NONE:
            return False
        var piv = self.selection_gizmo_pivot()
        var cam = StudioCameraState(
            self.cam_pos,
            self.cam_fwd,
            self.cam_right,
            self.cam_up,
            self.cam_target,
            self.fov_y_deg,
            self.near_z,
            Float32(1000.0),
            self.cam_ortho,
            self.cam_ortho_half_height,
        )
        self.viewport_ctrl.camera = cam
        self.viewport_ctrl.viewport_xf = self.viewport_xf
        self.viewport_ctrl.gizmo.local_space = self.gizmo_local_space
        self.viewport_ctrl.gizmo.begin_drag(
            h,
            self.gizmo_mode,
            mx,
            my,
            piv[1],
            self.selection_gizmo_rotation(),
            self.capture_selected_transforms(),
            self.viewport_ctrl.viewport_xf,
            cam,
        )
        self.gz_dragging = True
        self.active_gizmo_handle = h
        self.gz_saved_redo.clear()
        swap(self.gz_saved_redo, self.redo_stack)
        return True

    def gizmo_drag_update(mut self, mx: Float32, my: Float32) -> Bool:
        if not self.viewport_ctrl.gizmo.dragging or len(self.viewport_ctrl.gizmo.snaps) == 0:
            return False
        if self.gizmo_mode != self.viewport_ctrl.gizmo.drag_mode or (not self.gizmo_interactive_allowed()):
            self.gizmo_drag_cancel()
            return False
        var cam = StudioCameraState(
            self.cam_pos,
            self.cam_fwd,
            self.cam_right,
            self.cam_up,
            self.cam_target,
            self.fov_y_deg,
            self.near_z,
            Float32(1000.0),
            self.cam_ortho,
            self.cam_ortho_half_height,
        )
        self.viewport_ctrl.camera = cam
        self.viewport_ctrl.viewport_xf = self.viewport_xf
        var step = self.viewport_ctrl.gizmo.step_drag(
            mx,
            my,
            self.viewport_ctrl.viewport_xf,
            cam,
            self.snap_enabled,
            self.grid_snap_m,
            self.angle_snap_deg,
            self.scale_snap,
        )
        if not step.apply:
            return False
        var snaps = self.viewport_ctrl.gizmo.snaps.copy()
        return self.apply_gizmo_drag_selected(
            snaps,
            step.pivot,
            step.world_delta_pos,
            step.world_dq_rot,
            step.scale_factor,
            step.mode,
            coalesce_key=step.coalesce_key,
            gizmo_rot=step.gizmo_rot,
            scale_snap=step.scale_snap,
        )

    def gizmo_drag_cancel(mut self):
        """Esc / right-click / mode switch during a drag: restores start pose and leaves no undo entry."""
        if not self.viewport_ctrl.gizmo.dragging:
            return
        var gz_seq = self.viewport_ctrl.gizmo.seq
        var restored = False
        var had_tx = False
        if len(self.undo_stack) > 0 and len(self.redo_stack) == 0:
            ref top = self.undo_stack[len(self.undo_stack) - 1]
            if top.coalesce_key == gz_seq and top.op == TX_BATCH_EDIT:
                had_tx = True
                var tx = self.undo_stack.pop()
                restored = self._restore_tx_state(tx, use_after=False)
                if not restored:
                    self.undo_stack.append(tx^)
                else:
                    self._restore_selection(tx.prev_selected_ids, tx.prev_selected_id, tx.prev_anchor_id)
                    self._refresh_dirty_from_history()
        if not restored and self.viewport_ctrl.gizmo.applied and len(self.viewport_ctrl.gizmo.snaps) > 0:
            var start_snaps = self.viewport_ctrl.gizmo.snaps.copy()
            var start_piv = self.viewport_ctrl.gizmo.start_pivot
            _ = self.apply_gizmo_drag_selected(
                start_snaps, start_piv, Vec3(), Quat.identity(), Vec3(1.0, 1.0, 1.0), GIZMO_MODE_TRANSLATE,
                coalesce_key=gz_seq,
            )
            if (
                not had_tx
                and len(self.undo_stack) > 0
                and self.undo_stack[len(self.undo_stack) - 1].coalesce_key == gz_seq
            ):
                _ = self.undo_stack.pop()
                self._refresh_dirty_from_history()
        if restored or not had_tx:
            swap(self.gz_saved_redo, self.redo_stack)
        self.gz_saved_redo.clear()
        self._end_gizmo_drag_state()

    def gizmo_drag_end(mut self):
        var gz_seq = self.viewport_ctrl.gizmo.seq
        if self.viewport_ctrl.gizmo.dragging and len(self.redo_stack) == 0:
            var moved = (
                len(self.undo_stack) > 0
                and self.undo_stack[len(self.undo_stack) - 1].coalesce_key == gz_seq
            )
            if not moved:
                swap(self.gz_saved_redo, self.redo_stack)
        self.gz_saved_redo.clear()
        self._end_gizmo_drag_state()

    def _end_gizmo_drag_state(mut self):
        self.viewport_ctrl.gizmo.end_drag()
        self.gz_dragging = False
        self.active_gizmo_handle = GIZMO_AXIS_NONE

    # ---- Marquee selection, nudging and framing ----

    def entities_in_screen_rect(self, x0: Float32, y0: Float32, x1: Float32, y1: Float32) -> List[Int]:
        """Entities whose origin projects inside the rect (physical pixels) and inside the viewport panel."""
        var out = List[Int]()
        var vx = self.viewport_xf
        var pnl = vx.panel_phys()
        var lx = max(min(x0, x1), pnl.x)
        var hx = min(max(x0, x1), pnl.x + pnl.w)
        var ly = max(min(y0, y1), pnl.y)
        var hy = min(max(y0, y1), pnl.y + pnl.h)
        if hx <= lx or hy <= ly:
            return out^
        for i in range(len(self.entities)):
            if not self.is_alive_id(i) or self.entities[i].locked or not self.entities[i].visible:
                continue  # locked and hidden entities cannot be marquee-selected
            var p = self.entities[i].translation
            var gt = self.app.world.get_ptr[GlobalTransform](self.resolve_entity(i))
            if gt:
                p = gt.value()[unsafe_offset=0].translation
            var sp = (
                project_world_to_viewport_ortho(
                    p, Float32(0.0), Float32(0.0), vx.proj_phys_w(), vx.proj_phys_h(),
                    self.cam_pos, self.cam_fwd, self.cam_right, self.cam_up, self.cam_ortho_half_height,
                )
                if self.cam_ortho
                else project_world_to_viewport(
                    p, Float32(0.0), Float32(0.0), vx.proj_phys_w(), vx.proj_phys_h(),
                    self.cam_pos, self.cam_fwd, self.cam_right, self.cam_up, self.fov_y_deg,
                )
            )
            if sp[3] and sp[0] >= lx and sp[0] <= hx and sp[1] >= ly and sp[1] <= hy:
                out.append(i)
        return out^

    def marquee_select(
        mut self, x0: Float32, y0: Float32, x1: Float32, y1: Float32, additive: Bool, toggle: Bool = False
    ) -> Int:
        """Box select. Plain replaces the selection, `additive` (Shift) adds every hit, `toggle` (Ctrl)
        flips each hit in or out."""
        var hits = self.entities_in_screen_rect(x0, y0, x1, y1)
        if not additive and not toggle:
            self.clear_selection()
        for k in range(len(hits)):
            self.select_entity(hits[k], multi_select=True, add_only=not toggle)
        return len(hits)

    def click_select(mut self, entity_id: Int, hit: Bool, additive: Bool, toggle: Bool):
        """Viewport click: plain replaces (or clears on a miss), Shift (`additive`) adds, Ctrl (`toggle`)
        flips the clicked entity. A modified click on empty space keeps the selection."""
        if hit and self.is_alive_id(entity_id):
            self.select_entity(entity_id, multi_select=additive or toggle, add_only=additive and not toggle)
        elif not (additive or toggle):
            self.clear_selection()

    def arrows_drive_nudge(self) -> Bool:
        """The arrow keys have one owner: they nudge the selection while the pointer is over the viewport
        and something is selected, and orbit the camera otherwise."""
        return (
            self.viewport_hovered
            and self.selected_count() > 0
            and not self.viewport_ctrl.gizmo.dragging
            and self.pie.mode == PIE_STOPPED
            and not self.wants_keyboard()
        )

    def nudge_selection(mut self, dir_x: Int, dir_y: Int, dir_z: Int) -> Bool:
        """Arrow-key nudge by one grid step. X/Z follow the camera's heading (snapped to the nearest
        world axis) so "left" on screen moves left; PageUp/PageDown move along world Y."""
        var snaps = self.capture_selected_transforms()
        if len(snaps) == 0:
            return False
        var step = self.grid_snap_m if self.grid_snap_m > Float32(1.0e-4) else Float32(0.25)
        var right = Vec3(self.cam_right.x, 0.0, self.cam_right.z)
        var fwd = Vec3(self.cam_fwd.x, 0.0, self.cam_fwd.z)
        var one = Float32(1.0)
        var zero = Float32(0.0)
        var r_ax = Vec3(one if right.x >= zero else -one, zero, zero) if abs(right.x) >= abs(right.z) else Vec3(zero, zero, one if right.z >= zero else -one)
        var f_ax = Vec3(one if fwd.x >= zero else -one, zero, zero) if abs(fwd.x) > abs(fwd.z) else Vec3(zero, zero, one if fwd.z >= zero else -one)
        var d = (r_ax * Float32(dir_x) + Vec3(0.0, Float32(dir_y), 0.0) + f_ax * Float32(dir_z)) * step
        var piv = self.selection_gizmo_pivot()
        return self.apply_gizmo_drag_selected(snaps, piv[1], d, Quat.identity(), Vec3(1.0, 1.0, 1.0), GIZMO_MODE_TRANSLATE)

    def selection_bounds(self) -> Tuple[Bool, Vec3, Vec3]:
        """World AABB of the selection from each entity's position and scaled collider extents."""
        var lo = Vec3(Float32(1.0e30), Float32(1.0e30), Float32(1.0e30))
        var hi = Vec3(Float32(-1.0e30), Float32(-1.0e30), Float32(-1.0e30))
        var any = False
        var ids = self.selected_entity_ids.copy()
        if len(ids) == 0 and self.is_alive_id(self.selected_entity_id):
            ids.append(self.selected_entity_id)
        for k in range(len(ids)):
            var i = ids[k]
            if not self.is_alive_id(i):
                continue
            var p = self.entities[i].translation
            var gt = self.app.world.get_ptr[GlobalTransform](self.resolve_entity(i))
            if gt:
                p = gt.value()[unsafe_offset=0].translation
            var he = self.entities[i].collider_half_extents
            var sc = self.entities[i].scale
            var ext = Vec3(abs(he.x * sc.x), abs(he.y * sc.y), abs(he.z * sc.z))
            var r = max(Float32(0.25), max(ext.x, max(ext.y, ext.z)))
            lo = Vec3(min(lo.x, p.x - r), min(lo.y, p.y - r), min(lo.z, p.z - r))
            hi = Vec3(max(hi.x, p.x + r), max(hi.y, p.y + r), max(hi.z, p.z + r))
            any = True
        return (any, lo, hi)

    def toggle_ortho_camera(mut self):
        """Toggles real Reverse-Z orthographic projection (`cam_ortho`) and syncs offscreen viewport panes."""
        self.cam_ortho = not self.cam_ortho
        if self.cam_ortho:
            var dist = max(Float32(1.0), (self.cam_pos - self.cam_target).length())
            self.cam_ortho_half_height = max(Float32(1.0), dist * Float32(0.45))
            self.viewport_ctrl.quad_view.ortho_half_height = self.cam_ortho_half_height
        self.sync_offscreen_viewports()
        self.push_toast(
            "Camera: Orthographic" if self.cam_ortho else "Camera: Perspective",
            TOAST_INFO,
            2.0,
        )

    def toggle_quad_view(mut self):
        """Toggles 2x2 Quad-View (Perspective + Top/Front/Right Orthographic offscreen panes)."""
        self.viewport_ctrl.quad_view.enabled = not self.viewport_ctrl.quad_view.enabled
        self.sync_offscreen_viewports()
        self.push_toast(
            "Viewport: Quad-View (Persp/Top/Front/Right)" if self.viewport_ctrl.quad_view.enabled else "Viewport: Single",
            TOAST_INFO,
            2.0,
        )

    def set_pip_viewport(
        mut self,
        enabled: Bool,
        cam_pos: Vec3 = Vec3(0.0, 2.5, 6.0),
        cam_target: Vec3 = Vec3(0.0, 0.5, 0.0),
        fov_y_deg: Float32 = 50.0,
        label: String = "Camera PiP",
    ):
        """Enables or disables an offscreen Picture-in-Picture (PiP) sub-viewport camera preview."""
        self.viewport_ctrl.quad_view.configure_pip(enabled, cam_pos, cam_target, fov_y_deg, label)
        self.sync_offscreen_viewports()

    def bind_pane_texture_slot(mut self, pane_idx: Int, tex_slot: Int, is_gpu_slot: Bool = True):
        """Binds a per-pane `OffscreenViewportTarget` texture slot directly onto `viewport_ctrl`."""
        self.viewport_ctrl.bind_pane_texture_slot(pane_idx, tex_slot, is_gpu_slot=is_gpu_slot)

    def shutdown_viewport_panes(mut self):
        """Releases persistent per-pane `PaneRenderTarget` and `VisBufferGpuPicker` Vulkan resources."""
        var r_opt = self.app.resources.get_ptr_mut[ScalableRenderer]()
        if r_opt:
            self.viewport_ctrl.shutdown_gpu_resources(r_opt.value()[unsafe_offset=0])
        self.pending_pane_pick_mods.clear()

    def reset_viewport_panes_after_device_loss(mut self):
        """Resets persistent per-pane targets and pickers after Vulkan device recovery."""
        self.viewport_ctrl.reset_after_device_loss()
        self.pending_pane_pick_mods.clear()

    def dispatch_primary_pane_picks(
        mut self,
        mut inst_to_ent: List[Int],
        mut inst_to_bits: List[UInt64],
    ) -> Int:
        """Dispatches queued 1-pixel and marquee box picks on `viewport_ctrl.pane_pickers[0..4]`
        after the main viewport renders using live `fill_render_instance_entity_maps`."""
        self.fill_render_instance_entity_maps(inst_to_ent, inst_to_bits)
        var r_opt = self.app.resources.get_ptr_mut[ScalableRenderer]()
        if not r_opt or not r_opt.value()[unsafe_offset=0].uses_vulkan():
            return 0
        ref gpu = r_opt.value()[unsafe_offset=0].gpu_slot[0]
        var dispatched = 0
        for pi in range(len(self.viewport_ctrl.pane_pickers)):
            ref pk = self.viewport_ctrl.pane_pickers[pi]
            if not pk.has_pending_pick and not pk.has_pending_box_pick:
                continue
            if pi == 0 or not self.viewport_ctrl.quad_view.enabled:
                pk.configure_pane_target(
                    pi,
                    gpu.output_w,
                    gpu.output_h,
                    gpu.render_w,
                    gpu.render_h,
                    gpu.vis_img.image,
                    gpu.depth_img.image,
                    gpu.desc_set,
                )
            if pk.has_pending_pick:
                if pk.dispatch_pending_pick(gpu, inst_to_ent, inst_to_bits):
                    dispatched += 1
            if pk.has_pending_box_pick:
                if pk.dispatch_pending_box_pick(gpu, inst_to_ent):
                    dispatched += 1
        return dispatched

    def route_viewport_pick(self, logical_x: Float32, logical_y: Float32) -> Tuple[Int, Int, Int, Bool, Float32]:
        """Routes pointer coordinates to `(pane_idx, px, py, is_ortho, ortho_half_height)` using bound per-pane
        `OffscreenViewportTarget` rects."""
        var s = self.viewport_ctrl.viewport_xf.ui_scale if self.viewport_ctrl.viewport_xf.ui_scale > Float32(0.0) else Float32(1.0)
        if self.viewport_ctrl.any_bound_pane_target() or self.viewport_ctrl.quad_view.enabled:
            return self.viewport_ctrl.route_pane_pick(logical_x, logical_y, s)
        return (0, Int(logical_x * s), Int(logical_y * s), self.viewport_ctrl.camera.ortho, self.viewport_ctrl.camera.ortho_half_height)

    def dispatch_routed_viewport_pick(
        mut self,
        logical_x: Float32,
        logical_y: Float32,
        additive: Bool = False,
        toggle: Bool = False,
    ) -> Tuple[Int, UInt64]:
        """Routes `(logical_x, logical_y)` to its active offscreen pane and queues a 1-pixel pick on
        that pane's `VisBufferGpuPicker` (`viewport_ctrl.pane_pickers[pane_idx]`). Resolved on GPU in
        `render_viewport_panes_pre_ui` / `dispatch_primary_pane_picks` (Vulkan) or on CPU in `harvest_routed_pane_picks` (Tier-0)."""
        var s = self.viewport_ctrl.viewport_xf.ui_scale if self.viewport_ctrl.viewport_xf.ui_scale > Float32(0.0) else self.effective_ui_scale()
        var res = self.viewport_ctrl.queue_routed_point_pick(
            logical_x, logical_y, s, far_z=Float32(1000.0)
        )
        var mods = (1 if additive else 0) | (2 if toggle else 0)
        self.pending_pane_pick_mods.append((res[0], res[1], mods))
        return res

    def dispatch_routed_viewport_box_pick(
        mut self,
        lx0: Float32,
        ly0: Float32,
        lx1: Float32,
        ly1: Float32,
        additive: Bool = False,
        toggle: Bool = False,
    ) -> Tuple[Int, UInt64]:
        """Routes a marquee drag `(lx0, ly0) -> (lx1, ly1)` to its active pane's `VisBufferGpuPicker`."""
        var s = self.viewport_ctrl.viewport_xf.ui_scale if self.viewport_ctrl.viewport_xf.ui_scale > Float32(0.0) else self.effective_ui_scale()
        return self.viewport_ctrl.queue_routed_box_pick(
            lx0, ly0, lx1, ly1, s, additive=additive, toggle=toggle
        )

    def harvest_routed_pane_picks(mut self) -> Int:
        """Harvests completed 1-pixel and marquee box picks across all `viewport_ctrl.pane_pickers[0..4]`
        and applies selection updates onto Studio (with Tier-0 software raycast/marquee fallback when Vulkan is inactive)."""
        var harvested_n = 0
        var r_pick = self.app.resources.get_ptr_mut[ScalableRenderer]()
        var use_vk = Bool(r_pick) and r_pick.value()[unsafe_offset=0].uses_vulkan()
        for pi in range(len(self.viewport_ctrl.pane_pickers)):
            if use_vk and r_pick:
                _ = self.viewport_ctrl.pane_pickers[pi].poll_completed_pick_entry(
                    r_pick.value()[unsafe_offset=0].gpu_slot[0]
                )
            else:
                if self.viewport_ctrl.pane_pickers[pi].has_pending_pick:
                    ref pk = self.viewport_ctrl.pane_pickers[pi]
                    var p_pos = pk.pane_cam_pos if pk.has_pane_camera else self.viewport_ctrl.camera.pos
                    var p_fwd = pk.pane_cam_fwd if pk.has_pane_camera else self.viewport_ctrl.camera.fwd
                    var p_rgt = pk.pane_cam_right if pk.has_pane_camera else self.viewport_ctrl.camera.right
                    var p_up = pk.pane_cam_up if pk.has_pane_camera else self.viewport_ctrl.camera.up
                    var p_fov = pk.pane_fov_y_deg if pk.has_pane_camera else self.viewport_ctrl.camera.fov_y_deg
                    var pw = Float32(max(1, pk.target_pane_w))
                    var ph = Float32(max(1, pk.target_pane_h))
                    var ray = (
                        ViewportRay.from_screen_ortho(
                            Float32(pk.queued_px), Float32(pk.queued_py), Float32(0.0), Float32(0.0), pw, ph,
                            p_pos, p_fwd, p_rgt, p_up, pk.queued_ortho_half_height,
                        )
                        if pk.queued_is_ortho
                        else ViewportRay.from_screen(
                            Float32(pk.queued_px), Float32(pk.queued_py), Float32(0.0), Float32(0.0), pw, ph,
                            p_pos, p_fwd, p_rgt, p_up, p_fov,
                        )
                    )
                    var req_id = pk.queued_request_id
                    var hit = self.raycast_scene(ray.origin, ray.dir)
                    var pres = ViewportPickResult()
                    pres.hit = hit.hit and self.is_alive_id(hit.entity_id)
                    if pres.hit:
                        pres.entity_id = hit.entity_id
                        pres.entity_bits = self.resolve_entity(hit.entity_id).to_bits()
                        pres.world_pos = hit.point
                        pres.linear_depth_m = hit.distance
                    self.viewport_ctrl.pane_pickers[pi].push_software_pick_result(req_id, pres)
                if self.viewport_ctrl.pane_pickers[pi].has_pending_box_pick:
                    var brect = self.viewport_ctrl.pane_pickers[pi].queued_box_rect
                    var breq_id = self.viewport_ctrl.pane_pickers[pi].queued_box_request_id
                    self.viewport_ctrl.pane_pickers[pi].has_pending_box_pick = False
                    ref pk = self.viewport_ctrl.pane_pickers[pi]
                    var prect = self.viewport_ctrl.pane_logical_rect(pi)
                    var s = self.viewport_ctrl.viewport_xf.ui_scale if self.viewport_ctrl.viewport_xf.ui_scale > Float32(0.0) else Float32(1.0)
                    var ox = prect.x * s
                    var oy = prect.y * s
                    # Save/restore main viewport panel & camera so Tier-0 marquee box-picking projects strictly in pane `pi`'s rect & view
                    var sv_panel = self.viewport_xf.panel
                    var sv_pos = self.cam_pos
                    var sv_fwd = self.cam_fwd
                    var sv_rgt = self.cam_right
                    var sv_up = self.cam_up
                    var sv_fov = self.fov_y_deg
                    var sv_ortho = self.cam_ortho
                    var sv_hh = self.cam_ortho_half_height
                    self.viewport_xf.panel = prect
                    if pk.has_pane_camera:
                        self.cam_pos = pk.pane_cam_pos
                        self.cam_fwd = pk.pane_cam_fwd
                        self.cam_right = pk.pane_cam_right
                        self.cam_up = pk.pane_cam_up
                        self.fov_y_deg = pk.pane_fov_y_deg
                    if pi == 4 and self.viewport_ctrl.quad_view.pip_enabled and self.viewport_ctrl.quad_view.pip_pane.active:
                        self.cam_ortho = self.viewport_ctrl.quad_view.pip_pane.cam_ortho
                        self.cam_ortho_half_height = self.viewport_ctrl.quad_view.pip_pane.ortho_half_height
                    elif self.viewport_ctrl.quad_view.enabled and pi >= 0 and pi < 4:
                        self.cam_ortho = self.viewport_ctrl.quad_view.panes[pi].cam_ortho
                        self.cam_ortho_half_height = self.viewport_ctrl.quad_view.panes[pi].ortho_half_height
                    _ = self.marquee_select(
                        ox + Float32(brect.x0),
                        oy + Float32(brect.y0),
                        ox + Float32(brect.x1),
                        oy + Float32(brect.y1),
                        brect.additive,
                        toggle=brect.toggle,
                    )
                    self.viewport_xf.panel = sv_panel
                    self.cam_pos = sv_pos
                    self.cam_fwd = sv_fwd
                    self.cam_right = sv_rgt
                    self.cam_up = sv_up
                    self.fov_y_deg = sv_fov
                    self.cam_ortho = sv_ortho
                    self.cam_ortho_half_height = sv_hh
                    _ = breq_id
                    harvested_n += 1
            while self.viewport_ctrl.pane_pickers[pi].has_completed_pick():
                var entry = self.viewport_ctrl.pane_pickers[pi].completed_results.pop(0)
                var h_req_id = entry[0]
                var pres = entry[1]
                var pick_mods = 0
                var kept = List[Tuple[Int, UInt64, Int]](capacity=len(self.pending_pane_pick_mods))
                for mi in range(len(self.pending_pane_pick_mods)):
                    if self.pending_pane_pick_mods[mi][0] == pi and self.pending_pane_pick_mods[mi][1] == h_req_id:
                        pick_mods = self.pending_pane_pick_mods[mi][2]
                    else:
                        kept.append(self.pending_pane_pick_mods[mi])
                self.pending_pane_pick_mods = kept^
                var pick_hit = (
                    pres.hit
                    and pres.entity_id >= 0
                    and self.is_alive_id(pres.entity_id)
                    and (pres.entity_bits == 0 or self.resolve_entity(pres.entity_id).to_bits() == pres.entity_bits)
                )
                if not (pick_hit and self.is_entity_locked(pres.entity_id)):
                    self.click_select(pres.entity_id, pick_hit, (pick_mods & 1) != 0, (pick_mods & 2) != 0)
                harvested_n += 1
            while True:
                var box_h = self.viewport_ctrl.pane_pickers[pi].take_completed_box_pick_with_modifiers()
                if not box_h[0]:
                    break
                var b_add = box_h[3]
                var b_tog = box_h[4]
                if not b_add and not b_tog:
                    self.clear_selection()
                for bi in range(len(box_h[2])):
                    var beid = box_h[2][bi]
                    if self.is_alive_id(beid) and (not self.is_entity_locked(beid)) and self.entities[beid].visible:
                        self.select_entity(beid, multi_select=True, add_only=not b_tog)
                harvested_n += 1
        return harvested_n

    def sync_offscreen_viewports(mut self):
        """Synchronizes panel-scoped offscreen viewport targets & Quad-View/PiP panes via `viewport_ctrl`
        and ensures active pane targets are bound so `any_bound_pane_target()` is `True` at runtime."""
        self.viewport_ctrl.sync_offscreen_viewports(
            self.viewport_xf.panel,
            self._last_screen_w,
            self._last_screen_h,
            self.viewport_xf.ui_scale,
            self.cam_pos,
            self.cam_fwd,
            self.cam_right,
            self.cam_up,
            self.cam_target,
            self.fov_y_deg,
            self.near_z,
            Float32(1000.0),
            self.cam_ortho,
            self.cam_ortho_half_height,
        )
        self.viewport_ctrl.ensure_logical_pane_targets_bound()

    def render_viewport_panes_pre_ui(mut self, screen_w: Int, screen_h: Int) -> Int:
        """Dedicated pre-UI multi-pane viewport render pass called BEFORE `emit_studio_ui_draw_list`.

        Renders active secondary panes (Quad-View Persp/Top/Front/Right & PiP) into persistent
        `StudioViewportController.pane_targets[0..4]` with ZERO mid-UI-emit `ren.resize()` calls
        (resizing a pane's target ONLY when that pane's dimensions change), while dispatching
        per-pane `VisBufferGpuPicker` point & marquee picks with live `fill_render_instance_entity_maps`."""
        if screen_w > 0:
            self._last_screen_w = Float32(screen_w)
        if screen_h > 0:
            self._last_screen_h = Float32(screen_h)
        self.sync_offscreen_viewports()
        var need_quad = self.viewport_ctrl.quad_view.enabled
        var need_pip = self.viewport_ctrl.quad_view.pip_enabled and self.viewport_ctrl.quad_view.pip_pane.active
        if not need_quad and not need_pip:
            return 1 if self.viewport_ctrl.any_bound_pane_target() else 0

        var any_pane_pick_pending = False
        for pi in range(len(self.viewport_ctrl.pane_pickers)):
            if self.viewport_ctrl.pane_pickers[pi].has_pending_pick or self.viewport_ctrl.pane_pickers[pi].has_pending_box_pick:
                any_pane_pick_pending = True
                break

        var sig = self.scene_version ^ (UInt64(1 if need_quad else 0) << 40) ^ (UInt64(1 if need_pip else 0) << 41)
        sig ^= UInt64(Int(self.viewport_ctrl.camera.pos.x * 100.0)) * UInt64(0x9E3779B97F4A7C15)
        sig ^= UInt64(Int(self.viewport_ctrl.camera.pos.y * 100.0)) * UInt64(0xBF58476D1CE4E5B9)
        sig ^= UInt64(Int(self.viewport_ctrl.camera.pos.z * 100.0)) * UInt64(0x94D049BB133111EB)
        sig ^= UInt64(max(1, screen_w)) * UInt64(0x2545F4914F6CDD1D)
        sig ^= UInt64(max(1, screen_h)) * UInt64(0x517CC1B727220A95)
        if not any_pane_pick_pending and sig == self._last_offscreen_pane_sig and self.viewport_ctrl.any_bound_pane_target():
            var active_n = 4 if need_quad else 1
            if need_pip:
                active_n += 1
            return active_n
        self._last_offscreen_pane_sig = sig

        var saved_pos = self.cam_pos
        var saved_fwd = self.cam_fwd
        var saved_rgt = self.cam_right
        var saved_up = self.cam_up
        var saved_fov = self.fov_y_deg
        var saved_ortho = self.cam_ortho
        var saved_hh = self.cam_ortho_half_height
        var saved_lazy = self.allow_lazy_headless_vulkan
        self.allow_lazy_headless_vulkan = False

        var use_gpu_panes = False
        var r_chk = self.app.resources.get_ptr[ScalableRenderer]()
        if r_chk and r_chk.value()[unsafe_offset=0].uses_vulkan():
            use_gpu_panes = True

        var inst_to_ent = List[Int]()
        var inst_to_bits = List[UInt64]()
        var rendered = 0
        var pane_indices = List[Int]()
        if need_quad:
            for pi in range(4):
                pane_indices.append(pi)
        if need_pip:
            pane_indices.append(4)

        for idx in range(len(pane_indices)):
            var pi = pane_indices[idx]
            var p_pos: Vec3
            var p_fwd: Vec3
            var p_rgt: Vec3
            var p_up: Vec3
            var p_fov: Float32
            var p_ortho: Bool
            var p_hh: Float32
            var p_w: Int
            var p_h: Int
            if pi == 4:
                ref pip = self.viewport_ctrl.quad_view.pip_pane
                p_pos = pip.cam_pos
                p_fwd = pip.cam_fwd
                p_rgt = pip.cam_right
                p_up = pip.cam_up
                p_fov = pip.fov_y_deg
                p_ortho = pip.cam_ortho
                p_hh = pip.ortho_half_height
                p_w = max(96, min(320, Int(pip.rect.w)))
                p_h = max(64, min(240, Int(pip.rect.h)))
            else:
                ref q = self.viewport_ctrl.quad_view.panes[pi]
                p_pos = q.cam_pos
                p_fwd = q.cam_fwd
                p_rgt = q.cam_right
                p_up = q.cam_up
                p_fov = q.fov_y_deg
                p_ortho = q.cam_ortho
                p_hh = q.ortho_half_height
                p_w = max(96, min(384, Int(q.rect.w)))
                p_h = max(64, min(288, Int(q.rect.h)))
            self.cam_pos = p_pos
            self.cam_fwd = p_fwd
            self.cam_right = p_rgt
            self.cam_up = p_up
            self.fov_y_deg = p_fov
            self.cam_ortho = p_ortho
            self.cam_ortho_half_height = p_hh
            if use_gpu_panes:
                # Persistent isolated GPU pane render path (`#100`): NEVER calls `ren.resize()` per pane!
                # Cuts over `gpu.output_w/h`, `gpu.render_w/h`, and `ren.width/height` to pane resolution
                # `(p_w, p_h)` with dedicated `PaneRenderTarget` `vis_img`/`depth_img`/`color_img` while
                # saving/restoring main-viewport resolution, Hi-Z, and TSR/temporal state.
                var rend_gpu = self.app.resources.get_ptr_mut[ScalableRenderer]()
                if rend_gpu:
                    ref ren = rend_gpu.value()[unsafe_offset=0]
                    var prev_rb = ren.gpu_slot[0].force_readback
                    var prev_ren_w = ren.width
                    var prev_ren_h = ren.height
                    ren.gpu_slot[0].force_readback = False
                    var iso = self.viewport_ctrl.begin_secondary_pane_isolation(pi, ren.gpu_slot[0], p_w, p_h)
                    var eff_pane_w = ren.gpu_slot[0].output_w if ren.gpu_slot[0].output_w > 0 else p_w
                    var eff_pane_h = ren.gpu_slot[0].output_h if ren.gpu_slot[0].output_h > 0 else p_h
                    ren.width = eff_pane_w
                    ren.height = eff_pane_h
                    self._sync_studio_pre_render(
                        eff_pane_w, eff_pane_h, mounted_packs=0, mcp_clients=0, dt=Float32(1.0 / 60.0), emit_ui=False
                    )
                    self.app.schedule.run_stage(
                        STAGE_LAST, self.app.world, self.app.resources, self.app.pool, self.app.commands
                    )
                    self.app.world.flush_commands(self.app.commands)
                    ren.gpu_slot[0].flush_deferred_frame()
                    _ = self.viewport_ctrl.capture_gpu_pane_texture(pi, ren)
                    self.viewport_ctrl.end_secondary_pane_isolation(iso, ren.gpu_slot[0])
                    ren.width = prev_ren_w
                    ren.height = prev_ren_h
                    self.fill_render_instance_entity_maps(inst_to_ent, inst_to_bits)
                    var pt_vis = (
                        self.viewport_ctrl.pane_targets[pi].vis_img.image
                        if self.viewport_ctrl.pane_targets[pi].vis_img.image != 0
                        else ren.gpu_slot[0].vis_img.image
                    )
                    var pt_dep = (
                        self.viewport_ctrl.pane_targets[pi].depth_img.image
                        if self.viewport_ctrl.pane_targets[pi].depth_img.image != 0
                        else ren.gpu_slot[0].depth_img.image
                    )
                    var pt_ds = (
                        self.viewport_ctrl.pane_targets[pi].desc_set
                        if self.viewport_ctrl.pane_targets[pi].desc_set != 0
                        else ren.gpu_slot[0].desc_set
                    )
                    var pk_out_w = iso.pane_output_w if iso.pane_output_w > 0 else eff_pane_w
                    var pk_out_h = iso.pane_output_h if iso.pane_output_h > 0 else eff_pane_h
                    var pk_ren_w = iso.pane_render_w if iso.pane_render_w > 0 else pk_out_w
                    var pk_ren_h = iso.pane_render_h if iso.pane_render_h > 0 else pk_out_h
                    self.viewport_ctrl.pane_pickers[pi].configure_pane_target(
                        pi,
                        pk_out_w,
                        pk_out_h,
                        pk_ren_w,
                        pk_ren_h,
                        pt_vis,
                        pt_dep,
                        pt_ds,
                    )
                    self.viewport_ctrl.pane_pickers[pi].configure_pane_camera(
                        p_pos, p_fwd, p_rgt, p_up, p_fov, self.near_z
                    )
                    if self.viewport_ctrl.pane_pickers[pi].has_pending_pick:
                        _ = self.viewport_ctrl.pane_pickers[pi].dispatch_pending_pick(
                            ren.gpu_slot[0], inst_to_ent, inst_to_bits
                        )
                    if self.viewport_ctrl.pane_pickers[pi].has_pending_box_pick:
                        _ = self.viewport_ctrl.pane_pickers[pi].dispatch_pending_box_pick(
                            ren.gpu_slot[0], inst_to_ent
                        )
                    ren.gpu_slot[0].force_readback = prev_rb
            else:
                var cap = self.render_viewport_capture(p_w, p_h, suppress_stdio=True)
                var rend_opt = self.app.resources.get_ptr_mut[ScalableRenderer]()
                if rend_opt:
                    _ = self.viewport_ctrl.upload_and_bind_pane_pixels(
                        pi, cap[2], cap[0], cap[1], rend_opt.value()[unsafe_offset=0]
                    )
                else:
                    _ = self.viewport_ctrl.pane_targets[pi].ensure_logical_size(p_w, p_h)
                    self.viewport_ctrl.bind_pane_texture_slot(pi, pi, is_gpu_slot=False)
            rendered += 1

        self.cam_pos = saved_pos
        self.cam_fwd = saved_fwd
        self.cam_right = saved_rgt
        self.cam_up = saved_up
        self.fov_y_deg = saved_fov
        self.cam_ortho = saved_ortho
        self.cam_ortho_half_height = saved_hh
        self.allow_lazy_headless_vulkan = saved_lazy
        self._pre_ui_panes_frame_epoch = UInt64(self.app.world.current_tick) + UInt64(1)
        return rendered

    def render_offscreen_viewport_panes(mut self) -> Int:
        """Compatibility wrapper delegating to dedicated pre-UI `render_viewport_panes_pre_ui`."""
        return self.render_viewport_panes_pre_ui(Int(self._last_screen_w), Int(self._last_screen_h))

    def _commit_kimodo_clip(
        mut self,
        var gen_clip: NeuralMotionClip,
        eff_prompt: String,
        eff_eid: Int,
        eff_fps: Float32,
        seed: UInt32,
        used_onnx: Bool,
        used_text_enc: Bool,
    ) -> Tuple[Int, Int, String]:
        var e_h = self.resolve_entity(eff_eid) if self.is_alive_id(eff_eid) else Entity()
        var res = ai_commit_kimodo_clip(
            self.app, e_h, gen_clip^, eff_prompt, eff_eid, eff_fps, seed, used_onnx, used_text_enc
        )
        if res[4] and self.is_alive_id(eff_eid):
            var cur_scl = self.entities[eff_eid].scale
            _ = self.set_entity_transform(
                eff_eid, res[5], res[6], cur_scl, coalesce_key=UInt64(0x4B494D4F444F5030)
            )
        self._last_kimodo_status = res[3]
        self.menu.message = res[3]
        self.push_toast(res[3], 0, 2.5)
        return (res[0], res[1], res[2])

    def submit_kimodo_generation_async(
        mut self, prompt: String, frames: Int = 60, seed: UInt32 = 1337,
        model_dir: String = "", fps: Float32 = Float32(30.0), target_entity_id: Int = -1,
        steps: Int = -1, text_guidance: Float32 = Float32(-1.0),
        spatial_guidance: Float32 = Float32(-1.0), conditioner: KimodoConditioner = KimodoConditioner(),
    ) -> Tuple[Bool, Int, Int, Bool, String]:
        var eff_eid = target_entity_id if target_entity_id >= 0 else max(0, self.selected_entity_id)
        var e_bits = self.resolve_entity(eff_eid).to_bits() if self.is_alive_id(eff_eid) else UInt64(0)
        var eff_steps = max(2, min(100, steps if steps > 0 else self.kimodo_steps))
        var eff_tg = text_guidance if text_guidance >= Float32(0.0) else self.kimodo_guidance
        var eff_sg = spatial_guidance if spatial_guidance >= Float32(0.0) else self.kimodo_spatial_guidance
        var eff_frames = max(8, min(max(8, self.kimodo_max_frames), frames))
        var use_studio_cond = (
            len(conditioner.spatial_constraints) == 0 and len(conditioner.token_embeddings) == 0
            and conditioner.first_heading_angle == Float32(0.0)
            and (len(self.kimodo_conditioner.spatial_constraints) > 0 or self.kimodo_conditioner.first_heading_angle != Float32(0.0))
        )
        var eff_cond = self.kimodo_conditioner.copy() if use_studio_cond else conditioner.copy()
        eff_cond.set_sampling_params(eff_steps, eff_tg, eff_sg, Int(seed))
        return ai_submit_kimodo_generation_async(
            self.app, self._kimodo_tok, self._kimodo_enc, self._kimodo_worker,
            self._kimodo_loaded_dir, self._kimodo_loaded_text_path, self._kimodo_loaded_tok_path,
            self._kimodo_worker_loads, self._kimodo_jobs, self._next_kimodo_job_id,
            self._last_kimodo_status, prompt, eff_frames, seed, model_dir, fps, eff_eid, e_bits,
            steps=eff_steps, text_guidance=eff_tg, spatial_guidance=eff_sg, conditioner=eff_cond,
        )

    def poll_kimodo_generation(mut self) -> Int:
        if not self._kimodo_worker or len(self._kimodo_jobs) == 0:
            return 0
        var completed_now = 0
        for i in range(len(self._kimodo_jobs)):
            if self._kimodo_jobs[i].completed:
                continue
            var slot = self._kimodo_jobs[i].slot
            var polled = self._kimodo_worker.value().poll_slot(self.app.pool, slot)
            if not polled:
                continue
            var clip = polled.take()
            var pr = self._kimodo_jobs[i].prompt
            var eid = self._kimodo_jobs[i].target_entity_id
            var fps = self._kimodo_jobs[i].fps
            var sd = self._kimodo_jobs[i].seed
            var u_onnx = self._kimodo_jobs[i].used_onnx
            var u_txt = self._kimodo_worker.value().last_slot_used_neural_encoder(slot)
            var enc_off = self._kimodo_worker.value().last_slot_encoded_off_thread(slot)
            var committed = self._commit_kimodo_clip(clip^, pr, eid, fps, sd, u_onnx, u_txt)
            self._kimodo_jobs[i].used_text_enc = u_txt
            self._kimodo_jobs[i].encoded_off_thread = enc_off
            self._kimodo_jobs[i].completed = True
            self._kimodo_jobs[i].ok = True
            self._kimodo_jobs[i].out_frames = committed[0]
            self._kimodo_jobs[i].out_channels = committed[1]
            self._kimodo_jobs[i].status = committed[2]
            completed_now += 1
        return completed_now

    def get_kimodo_job_status(
        mut self, job_id: Int
    ) -> Tuple[Bool, Bool, Int, Int, Bool, Int, String]:
        _ = self.poll_kimodo_generation()
        for i in range(len(self._kimodo_jobs)):
            if self._kimodo_jobs[i].job_id == job_id:
                ref j = self._kimodo_jobs[i]
                return (True, j.completed, j.out_frames, j.out_channels, j.used_onnx, j.target_entity_id, j.status)
        return (False, False, 0, 0, False, -1, "unknown job_id")

    def run_kimodo_generation(
        mut self, prompt: String, frames: Int = 60, seed: UInt32 = 1337,
        model_dir: String = "", fps: Float32 = Float32(30.0), target_entity_id: Int = -1,
        async_mode: Bool = False, steps: Int = -1, text_guidance: Float32 = Float32(-1.0),
        spatial_guidance: Float32 = Float32(-1.0), conditioner: KimodoConditioner = KimodoConditioner(),
    ) -> Tuple[Bool, Int, Int, Bool, String]:
        var sub = self.submit_kimodo_generation_async(
            prompt, frames, seed, model_dir, fps, target_entity_id,
            steps=steps, text_guidance=text_guidance, spatial_guidance=spatial_guidance, conditioner=conditioner,
        )
        if not sub[0] or async_mode:
            return sub
        var jid = sub[1]
        var slot = sub[2]
        if self._kimodo_worker:
            var waited = self._kimodo_worker.value().wait_slot(self.app.pool, slot)
            if waited:
                var clip = waited.take()
                var u_txt = self._kimodo_worker.value().last_slot_used_neural_encoder(slot)
                var enc_off = self._kimodo_worker.value().last_slot_encoded_off_thread(slot)
                for i in range(len(self._kimodo_jobs)):
                    if self._kimodo_jobs[i].job_id == jid:
                        var pr = self._kimodo_jobs[i].prompt
                        var eid = self._kimodo_jobs[i].target_entity_id
                        var jfps = self._kimodo_jobs[i].fps
                        var jsd = self._kimodo_jobs[i].seed
                        var u_onnx = self._kimodo_jobs[i].used_onnx
                        var committed = self._commit_kimodo_clip(clip^, pr, eid, jfps, jsd, u_onnx, u_txt)
                        self._kimodo_jobs[i].used_text_enc = u_txt
                        self._kimodo_jobs[i].encoded_off_thread = enc_off
                        self._kimodo_jobs[i].completed = True
                        self._kimodo_jobs[i].ok = True
                        self._kimodo_jobs[i].out_frames = committed[0]
                        self._kimodo_jobs[i].out_channels = committed[1]
                        self._kimodo_jobs[i].status = committed[2]
                        return (True, committed[0], committed[1], u_onnx, committed[2])
        return (False, 0, 0, sub[3], "failed")

    def box_pick_entities_visbuffer(
        mut self,
        rect: MarqueeSelectionRect,
        vis_w0: List[UInt32],
        vis_w1: List[UInt32],
        buf_w: Int,
        buf_h: Int,
        instance_to_entity: List[Int] = List[Int](),
    ) -> List[Int]:
        """Marquee box-pick directly against a GPU VisBuffer, filtering locked/hidden entities and updating selection."""
        var excluded = List[Int]()
        for i in range(len(self.entities)):
            if not self.is_alive_id(i) or self.entities[i].locked or not self.entities[i].visible:
                excluded.append(i)
        var hits = StudioViewportController.resolve_visbuffer_box_hits(
            rect, vis_w0, vis_w1, buf_w, buf_h, instance_to_entity, excluded
        )
        if not rect.additive and not rect.toggle:
            self.clear_selection()
        for k in range(len(hits)):
            if self.is_alive_id(hits[k]):
                self.select_entity(hits[k], multi_select=True, add_only=not rect.toggle)
        return hits^

    def capture_selected_transforms(self) -> List[SelectedTransformSnap]:
        var top_ids = self._top_level_selected_ids()
        var snaps = List[SelectedTransformSnap](capacity=len(top_ids))
        for i in range(len(top_ids)):
            var eid = top_ids[i]
            var e = self.resolve_entity(eid)
            if not e.valid() or self.is_entity_locked(eid):
                continue  # locked entities never move with the gizmo or nudges
            var lt = self.app.world.get[LocalTransform](e) if self.app.world.has[LocalTransform](e) else LocalTransform()
            var gt = self.app.world.get[GlobalTransform](e) if self.app.world.has[GlobalTransform](e) else GlobalTransform.from_local(lt)
            snaps.append(
                SelectedTransformSnap(
                    eid,
                    lt.translation,
                    lt.rotation,
                    lt.scale,
                    gt.translation,
                    gt.rotation,
                    gt.scale,
                    self.parent_of(eid),
                )
            )
        return snaps^

    def apply_gizmo_drag_selected(
        mut self,
        snaps: List[SelectedTransformSnap],
        pivot: Vec3,
        world_delta_pos: Vec3,
        world_dq_rot: Quat,
        scale_factor: Vec3,
        mode: Int,
        coalesce_key: UInt64 = 0,
        gizmo_rot: Quat = Quat.identity(),
        scale_snap: Float32 = 0.0,
    ) -> Bool:
        """`scale_snap > 0` snaps each scaled axis's resulting local scale to that step (sign kept)."""
        if len(snaps) == 0:
            return False
        var g_rot = gizmo_rot.normalized() if gizmo_rot.length_squared() > Float32(1.0e-8) else Quat.identity()
        var g_inv = g_rot.conjugate()

        var primary_id = self.selected_entity_id if self.selected_entity_id >= 0 else snaps[0].entity_id
        var single_delta = len(snaps) == 1 and self.is_alive_id(snaps[0].entity_id) and primary_id == snaps[0].entity_id
        var can_coalesce = (
            coalesce_key != 0
            and len(self.undo_stack) > 0
            and len(self.redo_stack) == 0
            and self.undo_stack[len(self.undo_stack) - 1].is_entity_delta == single_delta
            and self.undo_stack[len(self.undo_stack) - 1].op == TX_BATCH_EDIT
            and self.undo_stack[len(self.undo_stack) - 1].entity_id == primary_id
            and self.undo_stack[len(self.undo_stack) - 1].coalesce_key == coalesce_key
        )
        var before_delta = (
            self._capture_entity_delta_blob(primary_id)
            if (single_delta and not can_coalesce)
            else List[UInt8]()
        )
        var before_blob = (
            self._capture_world_blob()
            if ((not single_delta) and not can_coalesce)
            else List[UInt8]()
        )
        var prev_ids = self.selected_entity_ids.copy()
        var prev_primary = self.selected_entity_id
        var prev_anchor = self.selection_anchor_id

        var aff = List[Int](capacity=len(snaps))
        for i in range(len(snaps)):
            ref sn = snaps[i]
            var e = self.resolve_entity(sn.entity_id)
            if not e.valid():
                continue
            aff.append(sn.entity_id)

            var target_w_pos = sn.world_pos
            var target_w_rot = sn.world_rot
            var target_local_scl = sn.local_scl
            if mode == GIZMO_MODE_TRANSLATE:
                if isfinite(world_delta_pos.x) and isfinite(world_delta_pos.y) and isfinite(world_delta_pos.z):
                    target_w_pos = sn.world_pos + world_delta_pos
            elif mode == GIZMO_MODE_ROTATE:
                if (
                    isfinite(pivot.x) and isfinite(pivot.y) and isfinite(pivot.z)
                    and isfinite(world_dq_rot.x) and isfinite(world_dq_rot.y)
                    and isfinite(world_dq_rot.z) and isfinite(world_dq_rot.w)
                ):
                    var rel = sn.world_pos - pivot
                    target_w_pos = pivot + world_dq_rot.rotate(rel)
                    target_w_rot = world_dq_rot.multiply(sn.world_rot).normalized()
            elif mode == GIZMO_MODE_SCALE:
                var sx_f = scale_factor.x if isfinite(scale_factor.x) else Float32(1.0)
                var sy_f = scale_factor.y if isfinite(scale_factor.y) else Float32(1.0)
                var sz_f = scale_factor.z if isfinite(scale_factor.z) else Float32(1.0)
                var lx = sn.local_scl.x * sx_f
                var ly = sn.local_scl.y * sy_f
                var lz = sn.local_scl.z * sz_f
                # Sign-preserving clamp: a mirrored (negative-scale) object stays mirrored.
                target_local_scl = Vec3(
                    studio_signed_scale(lx, sn.local_scl.x, scale_snap if sx_f != Float32(1.0) else Float32(0.0)),
                    studio_signed_scale(ly, sn.local_scl.y, scale_snap if sy_f != Float32(1.0) else Float32(0.0)),
                    studio_signed_scale(lz, sn.local_scl.z, scale_snap if sz_f != Float32(1.0) else Float32(0.0)),
                )
                if len(snaps) > 1 and isfinite(pivot.x) and isfinite(pivot.y) and isfinite(pivot.z):
                    # A multi-selection scales as a group: positions spread from the pivot along the
                    # gizmo axes, instead of every object growing in place.
                    var rel_g = g_inv.rotate(sn.world_pos - pivot)
                    var moved = pivot + g_rot.rotate(Vec3(rel_g.x * sx_f, rel_g.y * sy_f, rel_g.z * sz_f))
                    if isfinite(moved.x) and isfinite(moved.y) and isfinite(moved.z):
                        target_w_pos = moved

            var new_lt = LocalTransform(target_w_pos, target_w_rot, target_local_scl)
            if sn.parent_id >= 0:
                var pe = self.resolve_entity(sn.parent_id)
                if pe.valid():
                    var pgt_opt = self.app.world.get_ptr[GlobalTransform](pe)
                    if pgt_opt:
                        ref pgt = pgt_opt.value()[unsafe_offset=0]
                        var inv_q = pgt.rotation.conjugate()
                        var lp = inv_q.rotate(target_w_pos - pgt.translation)
                        var sx = pgt.scale.x if abs(pgt.scale.x) > Float32(1.0e-6) else Float32(1.0)
                        var sy = pgt.scale.y if abs(pgt.scale.y) > Float32(1.0e-6) else Float32(1.0)
                        var sz = pgt.scale.z if abs(pgt.scale.z) > Float32(1.0e-6) else Float32(1.0)
                        new_lt = LocalTransform(
                            Vec3(lp.x / sx, lp.y / sy, lp.z / sz),
                            (inv_q * target_w_rot).normalized(),
                            target_local_scl,
                        )
            _ = self.app.world.insert[LocalTransform](e, new_lt)

        if len(aff) == 0:
            return False

        if mode == GIZMO_MODE_TRANSLATE:
            var mag = world_delta_pos.length()
            if isfinite(mag) and mag > Float32(1.0e-4):
                var sgn = String("+") if (world_delta_pos.x + world_delta_pos.y + world_delta_pos.z) >= Float32(0.0) else String("-")
                self.viewport_ctrl.gizmo.drag_delta_text = sgn + _fmt_f32_2dp(mag) + "m"
        elif mode == GIZMO_MODE_ROTATE:
            var w_clamped = max(Float32(-1.0), min(Float32(1.0), abs(world_dq_rot.w)))
            var ang_deg = Float32(2.0) * Float32(acos(Float64(w_clamped))) * (Float32(180.0) / PI)
            if isfinite(ang_deg) and ang_deg > Float32(0.05):
                self.viewport_ctrl.gizmo.drag_delta_text = _fmt_f32_2dp(ang_deg) + "°"
        elif mode == GIZMO_MODE_SCALE:
            var avg_s = (scale_factor.x + scale_factor.y + scale_factor.z) / Float32(3.0)
            if isfinite(avg_s) and abs(avg_s - Float32(1.0)) > Float32(1.0e-3):
                self.viewport_ctrl.gizmo.drag_delta_text = _fmt_f32_2dp(avg_s) + "x"

        if single_delta:
            self._sync_ecs_and_physics_entity(primary_id)
            self._record_entity_delta_tx(
                TX_BATCH_EDIT,
                primary_id,
                before_delta^,
                prev_ids,
                prev_primary,
                prev_anchor,
                "Transform Selected",
                coalesce_key=coalesce_key,
            )
            return True

        self._sync_ecs_and_physics()
        self._record_world_tx(
            TX_BATCH_EDIT,
            primary_id,
            aff^,
            before_blob^,
            prev_ids,
            prev_primary,
            prev_anchor,
            "Transform Selected",
            coalesce_key=coalesce_key,
        )
        return True

    def bulk_translate_selected(mut self, delta: Vec3, coalesce_key: UInt64 = 0) -> Bool:
        var snaps = self.capture_selected_transforms()
        if len(snaps) == 0:
            return False
        var piv = self.selection_gizmo_pivot()
        return self.apply_gizmo_drag_selected(
            snaps,
            piv[1],
            delta,
            Quat(0.0, 0.0, 0.0, 1.0),
            Vec3(1.0, 1.0, 1.0),
            GIZMO_MODE_TRANSLATE,
            coalesce_key=coalesce_key,
        )

    def bulk_rotate_selected(mut self, delta_euler_deg: Vec3, coalesce_key: UInt64 = 0) -> Bool:
        """Applies a bulk Euler-degree rotation delta around the selection pivot with undo support."""
        var snaps = self.capture_selected_transforms()
        if len(snaps) == 0:
            return False
        var piv = self.selection_gizmo_pivot()
        var deg2rad = PI / Float32(180.0)
        var qx = Quat.from_axis_angle(Vec3(1.0, 0.0, 0.0), delta_euler_deg.x * deg2rad)
        var qy = Quat.from_axis_angle(Vec3(0.0, 1.0, 0.0), delta_euler_deg.y * deg2rad)
        var qz = Quat.from_axis_angle(Vec3(0.0, 0.0, 1.0), delta_euler_deg.z * deg2rad)
        var dq = qy.multiply(qx).multiply(qz).normalized()
        return self.apply_gizmo_drag_selected(
            snaps,
            piv[1],
            Vec3(),
            dq,
            Vec3(1.0, 1.0, 1.0),
            GIZMO_MODE_ROTATE,
            coalesce_key=coalesce_key,
        )

    def bulk_scale_selected(mut self, scale_factor: Vec3, coalesce_key: UInt64 = 0) -> Bool:
        """Applies a bulk multiplicative scale factor across selected entities with undo support."""
        var snaps = self.capture_selected_transforms()
        if len(snaps) == 0:
            return False
        var piv = self.selection_gizmo_pivot()
        return self.apply_gizmo_drag_selected(
            snaps,
            piv[1],
            Vec3(),
            Quat(0.0, 0.0, 0.0, 1.0),
            scale_factor,
            GIZMO_MODE_SCALE,
            coalesce_key=coalesce_key,
        )

    def compute_selection_mixed_flags(self) -> Tuple[Bool, Bool, Bool, Bool, Bool, Bool, Bool]:
        """Returns `(mixed_pos, mixed_rot, mixed_scale, mixed_color, mixed_roughness, mixed_metallic, mixed_visible)`
        across `selected_entity_ids` so the multi-entity Inspector renders `—` for differing fields."""
        var alive_ids = List[Int]()
        for i in range(len(self.selected_entity_ids)):
            var eid = self.selected_entity_ids[i]
            if self.is_alive_id(eid):
                alive_ids.append(eid)
        if len(alive_ids) <= 1:
            return (False, False, False, False, False, False, False)
        ref a = self.entities[alive_ids[0]]
        var m_pos = False
        var m_rot = False
        var m_scl = False
        var m_col = False
        var m_rgh = False
        var m_met = False
        var m_vis = False
        var eps = Float32(1.0e-3)
        for i in range(1, len(alive_ids)):
            ref b = self.entities[alive_ids[i]]
            if (a.translation - b.translation).length() > eps:
                m_pos = True
            var qdot = abs(a.rotation.x * b.rotation.x + a.rotation.y * b.rotation.y + a.rotation.z * b.rotation.z + a.rotation.w * b.rotation.w)
            if qdot < Float32(0.9999):
                m_rot = True
            if (a.scale - b.scale).length() > eps:
                m_scl = True
            if (a.base_color - b.base_color).length() > eps:
                m_col = True
            if abs(a.roughness - b.roughness) > eps:
                m_rgh = True
            if abs(a.metallic - b.metallic) > eps:
                m_met = True
            if a.visible != b.visible:
                m_vis = True
        return (m_pos, m_rot, m_scl, m_col, m_rgh, m_met, m_vis)

    # ---- Complete Prefab Workflow (Create / Edit Stage / Apply / Revert / Unpack) ----

    def _resolve_prefab_disk_path(self, ref_or_path: String) -> String:
        """Confines a prefab path strictly inside `self.project_root` (rejecting `..`, symlinks/hidden
        config segments, and absolute paths outside the workspace root)."""
        if ref_or_path.byte_length() == 0:
            return String("")
        var root = self.project_root if self.project_root.byte_length() > 0 else String(".")
        try:
            var cp = resolve_confined_path(root, ref_or_path)
            return cp.abs()
        except:
            return String("")

    def _populate_prefab_node_all_components(self, mut pf: Prefab, slot: Int, e: Entity):
        """Serializes ALL registered components on `e` (built-in and custom POD schemas) into
        `pf.nodes[slot]`, excluding derived transforms and `PrefabInstanceComponent`."""
        if not e.valid() or slot < 0 or slot >= len(pf.nodes):
            return
        var sorted_idx = self.registry.sorted_entry_indices()
        for si in range(len(sorted_idx)):
            var ci = sorted_idx[si]
            var sname = self.registry.entries[ci].schema_name
            if (
                sname == String(PrefabInstanceComponent.SCHEMA_NAME)
                or sname == String(GlobalTransform.SCHEMA_NAME)
                or sname == String(PrevGlobalTransform.SCHEMA_NAME)
            ):
                continue
            if self.registry.has_on_entity(ci, self.app.world, e):
                var comp_json = String("")
                if self.registry.write_entity_json(ci, self.app.world, e, comp_json) and comp_json.byte_length() > 0:
                    pf.nodes[slot].set_raw_component(sname, comp_json)
        # Ensure core transform/material/mesh components are always captured even if unregistered
        if self.app.world.has[LocalTransform](e):
            pf.set_component[LocalTransform](slot, self.app.world.get[LocalTransform](e))
        if self.app.world.has[MaterialOverrideComponent](e):
            pf.set_component[MaterialOverrideComponent](slot, self.app.world.get[MaterialOverrideComponent](e))
        if self.app.world.has[MeshRendererComponent](e):
            pf.set_component[MeshRendererComponent](slot, self.app.world.get[MeshRendererComponent](e))

    def _prefab_rel_ref(self, path_or_rel: String, pname: String) -> AssetRef:
        var rel = path_or_rel
        if self.project_root.byte_length() > 0 and rel.startswith(self.project_root + "/"):
            var stripped = String(rel[byte = self.project_root.byte_length() + 1 :])
            rel = stripped^
        var r = AssetRef.from_path(rel)
        if r.rel_path.byte_length() == 0:
            r = AssetRef.from_path("assets/prefabs/" + pname + ".flprefab")
        return r^

    def create_prefab_from_selection(
        mut self,
        out_path: String = "",
        prefab_name: String = "",
    ) -> Tuple[Bool, String]:
        """Creates a `.flprefab` asset from the current selection hierarchy (preserving ALL serialized
        components) and links instances via `PrefabInstanceComponent`."""
        self._normalize_selection_from_primary()
        var sel = List[Int]()
        for i in range(len(self.selected_entity_ids)):
            var eid = self.selected_entity_ids[i]
            if self.is_alive_id(eid):
                sel.append(eid)
        if len(sel) == 0:
            return (False, String(""))
        var root_eid = self.selected_entity_id if self.is_alive_id(self.selected_entity_id) else sel[0]
        var pname = prefab_name if prefab_name.byte_length() > 0 else self.entities[root_eid].name
        if pname.byte_length() == 0:
            pname = String("Prefab")
        var pf = Prefab(pname)
        var eid_to_slot = Dict[Int, Int]()
        for i in range(len(sel)):
            var eid = sel[i]
            var pslot = -1
            var pid = self.parent_of(eid)
            if pid in eid_to_slot:
                try:
                    pslot = eid_to_slot[pid]
                except:
                    pslot = -1
            var slot = pf.add_node(self.entities[eid].name, pslot)
            eid_to_slot[eid] = slot
            var e = self.resolve_entity(eid)
            if e.valid():
                self._populate_prefab_node_all_components(pf, slot, e)
        var target_rel = out_path if out_path.byte_length() > 0 else ("assets/prefabs/" + pname + ".flprefab")
        var disk_path = self._resolve_prefab_disk_path(target_rel)
        if disk_path.byte_length() == 0:
            self.push_toast("Prefab path rejected (outside workspace root)", 2, 3.0)
            return (False, String(""))
        var pdir = parent_directory(disk_path)
        if pdir.byte_length() > 0 and pdir != ".":
            _ = make_dirs(pdir)
        if not save_flprefab_file(disk_path, pf):
            return (False, String(""))
        var pf_ref = self._prefab_rel_ref(target_rel, pname)
        self.registry.ensure_registered_in_world(self.app.world)
        for i in range(len(sel)):
            var eid = sel[i]
            var e = self.resolve_entity(eid)
            if e.valid():
                var slot: Int
                try:
                    slot = eid_to_slot[eid]
                except:
                    slot = 0
                _ = self.app.world.insert[PrefabInstanceComponent](e, PrefabInstanceComponent(pname, pf_ref.copy(), slot))
        self.last_prefab_entry = pf_ref.rel_path
        self.push_toast("Created Prefab: " + pname, 0, 2.0)
        return (True, disk_path)

    def enter_prefab_edit_stage(mut self, prefab_path: String) -> Bool:
        """Enters an isolated Prefab Edit Stage for `prefab_path`, stashing the active scene and
        undo/redo stack BEFORE clearing, and restoring automatically if instantiation fails."""
        if prefab_path.byte_length() == 0:
            return False
        var disk_path = self._resolve_prefab_disk_path(prefab_path)
        if disk_path.byte_length() == 0:
            self.push_toast("Prefab path rejected (outside workspace root)", 2, 3.0)
            return False
        var pf: Prefab
        try:
            pf = load_flprefab_file(disk_path)
        except:
            return False
        if len(pf.nodes) == 0:
            return False

        # Snapshot the live world BEFORE clearing anything so failure can never lose scene data.
        var snapshot_blob = self._capture_world_blob()
        if len(snapshot_blob) == 0:
            return False
        var prev_active = self.prefab_edit_active
        var prev_path = self.prefab_edit_path
        if not prev_active:
            self.prefab_edit_return_scene_blob = snapshot_blob.copy()
            self.prefab_edit_saved_undo = self.undo_stack.copy()
            self.prefab_edit_saved_redo = self.redo_stack.copy()
            self.prefab_edit_saved_dirty = self.dirty
            self.prefab_edit_saved_tx_id = self._saved_tx_id
            self.undo_stack.clear()
            self.redo_stack.clear()

        # Clear current entities and instantiate the prefab cleanly inside the isolated stage
        var to_despawn = List[Int]()
        for i in range(len(self.entities)):
            if self.is_alive_id(i):
                to_despawn.append(i)
        for i in range(len(to_despawn)):
            var e = self.resolve_entity(to_despawn[i])
            if e.valid():
                _ = self.app.world.despawn(e)
        var pf_ref = self._prefab_rel_ref(prefab_path, pf.name)
        var spawned = List[Entity]()
        var inst_ok = True
        try:
            spawned = pf.instantiate(self.app.world, self.registry, prefab_ref=pf_ref)
        except:
            inst_ok = False

        if not inst_ok or len(spawned) == 0:
            # Automatic atomic rollback of the main scene & undo stack on instantiation failure!
            _ = self._restore_world_blob(snapshot_blob)
            if not prev_active:
                self.undo_stack = self.prefab_edit_saved_undo.copy()
                self.redo_stack = self.prefab_edit_saved_redo.copy()
                self.dirty = self.prefab_edit_saved_dirty
                self._saved_tx_id = self.prefab_edit_saved_tx_id
                self.prefab_edit_saved_undo.clear()
                self.prefab_edit_saved_redo.clear()
                self.prefab_edit_return_scene_blob.clear()
                self.prefab_edit_active = False
                self.prefab_edit_path = String("")
            else:
                self.prefab_edit_active = prev_active
                self.prefab_edit_path = prev_path
            self._sync_ecs_and_physics()
            self.push_toast("Prefab Edit Stage failed; restored main scene", 2, 3.0)
            return False

        self.prefab_edit_active = True
        self.prefab_edit_path = prefab_path
        self._sync_ecs_and_physics()
        for i in range(len(self.entities)):
            if self.is_alive_id(i):
                self.select_entity(i)
                break
        self.push_toast("Editing Prefab Stage: " + pf.name, 0, 2.0)
        return True

    def exit_prefab_edit_stage(mut self, save_changes: Bool = True) -> Bool:
        """Exits the Prefab Edit Stage, optionally saving all components back to `.flprefab` and
        restoring the main scene and isolated undo/redo stacks."""
        if not self.prefab_edit_active:
            return False
        if save_changes and self.prefab_edit_path.byte_length() > 0:
            var all_ids = List[Int]()
            for i in range(len(self.entities)):
                if self.is_alive_id(i):
                    all_ids.append(i)
            if len(all_ids) > 0:
                self.selected_entity_ids = all_ids^
                self.selected_entity_id = self.selected_entity_ids[0]
                var save_p = self.prefab_edit_path
                _ = self.create_prefab_from_selection(save_p)
        if len(self.prefab_edit_return_scene_blob) > 0:
            var blob = self.prefab_edit_return_scene_blob.copy()
            _ = self._restore_world_blob(blob)
            self._sync_ecs_and_physics()
        self.undo_stack = self.prefab_edit_saved_undo.copy()
        self.redo_stack = self.prefab_edit_saved_redo.copy()
        self.dirty = self.prefab_edit_saved_dirty
        self._saved_tx_id = self.prefab_edit_saved_tx_id
        self.prefab_edit_saved_undo.clear()
        self.prefab_edit_saved_redo.clear()
        self.prefab_edit_active = False
        self.prefab_edit_path = String("")
        self.prefab_edit_return_scene_blob.clear()
        self.push_toast("Exited Prefab Edit Stage", 0, 1.8)
        return True

    def apply_prefab_overrides(mut self, entity_id: Int = -1) -> Bool:
        """Writes live entity component overrides (all registered components) back to its source `.flprefab` asset and clears instance overrides."""
        var eid = entity_id if entity_id >= 0 else self.selected_entity_id
        if not self.is_alive_id(eid):
            return False
        var e = self.resolve_entity(eid)
        if not e.valid() or not self.app.world.has[PrefabInstanceComponent](e):
            return False
        var pcomp = self.app.world.get[PrefabInstanceComponent](e)
        var pf_path = self._resolve_prefab_disk_path(pcomp.prefab_ref.rel_path)
        if pf_path.byte_length() == 0:
            return False
        var pf: Prefab
        try:
            pf = load_flprefab_file(pf_path)
        except:
            return False
        var slot = pcomp.node_slot
        if slot < 0 or slot >= len(pf.nodes):
            slot = 0
        if slot < len(pf.nodes):
            self._populate_prefab_node_all_components(pf, slot, e)
        if not save_flprefab_file(pf_path, pf):
            return False
        var p_mut = self.app.world.get_ptr_mut[PrefabInstanceComponent](e)
        if p_mut:
            p_mut.value()[unsafe_offset=0].overrides.clear()
        self.push_toast("Applied Prefab Overrides -> " + pf.name, 0, 2.0)
        return True

    def revert_prefab_overrides(mut self, entity_id: Int = -1) -> Bool:
        """Reverts an entity's transform/material components back to its `.flprefab` baseline and clears overrides."""
        var eid = entity_id if entity_id >= 0 else self.selected_entity_id
        if not self.is_alive_id(eid):
            return False
        var e = self.resolve_entity(eid)
        if not e.valid() or not self.app.world.has[PrefabInstanceComponent](e):
            return False
        var pcomp = self.app.world.get[PrefabInstanceComponent](e)
        var pf_path = self._resolve_prefab_disk_path(pcomp.prefab_ref.rel_path)
        if pf_path.byte_length() == 0:
            return False
        var pf: Prefab
        try:
            pf = load_flprefab_file(pf_path)
        except:
            return False
        var slot = pcomp.node_slot
        if slot < 0 or slot >= len(pf.nodes):
            slot = 0
        if slot >= len(pf.nodes):
            return False
        ref node = pf.nodes[slot]
        for ci in range(len(node.schema_names)):
            var sname = node.schema_names[ci]
            var payload = node.json_payloads[ci]
            var pbytes = List[UInt8](capacity=payload.byte_length())
            for pb in payload.as_bytes():
                pbytes.append(pb)
            var pdoc = parse_json(pbytes)
            if not pdoc.valid or pdoc.root < 0:
                continue
            if sname == String(LocalTransform.SCHEMA_NAME):
                try:
                    var lt = LocalTransform.read_json(pdoc, pdoc.root)
                    _ = self.app.world.insert[LocalTransform](e, lt)
                except:
                    pass
            elif sname == String(MaterialOverrideComponent.SCHEMA_NAME):
                try:
                    var mat = MaterialOverrideComponent.read_json(pdoc, pdoc.root)
                    _ = self.app.world.insert[MaterialOverrideComponent](e, mat^)
                except:
                    pass
        var p_mut = self.app.world.get_ptr_mut[PrefabInstanceComponent](e)
        if p_mut:
            p_mut.value()[unsafe_offset=0].overrides.clear()
        self._sync_ecs_and_physics()
        self.push_toast("Reverted Prefab Instance: " + pf.name, 0, 2.0)
        return True

    def unpack_prefab(mut self, entity_id: Int = -1) -> Bool:
        """Unpacks a prefab instance (removing `PrefabInstanceComponent` from the root & descendants)."""
        var eid = entity_id if entity_id >= 0 else self.selected_entity_id
        if not self.is_alive_id(eid):
            return False
        var e = self.resolve_entity(eid)
        if not e.valid() or not self.app.world.has[PrefabInstanceComponent](e):
            return False
        var before_blob = self._capture_world_blob()
        var prev_ids = self.selected_entity_ids.copy()
        var prev_primary = self.selected_entity_id
        var prev_anchor = self.selection_anchor_id
        var aff = List[Int]()
        var queue = List[Int]()
        queue.append(eid)
        while len(queue) > 0:
            var cur = queue.pop(0)
            var ce = self.resolve_entity(cur)
            if ce.valid() and self.app.world.has[PrefabInstanceComponent](ce):
                _ = self.app.world.remove[PrefabInstanceComponent](ce)
                aff.append(cur)
            for i in range(len(self.entities)):
                if self.is_alive_id(i) and self.parent_of(i) == cur:
                    queue.append(i)
        if len(aff) == 0:
            return False
        self._sync_ecs_and_physics()
        self._record_world_tx(
            TX_BATCH_EDIT, eid, aff^, before_blob^, prev_ids, prev_primary, prev_anchor, "Unpack Prefab"
        )
        self.push_toast("Unpacked Prefab", 0, 1.8)
        return True

    def bulk_patch_field(
        mut self,
        field_name: String,
        new_val: InspectedField,
        coalesce_key: UInt64 = 0,
    ) -> Int:
        self._normalize_selection_from_primary()
        var targets = List[Int]()
        for i in range(len(self.selected_entity_ids)):
            if self.is_alive_id(self.selected_entity_ids[i]):
                targets.append(self.selected_entity_ids[i])
        if len(targets) == 0:
            return 0

        var primary_id = self.selected_entity_id if self.selected_entity_id >= 0 else targets[0]
        var can_coalesce = (
            coalesce_key != 0
            and len(self.undo_stack) > 0
            and len(self.redo_stack) == 0
            and self.undo_stack[len(self.undo_stack) - 1].op == TX_BATCH_EDIT
            and self.undo_stack[len(self.undo_stack) - 1].entity_id == primary_id
            and self.undo_stack[len(self.undo_stack) - 1].coalesce_key == coalesce_key
        )
        var before_blob = List[UInt8]() if can_coalesce else self._capture_world_blob()
        var prev_ids = self.selected_entity_ids.copy()
        var prev_primary = self.selected_entity_id
        var prev_anchor = self.selection_anchor_id

        var patched = 0
        for i in range(len(targets)):
            var eid = targets[i]
            var v = self.entities[eid].copy()
            var vis = FieldVisitor.for_patch(field_name, new_val)
            v.inspect_fields(vis)
            if vis.mutated and self._apply_view_to_world(eid, v):
                patched += 1

        if patched > 0:
            self._sync_ecs_and_physics()
            self._record_world_tx(
                TX_BATCH_EDIT,
                primary_id,
                targets^,
                before_blob^,
                prev_ids,
                prev_primary,
                prev_anchor,
                "Bulk Patch " + field_name,
                coalesce_key=coalesce_key,
            )
        return patched

    def configure_entity_npr_cel(
        mut self,
        entity_id: Int,
        cel_shadow_tint: Vec3 = Vec3(0.55, 0.38, 0.44),
        cel_outline_width_px: Float32 = 2.0,
        cel_outline_color: Vec3 = Vec3(0.015, 0.012, 0.018),
        cel_rim_color: Vec3 = Vec3(0.45, 0.52, 0.68),
        cel_hair_halo: Float32 = 0.0,
        anim_step_hz: Float32 = 0.0,
        smear_stretch: Float32 = 1.0,
        coalesce_key: UInt64 = 0,
    ) -> Bool:
        if not self.is_alive_id(entity_id):
            return False
        var v = self.entities[entity_id].copy()
        v.shading_mode = SHADING_NPR_CEL
        v.cel_shadow_tint = Vec3(
            cel_shadow_tint.x if isfinite(cel_shadow_tint.x) else Float32(0.55),
            cel_shadow_tint.y if isfinite(cel_shadow_tint.y) else Float32(0.38),
            cel_shadow_tint.z if isfinite(cel_shadow_tint.z) else Float32(0.44),
        )
        var ow = cel_outline_width_px if isfinite(cel_outline_width_px) else Float32(2.0)
        v.cel_outline_width_px = max(Float32(0.0), min(Float32(24.0), ow))
        v.cel_outline_color = Vec3(
            cel_outline_color.x if isfinite(cel_outline_color.x) else Float32(0.015),
            cel_outline_color.y if isfinite(cel_outline_color.y) else Float32(0.012),
            cel_outline_color.z if isfinite(cel_outline_color.z) else Float32(0.018),
        )
        v.cel_rim_color = Vec3(
            cel_rim_color.x if isfinite(cel_rim_color.x) else Float32(0.45),
            cel_rim_color.y if isfinite(cel_rim_color.y) else Float32(0.52),
            cel_rim_color.z if isfinite(cel_rim_color.z) else Float32(0.68),
        )
        var hh = cel_hair_halo if isfinite(cel_hair_halo) else Float32(0.0)
        var hz = anim_step_hz if isfinite(anim_step_hz) else Float32(0.0)
        var sm = smear_stretch if isfinite(smear_stretch) else Float32(1.0)
        v.cel_hair_halo = max(Float32(0.0), hh)
        v.anim_step_hz = max(Float32(0.0), hz)
        v.smear_stretch = max(Float32(0.55), min(Float32(3.2), sm))
        return self.commit_node_edit(entity_id, v^, "Configure NPR Cel", coalesce_key)

    def configure_entity_stylized_vfx(
        mut self,
        entity_id: Int,
        vfx_erosion: Float32 = 0.35,
        vfx_scroll_speed: Float32 = 3.2,
        vfx_core_color: Vec3 = Vec3(8.5, 6.2, 2.2),
        vfx_edge_color: Vec3 = Vec3(4.2, 0.30, 0.04),
        anim_step_hz: Float32 = 0.0,
        smear_stretch: Float32 = 1.0,
        coalesce_key: UInt64 = 0,
    ) -> Bool:
        if not self.is_alive_id(entity_id):
            return False
        var v = self.entities[entity_id].copy()
        v.shading_mode = SHADING_STYLIZED_VFX
        var er = vfx_erosion if isfinite(vfx_erosion) else Float32(0.35)
        v.vfx_erosion = max(Float32(0.0), min(Float32(1.0), er))
        v.vfx_scroll_speed = vfx_scroll_speed if isfinite(vfx_scroll_speed) else Float32(3.2)
        v.vfx_core_color = Vec3(
            vfx_core_color.x if isfinite(vfx_core_color.x) else Float32(8.5),
            vfx_core_color.y if isfinite(vfx_core_color.y) else Float32(6.2),
            vfx_core_color.z if isfinite(vfx_core_color.z) else Float32(2.2),
        )
        v.vfx_edge_color = Vec3(
            vfx_edge_color.x if isfinite(vfx_edge_color.x) else Float32(4.2),
            vfx_edge_color.y if isfinite(vfx_edge_color.y) else Float32(0.30),
            vfx_edge_color.z if isfinite(vfx_edge_color.z) else Float32(0.04),
        )
        var hz = anim_step_hz if isfinite(anim_step_hz) else Float32(0.0)
        var sm = smear_stretch if isfinite(smear_stretch) else Float32(1.0)
        v.anim_step_hz = max(Float32(0.0), hz)
        v.smear_stretch = max(Float32(0.55), min(Float32(3.2), sm))
        return self.commit_node_edit(entity_id, v^, "Configure Stylized VFX", coalesce_key)

    def attach_static_bvh_collider(mut self, entity_id: Int, var bvh: Bvh8MeshCollider):
        var e = self.resolve_entity(entity_id)
        if not e.valid():
            return
        var slot = len(self.static_bvh_colliders)
        self.static_bvh_colliders.append(bvh^)
        var meta_opt = self.app.world.get_ptr_mut[StudioEntityMetaComponent](e)
        if meta_opt:
            meta_opt.value()[unsafe_offset=0].collider_kind = COLLIDER_STATIC_MESH
            meta_opt.value()[unsafe_offset=0].bvh_slot = slot
        self._sync_compat_view()

    def can_undo(self) -> Bool:
        return len(self.undo_stack) > 0

    def can_redo(self) -> Bool:
        return len(self.redo_stack) > 0

    def undo(mut self) -> Bool:
        if self.pie.mode != PIE_STOPPED or len(self.undo_stack) == 0:
            return False
        if self._time_travel_blocks_edit():
            return False
        self._int_edit_wid = UInt64(0)
        self._int_edit_entity_id = -1
        self._int_edit_buf = ""
        var tx = self.undo_stack.pop()
        var tx_agent_id = tx.agent_id
        var tx_entity_id = tx.entity_id
        var tx_label = tx.label
        var ename = self._entity_name_if_alive(tx_entity_id)
        if not self._restore_tx_state(tx, use_after=False):
            self.undo_stack.append(tx^)
            return False
        self._restore_selection(tx.prev_selected_ids, tx.prev_selected_id, tx.prev_anchor_id)
        if tx.changes_scene_path:
            self.scene_file_path = tx.prev_scene_path
            self._saved_tx_id = tx.prev_saved_tx_id  # clean again only if it was clean before the load
            self._reset_pie_tweaks_for_scene()
        if tx.changes_art_view:
            self.fov_y_deg = tx.prev_fov_y_deg
            self.look_at(tx.prev_cam_pos, tx.prev_cam_target)
            self.art_env = tx.prev_art_env.copy()
            var prev_sup_u = self._suppress_undo_record
            self._suppress_undo_record = True
            self.apply_art_env_to_renderer()
            self._suppress_undo_record = prev_sup_u
            self._sync_art_camera_to_render_plugin()
        self.invalidate_capture_cache()
        var undo_ms = UInt64(max(1, Int(self.ui_time_sec * Float32(1000.0))))
        _ = self.coop_bridge.emit_tx_undo_op(tx, undo_ms)
        self.redo_stack.append(tx^)
        self._refresh_dirty_from_history()
        if self._active_tx_agent_id == 0 and tx_agent_id != 0:
            if ename.byte_length() == 0:
                ename = self._entity_name_if_alive(tx_entity_id)
            self._record_user_undo_redo_note("Undid", tx_label, ename)
        return True

    def redo(mut self) -> Bool:
        if self.pie.mode != PIE_STOPPED or len(self.redo_stack) == 0:
            return False
        if self._time_travel_blocks_edit():
            return False
        self._int_edit_wid = UInt64(0)
        self._int_edit_entity_id = -1
        self._int_edit_buf = ""
        var tx = self.redo_stack.pop()
        var tx_agent_id = tx.agent_id
        var tx_entity_id = tx.entity_id
        var tx_label = tx.label
        var ename = self._entity_name_if_alive(tx_entity_id)
        if not self._restore_tx_state(tx, use_after=True):
            self.redo_stack.append(tx^)
            return False
        self._restore_selection(tx.next_selected_ids, tx.next_selected_id, tx.next_anchor_id)
        var redo_clean = tx.changes_scene_path and tx.load_leaves_clean
        if tx.changes_scene_path:
            self.scene_file_path = tx.next_scene_path
            self._reset_pie_tweaks_for_scene()
        if tx.changes_art_view:
            self.fov_y_deg = tx.next_fov_y_deg
            self.look_at(tx.next_cam_pos, tx.next_cam_target)
            self.art_env = tx.next_art_env.copy()
            var prev_sup_r = self._suppress_undo_record
            self._suppress_undo_record = True
            self.apply_art_env_to_renderer()
            self._suppress_undo_record = prev_sup_r
            self._sync_art_camera_to_render_plugin()
        self.invalidate_capture_cache()
        var redo_ms = UInt64(max(1, Int(self.ui_time_sec * Float32(1000.0))))
        _ = self.coop_bridge.emit_tx_redo_op(tx, redo_ms)
        # Redo keeps the entry's original origin: whoever triggers the redo, it is still the edit of
        # whoever made it (an agent's MCP redo must not relabel the user's work as the agent's).
        var keep_agent = self._active_tx_agent_id
        var keep_step = self._active_tx_step_id
        self._active_tx_agent_id = 0
        self._active_tx_step_id = UInt64(0)
        self._push_undo(tx^)
        self._active_tx_agent_id = keep_agent
        self._active_tx_step_id = keep_step
        if redo_clean:
            self._saved_tx_id = self._top_tx_id()  # re-applying a load matches the loaded file again
        self._refresh_dirty_from_history()
        if keep_agent == 0 and tx_agent_id != 0:
            if ename.byte_length() == 0:
                ename = self._entity_name_if_alive(tx_entity_id)
            self._record_user_undo_redo_note("Redid", tx_label, ename)
        return True

    # ---- Deterministic `PhysicsWorld` Step, Editor Frame Render & Analytical/Physics Raycast ----

    def _advance_frame_time(mut self, dt: Float32, clamp_max: Bool = True) -> Float32:
        return pie_advance_frame_time(self.app, dt, clamp_max)

    def _capture_pie_trigger_events(mut self):
        pie_capture_trigger_events(self.app, self.pie.mode, self._pie_trigger_buffer, self._pie_trigger_drain_cursor)

    def _reset_pie_trigger_buffer(mut self):
        pie_reset_trigger_buffer(self.app, self._pie_trigger_buffer, self._pie_trigger_drain_cursor)

    def _invoke_event_swap_hooks(mut self):
        pie_invoke_event_swap_hooks(self.app, self.pie.mode, self._pie_trigger_buffer, self._pie_trigger_drain_cursor)

    def step_simulation(
        mut self,
        ticks: Int = 1,
        dt: Float32 = Float32(1.0 / 60.0),
        step_gameplay_plugin: Bool = False,
    ) -> Int:
        if ticks <= 0:
            return 0
        self._ensure_ground_plane()
        var res = pie_step_simulation(
            self.app,
            self.hot_reload_host,
            self.pie.mode,
            self.sim_tick,
            self._pie_trigger_buffer,
            self._pie_trigger_drain_cursor,
            ticks,
            dt,
            step_gameplay_plugin,
        )
        if res[1]:
            self._sync_registered_pod_schemas()
        self._sync_compat_view()
        return res[0]

    def _compute_pie_tweak_scene_defaults(mut self) -> Tuple[Float32, Float32, Float32]:
        return pie_compute_tweak_scene_defaults(self.app.world, self.gravity.y, self.fov_y_deg)

    def _refresh_pie_tweak_default(mut self, name: String, raw_default: Float32):
        pie_refresh_tweak_default(self.pie_tweaks, name, raw_default)

    def _seed_pie_tweaks(mut self):
        pie_seed_tweaks(
            self.app.world,
            self.pie_tweaks,
            self._pie_tweaks_seeded,
            self._pie_tweaks_applied_rev,
            self.project_root,
            self.gravity.y,
            self.fov_y_deg,
        )

    def _apply_pie_tweaks(mut self):
        if not pie_apply_tweaks(
            self.app, self.pie.mode, self.pie_tweaks, self._pie_tweaks_applied_rev, self.gravity
        ):
            return
        if not self._applying_remote_coop:
            var tw_updates = List[Tuple[String, Float32]]()
            for ti in range(len(self.pie_tweaks.tweaks)):
                ref tw = self.pie_tweaks.tweaks[ti]
                if tw.kind != TWEAK_ACTION:
                    var prev_opt = self.coop_bridge.synced_tweaks.get(tw.name)
                    if (not prev_opt) or abs(prev_opt.value() - tw.value) > Float32(1.0e-5):
                        tw_updates.append((tw.name, tw.value))
            for ui in range(len(tw_updates)):
                self.broadcast_tweak_coop(tw_updates[ui][0], tw_updates[ui][1])

    def _reset_pie_tweaks_ui(mut self):
        pie_reset_tweaks_ui(self.pie_tweaks, self._pie_tweaks_applied_rev)

    def _reset_pie_tweaks_for_scene(mut self):
        pie_reset_tweaks_for_scene(self.pie_tweaks, self._pie_tweaks_seeded, self._pie_tweaks_applied_rev)

    def step_pie_frame(mut self, dt: Float32) -> Int:
        if self.pie.mode != PIE_PLAYING:
            return 0
        self._apply_pie_tweaks()
        self._ensure_ground_plane()
        if self.selected_entity_id >= 0 and self.is_alive_id(self.selected_entity_id):
            var st_opt = self.app.world.get_ptr[StudioStyleComponent](self.resolve_entity(self.selected_entity_id))
            if st_opt and st_opt.value()[unsafe_offset=0].anim_step_hz > Float32(0.0):
                self.stepped_clock.step_hz = st_opt.value()[unsafe_offset=0].anim_step_hz
        var res = pie_step_frame(
            self.app,
            self.hot_reload_host,
            self.pie,
            self.pie_tweaks,
            self.sim_tick,
            self.stepped_clock,
            self._pie_frame_updated,
            dt,
        )
        if res[1]:
            self._sync_registered_pod_schemas()
        self._sync_compat_view()
        return res[0]

    def step_physics_deterministic(mut self, ticks: Int = 1, dt: Float32 = Float32(1.0 / 60.0)) -> Int:
        """Forwarding alias to `step_simulation(ticks, dt)` (`PhysicsPlugin` + `PhysicsWorld`)."""
        return self.step_simulation(ticks, dt)

    def _sync_studio_pre_render(
        mut self,
        screen_w: Int,
        screen_h: Int,
        gpu_ms: Float64 = 0.0,
        mounted_packs: Int = 0,
        mcp_clients: Int = 0,
        input: InputState = InputState(),
        dt: Float32 = 1.0 / 60.0,
        emit_ui: Bool = True,
    ):
        if self.pie.mode != PIE_PLAYING:
            snapshot_prev_global_transforms(self.app.world, self.app.pool)
            var fix_edit = self.app.resources.get_ptr_mut[FixedTime]()
            if fix_edit:
                fix_edit.value()[unsafe_offset=0].overstep_alpha = Float32(1.0)

        var srv_hr = self.app.resources.get_ptr[AssetServer]()
        if srv_hr and srv_hr.value()[unsafe_offset=0].hot_reloads_applied != self._last_hot_reload_count:
            self._last_hot_reload_count = srv_hr.value()[unsafe_offset=0].hot_reloads_applied
            self.asset_browser_scanned = False

        _ = self.sync_brush_sdf_zero_readback_slots()

        # 1. Sync camera (isolate Edit/Paused mode or Shift+F1 ejected PIE from CameraComponent hijack)
        if self.pie.mode != PIE_STOPPED:
            self._apply_pie_tweaks()
        var ed_fov = self.fov_y_deg
        var ed_exp = self.art_env.exposure if self.art_env.has_override else Float32(1.08)
        if self.pie.mode != PIE_STOPPED:
            var fov_idx = self.pie_tweaks.find("camera.fov")
            if fov_idx >= 0 and self.pie_tweaks.tweaks[fov_idx].value != self.pie_tweaks.tweaks[fov_idx].default:
                ed_fov = max(Float32(25.0), min(Float32(110.0), self.pie_tweaks.tweaks[fov_idx].value))
            var exp_idx = self.pie_tweaks.find("lighting.exposure")
            if exp_idx >= 0 and self.pie_tweaks.tweaks[exp_idx].value != self.pie_tweaks.tweaks[exp_idx].default:
                ed_exp = max(Float32(0.05), min(Float32(8.0), self.pie_tweaks.tweaks[exp_idx].value))
        var use_editor_cam = (self.pie.mode != PIE_PLAYING) or self.pie_camera_ejected
        var ed_cam = RenderCameraPacket(
            self.cam_pos,
            self.cam_pos + self.cam_fwd * Float32(10.0),
            Vec3(0.0, 1.0, 0.0),
            ed_fov,
            self.near_z,
            Float32(1000.0),
            ed_exp,
        )
        var rps_cam_opt = self.app.resources.get_ptr_mut[RenderPluginStateResource]()
        if rps_cam_opt:
            rps_cam_opt.value()[unsafe_offset=0].editor_camera_override = use_editor_cam
            rps_cam_opt.value()[unsafe_offset=0].editor_camera = ed_cam
            rps_cam_opt.value()[unsafe_offset=0].has_editor_camera = True
            rps_cam_opt.value()[unsafe_offset=0].studio_override_mat_ids.clear()
            rps_cam_opt.value()[unsafe_offset=0].entity_smear_scales.clear()
            if self.pie.mode != PIE_STOPPED or not self.viewport_anim_preview:
                rps_cam_opt.value()[unsafe_offset=0].preview_skeletons.clear()
                rps_cam_opt.value()[unsafe_offset=0].preview_bone_palettes.clear()
                rps_cam_opt.value()[unsafe_offset=0].preview_prev_bone_palettes.clear()

        var has_cam_ent = False
        if not use_editor_cam:
            var cam_mask = self.app.world.bit_for[CameraComponent]()
            var cam_ents = self.app.world.query_entities(cam_mask)
            for i in range(len(cam_ents)):
                var c_opt = self.app.world.get_ptr[CameraComponent](cam_ents[i])
                if c_opt and c_opt.value()[unsafe_offset=0].active:
                    has_cam_ent = True
                    break
        if use_editor_cam or not has_cam_ent:
            var rw_opt = self.app.resources.get_ptr_mut[RenderWorld]()
            if rw_opt:
                rw_opt.value()[unsafe_offset=0].camera = ed_cam

        # 2. Sync GPU NPR Cel / VFX materials & post-FX onto ScalableRenderer + gpu_slot[0]
        var rend_opt = self.app.resources.get_ptr_mut[ScalableRenderer]()
        var font_slot = -1
        var font_copy = SdfFont()
        if rend_opt:
            ref renderer = rend_opt.value()[unsafe_offset=0]
            if emit_ui and self.editor_font_slot == -2:
                self.editor_font_slot = -1
                var face = SdfFont()
                var reg_ok = (
                    face.load_msdf("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 48, 6)
                    or face.load_msdf("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf", 48, 6)
                    or face.load_ttf("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 48, 6)
                )
                if reg_ok:
                    self.editor_font_slot = renderer.register_ui_font(face)
                    if self.editor_font_slot >= 0:
                        face.mark_clean()
                        self.ui_ctx.font = face^
            if self.editor_font_bold_slot == -2:
                self.editor_font_bold_slot = -1
                var bold_face = SdfFont()
                var bold_ok = (
                    bold_face.load_msdf("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 48, 6)
                    or bold_face.load_msdf("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf", 48, 6)
                    or bold_face.load_ttf("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 48, 6)
                )
                if bold_ok:
                    self.editor_font_bold_slot = renderer.register_ui_font(bold_face)
                    if self.editor_font_bold_slot >= 0:
                        bold_face.mark_clean()
                        self.ui_ctx.set_bold_font(bold_face^, self.editor_font_bold_slot)
            if self.editor_font_mono_slot == -2:
                self.editor_font_mono_slot = -1
                var mono_face = SdfFont()
                var mono_ok = (
                    mono_face.load_msdf("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 48, 6)
                    or mono_face.load_msdf("/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf", 48, 6)
                    or mono_face.load_msdf("/usr/share/fonts/truetype/noto/NotoSansMono-Regular.ttf", 48, 6)
                    or mono_face.load_ttf("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 48, 6)
                )
                if mono_ok:
                    self.editor_font_mono_slot = renderer.register_ui_font(mono_face)
                    if self.editor_font_mono_slot >= 0:
                        mono_face.mark_clean()
                        self.ui_ctx.set_mono_font(mono_face^, self.editor_font_mono_slot)
            font_slot = self.editor_font_slot
            ecs_sync_gpu_materials_pre_render(
                self.app.world,
                renderer,
                self.gpu_materials,
                rps_cam_opt,
                font_slot,
                font_copy,
                self.ui_ctx.font.valid,
                self.preview_shockwave_active,
                self.preview_shockwave_radius,
                self.preview_impact_blend,
                self.preview_impact_invert,
            )
        ecs_sync_smear_and_preview_anim(
            self.app.world,
            self.app.resources,
            rps_cam_opt,
            self.pie.mode == PIE_STOPPED,
            self.viewport_anim_preview,
            self.preview_anim_time,
            self._last_preview_anim_time,
            dt,
        )

        # 3. Emit Studio DockSpace + Hierarchy + Inspector + Gizmos into RenderPluginStateResource.ui_draw_list
        var ui_copy = UiDrawList()
        if emit_ui:
            if self.anim_mode != UI_ANIM_INSTANT:
                var safe_dt_t = Float32(0.0) if (not isfinite(dt) or dt < Float32(0.0)) else min(dt, Float32(0.1))
                self.ui_time_sec += safe_dt_t
            self.poll_agent_runtime(dt)
            var rend_time_opt = self.app.resources.get_ptr_mut[ScalableRenderer]()
            if rend_time_opt:
                rend_time_opt.value()[unsafe_offset=0].ui_time_sec = self.ui_time_sec

            emit_studio_ui_draw_list(
                ui_copy,
                self,
                font_slot,
                font_copy,
                screen_w,
                screen_h,
                gpu_ms=gpu_ms,
                mounted_packs=mounted_packs,
                mcp_clients=mcp_clients,
                input=input,
                dt=dt,
            )
            if rend_time_opt:
                ref font_renderer = rend_time_opt.value()[]
                if self.editor_font_slot >= 0 and self.ui_ctx.font.is_dirty():
                    if (not font_renderer.uses_vulkan() or
                        font_renderer.gpu_slot[0].update_ui_font_atlas_slot(self.editor_font_slot, self.ui_ctx.font)):
                        self.ui_ctx.font.mark_clean()
                        font_renderer.cpu_ui_fonts[self.editor_font_slot] = self.ui_ctx.font.copy()
                if self.editor_font_bold_slot >= 0 and self.ui_ctx.font_bold.is_dirty():
                    if (not font_renderer.uses_vulkan() or
                        font_renderer.gpu_slot[0].update_ui_font_atlas_slot(self.editor_font_bold_slot, self.ui_ctx.font_bold)):
                        self.ui_ctx.font_bold.mark_clean()
                        font_renderer.cpu_ui_fonts[self.editor_font_bold_slot] = self.ui_ctx.font_bold.copy()
                if self.editor_font_mono_slot >= 0 and self.ui_ctx.font_mono.is_dirty():
                    if (not font_renderer.uses_vulkan() or
                        font_renderer.gpu_slot[0].update_ui_font_atlas_slot(self.editor_font_mono_slot, self.ui_ctx.font_mono)):
                        self.ui_ctx.font_mono.mark_clean()
                        font_renderer.cpu_ui_fonts[self.editor_font_mono_slot] = self.ui_ctx.font_mono.copy()
            var nav_res = self.app.resources.get_ptr_mut[NavPluginStateResource]()
            if nav_res:
                nav_res.value()[unsafe_offset=0].draw_debug = self.show_navmesh_overlay

            if self.agent_bus.has_active_visuals() or len(self.coop_bridge.remote_peers) > 0:
                var rw_ag = self.app.resources.get_ptr_mut[RenderWorld]()
                if rw_ag:
                    if self.agent_bus.has_active_visuals():
                        _ = emit_agent_viewport_3d_overlays(
                            self.agent_bus,
                            rw_ag.value()[unsafe_offset=0].overlay_lines,
                            self.ui_time_sec,
                        )
                    if len(self.coop_bridge.remote_peers) > 0:
                        _ = emit_coop_peer_3d_overlays(
                            self.coop_bridge.remote_peers,
                            rw_ag.value()[unsafe_offset=0].overlay_lines,
                            self.ui_time_sec,
                        )

        var has_point_light = ecs_emit_collider_overlay_and_check_lights(
            self.app.world, self.app.resources, emit_ui, self.show_collider_overlay
        )

        var rps_opt = self.app.resources.get_ptr_mut[RenderPluginStateResource]()
        if rps_opt:
            ref rps = rps_opt.value()[unsafe_offset=0]
            rps.ui_draw_list = ui_copy^
            rps.extra_lights.clear()
            if not has_point_light:
                rps.extra_lights.append(
                    AaaClusterLight.point(Vec3(-2.8, 3.8, -2.5), Vec3(18.0, 14.0, 10.0), Float32(14.0))
                )
                rps.extra_lights.append(
                    AaaClusterLight.point(Vec3(4.8, 4.2, 0.5), Vec3(8.0, 14.0, 24.0), Float32(14.0))
                )

    def render_editor_frame(
        mut self,
        screen_w: Int,
        screen_h: Int,
        gpu_ms: Float64 = 0.0,
        mounted_packs: Int = 0,
        mcp_clients: Int = 0,
        input: InputState = InputState(),
        dt: Float32 = 1.0 / 60.0,
        emit_ui: Bool = True,
        gpu_pass_timings: List[AaaGpuPassTiming] = List[AaaGpuPassTiming](),
        rg_aliasing: RgAliasingMetrics = RgAliasingMetrics(0, 0, 0, Float32(0.0), 0, 0),
    ):
        """Runs Edit/Paused pre/post stages (`STAGE_PRE_UPDATE`, `STAGE_POST_UPDATE` — never `STAGE_UPDATE`)
        or completes an interactive PIE frame after `step_pie_frame`, then renders via `STAGE_LAST`."""
        var cpu_t0 = code_build_now()
        self._has_live_gpu_timings = len(gpu_pass_timings) > 0 or rg_aliasing.transient_resource_count > 0
        if self._has_live_gpu_timings:
            self._live_gpu_pass_timings = gpu_pass_timings.copy()
            self._live_rg_aliasing = rg_aliasing
        self._ensure_ground_plane()
        var already_updated = self._pie_frame_updated
        self._pie_frame_updated = False
        if not already_updated:
            _ = self._advance_frame_time(dt, clamp_max=True)
            self.app._observe_tick_sync()
            self.app.schedule.run_stage(
                STAGE_PRE_UPDATE,
                self.app.world,
                self.app.resources,
                self.app.pool,
                self.app.commands,
            )
            self.app.world.flush_commands(self.app.commands)
            self.app._observe_tick_sync()
            self.app.schedule.run_stage(
                STAGE_POST_UPDATE,
                self.app.world,
                self.app.resources,
                self.app.pool,
                self.app.commands,
            )
            self.app.world.flush_commands(self.app.commands)
            var sync_rst = self.app.resources.get_ptr_mut[WorldTickSyncResource]()
            if sync_rst:
                sync_rst.value()[unsafe_offset=0].reset()

        if emit_ui and self._pre_ui_panes_frame_epoch != (UInt64(self.app.world.current_tick) + UInt64(1)):
            _ = self.render_viewport_panes_pre_ui(screen_w, screen_h)
        self._sync_studio_pre_render(screen_w, screen_h, gpu_ms, mounted_packs, mcp_clients, input, dt, emit_ui=emit_ui)
        _ = self.harvest_routed_pane_picks()

        self.app.schedule.run_stage(STAGE_LAST, self.app.world, self.app.resources, self.app.pool, self.app.commands)
        self.app.world.flush_commands(self.app.commands)

        self._invoke_event_swap_hooks()
        _ = self.app.world.advance_tick()
        self._sync_compat_view()
        self.last_frame_cpu_ms = max(Float32(0.0), Float32((code_build_now() - cpu_t0) * 1000.0))

    def invalidate_capture_cache(mut self):
        self._capture_cache_sig = UInt64(0)
        self._capture_cache_w = 0
        self._capture_cache_h = 0
        self._capture_cache_px.clear()

    def _sync_art_camera_to_render_plugin(mut self):
        var ed_exp = self.art_env.exposure if self.art_env.has_override else Float32(1.08)
        var ortho_h = (self.cam_ortho_half_height * Float32(2.0)) if self.cam_ortho else Float32(0.0)
        var ed_cam = RenderCameraPacket(
            self.cam_pos,
            self.cam_pos + self.cam_fwd * Float32(10.0),
            Vec3(0.0, 1.0, 0.0),
            self.fov_y_deg,
            self.near_z,
            Float32(1000.0),
            ed_exp,
            ortho_height=ortho_h,
        )
        var rps_opt = self.app.resources.get_ptr_mut[RenderPluginStateResource]()
        if rps_opt:
            rps_opt.value()[unsafe_offset=0].editor_camera_override = (self.pie.mode != PIE_PLAYING) or self.pie_camera_ejected
            rps_opt.value()[unsafe_offset=0].editor_camera = ed_cam
            rps_opt.value()[unsafe_offset=0].has_editor_camera = True
        var rw_opt = self.app.resources.get_ptr_mut[RenderWorld]()
        if rw_opt:
            rw_opt.value()[unsafe_offset=0].camera = ed_cam

    def _upsert_environment_component(
        mut self,
        sun_dir: Vec3,
        sun_radiance: Vec3,
        ibl_intensity: Float32,
        exposure: Float32,
        turbidity: Float32,
    ):
        var env_mask = self.app.world.bit_for[EnvironmentComponent]()
        var env_ents = self.app.world.query_entities(env_mask)
        if len(env_ents) > 0:
            var ec_opt = self.app.world.get_ptr_mut[EnvironmentComponent](env_ents[0])
            if ec_opt:
                ref ec = ec_opt.value()[unsafe_offset=0]
                ec.sun_dir = sun_dir.normalized() if sun_dir.length_squared() > Float32(1.0e-8) else Vec3(0.45, 0.22, 0.87).normalized()
                ec.sun_radiance = sun_radiance
                ec.ibl_intensity = max(Float32(0.0), ibl_intensity)
                ec.exposure = max(Float32(0.05), exposure)
                ec.turbidity = max(Float32(0.5), turbidity)
                ec.enabled = True
                self.bump_scene_version()
                self._sync_compat_view()
        self.bump_scene_version()

    def apply_art_env_to_renderer(mut self):
        ecs_apply_art_env_to_renderer(self.app.resources, self.art_env)
        if not self._applying_remote_coop:
            self.broadcast_art_env_coop()

    def apply_mood_preset(mut self, preset: String, update_ecs: Bool = True) -> Bool:
        """Applies one of the 6 Creative 3D mood presets (`golden_hour`, `overcast_studio`, `neon_rain`,
        `moonlit_fog`, `stylized_meadow`, `void_gallery`), matching `Stage3D.mood`."""
        var built = ecs_build_mood_preset(preset)
        if not built[0]:
            return False
        var ae = built[1].copy()
        var s_dir = ae.sun_dir
        var s_rad = ae.sun_radiance
        var s_ibl = ae.ibl_intensity
        var s_exp = ae.exposure
        var s_turb = ae.turbidity
        self.art_env = ae^
        if update_ecs:
            self._upsert_environment_component(s_dir, s_rad, s_ibl, s_exp, s_turb)
        self.apply_art_env_to_renderer()
        self.invalidate_capture_cache()
        return True

    def sync_proc_materials_to_gpu(mut self):
        ecs_sync_proc_materials_to_gpu(self.app.resources, self.proc_materials)

    def _compute_capture_sig(self, req_w: Int, req_h: Int, uses_vk: Bool, n_mats: Int, n_meshes: Int) -> UInt64:
        var w = BlobWriter()
        w.u64(self.state_hash())
        w.vec3(self.cam_pos)
        w.vec3(self.cam_fwd)
        w.vec3(self.cam_up)
        w.f32(self.fov_y_deg)
        w.f32(self.near_z)
        w.u64(self.art_env.hash64())
        w.f32(self.preview_impact_blend)
        w.integer(1 if self.preview_impact_invert else 0)
        w.integer(1 if self.preview_shockwave_active else 0)
        w.f32(self.preview_shockwave_radius)
        w.integer(self.pie.mode)
        w.integer(self.pie.ticks_simulated)
        w.integer(self.sim_tick)
        w.integer(self.selected_entity_id)
        w.integer(req_w)
        w.integer(req_h)
        w.integer(1 if uses_vk else 0)
        w.integer(n_mats)
        w.integer(n_meshes)
        var h = fnv64(w.data)
        return h if h != 0 else UInt64(1)

    def render_viewport_capture(
        mut self, width: Int, height: Int, suppress_stdio: Bool = False
    ) -> Tuple[Int, Int, List[UInt32]]:
        """Renders the clean 3D viewport (without DockSpace UI overlays) for headless / `--mcp-stdio`
        `render.capture_viewport`, lazily initializing headless Vulkan if enabled and available."""
        var req_w = max(64, min(2048, width))
        var req_h = max(64, min(2048, height))
        var rend_opt = self.app.resources.get_ptr_mut[ScalableRenderer]()
        if not rend_opt:
            var blank = List[UInt32](length=req_w * req_h, fill=UInt32(0xFF101828))
            return (req_w, req_h, blank^)

        ref renderer = rend_opt.value()[unsafe_offset=0]
        if self.allow_lazy_headless_vulkan and not renderer.uses_vulkan():
            if renderer.try_enable_headless_vulkan(req_w, req_h, suppress_stdio=suppress_stdio):
                self.apply_art_env_to_renderer()
                self.sync_proc_materials_to_gpu()
                self.invalidate_capture_cache()
        elif renderer.uses_vulkan():
            self.sync_proc_materials_to_gpu()

        var sig = self._compute_capture_sig(
            req_w,
            req_h,
            renderer.uses_vulkan(),
            len(renderer.materials),
            len(renderer.cpu_meshes),
        )
        if (
            self._capture_cache_sig == sig
            and self._capture_cache_w == req_w
            and self._capture_cache_h == req_h
            and len(self._capture_cache_px) == req_w * req_h
        ):
            return (req_w, req_h, self._capture_cache_px.copy())

        var saved_out: Int32 = -1
        var saved_err: Int32 = -1
        var devnull_fd: Int32 = -1
        if suppress_stdio and renderer.uses_vulkan():
            devnull_fd = Int32(open_path_fd("/dev/null", Int32(1)))
            if devnull_fd >= 0:
                saved_out = external_call["dup", Int32](Int32(1))
                saved_err = external_call["dup", Int32](Int32(2))
                if saved_out >= 0:
                    _ = external_call["dup2", Int32](devnull_fd, Int32(1))
                if saved_err >= 0:
                    _ = external_call["dup2", Int32](devnull_fd, Int32(2))

        if renderer.width != req_w or renderer.height != req_h:
            _ = renderer.resize(req_w, req_h)
        var cap_w = renderer.width
        var cap_h = renderer.height

        var prev_ui_time = self.ui_time_sec
        var prev_anim_mode = self.anim_mode
        var prev_preview_anim = self.viewport_anim_preview
        var prev_pie_updated = self._pie_frame_updated
        self.ui_time_sec = Float32(0.0)
        self.anim_mode = UI_ANIM_INSTANT
        self.viewport_anim_preview = False

        if renderer.uses_vulkan():
            var prev_force_rb = renderer.gpu_slot[0].force_readback
            var prev_tsr_w = renderer.gpu_slot[0].tsr_history_weight
            renderer.gpu_slot[0].frame_index = 0
            renderer.gpu_slot[0].has_prev_vp = False
            renderer.gpu_slot[0].has_prev_cam = False
            renderer.gpu_slot[0].spec_reblur_valid_frames = 0
            renderer.gpu_slot[0].froxel_valid_frames = 0
            renderer.gpu_slot[0].scene_time_sec = Float32(0.0)
            for sub in range(3):
                renderer.gpu_slot[0].tsr_history_weight = Float32(0.0) if sub == 0 else Float32(0.75)
                renderer.gpu_slot[0].force_readback = (sub == 2)
                renderer.ui_time_sec = Float32(0.0)
                self._ensure_ground_plane()
                if sub == 0 and not prev_pie_updated:
                    self.app._observe_tick_sync()
                    self.app.schedule.run_stage(
                        STAGE_PRE_UPDATE,
                        self.app.world,
                        self.app.resources,
                        self.app.pool,
                        self.app.commands,
                    )
                    self.app.world.flush_commands(self.app.commands)
                    self.app._observe_tick_sync()
                    self.app.schedule.run_stage(
                        STAGE_POST_UPDATE,
                        self.app.world,
                        self.app.resources,
                        self.app.pool,
                        self.app.commands,
                    )
                    self.app.world.flush_commands(self.app.commands)
                    var sync_rst = self.app.resources.get_ptr_mut[WorldTickSyncResource]()
                    if sync_rst:
                        sync_rst.value()[unsafe_offset=0].reset()
                self._sync_studio_pre_render(
                    cap_w, cap_h, mounted_packs=0, mcp_clients=0, dt=Float32(1.0 / 60.0), emit_ui=False
                )
                self.app.schedule.run_stage(
                    STAGE_LAST, self.app.world, self.app.resources, self.app.pool, self.app.commands
                )
                self.app.world.flush_commands(self.app.commands)
            renderer.gpu_slot[0].flush_deferred_frame()
            renderer.gpu_slot[0].force_readback = prev_force_rb
            renderer.gpu_slot[0].tsr_history_weight = prev_tsr_w
        else:
            self._ensure_ground_plane()
            if not prev_pie_updated:
                self.app._observe_tick_sync()
                self.app.schedule.run_stage(
                    STAGE_PRE_UPDATE,
                    self.app.world,
                    self.app.resources,
                    self.app.pool,
                    self.app.commands,
                )
                self.app.world.flush_commands(self.app.commands)
                self.app._observe_tick_sync()
                self.app.schedule.run_stage(
                    STAGE_POST_UPDATE,
                    self.app.world,
                    self.app.resources,
                    self.app.pool,
                    self.app.commands,
                )
                self.app.world.flush_commands(self.app.commands)
                var sync_rst = self.app.resources.get_ptr_mut[WorldTickSyncResource]()
                if sync_rst:
                    sync_rst.value()[unsafe_offset=0].reset()
            self._sync_studio_pre_render(
                cap_w, cap_h, mounted_packs=0, mcp_clients=0, dt=Float32(1.0 / 60.0), emit_ui=False
            )
            self.app.schedule.run_stage(
                STAGE_LAST, self.app.world, self.app.resources, self.app.pool, self.app.commands
            )
            self.app.world.flush_commands(self.app.commands)

        var px = renderer.readback_pixels()
        self.ui_time_sec = prev_ui_time
        self.anim_mode = prev_anim_mode
        self.viewport_anim_preview = prev_preview_anim
        self._pie_frame_updated = prev_pie_updated

        if suppress_stdio and renderer.uses_vulkan():
            if saved_out >= 0:
                _ = external_call["dup2", Int32](saved_out, Int32(1))
                close_fd(Int(saved_out))
            if saved_err >= 0:
                _ = external_call["dup2", Int32](saved_err, Int32(2))
                close_fd(Int(saved_err))
            if devnull_fd >= 0:
                close_fd(Int(devnull_fd))

        var post_sig = self._compute_capture_sig(
            cap_w,
            cap_h,
            renderer.uses_vulkan(),
            len(renderer.materials),
            len(renderer.cpu_meshes),
        )
        self._capture_cache_sig = post_sig
        self._capture_cache_w = cap_w
        self._capture_cache_h = cap_h
        self._capture_cache_px = px.copy()
        return (cap_w, cap_h, px^)

    # ---- 1-Click Play-In-Editor (`PieSession` + `Scene` + `PhysicsWorld` + LZ4) ----

    def pie_play(mut self) -> Bool:
        self._pie_frame_updated = False
        self.preview_anim_time = Float32(0.0)
        self._last_preview_anim_time = Float32(0.0)
        var fix_rst = self.app.resources.get_ptr_mut[FixedTime]()
        if fix_rst:
            fix_rst.value()[unsafe_offset=0].accumulator = 0.0
            fix_rst.value()[unsafe_offset=0].overstep_alpha = Float32(1.0)
            fix_rst.value()[unsafe_offset=0].clamped_last_frame = False
        if self.pie.mode == PIE_PLAYING:
            return True
        if self.pie.mode == PIE_PAUSED:
            self.pie.mode = PIE_PLAYING
            var rps_res = self.app.resources.get_ptr_mut[RenderPluginStateResource]()
            if rps_res:
                rps_res.value()[unsafe_offset=0].editor_camera_override = self.pie_camera_ejected
            return True
        self.pie_camera_ejected = False
        self._reset_pie_trigger_buffer()
        self._ensure_editor_ids()
        self.pie.pre_play_hash = self.state_hash()
        var srv_entry = self.app.resources.get_ptr[AssetServer]()
        self._pie_entry_hot_reloads = srv_entry.value()[unsafe_offset=0].hot_reloads_applied if srv_entry else 0
        var res_entry = self.app.resources.get_ptr[SceneAssetResolver]()
        self._pie_entry_epochs = (
            res_entry.value()[unsafe_offset=0].capture_pie_epoch_snapshot()
            if res_entry
            else PieResolverEpochSnapshot()
        )
        var style_entry = self.app.resources.get_ptr[StudioFlmatStyleSyncResource]()
        self._pie_entry_style_epochs = (
            _copy_u64_style_epoch_dict(style_entry.value()[unsafe_offset=0].synced_entity_epochs)
            if style_entry
            else Dict[UInt64, Tuple[String, UInt64]]()
        )
        try:
            self.scene.enter_pie(self.app.world)
        except:
            pass
        var w = BlobWriter()
        self.serialize(w)
        self.pie.checkpoint_lz4 = pack_checkpoint_lz4(w)
        var meta = PieAuthoringMetaSnapshot()
        meta.valid = True
        meta.selected_entity_id = self.selected_entity_id
        meta.selected_entity_ids = self.selected_entity_ids.copy()
        meta.selection_anchor_id = self.selection_anchor_id
        meta.sim_tick = self.sim_tick
        meta.gravity = self.gravity
        meta.ground_plane_y = self.ground_plane_y
        meta.has_ground_plane = self.has_ground_plane
        meta.ground_body_id = self._ground_body_id
        meta.stepped_clock = self.stepped_clock
        meta.preview_impact_blend = self.preview_impact_blend
        meta.preview_impact_invert = self.preview_impact_invert
        meta.preview_shockwave_active = self.preview_shockwave_active
        meta.preview_shockwave_radius = self.preview_shockwave_radius
        self._pie_authoring_meta = meta^
        pie_isolate_world_and_physics(
            self.app,
            self.registry,
            self.gravity.y,
            self.pie_authoring_world,
            self.pie_authoring_physics,
            self.pie_authoring_physics_sync,
        )
        self.pie.ticks_simulated = 0
        self.pie.last_restore_verified = False
        self.pie.mode = PIE_PLAYING
        self._seed_pie_tweaks()
        _ = self.input_map.pop_context("StudioPlay")
        self.input_map.push_context("StudioPlay")
        var rps_play = self.app.resources.get_ptr_mut[RenderPluginStateResource]()
        if rps_play:
            rps_play.value()[unsafe_offset=0].editor_camera_override = False
        if (not self.hot_reload_host.is_loaded()) and self.gameplay_so_path.byte_length() > 0:
            var so_p = self.gameplay_so_path
            _ = self.load_gameplay_plugin(so_p)
        return len(self.pie.checkpoint_lz4) > 0 or Bool(self.pie_authoring_world)

    def pie_pause(mut self) -> Bool:
        self._pie_frame_updated = False
        if self.pie.mode == PIE_PLAYING:
            self.pie.mode = PIE_PAUSED
            var rps_pause = self.app.resources.get_ptr_mut[RenderPluginStateResource]()
            if rps_pause:
                rps_pause.value()[unsafe_offset=0].editor_camera_override = True
            return True
        if self.pie.mode == PIE_PAUSED:
            self.pie.mode = PIE_PLAYING
            var rps_res = self.app.resources.get_ptr_mut[RenderPluginStateResource]()
            if rps_res:
                rps_res.value()[unsafe_offset=0].editor_camera_override = self.pie_camera_ejected
            return True
        return False

    def pie_step(mut self, ticks: Int = 1, dt: Float32 = Float32(1.0 / 60.0)) -> Int:
        if self.pie.mode == PIE_STOPPED:
            if not self.pie_play():
                return 0
            self.pie.mode = PIE_PAUSED
            var rps_step = self.app.resources.get_ptr_mut[RenderPluginStateResource]()
            if rps_step:
                rps_step.value()[unsafe_offset=0].editor_camera_override = True
        self._apply_pie_tweaks()
        if self.selected_entity_id >= 0 and self.is_alive_id(self.selected_entity_id):
            var st_opt = self.app.world.get_ptr[StudioStyleComponent](self.resolve_entity(self.selected_entity_id))
            if st_opt and st_opt.value()[unsafe_offset=0].anim_step_hz > Float32(0.0):
                self.stepped_clock.step_hz = st_opt.value()[unsafe_offset=0].anim_step_hz
        var ts_idx = self.pie_tweaks.find("time.scale")
        var time_scale = max(Float32(0.0), self.pie_tweaks.tweaks[ts_idx].value) if ts_idx >= 0 else Float32(1.0)
        var scaled_dt = dt * time_scale
        var done = self.step_simulation(ticks, scaled_dt, step_gameplay_plugin=True)
        for _ in range(done):
            _ = self.stepped_clock.advance(scaled_dt)
        self.pie.ticks_simulated += done
        return done

    def _abort_pie_session(mut self):
        """Cleanly aborts an active/paused PIE session without restoring the pre-PIE scene."""
        self._pie_frame_updated = False
        self._int_edit_wid = UInt64(0)
        self._int_edit_entity_id = -1
        self._int_edit_buf = ""
        self._reset_pie_trigger_buffer()
        pie_teardown_runtime_subsystems(self.app, self.hot_reload_host, self.input_map, self.pie_camera_ejected)
        self.release_pointer_lock()
        self.pie.mode = PIE_STOPPED
        self._reset_pie_tweaks_ui()
        self.pie.checkpoint_lz4.clear()
        self.pie_authoring_world = None
        self.pie_authoring_physics = None
        self.pie_authoring_physics_sync = None
        self._pie_authoring_meta = PieAuthoringMetaSnapshot()
        self.pie.pre_play_hash = 0
        self.pie.ticks_simulated = 0
        self.pie.last_restore_verified = False
        self.scene.has_pie_snapshot = False
        self.scene.pie_snapshot.clear()
        self._pie_entry_hot_reloads = 0
        self._pie_entry_epochs = PieResolverEpochSnapshot()
        self._pie_entry_style_epochs.clear()

    def pie_stop(mut self) raises -> Bool:
        """Swaps the untouched authoring `World` + `PhysicsWorld` back into Studio (with LZ4 fallback)
        and verifies bit-exact `fnv64` equality against `pre_play_hash`."""
        self._pie_frame_updated = False
        self._int_edit_wid = UInt64(0)
        self._int_edit_entity_id = -1
        self._int_edit_buf = ""
        self._reset_pie_trigger_buffer()
        pie_teardown_runtime_subsystems(self.app, self.hot_reload_host, self.input_map, self.pie_camera_ejected)
        self.release_pointer_lock()
        if self.pie.mode == PIE_STOPPED or (
            (not self.pie_authoring_world) and len(self.pie.checkpoint_lz4) == 0
        ):
            self.pie.mode = PIE_STOPPED
            self._reset_pie_tweaks_ui()
            self.pie.checkpoint_lz4.clear()
            self.pie_authoring_world = None
            self.pie_authoring_physics = None
            self.pie_authoring_physics_sync = None
            self._pie_authoring_meta = PieAuthoringMetaSnapshot()
            return False
        var play_end_hash = self.state_hash()
        if self.pie_authoring_world and self._pie_authoring_meta.valid:
            var prev_rt_epoch = self.app.world.restore_epoch
            var restored_world = self.pie_authoring_world.take()
            swap(self.app.world, restored_world)
            self.app.world.restore_epoch = max(self.app.world.restore_epoch, prev_rt_epoch) + 1
            self.bump_scene_version()
            self.registry.ensure_registered_in_world(self.app.world)
            self.selected_entity_id = self._pie_authoring_meta.selected_entity_id
            self.selected_entity_ids = self._pie_authoring_meta.selected_entity_ids.copy()
            self.selection_anchor_id = self._pie_authoring_meta.selection_anchor_id
            self.sim_tick = self._pie_authoring_meta.sim_tick
            self.gravity = self._pie_authoring_meta.gravity
            self.ground_plane_y = self._pie_authoring_meta.ground_plane_y
            self.has_ground_plane = self._pie_authoring_meta.has_ground_plane
            self._ground_body_id = self._pie_authoring_meta.ground_body_id
            self.stepped_clock = self._pie_authoring_meta.stepped_clock
            self.preview_impact_blend = self._pie_authoring_meta.preview_impact_blend
            self.preview_impact_invert = self._pie_authoring_meta.preview_impact_invert
            self.preview_shockwave_active = self._pie_authoring_meta.preview_shockwave_active
            self.preview_shockwave_radius = self._pie_authoring_meta.preview_shockwave_radius
            if self.pie_authoring_physics:
                var restored_phys = self.pie_authoring_physics.take()
                var phys_opt = self.app.resources.get_ptr_mut[PhysicsWorld]()
                if phys_opt:
                    swap(phys_opt.value()[unsafe_offset=0], restored_phys)
                    phys_opt.value()[unsafe_offset=0].gravity = -self.gravity.y
                if self.pie_authoring_physics_sync:
                    var restored_sync = self.pie_authoring_physics_sync.take()
                    var sync_opt = self.app.resources.get_ptr_mut[PhysicsSyncStateResource]()
                    if sync_opt:
                        swap(sync_opt.value()[unsafe_offset=0], restored_sync)
                self._propagate_transforms_immediate()
                self._sync_compat_view()
            else:
                self.pie_authoring_physics_sync = None
                self._reset_physics_world_and_sync()
            self._pie_authoring_meta = PieAuthoringMetaSnapshot()
            self._prune_selection()
        else:
            self.pie_authoring_world = None
            self.pie_authoring_physics = None
            self.pie_authoring_physics_sync = None
            self._pie_authoring_meta = PieAuthoringMetaSnapshot()
            var reader = unpack_checkpoint_lz4(self.pie.checkpoint_lz4)
            self.deserialize(reader)
        self.gpu_materials.clear_entity_slots()
        if play_end_hash != self.pie.pre_play_hash:
            self.push_toast("Stopped: changes made during Play were discarded", 0, 2.5)
        self.pie.mode = PIE_STOPPED
        self._reset_pie_tweaks_ui()
        self.pie.checkpoint_lz4.clear()
        self.scene.has_pie_snapshot = False
        self.scene.pie_snapshot.clear()
        var restored_hash = self.state_hash()
        self.pie.last_restore_verified = restored_hash == self.pie.pre_play_hash
        if pie_restore_epochs_after_stop(
            self.app, self._pie_entry_hot_reloads, self._pie_entry_epochs, self._pie_entry_style_epochs
        ):
            self._sync_compat_view()
        if not self.pie.last_restore_verified:
            raise Error("PIE LZ4 world restore hash mismatch")
        return True

    def _resolve_default_gameplay_so_path(self) -> String:
        if self.project_root.byte_length() == 0:
            return String()
        var root = self.project_root
        while root.byte_length() > 1 and root.endswith("/"):
            var trimmed = String(root[byte=0 : root.byte_length() - 1])
            root = trimmed^
        var cand1 = root + "/build/gameplay.so"
        if file_size(cand1) > 0:
            return cand1
        var cand2 = root + "/build/libgameplay.so"
        if file_size(cand2) > 0:
            return cand2
        return String()

    def _sync_registered_pod_schemas(mut self):
        var res_opt = self.app.resources.get_ptr[PodSchemaRegistryResource]()
        if not res_opt:
            return
        ref res_reg = res_opt.value()[unsafe_offset=0]
        if res_reg.epoch == self._synced_pod_schema_epoch:
            return
        for i in range(len(res_reg.schemas)):
            _ = self.registry.register_pod_schema(res_reg.schemas[i])
        self.registry.ensure_registered_in_world(self.app.world)
        self._synced_pod_schema_epoch = res_reg.epoch

    def configure_hot_reload_trust_policy(
        mut self,
        workspace_root: String = "",
        require_signature: Bool = False,
        ed25519_public_key_hex: String = "",
    ):
        """Installs a workspace-scoped fail-closed `HotReloadTrustPolicy` routed through
        `resolve_effective_plugin_pubkey` and `create_game_hot_reload_host` (`#025`).

        Never adds bare `.` (arbitrary CWD) to `trusted_roots`: when `workspace_root` / `project_root`
        is empty or `.`, trusts only explicit workspace/plugin subdirectories (`build`, `plugins`).
        """
        var root = workspace_root if workspace_root.byte_length() > 0 else self.project_root
        var toml_root = root if root.byte_length() > 0 else String(".")
        var eff_pubkey = resolve_effective_plugin_pubkey(
            ed25519_public_key_hex, toml_root, release_mode=False
        )
        var eff_req_sig = require_signature or eff_pubkey.byte_length() > 0
        var policy = HotReloadTrustPolicy(
            enabled=True,
            require_signature=eff_req_sig,
            ed25519_public_key_hex=eff_pubkey,
        )
        policy.add_standard_plugin_roots(toml_root)
        if (
            self.project_root.byte_length() > 0
            and self.project_root != "."
            and self.project_root != root
        ):
            policy.add_standard_plugin_roots(self.project_root)
        self.app.insert_resource[HotReloadTrustPolicyResource](
            HotReloadTrustPolicyResource(policy, eff_req_sig)
        )
        if not self.hot_reload_host.is_loaded():
            self.hot_reload_host = create_game_hot_reload_host(self.app)
        else:
            self.hot_reload_host.set_trust_policy(policy)
        self._hot_reload_policy_root = root

    def load_gameplay_plugin(mut self, so_path: String) -> Bool:
        if so_path.byte_length() == 0:
            self.push_toast("Gameplay .so load failed: empty path", 2, 3.0)
            return False
        if (
            self.project_root.byte_length() > 0
            and self.project_root != self._hot_reload_policy_root
            and not self.hot_reload_host.trust_policy.requires_sig_check()
        ):
            var pr = self.project_root
            self.configure_hot_reload_trust_policy(pr)
        var ok = self.hot_reload_host.load_or_reload(so_path, self.app.world, self.app.resources)
        if not ok:
            self.push_toast("Gameplay .so load failed: " + self.hot_reload_host.last_error, 2, 3.5)
            return False
        self.gameplay_so_path = so_path
        self._sync_registered_pod_schemas()
        self._sync_compat_view()
        self.push_toast("Loaded gameplay .so (gen " + String(self.hot_reload_host.reload_generation) + ")", 0, 2.0)
        return True

    def reload_gameplay_plugin(mut self, so_path: String = "") -> Bool:
        var target = so_path
        if target.byte_length() == 0:
            target = self.gameplay_so_path
        if target.byte_length() == 0:
            target = self.hot_reload_host.source_path
        if target.byte_length() == 0:
            target = self._resolve_default_gameplay_so_path()
        if target.byte_length() == 0:
            self.push_toast("Reload .so failed: no gameplay .so configured", 2, 3.0)
            return False
        return self.load_gameplay_plugin(target)

    # ---- Code Drawer: Build & Reload, diagnostic jumps ----

    def _code_build_compiler(self, root: String) -> String:
        """Same toolchain resolution as MCP `code.build_hot_reload`: `FLINT_MOJO_BIN`, then the
        project's / engine's pixi env, then `mojo` on PATH."""
        var compiler = env_value("FLINT_MOJO_BIN")
        if compiler.byte_length() > 0:
            return compiler
        var ws_mojo = root + "/.pixi/envs/default/bin/mojo"
        if file_size(ws_mojo) > 0:
            return ws_mojo
        if file_size(".pixi/envs/default/bin/mojo") > 0:
            return String(".pixi/envs/default/bin/mojo")
        return String("mojo")

    def start_code_build(mut self) -> Bool:
        """Build & Reload: starts the async `mojo build --emit shared-lib` of the project's
        `src/gameplay.mojo` into `build/gameplay.so`. `poll_code_build` (every frame) feeds the
        compiler diagnostics into the Code Drawer and hot-reloads only on success."""
        if self.code_build_id >= 0:
            self.push_toast("A gameplay build is already running", 1, 2.0)
            return False
        var root = self.project_root if self.project_root.byte_length() > 0 else String(".")
        while root.byte_length() > 1 and root.endswith("/"):
            var trimmed = String(root[byte=0 : root.byte_length() - 1])
            root = trimmed^
        var entry = root + "/src/gameplay.mojo"
        if file_size(entry) <= 0:
            self.code_drawer.set_build_status(BUILD_STATUS_ERROR, self.code_drawer.build_generation, 1, 0, "No gameplay.mojo")
            self.push_toast("Build failed: " + entry + " not found", 2, 3.0)
            return False
        var so = root + "/build/gameplay.so"
        _ = make_dirs(root + "/build")
        var inc = List[String]()
        inc.append(root + "/src")
        if is_directory("src") and real_path("src")[1] != real_path(root + "/src")[1]:
            inc.append("src")
        var jid = self.code_build_jobs.start_gameplay_so_build(
            root, entry, so, inc, compiler=self._code_build_compiler(root), opt_flag="-O1", werror=True
        )
        if jid < 0:
            self.code_drawer.set_build_status(BUILD_STATUS_ERROR, self.code_drawer.build_generation, 1, 0, "Build start failed")
            self.push_toast("Build failed: could not start mojo", 2, 3.0)
            return False
        self.code_build_id = jid
        self.code_build_so = so
        self.code_build_deadline = code_build_now() + 300.0
        self.code_drawer.set_build_status(BUILD_STATUS_BUILDING, self.code_drawer.build_generation)
        return True

    def poll_code_build(mut self) -> Bool:
        """Advances a running Build & Reload. Returns True on the frame the build finished."""
        var toasts_out = List[Tuple[String, Int, Float32]]()
        var res = ai_poll_art_and_code_builds(
            self.art_jobs,
            self.code_build_jobs,
            self.code_build_id,
            self.code_build_deadline,
            code_build_now(),
            self.code_drawer,
            toasts_out,
        )
        for ti in range(len(toasts_out)):
            self.push_toast(toasts_out[ti][0], toasts_out[ti][1], toasts_out[ti][2])
        if res[0] and res[1]:
            var so_path = self.code_build_so
            var gen = self.code_drawer.build_generation
            if self.load_gameplay_plugin(so_path):
                self.code_drawer.set_build_status(BUILD_STATUS_OK, self.hot_reload_host.reload_generation, 0, res[2])
            else:
                self.code_drawer.set_build_status(BUILD_STATUS_ERROR, gen, 1, res[2], "Reload failed")
        return res[0]

    def open_code_location(mut self, path: String, line: Int = 1) -> Bool:
        """Opens `path` (compiler paths are absolute and used as-is; relative paths resolve
        against the project) in the Code Drawer at `line`, reusing an already-open tab.
        Shows an error toast when the file cannot be read."""
        var ti = self.code_drawer.find_tab(path)
        if ti < 0 and not path.startswith("/"):
            ti = self.code_drawer.find_tab(self._resolve_asset_disk_path(path))
        if ti >= 0:
            self.code_drawer.active_tab = ti
            self.code_drawer.jump_to_line(line)
            return True
        var disk = path if path.startswith("/") else self._resolve_asset_disk_path(path)
        if self.code_drawer.open_file(disk, line) < 0:
            self.push_toast("Cannot open " + path + ": " + self.code_drawer.last_error, 2, 3.0)
            return False
        return True

    # ---- `PhysicsWorld` + Static BVH Scene Raycast ----

    def raycast_scene(self, origin: Vec3, direction: Vec3, max_distance: Float32 = 1000.0) -> StudioRaycastHit:
        return ecs_raycast_scene(
            self.app.world,
            self.app.resources,
            self.static_bvh_colliders,
            self.has_ground_plane,
            self.ground_plane_y,
            self._ground_body_id,
            origin,
            direction,
            max_distance,
        )

    def fill_render_instance_entity_maps(
        self,
        mut out_inst_to_entity: List[Int],
        mut out_inst_to_bits: List[UInt64],
    ):
        ecs_fill_render_instance_entity_maps(self.app.resources, out_inst_to_entity, out_inst_to_bits)

def fill_instance_entity_maps(
    studio: FlintStudioState,
    mut out_inst_to_entity: List[Int],
    mut out_inst_to_bits: List[UInt64],
):
    """Shared helper populating compact GPU instance-to-entity maps for `VisBufferGpuPicker`."""
    studio.fill_render_instance_entity_maps(out_inst_to_entity, out_inst_to_bits)


# ============================================================================
# 5. Procedural Forge Bake-to-`.glb` (`glb_writer.mojo`)
# ============================================================================

def populate_default_studio_scene(mut studio: FlintStudioState):
    """Populates the engine-neutral procedural SubD + ArchKit + Botanical Studio showcase into `app.world`."""
    _ = studio.spawn_entity(
        "Studio_ReferenceGrid",
        position=Vec3(0.0, 0.0, 0.0),
        scale=Vec3(1.0, 1.0, 1.0),
        collider_kind=COLLIDER_BOX,
        collider_half_extents=Vec3(18.0, 0.05, 18.0),
        mass=0.0,
        base_color=Vec3(0.26, 0.31, 0.38),
        roughness=0.58,
        metallic=0.05,
        mesh_id=0,
        record_undo=False,
    )
    var orb_id = studio.spawn_entity(
        "SubD_MaterialOrb",
        position=Vec3(0.0, 0.92, 0.0),
        rotation=Quat(0.0, sin(Float32(-0.24)), 0.0, cos(Float32(-0.24))).normalized(),
        scale=Vec3(1.12, 1.12, 1.12),
        collider_kind=COLLIDER_SPHERE,
        collider_half_extents=Vec3(0.88, 0.88, 0.88),
        mass=0.0,
        base_color=Vec3(0.84, 0.22, 0.18),
        roughness=0.14,
        metallic=0.78,
        mesh_id=1,
        record_undo=False,
    )
    var orb_e = studio.resolve_entity(orb_id)
    if orb_e.valid():
        var st_opt = studio.app.world.get_ptr_mut[StudioStyleComponent](orb_e)
        if st_opt:
            st_opt.value()[unsafe_offset=0].clearcoat = Float32(0.88)
            st_opt.value()[unsafe_offset=0].clearcoat_roughness = Float32(0.05)
        var mo_orb = studio.app.world.get_ptr_mut[MaterialOverrideComponent](orb_e)
        if mo_orb:
            mo_orb.value()[unsafe_offset=0].clearcoat = Float32(0.88)
            mo_orb.value()[unsafe_offset=0].clearcoat_roughness = Float32(0.05)

    _ = studio.spawn_entity(
        "SubD_CatmullTorus",
        position=Vec3(3.1, 2.15, 1.2),
        rotation=Quat(sin(Float32(0.32)), sin(Float32(0.28)), 0.0, cos(Float32(0.42))).normalized(),
        scale=Vec3(1.05, 1.05, 1.05),
        collider_kind=COLLIDER_SPHERE,
        collider_half_extents=Vec3(0.85, 0.85, 0.85),
        mass=8.0,  # Dynamic body: drops & bounces onto reference grid on 1-Click PIE (`F5`)!
        base_color=Vec3(0.20, 0.64, 0.94),
        roughness=0.18,
        metallic=0.82,
        mesh_id=2,
        record_undo=False,
    )
    _ = studio.spawn_entity(
        "ArchKit_Colonnade",
        position=Vec3(0.0, 0.0, 6.0),
        scale=Vec3(1.35, 1.25, 1.25),
        collider_kind=COLLIDER_BOX,
        collider_half_extents=Vec3(4.0, 3.0, 1.5),
        mass=0.0,
        base_color=Vec3(0.76, 0.73, 0.68),
        roughness=0.48,
        metallic=0.08,
        mesh_id=3,
        record_undo=False,
    )
    var foliage_id = studio.spawn_entity(
        "Botanical_FoliageSample",
        position=Vec3(-4.6, 0.0, 2.4),
        scale=Vec3(0.92, 0.92, 0.92),
        collider_kind=COLLIDER_BOX,
        collider_half_extents=Vec3(0.9, 2.6, 0.9),
        mass=0.0,
        base_color=Vec3(0.34, 0.23, 0.14),
        roughness=0.84,
        metallic=0.0,
        mesh_id=4,
        record_undo=False,
    )
    _ = studio.spawn_entity(
        "Botanical_FoliageCanopy",
        position=Vec3(0.0, 0.0, 0.0),
        scale=Vec3(1.0, 1.0, 1.0),
        collider_kind=COLLIDER_NONE,
        mass=0.0,
        base_color=Vec3(0.18, 0.46, 0.22),
        roughness=0.68,
        metallic=0.0,
        mesh_id=5,
        parent_id=foliage_id,
        record_undo=False,
    )
    studio.select_entity(orb_id)
    studio.look_at(Vec3(-5.6, 3.75, -7.4), Vec3(0.15, 0.95, 1.1))
    upload_default_studio_gpu_assets(studio)


def upload_default_studio_gpu_assets(mut studio: FlintStudioState):
    """Registers dedicated non-recycled default mesh materials, showcase meshes (Tier 0 & Tier 1/2), and Bruneton sky onto `ScalableRenderer`."""
    var rend_opt = studio.app.resources.get_ptr_mut[ScalableRenderer]()
    if not rend_opt:
        return
    ref renderer = rend_opt.value()[unsafe_offset=0]

    var n_ents = len(studio.app.world.entities)
    studio.gpu_materials.clear_entity_slots()

    if not studio.gpu_materials.uploaded:
        # Dedicated, immutable, non-recycled default mesh materials (never aliased to `entity_pbr_mat_ids`).
        var mat_grid_id = renderer.register_material(
            MaterialAsset(base_color=Vec3(0.26, 0.31, 0.38), roughness=0.58, metallic=0.05)
        )
        var mat_orb = MaterialAsset(base_color=Vec3(0.84, 0.22, 0.18), roughness=0.14, metallic=0.78)
        mat_orb.clearcoat = Float32(0.88)
        mat_orb.clearcoat_roughness = Float32(0.05)
        var mat_orb_id = renderer.register_material(mat_orb)
        var mat_torus_id = renderer.register_material(
            MaterialAsset(base_color=Vec3(0.20, 0.64, 0.94), roughness=0.18, metallic=0.82)
        )
        var mat_colonnade_id = renderer.register_material(
            MaterialAsset(base_color=Vec3(0.76, 0.73, 0.68), roughness=0.48, metallic=0.08)
        )
        var mat_trunk_id = renderer.register_material(
            MaterialAsset(base_color=Vec3(0.34, 0.23, 0.14), roughness=0.84, metallic=0.0)
        )
        var mat_foliage_id = renderer.register_material(
            MaterialAsset(base_color=Vec3(0.18, 0.46, 0.22), roughness=0.68, metallic=0.0)
        )
        studio.gpu_materials.mat_trunk_id = mat_trunk_id
        studio.gpu_materials.mat_foliage_id = mat_foliage_id

        studio.gpu_materials.grid_mesh_id = renderer.register_mesh(
            build_studio_reference_grid_mesh(36.0, 24), mat_grid_id, build_lods=False
        )
        studio.gpu_materials.orb_mesh_id = renderer.register_mesh(
            build_subd_material_orb(0.88, 3), mat_orb_id, build_lods=True
        )
        studio.gpu_materials.torus_mesh_id = renderer.register_mesh(
            build_subd_catmull_torus(0.82, 0.30, 2), mat_torus_id, build_lods=True
        )
        studio.gpu_materials.colonnade_mesh_id = renderer.register_mesh(
            build_colonnade_arcade_bay(6.0, 4.8, 2.4), mat_colonnade_id, build_lods=True
        )
        var pn = build_botanical_pine(7, 5.4)
        studio.gpu_materials.foliage_trunk_id = renderer.register_mesh(
            pn[0], studio.gpu_materials.mat_trunk_id, build_lods=False
        )
        studio.gpu_materials.foliage_canopy_id = renderer.register_mesh(
            pn[1], studio.gpu_materials.mat_foliage_id, build_lods=False
        )
        studio.gpu_materials.uploaded = True

    # Bind registered showcase mesh IDs back onto matching default showcase entities
    for i in range(n_ents):
        var e = studio.resolve_entity(i)
        if not e.valid():
            continue
        var mr_opt = studio.app.world.get_ptr_mut[MeshRendererComponent](e)
        if not mr_opt or not mr_opt.value()[unsafe_offset=0].mesh_ref.is_empty():
            continue
        var meta_opt = studio.app.world.get_ptr[StudioEntityMetaComponent](e)
        if not meta_opt:
            continue
        var nm = meta_opt.value()[unsafe_offset=0].name
        if nm == "Studio_ReferenceGrid":
            mr_opt.value()[unsafe_offset=0].mesh_id = studio.gpu_materials.grid_mesh_id
        elif nm == "SubD_MaterialOrb":
            mr_opt.value()[unsafe_offset=0].mesh_id = studio.gpu_materials.orb_mesh_id
        elif nm == "SubD_CatmullTorus":
            mr_opt.value()[unsafe_offset=0].mesh_id = studio.gpu_materials.torus_mesh_id
        elif nm == "ArchKit_Colonnade":
            mr_opt.value()[unsafe_offset=0].mesh_id = studio.gpu_materials.colonnade_mesh_id
        elif nm == "Botanical_FoliageSample":
            mr_opt.value()[unsafe_offset=0].mesh_id = studio.gpu_materials.foliage_trunk_id
        elif nm == "Botanical_FoliageCanopy":
            mr_opt.value()[unsafe_offset=0].mesh_id = studio.gpu_materials.foliage_canopy_id

    if renderer.uses_vulkan():
        ref gpu = renderer.gpu_slot[0]
        var atm = BrunetonAtmosphereParams()
        atm.sun_dir = Vec3(0.46, 0.58, -0.67).normalized()
        atm.cloud_coverage = Float32(0.28)
        _ = gpu.set_bruneton_atmosphere(atm, enable_aerial=True)

        gpu.display_mode = AAA_DISPLAY_AGX_REC709
        gpu.enable_vsm = True
        gpu.vsm_scene_center = Vec3(0.0, 1.5, 2.0)
        gpu.vsm_ortho_half_extent = Float32(24.0)
        gpu.enable_rt_shadows = gpu.vk.has_ray_query
        gpu.enable_rt_reflections = gpu.vk.has_ray_query
        gpu.enable_rt_gi = gpu.vk.has_ray_query
        gpu.gi_rays_per_pixel = 6
        gpu.svgf_passes = 1
        gpu.exposure = Float32(1.08)
        gpu.bloom_intensity = Float32(0.08)
    studio._sync_compat_view()


@no_inline
def compute_studio_semantic_health(studio: FlintStudioState) -> StudioSemanticHealth:
    """Computes live floating, penetration, buried, and NavMesh walkability counts directly from Studio entities."""
    return ecs_compute_semantic_health(
        studio.app.world,
        studio.app.resources,
        studio.entities,
        studio.has_ground_plane,
        studio.ground_plane_y,
    )


struct StudioCriticRunResult(Copyable, Movable):
    """Unified output produced by `StudioCriticRunner` across live checks, creative placement, and MCP ratchet verify."""
    var verdict: CriticVerdict
    var metrics: CriticMetrics
    var health: StudioSemanticHealth
    var web_preview_source: String
    var webgpu_preview_validated: Bool
    var web_parity_flip: Float64
    var cap_pixels: List[UInt32]
    var cap_w: Int
    var cap_h: Int
    var prev_baseline_pixels: List[UInt32]
    var prev_baseline_w: Int
    var prev_baseline_h: Int
    var prev_baseline_tx_id: UInt64
    var prev_baseline_step_id: Int
    var used_hdr_flip: Bool

    def __init__(out self):
        self.verdict = CriticVerdict()
        self.metrics = CriticMetrics()
        self.health = StudioSemanticHealth()
        self.web_preview_source = String("missing")
        self.webgpu_preview_validated = False
        self.web_parity_flip = Float64(0.0)
        self.cap_pixels = List[UInt32]()
        self.cap_w = 0
        self.cap_h = 0
        self.prev_baseline_pixels = List[UInt32]()
        self.prev_baseline_w = 0
        self.prev_baseline_h = 0
        self.prev_baseline_tx_id = UInt64(0)
        self.prev_baseline_step_id = -1
        self.used_hdr_flip = False

    def __init__(out self, *, copy: Self):
        self.verdict = copy.verdict.copy()
        self.metrics = copy.metrics.copy()
        self.health = copy.health.copy()
        self.web_preview_source = copy.web_preview_source
        self.webgpu_preview_validated = copy.webgpu_preview_validated
        self.web_parity_flip = copy.web_parity_flip
        self.cap_pixels = copy.cap_pixels.copy()
        self.cap_w = copy.cap_w
        self.cap_h = copy.cap_h
        self.prev_baseline_pixels = copy.prev_baseline_pixels.copy()
        self.prev_baseline_w = copy.prev_baseline_w
        self.prev_baseline_h = copy.prev_baseline_h
        self.prev_baseline_tx_id = copy.prev_baseline_tx_id
        self.prev_baseline_step_id = copy.prev_baseline_step_id
        self.used_hdr_flip = copy.used_hdr_flip


struct StudioCriticRunner:
    """Single shared critic evaluation pipeline consolidating `run_live_critic_check`,
    `place_creative_result`, and `_tool_studio_ratchet_verify` (`#089`/`#090`):
      - Linear HDR-FLIP (`hdr_flip_error`) against reference or baseline pixels
      - Strict `source == "webgpu"` validation with `GATE_STATUS_AMBER` on `software_fallback`
      - Deterministic live semantic health, exposure, hero-thirds, and state-hash verification
      - Persistence of `last_verdict.json` under `.flint/memory/`."""

    @staticmethod
    def prepare(
        mut studio: FlintStudioState,
        workspace_root: String = "",
        pixels_in: List[UInt32] = List[UInt32](),
        w_in: Int = 0,
        h_in: Int = 0,
        ref_pixels: List[UInt32] = List[UInt32](),
        ref_w: Int = 0,
        ref_h: Int = 0,
        web_pixels_in: List[UInt32] = List[UInt32](),
        web_w_in: Int = 0,
        web_h_in: Int = 0,
        web_source_in: String = "",
        web_meta_path: String = "",
        min_floating: Int = 0,
        min_penetration: Int = 0,
        min_playtest_violations: Int = 0,
        min_hero_thirds: Float32 = Float32(0.0),
        caller_expected_hash: UInt64 = UInt64(0),
        caller_has_web_parity: Bool = False,
        caller_web_parity_flip: Float64 = Float64(0.0),
        default_w: Int = 160,
        default_h: Int = 90,
    ) -> StudioCriticRunResult:
        var out = StudioCriticRunResult()
        var eff_root = (
            workspace_root
            if workspace_root.byte_length() > 0
            else (studio.project_root if studio.project_root.byte_length() > 0 else studio.agent_runtime.workspace_root)
        )
        studio.ensure_memory_loaded(eff_root)
        if not studio.app.resources.has[AgentCritic]():
            studio.app.insert_resource(AgentCritic())

        # 1. Resolve viewport pixels
        if len(pixels_in) >= w_in * h_in and w_in > 0 and h_in > 0:
            out.cap_pixels = pixels_in.copy()
            out.cap_w = w_in
            out.cap_h = h_in
        elif len(studio._capture_cache_px) > 0 and studio._capture_cache_w > 0 and studio._capture_cache_h > 0:
            out.cap_pixels = studio._capture_cache_px.copy()
            out.cap_w = studio._capture_cache_w
            out.cap_h = studio._capture_cache_h
        else:
            var prev_lazy = studio.allow_lazy_headless_vulkan
            studio.allow_lazy_headless_vulkan = False
            var cap = studio.render_viewport_capture(default_w, default_h, suppress_stdio=True)
            studio.allow_lazy_headless_vulkan = prev_lazy
            out.cap_w = cap[0]
            out.cap_h = cap[1]
            out.cap_pixels = cap[2].copy()

        # 2. Live semantic health + visual exposure + hero thirds (never lowered by caller!)
        out.health = compute_studio_semantic_health(studio)
        var metrics = CriticMetrics()
        metrics.floating_count = max(out.health.floating_count, max(0, min_floating))
        metrics.penetration_count = max(out.health.penetration_count, max(0, min_penetration))
        metrics.nav_walkable_ratio = out.health.nav_walkable_ratio
        metrics.playtest_violations = max(studio.last_playtest_violations, max(0, min_playtest_violations))
        metrics.state_hash = studio.state_hash()
        for oi in range(min(len(out.health.offending_editor_ids), len(out.health.offending_reasons))):
            metrics.add_offender(out.health.offending_editor_ids[oi], out.health.offending_reasons[oi])
        if len(out.cap_pixels) >= out.cap_w * out.cap_h and out.cap_w > 0 and out.cap_h > 0:
            var exp = compute_image_exposure_ratios(out.cap_pixels)
            metrics.clipped_white_ratio = exp[0]
            metrics.crushed_black_ratio = exp[1]
            metrics.hero_thirds_offset = max(
                compute_hero_thirds_offset(out.cap_pixels, out.cap_w, out.cap_h),
                max(Float32(0.0), min_hero_thirds),
            )
        else:
            metrics.hero_thirds_offset = max(metrics.hero_thirds_offset, max(Float32(0.0), min_hero_thirds))

        # 3. Resolve expected_hash (caller -> pinned regression -> critic baseline_state_hash)
        var exp_hash = caller_expected_hash
        if exp_hash == UInt64(0):
            var m_peek = studio.app.resources.get_ptr[AgentMemoryStore]()
            if m_peek:
                ref regs = m_peek.value()[unsafe_offset=0].regressions
                for ri in range(len(regs)):
                    if regs[ri].expected_hash.byte_length() > 0:
                        var parsed_h = FlintStudioState._parse_u64_hash_str(regs[ri].expected_hash)
                        if parsed_h != UInt64(0):
                            exp_hash = parsed_h
                            break

        # 4. Strict fail-closed WebGPU preview resolution (`source == "webgpu"` + matching state hash)
        var eff_web_px = List[UInt32]()
        var eff_web_w = 0
        var eff_web_h = 0
        var resolved_src = String(web_source_in.strip()).lower()
        var expected_web_hash = studio.compute_web_preview_state_hash(
            max(1, out.cap_w) if out.cap_w > 0 else default_w,
            max(1, out.cap_h) if out.cap_h > 0 else default_h,
        )
        if len(web_pixels_in) >= web_w_in * web_h_in and web_w_in > 0 and web_h_in > 0:
            if resolved_src == "webgpu":
                var disk_provenance_ok: Bool
                if web_meta_path.byte_length() > 0:
                    var whash_sidecar = (
                        String(web_meta_path[byte=0 : web_meta_path.byte_length() - 5]) + ".hash"
                        if web_meta_path.endswith(".meta")
                        else String("")
                    )
                    disk_provenance_ok = FlintStudioState.verify_webgpu_capture_meta(
                        web_meta_path, expected_web_hash, whash_sidecar
                    )
                elif eff_root.byte_length() > 0:
                    disk_provenance_ok = FlintStudioState.has_real_webgpu_preview(
                        eff_root, expected_state_hash=expected_web_hash
                    )
                else:
                    disk_provenance_ok = (
                        studio.last_web_preview_is_webgpu
                        and studio.last_web_preview_state_hash == expected_web_hash
                    )
                if disk_provenance_ok:
                    studio.set_web_preview_pixels(
                        web_pixels_in, web_w_in, web_h_in, expected_web_hash, is_webgpu=True
                    )
                    eff_web_px = web_pixels_in.copy()
                    eff_web_w = web_w_in
                    eff_web_h = web_h_in
                else:
                    studio.last_web_preview_is_webgpu = False
                    studio.last_web_preview_source = String("unverified")
                    resolved_src = String("unverified")
            else:
                if resolved_src.byte_length() == 0:
                    resolved_src = String("unverified")
                studio.last_web_preview_is_webgpu = False
                studio.last_web_preview_source = resolved_src
        elif (
            resolved_src == "software_fallback"
            or resolved_src == "stale_webgpu"
            or resolved_src == "unverified"
        ):
            studio.last_web_preview_is_webgpu = False
            studio.last_web_preview_source = resolved_src
        else:
            var prev_root = studio.project_root
            if prev_root.byte_length() == 0 and eff_root.byte_length() > 0:
                studio.project_root = eff_root
            var has_wg = studio._auto_populate_web_preview_if_rendered(
                max(1, out.cap_w) if out.cap_w > 0 else default_w,
                max(1, out.cap_h) if out.cap_h > 0 else default_h,
            )
            studio.project_root = prev_root
            if has_wg and studio.last_web_preview_is_webgpu and studio.last_web_preview_state_hash == expected_web_hash:
                resolved_src = String("webgpu")
                eff_web_px = studio.last_web_preview_pixels.copy()
                eff_web_w = studio.last_web_preview_w
                eff_web_h = studio.last_web_preview_h
            elif studio.last_web_preview_source == "software_fallback":
                resolved_src = String("software_fallback")
            else:
                resolved_src = String("missing")
        if resolved_src.byte_length() == 0:
            resolved_src = String("missing")

        # 5. Linear HDR-FLIP against explicit ref_pixels OR critic.baseline_pixels + derived metrics
        var c_opt = studio.app.resources.get_ptr_mut[AgentCritic]()
        if c_opt:
            ref critic = c_opt.value()[unsafe_offset=0]
            out.prev_baseline_pixels = critic.baseline_pixels.copy()
            out.prev_baseline_w = critic.baseline_w
            out.prev_baseline_h = critic.baseline_h
            out.prev_baseline_tx_id = critic.baseline_tx_id
            out.prev_baseline_step_id = critic.baseline_step_id
            if exp_hash == UInt64(0) and critic.contract.require_deterministic_hash and critic.baseline_state_hash != UInt64(0):
                exp_hash = critic.baseline_state_hash

            if len(out.cap_pixels) >= out.cap_w * out.cap_h and out.cap_w > 0 and out.cap_h > 0:
                var cmp_ref = List[UInt32]()
                if len(ref_pixels) >= ref_w * ref_h and ref_w > 0 and ref_h > 0:
                    cmp_ref = (
                        ref_pixels.copy()
                        if (ref_w == out.cap_w and ref_h == out.cap_h and len(ref_pixels) == out.cap_w * out.cap_h)
                        else resample_argb_bilinear(ref_pixels, ref_w, ref_h, out.cap_w, out.cap_h)
                    )
                elif (
                    critic.has_baseline
                    and len(critic.baseline_pixels) >= critic.baseline_w * critic.baseline_h
                    and critic.baseline_w > 0
                    and critic.baseline_h > 0
                ):
                    cmp_ref = (
                        critic.baseline_pixels.copy()
                        if (critic.baseline_w == out.cap_w and critic.baseline_h == out.cap_h and len(critic.baseline_pixels) == out.cap_w * out.cap_h)
                        else resample_argb_bilinear(critic.baseline_pixels, critic.baseline_w, critic.baseline_h, out.cap_w, out.cap_h)
                    )
                if len(cmp_ref) == out.cap_w * out.cap_h:
                    var ref_hdr = FlintStudioState._argb_to_linear_hdr_rgb(cmp_ref)
                    var cur_hdr = FlintStudioState._argb_to_linear_hdr_rgb(out.cap_pixels)
                    metrics.flip_mean = Float64(hdr_flip_error(ref_hdr, cur_hdr, out.cap_w, out.cap_h, num_exposures=3))
                    metrics.has_flip = True
                    out.used_hdr_flip = True

            var prev_ht = metrics.hero_thirds_offset
            critic.populate_derived_metrics(
                metrics,
                out.cap_pixels,
                out.cap_w,
                out.cap_h,
                web_pixels=eff_web_px,
                web_w=eff_web_w,
                web_h=eff_web_h,
                expected_hash=exp_hash,
            )
            metrics.hero_thirds_offset = max(metrics.hero_thirds_offset, prev_ht)
            if caller_has_web_parity:
                if metrics.has_web_parity and resolved_src == "webgpu":
                    metrics.web_parity_flip = max(metrics.web_parity_flip, max(0.0, caller_web_parity_flip))
                # Fail-closed (#089/#090): caller-supplied `web_parity_flip` can NEVER
                # self-certify `metrics.has_web_parity` or promote `resolved_src` to `"webgpu"`
                # without verified `.flint/web_preview.meta` (`source == "webgpu"`) + matching state hash.

        metrics.web_preview_source = resolved_src
        out.web_preview_source = resolved_src
        out.webgpu_preview_validated = (resolved_src == "webgpu" and metrics.has_web_parity)
        out.web_parity_flip = metrics.web_parity_flip
        out.metrics = metrics^
        return out^

    @staticmethod
    def evaluate(
        mut studio: FlintStudioState,
        workspace_root: String = "",
        pixels_in: List[UInt32] = List[UInt32](),
        w_in: Int = 0,
        h_in: Int = 0,
        ref_pixels: List[UInt32] = List[UInt32](),
        ref_w: Int = 0,
        ref_h: Int = 0,
        web_pixels_in: List[UInt32] = List[UInt32](),
        web_w_in: Int = 0,
        web_h_in: Int = 0,
        web_source_in: String = "",
        web_meta_path: String = "",
        min_floating: Int = 0,
        min_penetration: Int = 0,
        min_playtest_violations: Int = 0,
        min_hero_thirds: Float32 = Float32(0.0),
        caller_expected_hash: UInt64 = UInt64(0),
        caller_has_web_parity: Bool = False,
        caller_web_parity_flip: Float64 = Float64(0.0),
        default_w: Int = 160,
        default_h: Int = 90,
        persist_verdict: Bool = True,
    ) -> StudioCriticRunResult:
        var res = Self.prepare(
            studio,
            workspace_root=workspace_root,
            pixels_in=pixels_in,
            w_in=w_in,
            h_in=h_in,
            ref_pixels=ref_pixels,
            ref_w=ref_w,
            ref_h=ref_h,
            web_pixels_in=web_pixels_in,
            web_w_in=web_w_in,
            web_h_in=web_h_in,
            web_source_in=web_source_in,
            web_meta_path=web_meta_path,
            min_floating=min_floating,
            min_penetration=min_penetration,
            min_playtest_violations=min_playtest_violations,
            min_hero_thirds=min_hero_thirds,
            caller_expected_hash=caller_expected_hash,
            caller_has_web_parity=caller_has_web_parity,
            caller_web_parity_flip=caller_web_parity_flip,
            default_w=default_w,
            default_h=default_h,
        )
        var c_opt = studio.app.resources.get_ptr_mut[AgentCritic]()
        if c_opt:
            ref critic = c_opt.value()[unsafe_offset=0]
            var v = critic.evaluate(
                res.metrics,
                res.cap_pixels,
                res.cap_w,
                res.cap_h,
                ref_pixels,
                ref_w,
                ref_h,
            )
            res.verdict = v^
            studio.last_web_preview_source = res.web_preview_source
            studio.last_web_parity_flip = res.metrics.web_parity_flip
            studio.last_web_preview_has_parity = res.metrics.has_web_parity
            var eff_root = (
                workspace_root
                if workspace_root.byte_length() > 0
                else (studio.project_root if studio.project_root.byte_length() > 0 else studio.agent_runtime.workspace_root)
            )
            if persist_verdict and eff_root.byte_length() > 0:
                _ = save_critic_verdict_state(
                    critic, res.web_preview_source, res.metrics.web_parity_flip, eff_root + "/.flint/memory"
                )
        return res^
