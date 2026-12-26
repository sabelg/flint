"""Flint Creative 3D Stage Facade (`flint.sketch.stage`).

Hides `EngineApp`, `World`, `Resources`, `TransformPlugin`, `WindowPlugin`, `InputPlugin`,
`RenderPlugin`, and `GamePresentPlugin` behind a concise `Stage3D` + `StageMaterial` API with:
- Move-safe state stored in `StageStateResource` + `TweakPanel` inside `app.resources`
- Forgiving defaults (AgX Rec.709 filmic tone mapping, VSM + RT soft shadows, Bruneton sky + IBL)
- 6 atmospheric `stage.mood(...)` presets (`golden_hour`, `overcast_studio`, `neon_rain`,
  `moonlit_fog`, `stylized_meadow`, `void_gallery`)
- Built-in orbit/pan/dolly camera + `frame_all()` world AABB auto-framing
- F6 `TweakPanel` controls & input capture gating
- `--shots` / `--out` / `--headless-smoke` multi-subframe TSR PNG capture
"""
from std.atomic import Atomic
from std.collections import Dict, List
from std.ffi import external_call, _Global
from std.math import abs, isfinite, max, min, sqrt, tan
from std.memory import bitcast
from std.sys.info import CompilationTarget
from flint.sketch.stage_props import StagePropStore
from flint.app import (
    AppConfig,
    EngineApp,
    FrameTime,
    Resource,
    Resources,
    STAGE_POST_UPDATE,
    STAGE_UPDATE,
)
from flint.app.game_runtime import GamePresentPlugin, GamePresentStateResource
from flint.app.hot_reload import HotReloadTrustPolicy, HotReloadTrustPolicyResource
from flint.app.window_plugin import WindowPlugin, WindowStateResource
from flint.anim.pose import decompose_trs
from flint.assets.city_gis import (
    Frustum6,
    I3dmInstance,
    SUBTREE_SCHEME_OCTREE,
    SUBTREE_SCHEME_QUADTREE,
    TILESET_BV_BOX,
    TILESET_REFINE_ADD,
    TILESET_REFINE_REPLACE,
    TileBatchMetadata,
    TilesetNode,
    TilesetTree,
    ecef_to_enu_pos,
    load_3dtiles_tileset,
    morton_2d,
    morton_3d,
    parse_3dtiles_subtree,
    parse_b3dm_glb_payload,
    parse_b3dm_glb_payload_ex,
    parse_b3dm_glb_payload_with_origin,
    parse_b3dm_glb_payload_with_origin_ex,
    parse_cmpt_payload,
    parse_i3dm_payload,
    resolve_3dtiles_uri,
    select_3dtiles_sse_culled,
    select_3dtiles_sse_report_culled,
    tileset_ecef_transform_to_enu_mat4,
)
from flint.assets.glb_native import parse_native_glb
from flint.assets.jpeg import decode_image_auto
from flint.assets.json import JsonDocument, parse_json
from flint.assets.json_write import json_quote, json_text
from flint.assets.model import NativeMesh, NativeModel
from flint.assets.virtual_mesh_pack import parse_flvm_toc_from_file
from flint.platform.os import (
    close_fd,
    env_value,
    file_size,
    get_time,
    make_dirs,
    parent_directory,
    read_bytes,
    write_file_durable,
)
from flint.net.ws_transport import (
    TLS_CONTENT_APPLICATION_DATA,
    Tls13Session,
    tls13_build_client_finished,
    tls13_build_client_hello,
    tls13_process_server_hello,
    tls13_unwrap_record,
    tls13_wrap_record,
)
from flint.audio.biome_soundscape import BiomeWeatherState
from flint.audio.server import AudioReactiveTelemetry, AudioServer, BUS_MUSIC
from flint.assets.server import AssetServer
from flint.sketch._assets import SketchAssetFiles, packed_entry, packed_model_entry, read_sketch_bytes
from flint.render.aaa_clustered_lights import AaaClusterLight
from flint.render.aaa_3dgs import GaussianSplat3D, compute_3dgs_bounds, parse_3dgs_auto
from flint.render.aaa_bsdf import AAA_MAT_MAX_TEX_ID
from flint.render.aaa_foliage_field import (
    DecalNormalBlendDesc,
    FoliageFieldDispatch,
    FoliageFieldSystem,
)
from flint.render.aaa_skinning_rt import DualQuat
from flint.render.aaa_visbuffer import AAA_IMPOSTOR_MESHLET_SENTINEL, AAA_MAX_BINDLESS
from flint.render.material_graph import (
    MAT_FLAG_ALPHA_BLEND,
    MAT_FLAG_ALPHA_MASKED,
    MAT_FLAG_EMISSIVE_BLOOM,
    MaterialAsset,
)
from flint.sketch._models import ModelInstance, ModelSkin, StageModels, node_transform
from flint.assets.model import NativeMesh
from flint.sketch.camera import StageCamera
from flint.render.shader_dsl import ShaderParamBlock
from flint.render.shader_transpile import emit_image_effect_glsl_es300, emit_image_effect_wgsl
from flint.render.sketch_effects import (
    CameraFeed,
    ImageEffectFn,
    ImageEffectInputs,
    StylizedLookdevConfig,
    compile_image_effect,
    compile_image_effect_ir,
)
from flint.camera.rig import CAM_MODE_ORBIT_FOLLOW, CameraRig
from flint.camera.spline_sequencer import DroneKeyframe, DroneSplinePath, evaluate_drone_spline
from flint.core.detmath import PI, det_atan2, det_cos, det_sin
from flint.core.jobs import JobPool
from flint.core.math import Mat4, Quat, Vec2, Vec3
from flint.core.serial import BlobWriter, fnv64
from flint.ui.tweaks import (
    TWEAK_ACTION,
    TWEAK_CHOICE,
    TWEAK_INTEGER,
    TWEAK_NUMBER,
    TWEAK_TOGGLE,
    TweakPanel,
)
from flint.ecs.world import (
    Entity,
    NULL_ENTITY,
    ParallelCommands,
    World,
    comp_hash64,
)
from flint.input.plugin import InputPlugin, InputStateResource
from flint.physics.plugin import (
    TearableClothComponent,
    TearableRopeComponent,
)
from flint.physics.world import PhysicsWorld
from flint.core.transform import trs
from flint.procedural.biome_scatter import BiomeInstance, BiomeScatterGraph, BiomeScatterResult
from flint.procedural.botany import (
    BotanySpeciesProfile,
    SPECIES_FOLIAGE_CONIFER,
    SPECIES_FOLIAGE_PALM,
    species_profile_for_biome_role,
)
from flint.procedural.foliage import (
    EcologyBatchRenderer,
    bake_conifer_needle_sprig_512,
    bake_fissured_bark_256,
    bake_oak_leaf_sprig_512,
    bake_palm_frond_512,
)
from flint.procedural.forest_succession import PLANT_LOD_DISSOLVE, PLANT_LOD_IMPOSTOR
from flint.render.octa_impostor import (
    OctaImpostorAtlas,
    bake_octa_impostor_atlas,
    dir_to_hemi_oct,
)
from flint.procedural.grammar_wfc import (
    WfcGrid3D,
    WfcSolveResult,
    build_wfc_settlement_mesh,
    build_wfc_settlement_mesh_on_terrain,
)
from flint.procedural.sdf import SdfDcConfig, SdfGraph, contour_sdf
from flint.procedural.terrain_graph import (
    PagedTerrainAtlas,
    PagedTerrainStreamer,
    TerrainField,
    build_cdlod_geomorph_surface_shader,
)
from flint.procedural.textures import TexCanvas
from flint.procedural.weathering import WeatheringAnalysis, WeatheringConfig, analyze_mesh_weathering
from flint.procedural.world_recipe import WorldRecipeGraph, WorldRecipeOutput
from flint.render.aaa_renderer import aaa_camera_basis
from flint.render.aaa_gpu_particles import AaaParticleEmitter
from flint.render.aaa_ibl import BakedIblEnvironment, bake_hdr_image_ibl_cubemap_and_sh9
from flint.render.aaa_post_tsr import (
    AAA_DISPLAY_AGX_REC709,
    CubeLut3D,
    make_lut3d_preset,
    srgb_u8_to_linear,
)
from flint.render.plugin import (
    CameraComponent,
    EnvironmentComponent,
    GaussianSplatComponent,
    MeshRendererComponent,
    PointLightComponent,
    RenderPlugin,
    RenderPluginStateResource,
    SpotLightComponent,
    register_render_codecs,
)
from flint.scene.scene import ComponentRegistry, Scene
from flint.render.render_world import (
    RENDER_TIER_0_HEADLESS_SIMD,
    RENDER_TIER_2_AAA_VISBUFFER_RT,
    RenderWorld,
    ScalableRenderer,
)
from flint.render.stage_material import (
    STAGE_MAT_CEL,
    STAGE_MAT_GLASS,
    STAGE_MAT_PBR,
    STAGE_MAT_SURFACE_SHADER,
    StageMaterial,
    TextureUploadTarget,
    hex_to_linear,
    stage_material_signature,
)
from flint.render.surface_shader import SurfaceShader
from flint.render.virtual_mesh_stream import (
    AsyncTileStreamer,
    DecodedTilePayload,
    VirtualCamera,
    VirtualMeshStreamer,
)
from flint.sketch.objects import StageHit, StageObjects, hit_mesh, local_euler_degrees, within_pick_bounds
from flint.scene.transform_hierarchy import (
    Children, clear_parent, collect_subtree, despawn_recursive,
    GlobalTransform,
    LocalTransform,
    Parent,
    TransformPlugin,
    set_parent,
)
from flint.sketch.geometry import line_geometry, point_geometry
from flint.render.instance_batch import InstanceBatch, valid_instances
from flint.sketch._strokes import StrokePath, StrokeView, stroke_geometry
from flint.sketch._scatter_sampler import ScatterPlacement, sample_surface_scatter
from flint.sketch.stage_camera import (
    StageMeshBound,
    clamp_f32_from_f64,
    compose_world_transform_f64,
    compute_world_matrix,
    frame_all_camera,
    global_transform_is_safe,
    handle_camera_navigation,
    set_camera_pose,
    sync_camera_to_world_and_render,
)
from flint.sketch.stage_capture import (
    StageCaptureContextResource,
    TurntableConfig,
    capture_turntable_frames,
    detect_cli_and_headless,
    execute_capture_subframes,
    execute_capture_subframes_pixels,
    resolve_capture_step_time,
    sync_stage_time_to_renderer,
    write_ab_comparison_png,
)
from flint.sketch.stage_moods import (
    apply_env_and_sun,
    apply_mood_preset,
    apply_sun_angles,
    apply_sun_direction_only,
)
from flint.sketch.stage_ecology import (
    V6_CMD_FIND_INDEXED,
    V6_CMD_SCATTER_BIOME,
    _EcologyImpostorDraw,
    _EcologyStreamEntry,
    _build_octa_impostor_card_mesh,
    _destroy_ecology_stream_entities,
    _ecology_impostor_bark_atlas,
    _ecology_impostor_sprig_atlas,
    _ensure_ecology_materials,
    _submit_ecology_impostors_frame,
    _submit_impostor_draw_batch,
    _u32_words_to_bytes,
    _update_ecology_stream,
    pack_v6_scatter_biome_cmd,
    unpack_and_apply_v6_scatter_biome_cmd,
)
from flint.sketch.stage_serial import (
    _stage_entity_meta_json,
    _stage_f32_json,
    _stage_group_of,
    _stage_label_of,
    _stage_vec3_json,
    build_art_env_json_impl,
    export_flscn_impl,
    export_web_tweaks_json_impl,
)
from flint.sketch.stage_tiles3d import (
    StageStreamingStats,
    TileFeaturePickHit,
    _PagedTerrainStreamEntry,
    _ResidentClusterEntity,
    _ResidentTerrainTile,
    _ResidentTileGpu,
    _ResidentTilePickRecord,
    _TileHttpCache,
    _TilesetStreamEntry,
    _VirtualMeshStreamEntry,
    _evict_resident_tile,
    _expand_3dtiles_1_1_features,
    _fetch_3dtiles_http_range,
    _http_is_remote_uri,
    _http_parent_url,
    _http_resolve_url,
    _tcp_recv_tls_record,
    _tcp_send_all,
    _update_paged_terrain_stream,
    _update_tileset_stream,
    _update_virtual_mesh_stream,
    pick_3dtiles_feature_ray_impl,
)

comptime _DEG_TO_RAD: Float32 = 0.017453292519943295
comptime _RAD_TO_DEG: Float32 = 57.29577951308232

comptime StageFrameFn = def(mut Stage3D, Float32) thin -> None


def _stage_uid_on_exit(ctrl: Int) abi("C"):
    if ctrl != 0:
        external_call["free", NoneType](ctrl)


def _init_stage_uid_ctrl() -> Int:
    var ctrl = external_call["aligned_alloc", Int](Int(64), Int(64))
    if ctrl == 0:
        return 0
    var p = Pointer[Int64, origin=MutAnyOrigin](unsafe_from_address=ctrl)
    for i in range(8):
        p[unsafe_offset=i] = 0
    _ = external_call["__cxa_atexit", Int32](_stage_uid_on_exit, ctrl, Int(0))
    return ctrl


comptime _STAGE_UID_GLOBAL = _Global["FLINT_STAGE_UID_CTRL", _init_stage_uid_ctrl]


def _next_stage_uid() -> UInt64:
    try:
        var ctrl = _STAGE_UID_GLOBAL.get_or_create_ptr()[unsafe_offset=0]
        if ctrl != 0:
            var prev = Pointer[Atomic[Int64], origin=MutAnyOrigin](unsafe_from_address=ctrl)[unsafe_offset=0].fetch_add(Int64(1))
            return UInt64(prev + Int64(1))
    except:
        pass
    return UInt64(1)


def _noop_stage_frame(mut _stage: Stage3D, _dt: Float32):
    pass


def _mean_glass_surface_color(pixels: List[UInt32], count: Int) -> Vec3:
    var linear = Array[Float64, 256](fill=0)
    for c in range(256):
        linear[c] = Float64(srgb_u8_to_linear(c))
    var r: Float64 = 0
    var g: Float64 = 0
    var b: Float64 = 0
    for i in range(count):
        var p = pixels[i]
        r += linear[Int((p >> 16) & 255)]
        g += linear[Int((p >> 8) & 255)]
        b += linear[Int(p & 255)]
    var inv_count = Float64(1) / Float64(count)
    return Vec3(Float32(r * inv_count), Float32(g * inv_count), Float32(b * inv_count))


def upload_extended_pbr_maps(
    mat: StageMaterial, mut ren: ScalableRenderer
) -> Tuple[Int, Int, Int, Int]:
    """Uploads `StageMaterial.pending_{bent_normal_px,aux_px,heights,weather_mask_px}` to Vulkan
    bindless texture slots and returns `(bent_normal_slot, aux_slot, height_slot, weather_mask_slot)`."""
    var s_bn = -1
    var s_aux = -1
    var s_h = -1
    var s_wm = -1
    if (
        mat.pending_bent_normal_w > 0
        and mat.pending_bent_normal_h > 0
        and len(mat.pending_bent_normal_px) >= mat.pending_bent_normal_w * mat.pending_bent_normal_h
    ):
        s_bn = ren.upload_procedural_texture(
            mat.pending_bent_normal_px,
            mat.pending_bent_normal_w,
            mat.pending_bent_normal_h,
            3,
            srgb=False,
            generate_mips=True,
        )
    if (
        mat.pending_aux_w > 0
        and mat.pending_aux_h > 0
        and len(mat.pending_aux_px) >= mat.pending_aux_w * mat.pending_aux_h
    ):
        s_aux = ren.upload_procedural_texture(
            mat.pending_aux_px,
            mat.pending_aux_w,
            mat.pending_aux_h,
            4,
            srgb=False,
            generate_mips=True,
        )
    if (
        mat.pending_heights_w > 0
        and mat.pending_heights_h > 0
        and len(mat.pending_heights) >= mat.pending_heights_w * mat.pending_heights_h
    ):
        var n_h = mat.pending_heights_w * mat.pending_heights_h
        var h_px = List[UInt32](capacity=n_h)
        for i in range(n_h):
            var v = max(Float32(0.0), min(Float32(1.0), mat.pending_heights[i]))
            var u = UInt32(Int(v * Float32(255.0) + Float32(0.5))) & UInt32(0xFF)
            h_px.append(UInt32(0xFF000000) | (u << UInt32(16)) | (u << UInt32(8)) | u)
        s_h = ren.upload_procedural_texture(
            h_px,
            mat.pending_heights_w,
            mat.pending_heights_h,
            5,
            srgb=False,
            generate_mips=True,
        )
    if (
        mat.pending_weather_mask_w > 0
        and mat.pending_weather_mask_h > 0
        and len(mat.pending_weather_mask_px) >= mat.pending_weather_mask_w * mat.pending_weather_mask_h
    ):
        s_wm = ren.upload_procedural_texture(
            mat.pending_weather_mask_px,
            mat.pending_weather_mask_w,
            mat.pending_weather_mask_h,
            6,
            srgb=False,
            generate_mips=True,
        )
    return (s_bn, s_aux, s_h, s_wm)


def _sketch_material_asset(mat: StageMaterial, mut ren: ScalableRenderer) -> Tuple[MaterialAsset, Bool]:
    var eff_asset = mat.asset.copy()
    var upload_failed = False
    if (
        mat.pending_albedo_w > 0
        and mat.pending_albedo_h > 0
        and len(mat.pending_albedo_px) >= mat.pending_albedo_w * mat.pending_albedo_h
    ):
        var s_alb = ren.upload_procedural_texture(
            mat.pending_albedo_px, mat.pending_albedo_w, mat.pending_albedo_h, 0, srgb=True, generate_mips=True
        )
        if s_alb >= 0:
            eff_asset.set_albedo_slot(s_alb)
        else:
            upload_failed = True
            if mat.kind == STAGE_MAT_GLASS and eff_asset.emissive.length_squared() > 0:
                # Preserve the integrated glow of a sparse painted shell on untextured backends.
                var n = mat.pending_albedo_w * mat.pending_albedo_h
                var mean = _mean_glass_surface_color(mat.pending_albedo_px, n)
                ref e = mat.asset.emissive
                eff_asset.emissive = Vec3(e.x * mean.x, e.y * mean.y, e.z * mean.z)
    if (
        mat.pending_normal_w > 0
        and mat.pending_normal_h > 0
        and len(mat.pending_normal_px) >= mat.pending_normal_w * mat.pending_normal_h
    ):
        var s_nrm = ren.upload_procedural_texture(
            mat.pending_normal_px, mat.pending_normal_w, mat.pending_normal_h, 1, srgb=False, generate_mips=True
        )
        if s_nrm >= 0:
            eff_asset.set_normal_slot(s_nrm)
        else:
            upload_failed = True
    if (
        mat.pending_orm_w > 0
        and mat.pending_orm_h > 0
        and len(mat.pending_orm_px) >= mat.pending_orm_w * mat.pending_orm_h
    ):
        var s_orm = ren.upload_procedural_texture(
            mat.pending_orm_px, mat.pending_orm_w, mat.pending_orm_h, 2, srgb=False, generate_mips=True
        )
        if s_orm >= 0:
            eff_asset.set_orm_slot(s_orm)
        else:
            upload_failed = True
    if (
        mat.pending_emissive_w > 0
        and mat.pending_emissive_h > 0
        and len(mat.pending_emissive_px) >= mat.pending_emissive_w * mat.pending_emissive_h
    ):
        var s_emi = ren.upload_procedural_texture(
            mat.pending_emissive_px, mat.pending_emissive_w, mat.pending_emissive_h, 0, srgb=True, generate_mips=True
        )
        if s_emi >= 0:
            eff_asset.set_emissive_slot(s_emi)
            eff_asset.flags |= MAT_FLAG_EMISSIVE_BLOOM
        else:
            upload_failed = True
    var ext_slots = upload_extended_pbr_maps(mat, ren)
    if ext_slots[0] >= 0:
        eff_asset.set_bent_normal_slot(ext_slots[0])
    if ext_slots[1] >= 0:
        eff_asset.set_aux_slot(ext_slots[1])
    if ext_slots[2] >= 0:
        eff_asset.set_height_slot(ext_slots[2])
    if ext_slots[3] >= 0:
        eff_asset.set_weather_mask_slot(ext_slots[3])
    return (eff_asset^, upload_failed)


def _mesh_signature(mesh: NativeMesh) -> UInt64:
    var w = BlobWriter()
    w.integer(len(mesh.positions))
    w.integer(len(mesh.indices))
    w.integer(len(mesh.texcoords))
    w.integer(len(mesh.texcoords1))
    w.integer(len(mesh.normals))
    w.integer(len(mesh.colors))
    w.integer(len(mesh.ao))
    w.boolean(mesh.double_sided)
    w.integer(mesh.alpha_mode)
    w.f32(mesh.alpha_cutoff)
    for i in range(len(mesh.positions)):
        w.f32(mesh.positions[i])
    for i in range(len(mesh.indices)):
        w.integer(mesh.indices[i])
    for i in range(len(mesh.texcoords)):
        w.f32(mesh.texcoords[i])
    for uv in mesh.texcoords1:
        w.f32(uv)
    for i in range(len(mesh.normals)):
        w.f32(mesh.normals[i])
    for i in range(len(mesh.colors)):
        w.u8(mesh.colors[i])
    for i in range(len(mesh.ao)):
        w.u8(mesh.ao[i])
    var h = fnv64(w.data)
    return h if h != 0 else UInt64(1)


@always_inline
def _finite_f32(v: Float32, fallback: Float32) -> Float32:
    return v if isfinite(v) else fallback


@always_inline
def _finite_v3(v: Vec3, fallback: Vec3) -> Vec3:
    return Vec3(
        v.x if isfinite(v.x) else fallback.x,
        v.y if isfinite(v.y) else fallback.y,
        v.z if isfinite(v.z) else fallback.z,
    )


@always_inline
def _is_finite_v3(v: Vec3) -> Bool:
    return isfinite(v.x) and isfinite(v.y) and isfinite(v.z)


@always_inline
def _is_finite_quat(q: Quat) -> Bool:
    return isfinite(q.x) and isfinite(q.y) and isfinite(q.z) and isfinite(q.w)


@always_inline
def _safe_scale_comp(v: Float32, fallback: Float32) -> Float32:
    if not isfinite(v):
        return fallback
    return max(Float32(-1.0e6), min(Float32(1.0e6), v))


@always_inline
def _safe_scale_v3(v: Vec3, fallback: Vec3) -> Vec3:
    return Vec3(
        _safe_scale_comp(v.x, fallback.x),
        _safe_scale_comp(v.y, fallback.y),
        _safe_scale_comp(v.z, fallback.z),
    )


@always_inline
def _safe_quat_from_euler_deg(rot_deg: Vec3, fallback: Quat) -> Quat:
    if not _is_finite_v3(rot_deg):
        return fallback
    var q = Quat.from_euler(
        rot_deg.x * _DEG_TO_RAD,
        rot_deg.y * _DEG_TO_RAD,
        rot_deg.z * _DEG_TO_RAD,
    )
    return q if _is_finite_quat(q) else fallback


@always_inline
def _finite_nonneg_v3(v: Vec3, fallback: Vec3) -> Vec3:
    return Vec3(
        max(Float32(0.0), v.x) if isfinite(v.x) else fallback.x,
        max(Float32(0.0), v.y) if isfinite(v.y) else fallback.y,
        max(Float32(0.0), v.z) if isfinite(v.z) else fallback.z,
    )


@always_inline
def _safe_dir_v3(v: Vec3, fallback: Vec3) -> Vec3:
    if not _is_finite_v3(v):
        return fallback
    var l2 = v.length_squared()
    if not isfinite(l2) or l2 <= Float32(1e-8):
        return fallback
    var d = v.normalized()
    return d if _is_finite_v3(d) else fallback


def _mesh_local_aabb(mesh: NativeMesh) -> Tuple[Vec3, Vec3]:
    var vc = len(mesh.positions) // 3
    if vc <= 0:
        return (Vec3(-0.5, -0.5, -0.5), Vec3(0.5, 0.5, 0.5))
    var ptr = mesh.positions.unsafe_ptr()
    var has_valid = False
    var min_x = Float32(0.0)
    var max_x = Float32(0.0)
    var min_y = Float32(0.0)
    var max_y = Float32(0.0)
    var min_z = Float32(0.0)
    var max_z = Float32(0.0)
    for i in range(vc):
        var px = ptr[unsafe_offset=i * 3 + 0]
        var py = ptr[unsafe_offset=i * 3 + 1]
        var pz = ptr[unsafe_offset=i * 3 + 2]
        if not (isfinite(px) and isfinite(py) and isfinite(pz)):
            continue
        if not has_valid:
            min_x = px
            max_x = px
            min_y = py
            max_y = py
            min_z = pz
            max_z = pz
            has_valid = True
        else:
            if px < min_x:
                min_x = px
            elif px > max_x:
                max_x = px
            if py < min_y:
                min_y = py
            elif py > max_y:
                max_y = py
            if pz < min_z:
                min_z = pz
            elif pz > max_z:
                max_z = pz
    if not has_valid:
        return (Vec3(-0.5, -0.5, -0.5), Vec3(0.5, 0.5, 0.5))
    return (Vec3(min_x, min_y, min_z), Vec3(max_x, max_y, max_z))


comptime _StageMeshBound = StageMeshBound


@fieldwise_init
struct _StageParticleEntry(Copyable, Movable):
    var preset: String
    var pos: Vec3
    var rate: Float32
    var scale: Float32
    var accum: Float32
    var first_emit: Bool


@fieldwise_init
struct StageStateResource(Resource, Movable):
    """Heap-allocated resource in `EngineApp.resources` owning all move-safe `Stage3D` scene & camera state."""
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.sketch.StageStateResource")
    var stage_uid: UInt64
    var objects: StageObjects
    var panel_used_pointer: Bool
    var frame_context: Int
    var frame_dispatch: def(Int) thin -> None
    var handles: List[Entity]
    var mesh_bounds: List[_StageMeshBound]
    var paint_slots: Dict[String, Tuple[Int, UInt64]]
    var material_cache: Dict[UInt64, Int]
    var asset_files: SketchAssetFiles
    var models: StageModels
    var model_parts: Dict[Int, List[Entity]]
    var strokes: List[StrokePath]
    var dynamic_geometry: Dict[UInt64, Int]
    var mesh_cache: Dict[UInt64, Int]
    var cam_rig: CameraRig
    var cam_target: Vec3
    var cam_near_z: Float32
    var cam_far_z: Float32
    var ortho_height: Float32
    var camera_controls: Bool
    var cam_exposure: Float32
    var camera_entity: Entity
    var camera_explicitly_set: Bool
    var camera_spline_active: Bool
    var camera_spline_path: DroneSplinePath
    var camera_spline_duration_s: Float32
    var camera_spline_loop: Bool
    var camera_spline_elapsed: Float32
    var env_entity: Entity
    var environment_probe: BakedIblEnvironment
    var probe_revision: Int
    var hdri_active: Bool
    var hdri_rotation_deg: Float32
    var hdri_intensity: Float32
    var hdri_show_background: Bool
    var clouds_explicitly_set: Bool
    var cloud_coverage: Float32
    var cloud_wind_velocity: Vec3
    var cloud_wind_offset: Vec3
    var cloud_altitude_km: Float32
    var active_mood: String
    var sun_az_deg: Float32
    var sun_el_deg: Float32
    var particles: List[_StageParticleEntry]
    var time_sec: Float32
    var dt: Float32
    var frame_count: Int
    var shots_mode: Bool
    var headless_smoke: Bool
    var effective_headless: Bool
    var shot_out_path: String
    var shot_written: Bool
    var state_i64: Dict[String, Int64]
    var state_blob: List[UInt8]
    var tilesets: List[_TilesetStreamEntry]
    var tileset_http_cache: _TileHttpCache
    var virtual_meshes: List[_VirtualMeshStreamEntry]
    var paged_terrains: List[_PagedTerrainStreamEntry]
    var ecology_streams: List[_EcologyStreamEntry]
    var direct_impostor_draws: List[_EcologyImpostorDraw]
    var extended_pbr_slots: Dict[Int, Tuple[Int, Int, Int, Int]]
    var next_stream_handle: Int
    var last_stream_cam_pos: Vec3
    var last_stream_cam_target: Vec3
    var last_stream_fov_y: Float32
    var last_stream_vp_h: Int
    var has_streamed_once: Bool
    var stream_dirty: Bool
    var stream_cut_frame: Int
    var foliage_trample_updates: Int
    var foliage_trample_count: Int

    def __init__(
        out self,
        shots_mode: Bool,
        headless_smoke: Bool,
        effective_headless: Bool,
        shot_out_path: String,
        stage_uid: UInt64 = 0,
    ):
        self.stage_uid = stage_uid if stage_uid != 0 else _next_stage_uid()
        self.objects = StageObjects()
        self.panel_used_pointer = False
        self.frame_context = 0
        self.frame_dispatch = _stage_frame_dispatch
        self.handles = List[Entity]()
        self.mesh_bounds = List[_StageMeshBound]()
        self.paint_slots = Dict[String, Tuple[Int, UInt64]]()
        self.material_cache = Dict[UInt64, Int]()
        self.asset_files = SketchAssetFiles()
        self.models = StageModels()
        self.model_parts = Dict[Int, List[Entity]]()
        self.strokes = List[StrokePath]()
        self.dynamic_geometry = Dict[UInt64, Int]()
        self.mesh_cache = Dict[UInt64, Int]()
        self.cam_rig = CameraRig(CAM_MODE_ORBIT_FOLLOW)
        self.cam_rig.min_pitch_deg = -90
        self.cam_rig.max_pitch_deg = 90
        self.cam_rig.yaw_deg = Float32(34.0)
        self.cam_rig.pitch_deg = Float32(12.0)
        self.cam_rig.fov_deg = Float32(55.0)
        self.cam_rig.look_offset = Vec3(0.0, 0.0, 0.0)
        self.cam_rig.spring_arm.target_length = Float32(8.0)
        self.cam_rig.spring_arm.current_length.value = Float32(8.0)
        self.cam_target = Vec3(0.0, 0.5, 0.0)
        self.cam_near_z = Float32(0.1)
        self.cam_far_z = Float32(1000.0)
        self.ortho_height = 0.0
        self.camera_controls = True
        self.cam_exposure = Float32(1.0)
        self.camera_entity = NULL_ENTITY
        self.camera_explicitly_set = False
        self.camera_spline_active = False
        self.camera_spline_path = DroneSplinePath()
        self.camera_spline_duration_s = Float32(10.0)
        self.camera_spline_loop = True
        self.camera_spline_elapsed = Float32(0.0)
        self.env_entity = NULL_ENTITY
        self.environment_probe = BakedIblEnvironment()
        self.probe_revision = 0
        self.hdri_active = False
        self.hdri_rotation_deg = Float32(0.0)
        self.hdri_intensity = Float32(1.0)
        self.hdri_show_background = True
        self.clouds_explicitly_set = False
        self.cloud_coverage = Float32(0.0)
        self.cloud_wind_velocity = Vec3(0.0, 0.0, 0.0)
        self.cloud_wind_offset = Vec3(0.0, 0.0, 0.0)
        self.cloud_altitude_km = Float32(1.8)
        self.active_mood = String("golden_hour")
        self.sun_az_deg = Float32(27.35)
        self.sun_el_deg = Float32(12.6)
        self.particles = List[_StageParticleEntry]()
        self.time_sec = Float32(0.0)
        self.dt = Float32(1.0 / 60.0)
        self.frame_count = 0
        self.shots_mode = shots_mode
        self.headless_smoke = headless_smoke
        self.effective_headless = effective_headless
        self.shot_out_path = shot_out_path
        self.shot_written = False
        self.state_i64 = Dict[String, Int64]()
        self.state_blob = List[UInt8]()
        self.tilesets = List[_TilesetStreamEntry]()
        self.tileset_http_cache = _TileHttpCache()
        self.virtual_meshes = List[_VirtualMeshStreamEntry]()
        self.paged_terrains = List[_PagedTerrainStreamEntry]()
        self.ecology_streams = List[_EcologyStreamEntry]()
        self.direct_impostor_draws = List[_EcologyImpostorDraw]()
        self.extended_pbr_slots = Dict[Int, Tuple[Int, Int, Int, Int]]()
        self.next_stream_handle = 1
        self.last_stream_cam_pos = Vec3()
        self.last_stream_cam_target = Vec3()
        self.last_stream_fov_y = Float32(0.0)
        self.last_stream_vp_h = 0
        self.has_streamed_once = False
        self.stream_dirty = False
        self.stream_cut_frame = 0
        self.foliage_trample_updates = 0
        self.foliage_trample_count = 0


def _sys_stage_sanitize_transforms(
    world_ptr: Pointer[World, MutAnyOrigin],
    _res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    ref world = world_ptr[unsafe_offset=0]
    var gt_mask = world.bit_for[GlobalTransform]()
    var entities = world.query_entities(gt_mask)
    for i in range(len(entities)):
        var e = entities[i]
        var gt_opt = world.get_ptr_mut[GlobalTransform](e)
        if not gt_opt:
            continue
        ref gt = gt_opt.value()[unsafe_offset=0]
        if global_transform_is_safe(gt):
            continue
        gt = compose_world_transform_f64(world, e)


def _compute_world_matrix(world: World, entity: Entity) -> Mat4:
    return compute_world_matrix(world, entity)


def _sync_camera_to_world_and_render(
    mut state: StageStateResource,
    mut world: World,
    mut rstate: RenderPluginStateResource,
):
    sync_camera_to_world_and_render(
        state.cam_rig,
        state.cam_target,
        state.cam_near_z,
        state.cam_far_z,
        state.ortho_height,
        state.cam_exposure,
        state.camera_entity,
        world,
        rstate,
    )


def _frame_all_state(
    mut state: StageStateResource,
    mut phys: PhysicsWorld,
    mut world: World,
    mut rstate: RenderPluginStateResource,
    view_w: Int,
    view_h: Int,
    padding: Float32 = 1.15,
):
    frame_all_camera(
        state.cam_rig,
        phys,
        state.cam_target,
        state.ortho_height,
        state.camera_explicitly_set,
        state.cam_near_z,
        state.cam_far_z,
        state.cam_exposure,
        state.camera_entity,
        state.mesh_bounds,
        world,
        rstate,
        view_w,
        view_h,
        padding=padding,
    )


def _build_particle_emitter(
    preset: String,
    pos: Vec3,
    spawn_count: Int,
    scale: Float32,
    use_vulkan: Bool,
) -> AaaParticleEmitter:
    var p = preset.lower()
    var safe_pos = _finite_v3(pos, Vec3(0.0, 0.0, 0.0))
    var sc = max(Float32(0.05), min(Float32(1000.0), scale)) if isfinite(scale) else Float32(1.0)
    var safe_spawn = max(0, min(8191, spawn_count))
    var safe_gy = safe_pos.y - Float32(2.0)
    if not isfinite(safe_gy):
        safe_gy = safe_pos.y
    if p == "sparks" or p == "spark" or p == "spark_burst" or p == "embers":
        if use_vulkan:
            return AaaParticleEmitter.sparks(
                safe_pos,
                Vec3(0.0, Float32(2.4) * sc, 0.0),
                spawn_count=safe_spawn,
                spread=Float32(4.2) * sc,
                lifetime=Float32(0.85),
                ground_y=safe_gy,
            )
        return AaaParticleEmitter.generic(
            safe_pos,
            Vec3(0.0, Float32(2.2) * sc, 0.0),
            safe_spawn,
            color=Vec3(1.0, 0.62, 0.18),
            end_color=Vec3(0.85, 0.20, 0.04),
            size=Float32(0.06) * sc,
            end_size=Float32(0.02) * sc,
            lifetime=Float32(0.85),
            spawn_radius=Float32(0.08) * sc,
            velocity_spread=Float32(3.0) * sc,
            gravity_scale=Float32(0.85),
            additive=True,
        )
    if p == "smoke" or p == "drift_smoke" or p == "steam":
        if use_vulkan:
            return AaaParticleEmitter.drift_smoke(
                safe_pos,
                Vec3(0.0, Float32(0.85) * sc, 0.0),
                spawn_count=safe_spawn,
                size=Float32(0.65) * sc,
                lifetime=Float32(1.05),
            )
        return AaaParticleEmitter.generic(
            safe_pos,
            Vec3(0.0, Float32(0.85) * sc, 0.0),
            safe_spawn,
            color=Vec3(0.74, 0.76, 0.80),
            end_color=Vec3(0.42, 0.44, 0.48),
            size=Float32(0.32) * sc,
            end_size=Float32(0.62) * sc,
            alpha=Float32(0.72),
            end_alpha=Float32(0.0),
            lifetime=Float32(1.05),
            spawn_radius=Float32(0.18) * sc,
            velocity_spread=Float32(1.2) * sc,
            gravity_scale=Float32(-0.15),
            additive=False,
            lit=True,
        )
    if p == "spray" or p == "water_spray" or p == "splash":
        if use_vulkan:
            return AaaParticleEmitter.water_spray(
                safe_pos,
                Vec3(0.0, Float32(1.4) * sc, 0.0),
                spawn_count=safe_spawn,
                size=Float32(0.42) * sc,
                lifetime=Float32(0.60),
            )
        return AaaParticleEmitter.generic(
            safe_pos,
            Vec3(0.0, Float32(1.4) * sc, 0.0),
            safe_spawn,
            color=Vec3(0.78, 0.86, 0.95),
            size=Float32(0.22) * sc,
            alpha=Float32(0.78),
            end_alpha=Float32(0.0),
            lifetime=Float32(0.60),
            spawn_radius=Float32(0.14) * sc,
            velocity_spread=Float32(1.8) * sc,
            gravity_scale=Float32(0.45),
            additive=False,
            lit=True,
        )
    if p == "plasma" or p == "exhaust_plasma" or p == "magic":
        if use_vulkan:
            return AaaParticleEmitter.exhaust_plasma(
                safe_pos,
                Vec3(0.0, Float32(1.8) * sc, 0.0),
                spawn_count=safe_spawn,
                size=Float32(0.14) * sc,
                lifetime=Float32(0.22),
            )
        return AaaParticleEmitter.generic(
            safe_pos,
            Vec3(0.0, Float32(1.6) * sc, 0.0),
            safe_spawn,
            color=Vec3(0.42, 0.78, 1.0),
            size=Float32(0.11) * sc,
            lifetime=Float32(0.32),
            spawn_radius=Float32(0.04) * sc,
            velocity_spread=Float32(0.8) * sc,
            gravity_scale=Float32(0.0),
            additive=True,
        )
    if p == "fire" or p == "flame":
        return AaaParticleEmitter.generic(
            safe_pos,
            Vec3(0.0, Float32(1.9) * sc, 0.0),
            safe_spawn,
            color=Vec3(4.2, 1.5, 0.25),
            end_color=Vec3(1.1, 0.15, 0.02),
            size=Float32(0.18) * sc,
            end_size=Float32(0.03) * sc,
            lifetime=Float32(0.65),
            spawn_radius=Float32(0.14) * sc,
            velocity_spread=Float32(0.85) * sc,
            gravity_scale=Float32(-0.35),
            additive=True,
        )
    return AaaParticleEmitter.generic(
        safe_pos,
        Vec3(0.0, Float32(0.25) * sc, 0.0),
        safe_spawn,
        color=Vec3(1.6, 1.45, 0.65),
        size=Float32(0.07) * sc,
        lifetime=Float32(1.5),
        spawn_radius=Float32(1.4) * sc,
        velocity_spread=Float32(0.6) * sc,
        gravity_scale=Float32(-0.02),
        additive=True,
    )


def _update_mesh_vertices(
    mut mesh_bounds: List[_StageMeshBound], mut dynamic_geometry: Dict[UInt64, Int],
    mut renderer: ScalableRenderer, entity: Entity, mut component: MeshRendererComponent, mesh: NativeMesh,
) -> Bool:
    var id = component.mesh_id
    if id < 0 or id >= len(renderer.cpu_meshes) or len(mesh.positions) == 0:
        return False
    ref old = renderer.cpu_meshes[id]
    if len(mesh.positions) != len(old.positions) or len(mesh.positions) % 3 != 0:
        return False
    if len(mesh.normals) != 0 and len(mesh.normals) != len(mesh.positions):
        return False
    if len(mesh.indices) > 0 and mesh.indices != old.indices:
        return False
    for value in mesh.positions:
        if not isfinite(value):
            return False
    for value in mesh.normals:
        if not isfinite(value):
            return False

    var bounds = _mesh_local_aabb(mesh)
    var center = bounds[0] * Float32(0.5) + bounds[1] * Float32(0.5)
    var radius = (bounds[1] - center).length() + Float32(0.01)
    if not isfinite(radius):
        return False
    var key = entity.to_bits()
    var is_private = dynamic_geometry.get(key, -1) == id
    if is_private:
        if renderer.uses_vulkan() and not renderer.gpu_slot[0].update_sketch_vertices(id, mesh, center, radius):
            return False
        for i in range(len(mesh.positions)):
            old.positions[i] = mesh.positions[i]
        if len(mesh.normals) > 0:
            old.normals.resize(len(mesh.normals), 0.0)
            for i in range(len(mesh.normals)):
                old.normals[i] = mesh.normals[i]
        old.bounds_verts = len(mesh.positions)
        old.bounds_center = center
        old.bounds_radius = radius
    else:
        # An ordinary stage.add shares immutable mesh data between identical instances.
        # Preserve UVs, vertex colours and untouched attributes of that source.
        var owned = old.copy()
        owned.positions = mesh.positions.copy()
        if len(mesh.normals) > 0:
            owned.normals = mesh.normals.copy()
        owned.bounds_verts = 0
        owned.ensure_bounds()
        var private_id = renderer.register_mesh(owned, component.material_id, build_lods=False)
        if private_id < 0 or (renderer.uses_vulkan() and renderer.gpu_slot[0].geom.meshes[private_id].lod_count == 0):
            return False
        component.mesh_id = private_id
        dynamic_geometry[key] = private_id
    for i in range(len(mesh_bounds)):
        if mesh_bounds[i].entity == entity:
            mesh_bounds[i].local_min = bounds[0]
            mesh_bounds[i].local_max = bounds[1]
            break
    return True


def _stage_frame_dispatch(addr: Int):
    ref stage = Pointer[Stage3D, MutAnyOrigin](unsafe_from_address=addr)[]
    stage._frame_cb(stage, stage.dt)
    stage._sync_time_to_renderer()


def _stage_prepare_shutter_substep(addr: Int, sub_dt: Float32):
    ref stage = Pointer[Stage3D, MutAnyOrigin](unsafe_from_address=addr)[]
    var st_opt = stage.app.resources.get_ptr_mut[StageStateResource]()
    if not st_opt:
        return
    ref st = st_opt.value()[unsafe_offset=0]
    var safe_sub = sub_dt if (isfinite(sub_dt) and sub_dt > Float32(0.0)) else Float32(0.0)
    var next_time_64 = Float64(stage.time_sec if isfinite(stage.time_sec) else Float32(0.0)) + Float64(safe_sub)
    if not isfinite(next_time_64) or next_time_64 > 1.0e12:
        next_time_64 = 1.0e12
    stage.dt = safe_sub
    stage.time_sec = Float32(next_time_64)
    st.dt = safe_sub
    st.time_sec = stage.time_sec
    if stage._has_frame_cb:
        st.frame_context = addr
        st.frame_dispatch = _stage_frame_dispatch
    stage._advance_cloud_wind(safe_sub)
    stage._sync_time_to_renderer()


def _stage3d_sketch_host_trust_policy(
    workspace_root: String = ".", stage_dir: String = ""
) -> HotReloadTrustPolicy:
    """Builds a fail-closed `HotReloadTrustPolicy` scoped via `add_standard_plugin_roots` (`#025`)
    so `Stage3D` / `Stage3DSketchHost` never widen plugin trust to raw workspace root `"."`."""
    var pol = HotReloadTrustPolicy(enabled=True)
    pol.add_standard_plugin_roots(workspace_root)
    if stage_dir.byte_length() > 0:
        pol.add_trusted_root(stage_dir)
    return pol^


def _update_stage_streaming(
    mut world: World,
    mut state: StageStateResource,
    mut renderer: ScalableRenderer,
    mut phys: PhysicsWorld,
    rstate: RenderPluginStateResource,
):
    if (
        len(state.tilesets) == 0
        and len(state.virtual_meshes) == 0
        and len(state.paged_terrains) == 0
        and len(state.ecology_streams) == 0
    ):
        return
    var cam_pos = rstate.editor_camera.eye
    var cam_tgt = rstate.editor_camera.target
    var fov_deg = rstate.editor_camera.fov_y_deg
    var vp_w = max(64, renderer.width)
    var vp_h = max(64, renderer.height)
    var aspect = Float32(vp_w) / Float32(vp_h)

    var need_update = (not state.has_streamed_once) or state.stream_dirty
    if not need_update:
        if (
            (cam_pos - state.last_stream_cam_pos).length_squared() >= Float32(1e-10)
            or (cam_tgt - state.last_stream_cam_target).length_squared() >= Float32(1e-10)
            or abs(fov_deg - state.last_stream_fov_y) >= Float32(1e-4)
            or vp_h != state.last_stream_vp_h
        ):
            need_update = True
        else:
            for ti in range(len(state.tilesets)):
                if (
                    state.tilesets[ti].dirty
                    or len(state.tilesets[ti].async_streamer.ready_queue) > 0
                    or len(state.tilesets[ti].async_streamer.pending_node_ids) > 0
                ):
                    need_update = True
                    break
            if not need_update:
                for vi in range(len(state.virtual_meshes)):
                    if state.virtual_meshes[vi].dirty:
                        need_update = True
                        break
            if not need_update:
                for pi in range(len(state.paged_terrains)):
                    if state.paged_terrains[pi].dirty:
                        need_update = True
                        break
            if not need_update:
                for ei in range(len(state.ecology_streams)):
                    if state.ecology_streams[ei].dirty:
                        need_update = True
                        break
    if not need_update:
        return

    state.last_stream_cam_pos = cam_pos
    state.last_stream_cam_target = cam_tgt
    state.last_stream_fov_y = fov_deg
    state.last_stream_vp_h = vp_h
    state.has_streamed_once = True
    state.stream_dirty = False
    state.stream_cut_frame += 1

    var fov_rad = fov_deg * Float32(0.017453292519943295)
    for ti in range(len(state.tilesets)):
        _update_tileset_stream(
            state.tilesets[ti], cam_pos, cam_tgt, fov_rad, aspect, vp_h, state.stream_cut_frame, world, renderer
        )
    for vi in range(len(state.virtual_meshes)):
        _update_virtual_mesh_stream(state.virtual_meshes[vi], cam_pos, fov_rad, vp_h, world, renderer)
    for pi in range(len(state.paged_terrains)):
        _update_paged_terrain_stream(state.paged_terrains[pi], cam_pos, world, renderer, phys)
    for ei in range(len(state.ecology_streams)):
        _update_ecology_stream(state.ecology_streams[ei], cam_pos, world, renderer)


def _clear_stage_streaming(
    mut world: World,
    mut state: StageStateResource,
    mut renderer: ScalableRenderer,
    mut phys: PhysicsWorld,
):
    for ti in range(len(state.tilesets)):
        ref ts = state.tilesets[ti]
        for ri in range(len(ts.resident_tiles) - 1, -1, -1):
            _evict_resident_tile(ts, ri, world, renderer)
        if not ts.anchor_entity.is_null() and world.is_alive(ts.anchor_entity):
            _ = despawn_recursive(world, ts.anchor_entity)
    state.tilesets.clear()

    for vi in range(len(state.virtual_meshes)):
        ref vm = state.virtual_meshes[vi]
        for ai in range(len(vm.active_entities)):
            var e = vm.active_entities[ai].entity
            if world.is_alive(e):
                _ = despawn_recursive(world, e)
        vm.active_entities.clear()
        vm.streamer.shutdown(renderer)
        if not vm.anchor_entity.is_null() and world.is_alive(vm.anchor_entity):
            _ = despawn_recursive(world, vm.anchor_entity)
    state.virtual_meshes.clear()

    for pi in range(len(state.paged_terrains)):
        ref pt = state.paged_terrains[pi]
        for ai in range(len(pt.active_tiles)):
            var rt = pt.active_tiles[ai]
            if world.is_alive(rt.entity):
                _ = despawn_recursive(world, rt.entity)
            if rt.mesh_id >= 0:
                _ = renderer.remove_mesh(rt.mesh_id)
            if rt.has_collider and rt.phys_body_slot >= 0:
                phys.remove_body(rt.phys_body_slot)
        pt.active_tiles.clear()
    state.paged_terrains.clear()
    for ei in range(len(state.ecology_streams)):
        _destroy_ecology_stream_entities(
            state.ecology_streams[ei], world, renderer, clear_cached_meshes=True
        )
    state.ecology_streams.clear()
    state.direct_impostor_draws.clear()
    state.has_streamed_once = False
    state.stream_dirty = False


def _sys_stage_update(
    world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    ref world = world_ptr[unsafe_offset=0]
    ref resources = res_ptr[unsafe_offset=0]
    var st_opt = resources.get_ptr_mut[StageStateResource]()
    var rend_opt = resources.get_ptr_mut[ScalableRenderer]()
    var rstate_opt = resources.get_ptr_mut[RenderPluginStateResource]()
    if not st_opt or not rend_opt or not rstate_opt:
        return
    if not resources.has[PhysicsWorld]():
        resources.insert[PhysicsWorld](PhysicsWorld())
    var phys_opt = resources.get_ptr_mut[PhysicsWorld]()
    if not phys_opt:
        return
    ref state = st_opt.value()[unsafe_offset=0]
    ref renderer = rend_opt.value()[unsafe_offset=0]
    ref rstate = rstate_opt.value()[unsafe_offset=0]
    ref phys = phys_opt.value()[unsafe_offset=0]

    var frame_dt = Float32(1.0 / 60.0)
    var ft_opt = resources.get_ptr[FrameTime]()
    if ft_opt:
        frame_dt = ft_opt.value()[unsafe_offset=0].delta_seconds

    state.models.update(world, renderer, frame_dt)
    # GamePresentPlugin handles F6 and pointer capture in PRE_UPDATE and draws
    # the panel in POST_UPDATE. Replaying the key edge here toggles it twice.
    var present = resources.get_ptr[GamePresentStateResource]()
    var panel_used = Bool(present) and present.value()[unsafe_offset=0].dev_overlays_consumed_input
    var inp_opt = resources.get_ptr_mut[InputStateResource]()
    var win_opt = resources.get_ptr_mut[WindowStateResource]()
    state.panel_used_pointer = panel_used
    if inp_opt:
        ref input = inp_opt.value()[unsafe_offset=0].input
        if input.key_pressed(256) and win_opt:  # Escape closes interactive window
            win_opt.value()[unsafe_offset=0].request_close()

        var safe_frame_dt = frame_dt if (isfinite(frame_dt) and frame_dt > Float32(0.0)) else Float32(0.0)
        if safe_frame_dt > Float32(1.0):
            safe_frame_dt = Float32(1.0)

        if not panel_used and state.camera_controls and not state.camera_spline_active:
            handle_camera_navigation(
                input,
                state.cam_rig,
                phys,
                state.cam_target,
                state.ortho_height,
                state.camera_explicitly_set,
                state.cam_near_z,
                state.cam_far_z,
                state.cam_exposure,
                state.camera_entity,
                state.mesh_bounds,
                world,
                rstate,
                renderer.width,
                renderer.height,
                safe_frame_dt,
            )

    var safe_dt = frame_dt if (isfinite(frame_dt) and frame_dt > Float32(0.0)) else Float32(0.0)
    if safe_dt > Float32(1.0):
        safe_dt = Float32(1.0)
    if state.camera_spline_active and len(state.camera_spline_path.keyframes) > 0:
        state.camera_spline_elapsed += safe_dt
        var dur = state.camera_spline_duration_s
        var eval_t = Float32(0.0)
        if dur > Float32(1e-5):
            if state.camera_spline_loop:
                var raw_t = state.camera_spline_elapsed
                var wraps = Float32(Int(raw_t / dur))
                eval_t = raw_t - wraps * dur
                if eval_t < Float32(0.0):
                    eval_t += dur
            else:
                eval_t = min(state.camera_spline_elapsed, dur)
        var cs = evaluate_drone_spline(state.camera_spline_path, eval_t)
        var look_dist = Float32(50.0)
        var n_kf = len(state.camera_spline_path.keyframes)
        if n_kf == 1:
            look_dist = max(Float32(0.5), (state.camera_spline_path.keyframes[0].look_at - cs.pos).length())
        set_camera_pose(
            state.cam_rig,
            phys,
            state.cam_target,
            state.camera_explicitly_set,
            state.cam_near_z,
            state.cam_far_z,
            state.ortho_height,
            state.cam_exposure,
            state.camera_entity,
            world,
            rstate,
            cs.pos,
            cs.pos + cs.forward * look_dist,
            fov_deg=cs.fov_deg,
        )
        rstate.editor_camera.up = cs.up
    else:
        state.cam_rig.update(phys, state.cam_target, safe_dt)
        _sync_camera_to_world_and_render(state, world, rstate)

    # Pump managed AudioServer (listener pose, offline deterministic quantums when headless, and u_audio[4])
    var audio_opt = resources.get_ptr_mut[AudioServer]()
    if audio_opt:
        ref srv = audio_opt.value()[unsafe_offset=0]
        var cam_pos = rstate.editor_camera.eye
        var cam_fwd = (rstate.editor_camera.target - cam_pos).normalized()
        var cam_up = rstate.editor_camera.up.normalized()
        var cam_right = cam_fwd.cross(cam_up).normalized()
        srv.set_listener(cam_pos, Vec3(), cam_fwd, cam_right, cam_up)
        if not srv.rt_running:
            var q_frames = max(64, min(512, srv.quantum_frames))
            var n_q = max(1, min(4, Int(safe_dt * Float32(srv.sample_rate) / Float32(q_frames) + Float32(0.5))))
            var scratch = List[Float32](length=q_frames * 2, fill=Float32(0.0))
            for _ in range(n_q):
                srv.render_offline_quantum(scratch, q_frames)
        renderer.set_audio_telemetry(srv.reactive_telemetry())

    var use_vk = renderer.uses_vulkan()
    for pi in range(len(state.particles)):
        ref entry = state.particles[pi]
        var eff_rate = max(Float32(0.0), min(Float32(500000.0), entry.rate)) if isfinite(entry.rate) else Float32(0.0)
        var spawn_n = 0
        if entry.first_emit:
            entry.first_emit = False
            if eff_rate > Float32(0.0):
                spawn_n = max(1, min(8191, Int(eff_rate + Float32(0.5))))
        elif safe_dt > Float32(0.0) and eff_rate > Float32(0.0):
            var prev_acc = entry.accum if (isfinite(entry.accum) and entry.accum >= Float32(0.0)) else Float32(0.0)
            var next_acc = min(Float32(8191.0), prev_acc + eff_rate * safe_dt)
            spawn_n = max(0, min(8191, Int(next_acc)))
            entry.accum = max(Float32(0.0), next_acc - Float32(spawn_n))
        if spawn_n > 0:
            rstate.extra_particle_emitters.append(
                _build_particle_emitter(entry.preset, entry.pos, spawn_n, entry.scale, use_vk)
            )

    # Window/input systems have pumped this frame; extraction and rendering still follow.
    # Consume the callback before calling it, so nested captures cannot dispatch it twice.
    if state.frame_context != 0:
        var addr = state.frame_context
        state.frame_context = 0
        state.frame_dispatch(addr)

    _update_stage_streaming(world, state, renderer, phys, rstate)
    _submit_ecology_impostors_frame(state.ecology_streams, state.direct_impostor_draws, renderer)

    for i in range(len(state.strokes)):
        ref stroke = state.strokes[i]
        var view = StrokeView(_compute_world_matrix(world, stroke.entity), rstate.editor_camera, renderer.height)
        if stroke.view.matches(view):
            continue
        var mr = world.get_ptr_mut[MeshRendererComponent](stroke.entity)
        if mr:
            var mesh = stroke_geometry(stroke.points, stroke.width_px, stroke.tip_width_px, view)
            if _update_mesh_vertices(state.mesh_bounds, state.dynamic_geometry, renderer, stroke.entity, mr.value()[], mesh):
                stroke.view = view^


def _detect_cli_and_headless(
    headless_arg: Bool,
) -> Tuple[Bool, Bool, Bool, String]:
    return detect_cli_and_headless(headless_arg)


struct Stage3D(Movable, TextureUploadTarget, StagePropStore):
    """High-level creative 3D stage hiding ECS, Vulkan, plugins, camera rig, and screenshot loops."""
    var app: EngineApp
    var time_sec: Float32
    var dt: Float32
    var _frame_cb: StageFrameFn
    var _has_frame_cb: Bool
    var _last_time_s: Float64
    var _stage_uid: UInt64

    def __init__(
        out self,
        title: String = "Flint Sketch",
        width: Int = 1280,
        height: Int = 720,
        mood: String = "golden_hour",
        headless: Bool = False,
        tier: UInt32 = RENDER_TIER_2_AAA_VISBUFFER_RT,
    ):
        var cli = _detect_cli_and_headless(headless)
        var shots_mode = cli[0]
        var headless_smoke = cli[1]
        var effective_headless = cli[2]
        var out_path = cli[3]

        self.app = EngineApp(
            AppConfig(
                title=title,
                headless=effective_headless,
                fixed_hz=Float32(60.0),
            )
        )
        self.time_sec = Float32(0.0)
        self.dt = Float32(1.0 / 60.0)
        self._frame_cb = _noop_stage_frame
        self._has_frame_cb = False
        self._last_time_s = get_time()
        self._stage_uid = _next_stage_uid()

        self.app.add_plugin(TransformPlugin(snapshot_prev_in_fixed=False))
        self.app.add_plugin(
            WindowPlugin(headless=effective_headless, width=width, height=height, title=title)
        )
        self.app.add_plugin(InputPlugin(enable_evdev=not effective_headless))
        self.app.add_plugin(RenderPlugin(tier=tier, width=width, height=height))
        self.app.add_plugin(GamePresentPlugin(vsync=True))

        var gp_opt = self.app.resources.get_ptr_mut[GamePresentStateResource]()
        if gp_opt:
            gp_opt.value()[unsafe_offset=0].primitives_registered = True

        if not self.app.resources.has[HotReloadTrustPolicyResource]():
            self.app.insert_resource[HotReloadTrustPolicyResource](
                HotReloadTrustPolicyResource(
                    policy=_stage3d_sketch_host_trust_policy(),
                    release_enforced=False,
                )
            )

        var pack_path = env_value("FLINT_ASSET_PACK")
        if not pack_path:
            pack_path = "assets.flpk"
        if file_size(pack_path) > 0:
            var server = AssetServer(enable_watcher=False)
            if server.mount_flpk(pack_path):
                self.app.insert_resource[AssetServer](server^)

        var tw = TweakPanel(visible=False)
        tw.canvas_w = max(64, width)
        tw.canvas_h = max(64, height)
        self.app.insert_resource[TweakPanel](tw^)

        var st = StageStateResource(
            shots_mode,
            headless_smoke,
            effective_headless,
            out_path,
            stage_uid=self._stage_uid,
        )

        var env_e = self.app.world.spawn()
        _ = self.app.world.insert[EnvironmentComponent](env_e, EnvironmentComponent())
        st.env_entity = env_e

        var cam_e = self.app.world.spawn()
        _ = self.app.world.insert[LocalTransform](cam_e, LocalTransform())
        _ = self.app.world.insert[GlobalTransform](cam_e, GlobalTransform())
        _ = self.app.world.insert[CameraComponent](
            cam_e, CameraComponent(fov_y_deg=55.0, near_z=0.1, far_z=1000.0, exposure=1.0, active=True, look_target_offset=Vec3(0.0, 0.0, 1.0))
        )
        if not self.app.resources.has[PhysicsWorld]():
            self.app.insert_resource[PhysicsWorld](PhysicsWorld())
        st.camera_entity = cam_e
        var init_phys_opt = self.app.resources.get_ptr_mut[PhysicsWorld]()
        if init_phys_opt:
            st.cam_rig.update(init_phys_opt.value()[unsafe_offset=0], st.cam_target, Float32(0.0))

        self.app.insert_resource[StageStateResource](st^)
        self.app.insert_resource[StageCaptureContextResource](StageCaptureContextResource())
        _ = self.app.add_system(STAGE_UPDATE, "flint.sketch.stage_update", _sys_stage_update, exclusive=True)
        var b_loc = self.app.world.bit_for[LocalTransform]()
        var b_gt = self.app.world.bit_for[GlobalTransform]()
        var b_par = self.app.world.bit_for[Parent]()
        _ = self.app.add_system_after_name(
            STAGE_POST_UPDATE,
            "flint.sketch.sanitize_global_transforms",
            "flint.scene.propagate_transforms",
            _sys_stage_sanitize_transforms,
            reads=b_loc.union(b_par),
            writes=b_gt,
            exclusive=False,
        )

        # Forgiving defaults on Vulkan renderer
        var rend_opt = self.app.resources.get_ptr_mut[ScalableRenderer]()
        if rend_opt and rend_opt.value()[unsafe_offset=0].uses_vulkan():
            ref gpu = rend_opt.value()[unsafe_offset=0].gpu_slot[0]
            gpu.display_mode = AAA_DISPLAY_AGX_REC709
            gpu.enable_vsm = True
            gpu.enable_vsm_clipmap_cascades = True
            gpu.enable_rt_shadows = gpu.vk.has_ray_query
            gpu.enable_rt_reflections = gpu.vk.has_ray_query
            gpu.enable_rt_gi = gpu.vk.has_ray_query
            gpu.sun_shadow_softness = Float32(0.012)

        self.mood(mood)
        self._sync_camera_now()

    def _state(mut self) -> ref [self] StageStateResource:
        return Pointer[StageStateResource, origin_of(self)](
            unsafe_from_address=Int(self.app.resources.get_ptr_mut[StageStateResource]().value())
        )[]

    def _sync_camera_now(mut self):
        var st_opt = self.app.resources.get_ptr_mut[StageStateResource]()
        var rs_opt = self.app.resources.get_ptr_mut[RenderPluginStateResource]()
        if st_opt and rs_opt:
            _sync_camera_to_world_and_render(
                st_opt.value()[unsafe_offset=0],
                self.app.world,
                rs_opt.value()[unsafe_offset=0],
            )

    def uses_vulkan(self) -> Bool:
        var r_opt = self.app.resources.get_ptr[ScalableRenderer]()
        if r_opt:
            return r_opt.value()[unsafe_offset=0].uses_vulkan()
        return False

    def renderer_tier(self) -> UInt32:
        var r_opt = self.app.resources.get_ptr[ScalableRenderer]()
        if r_opt:
            return r_opt.value()[unsafe_offset=0].tier
        return RENDER_TIER_0_HEADLESS_SIMD

    def width(self) -> Int:
        var r_opt = self.app.resources.get_ptr[ScalableRenderer]()
        return r_opt.value()[unsafe_offset=0].width if r_opt else 0

    def height(self) -> Int:
        var r_opt = self.app.resources.get_ptr[ScalableRenderer]()
        return r_opt.value()[unsafe_offset=0].height if r_opt else 0

    def active_mood(self) -> String:
        var s_opt = self.app.resources.get_ptr[StageStateResource]()
        return s_opt.value()[unsafe_offset=0].active_mood if s_opt else String("golden_hour")

    def sun_azimuth(self) -> Float32:
        var s_opt = self.app.resources.get_ptr[StageStateResource]()
        return s_opt.value()[unsafe_offset=0].sun_az_deg if s_opt else Float32(38.0)

    def sun_elevation(self) -> Float32:
        var s_opt = self.app.resources.get_ptr[StageStateResource]()
        return s_opt.value()[unsafe_offset=0].sun_el_deg if s_opt else Float32(22.0)

    def camera_eye(self) -> Vec3:
        var s_opt = self.app.resources.get_ptr[StageStateResource]()
        return s_opt.value()[unsafe_offset=0].cam_rig.world_pos if s_opt else Vec3()

    def camera_target(self) -> Vec3:
        var s_opt = self.app.resources.get_ptr[StageStateResource]()
        return s_opt.value()[unsafe_offset=0].cam_target if s_opt else Vec3()

    def entity_of(self, handle: Int) -> Entity:
        var s_opt = self.app.resources.get_ptr[StageStateResource]()
        if not s_opt:
            return NULL_ENTITY
        ref st = s_opt.value()[]
        var e = st.objects.entities_by_handle.get(handle, NULL_ENTITY)
        return e if self.app.world.is_alive(e) else NULL_ENTITY

    def handle_for(self, entity: Entity) -> Int:
        var st = self.app.resources.get_ptr[StageStateResource]()
        if not st or not self.app.world.is_alive(entity):
            return -1
        return st.value()[].objects.handles_by_entity.get(entity.to_bits(), -1)

    def name_of(self, handle: Int) -> String:
        var st = self.app.resources.get_ptr[StageStateResource]()
        if not st or self.entity_of(handle).is_null():
            return String()
        return st.value()[].objects.names.get(handle, String())

    def set_name(mut self, handle: Int, name: String) -> Bool:
        if self.entity_of(handle).is_null():
            return False
        self._state().objects.set_name(handle, name)
        return True

    def find(self, name: String, index: Int = 0) -> Int:
        """Live object with this name at creation-order `index` (default 0), or -1."""
        var st = self.app.resources.get_ptr[StageStateResource]()
        if not st or not name:
            return -1
        return st.value()[].objects.find(self.app.world, name, index)

    def parent_of(self, handle: Int) -> Int:
        var p = self.app.world.get_ptr[Parent](self.entity_of(handle))
        return self.handle_for(p.value()[].entity) if p else -1

    def children(self, handle: Int) -> List[Int]:
        var out = List[Int]()
        var ch = self.app.world.get_ptr[Children](self.entity_of(handle))
        if ch:
            for i in range(ch.value()[].len()):
                var h = self.handle_for(ch.value()[].at(i))
                if h >= 0:
                    out.append(h)
        return out^

    def position(self, handle: Int) -> Vec3:
        var lt = self.app.world.get_ptr[LocalTransform](self.entity_of(handle))
        return lt.value()[].translation if lt else Vec3()

    def rotation(self, handle: Int) -> Vec3:
        """Local pitch/yaw/roll in degrees, equivalent to the orientation passed to set_rot."""
        var lt = self.app.world.get_ptr[LocalTransform](self.entity_of(handle))
        return local_euler_degrees(lt.value()[].rotation) if lt else Vec3()

    def scale(self, handle: Int) -> Vec3:
        var lt = self.app.world.get_ptr[LocalTransform](self.entity_of(handle))
        return lt.value()[].scale if lt else Vec3()

    def world_position(self, handle: Int) -> Vec3:
        var e = self.entity_of(handle)
        return Vec3() if e.is_null() else _compute_world_matrix(self.app.world, e).transform_point(Vec3())

    def visible(self, handle: Int) -> Bool:
        """True when this node and every ancestor is visible."""
        var st = self.app.resources.get_ptr[StageStateResource]()
        return st.value()[].objects.visible(self.app.world, self.entity_of(handle)) if st else False

    def _sync_subtree_visibility(mut self, root: Entity):
        var nodes = collect_subtree(self.app.world, root)
        var st = self.app.resources.get_ptr[StageStateResource]()
        for i in range(len(nodes)):
            var e = nodes[i]
            var show = st.value()[].objects.visible(self.app.world, e)
            var mr = self.app.world.get_ptr_mut[MeshRendererComponent](e)
            if mr:
                mr.value()[].visible = show
            var gs = self.app.world.get_ptr_mut[GaussianSplatComponent](e)
            if gs:
                gs.value()[].visible = show
            var pt = self.app.world.get_ptr_mut[PointLightComponent](e)
            if pt:
                pt.value()[].enabled = show
            var spot = self.app.world.get_ptr_mut[SpotLightComponent](e)
            if spot:
                spot.value()[].enabled = show

    def set_visible(mut self, handle: Int, value: Bool) -> Bool:
        var e = self.entity_of(handle)
        if e.is_null():
            return False
        self._state().objects.hidden[e.to_bits()] = not value
        self._sync_subtree_visibility(e)
        return True

    def reparent(mut self, handle: Int, new_parent: Int = -1) -> Bool:
        """Keep the local transform. Passing -1 moves the node to the scene root."""
        var e = self.entity_of(handle)
        if e.is_null():
            return False
        if new_parent == -1:
            _ = clear_parent(self.app.world, e)
        elif not set_parent(self.app.world, e, self.entity_of(new_parent)):
            return False
        self._sync_subtree_visibility(e)
        return True

    def remove(mut self, handle: Int) -> Bool:
        var e = self.entity_of(handle)
        if e.is_null():
            return False
        _ = clear_parent(self.app.world, e)
        var nodes = collect_subtree(self.app.world, e)
        ref st = self.app.resources.get_ptr_mut[StageStateResource]().value()[]
        ref batches = self.app.resources.get_ptr_mut[RenderPluginStateResource]().value()[].instance_batches
        var renderer = self.app.resources.get_ptr_mut[ScalableRenderer]()
        for i in range(len(nodes)):
            var bits = nodes[i].to_bits()
            var gs_opt = self.app.world.get_ptr[GaussianSplatComponent](nodes[i])
            if gs_opt and renderer:
                _ = renderer.value()[].remove_3dgs_cloud(gs_opt.value()[].cloud_id)
            var h = st.objects.handles_by_entity.get(bits, -1)
            if bits in batches:
                try:
                    _ = batches.pop(bits)
                except:
                    pass
            if h >= 0:
                _ = st.model_parts.pop(h, List[Entity]())
                _ = st.objects.entities_by_handle.pop(h, NULL_ENTITY)
                st.objects.set_name(h, "")
                _ = st.objects.handles_by_entity.pop(bits, -1)
            _ = st.objects.hidden.pop(bits, False)
            _ = st.dynamic_geometry.pop(bits, -1)
        var removed = despawn_recursive(self.app.world, e)
        for i in range(len(st.strokes)-1, -1, -1):
            if not self.app.world.is_alive(st.strokes[i].entity):
                _ = st.strokes.pop(i)
        var keep_handles = List[Entity]()
        for i in range(len(st.handles)):
            if self.app.world.is_alive(st.handles[i]):
                keep_handles.append(st.handles[i])
        st.handles = keep_handles^
        var keep_bounds = List[_StageMeshBound]()
        for i in range(len(st.mesh_bounds)):
            if self.app.world.is_alive(st.mesh_bounds[i].entity):
                keep_bounds.append(st.mesh_bounds[i].copy())
        st.mesh_bounds = keep_bounds^
        if renderer:
            st.models.prune(self.app.world, renderer.value()[])
        return removed > 0

    def state_get(self, name: String, default: Float32 = 0.0) -> Float32:
        var st = self.app.resources.get_ptr[StageStateResource]()
        return st.value()[].objects.frame_values.get(name, default) if st else default

    def state_set(mut self, name: String, value: Float32):
        """Named animation value held by the stage across callbacks and successful guest rebuilds."""
        self._state().objects.frame_values[name] = value

    def state_get_i64(self, name: String, default: Int64 = 0) -> Int64:
        """Reads an exact 64-bit integer held across `on_frame` callbacks and guest rebuilds."""
        var st = self.app.resources.get_ptr[StageStateResource]()
        return st.value()[].state_i64.get(name, default) if st else default

    def state_set_i64(mut self, name: String, value: Int64):
        """Stores an exact 64-bit integer held across `on_frame` callbacks and guest rebuilds."""
        self._state().state_i64[name] = value

    def state_get_vec3(self, name: String, default: Vec3 = Vec3()) -> Vec3:
        """Reads a `Vec3` stored across `on_frame` callbacks and guest rebuilds."""
        return Vec3(
            self.state_get(name + ".x", default.x),
            self.state_get(name + ".y", default.y),
            self.state_get(name + ".z", default.z),
        )

    def state_set_vec3(mut self, name: String, value: Vec3):
        """Stores a `Vec3` across `on_frame` callbacks and guest rebuilds."""
        self.state_set(name + ".x", value.x)
        self.state_set(name + ".y", value.y)
        self.state_set(name + ".z", value.z)

    def get_state_bytes(self) -> List[UInt8]:
        """Returns a copy of the stage's opaque POD state byte blob (preserved across callbacks & reloads)."""
        var st = self.app.resources.get_ptr[StageStateResource]()
        return st.value()[].state_blob.copy() if st else List[UInt8]()

    def set_state_bytes(mut self, data: List[UInt8]):
        """Replaces the stage's opaque POD state byte blob (preserved across callbacks & reloads)."""
        self._state().state_blob = data.copy()

    def pointer_x(self) -> Float32:
        var inp = self.app.resources.get_ptr[InputStateResource]()
        var win = self.app.resources.get_ptr[WindowStateResource]()
        if not inp or not inp.value()[].input.has_mouse_position:
            return -1
        var w = win.value()[].width if win else 0
        var ratio = Float32(self.width()) / Float32(w) if w > 0 else Float32(1)
        return inp.value()[].input.last_mouse_x * ratio

    def pointer_y(self) -> Float32:
        var inp = self.app.resources.get_ptr[InputStateResource]()
        var win = self.app.resources.get_ptr[WindowStateResource]()
        if not inp or not inp.value()[].input.has_mouse_position:
            return -1
        var h = win.value()[].height if win else 0
        var ratio = Float32(self.height()) / Float32(h) if h > 0 else Float32(1)
        return inp.value()[].input.last_mouse_y * ratio

    def pointer_clicked(self, button: Int = 0) -> Bool:
        var inp = self.app.resources.get_ptr[InputStateResource]()
        var st = self.app.resources.get_ptr[StageStateResource]()
        if not inp or not st or st.value()[].panel_used_pointer:
            return False
        return inp.value()[].input.mouse_clicked(button)

    def pointer_down(self, button: Int = 0) -> Bool:
        var inp = self.app.resources.get_ptr[InputStateResource]()
        return inp.value()[].input.mouse_down(button) if inp else False

    def key_pressed(self, key: Int) -> Bool:
        var inp = self.app.resources.get_ptr[InputStateResource]()
        return inp.value()[].input.key_pressed(key) if inp else False

    def key_down(self, key: Int) -> Bool:
        var inp = self.app.resources.get_ptr[InputStateResource]()
        return inp.value()[].input.key_down(key) if inp else False

    def pick(self, x: Float32, y: Float32) -> StageHit:
        """Raycast visible sketch meshes at framebuffer-pixel coordinates (top-left origin)."""
        var best = StageHit()
        var width = self.width()
        var height = self.height()
        if not isfinite(x) or not isfinite(y) or x < 0 or x >= Float32(width) or y < 0 or y >= Float32(height):
            return best
        ref st = self.app.resources.get_ptr[StageStateResource]().value()[]
        ref ren = self.app.resources.get_ptr[ScalableRenderer]().value()[]
        ref cam = self.app.resources.get_ptr[RenderPluginStateResource]().value()[].editor_camera
        var fwd = (cam.target - cam.eye).normalized()
        var right = fwd.cross(cam.up).normalized()
        var up = right.cross(fwd).normalized()
        if ren.uses_vulkan():
            # The AAA rasterizer uses the rig's left-handed camera frame. The CPU
            # rasterizer's Camera3D uses its own right-handed, up-hint-aware frame.
            var basis = aaa_camera_basis(fwd)
            right = basis[0]
            up = basis[1]
        var ux = (2*x/Float32(width) - 1) * Float32(width)/Float32(height)
        var uy = 1 - 2*y/Float32(height)
        var offset = right * ux + up * uy
        var origin = cam.eye
        var direction = fwd
        if cam.ortho_height > 0:
            origin = origin + offset * (cam.ortho_height * Float32(0.5))
        else:
            direction = (fwd + offset * tan(cam.fov_y_deg * _DEG_TO_RAD * Float32(0.5))).normalized()
        var cos_view = direction.dot(fwd)
        for i in range(len(st.mesh_bounds)):
            ref b = st.mesh_bounds[i]
            var m = self.app.world.get_ptr[MeshRendererComponent](b.entity)
            if not m or not m.value()[].visible:
                continue
            var id = m.value()[].mesh_id
            if id < 0 or id >= len(ren.cpu_meshes):
                continue
            var matrix = _compute_world_matrix(self.app.world, b.entity)
            var near_t = cam.near_z / cos_view
            var far_t = best.distance if best.hit() else cam.far_z / cos_view
            ref batches = self.app.resources.get_ptr[RenderPluginStateResource]().value()[].instance_batches
            var key = b.entity.to_bits()
            if key in batches:
                try:
                    ref batch = batches[key]
                    for k in range(len(batch.matrices)):
                        var wm = matrix.multiply(batch.matrices[k])
                        var limit = best.distance if best.hit() else far_t
                        if within_pick_bounds(wm, b.local_min, b.local_max, origin, direction, near_t, limit):
                            var had_hit = best.hit()
                            hit_mesh(ren.cpu_meshes[id], wm, origin, direction, near_t, limit, self.handle_for(b.entity), best)
                            if best.hit() and (not had_hit or best.distance < limit):
                                best.instance_index = k
                except:
                    pass
                continue
            if within_pick_bounds(matrix, b.local_min, b.local_max, origin, direction, near_t, far_t):
                hit_mesh(ren.cpu_meshes[id], matrix, origin, direction, near_t, far_t, self.handle_for(b.entity), best)
        return best

    def create_paint_texture(mut self, name: String, canvas: TexCanvas) -> Int:
        """Create a named, editable sRGB texture for a material. Returns its GPU slot, or -1."""
        return self._paint_pixels(name, canvas.pixels, canvas.width, canvas.height, 0, 0, create=True)

    def paint_region(mut self, name: String, x: Int, y: Int, stamp: TexCanvas) -> Bool:
        """Copy a rectangular stamp into an existing paint texture without changing its material slot."""
        return self._paint_pixels(name, stamp.pixels, stamp.width, stamp.height, x, y, create=False) >= 0

    def _paint_pixels(mut self, name: String, pixels: List[UInt32], w: Int, h: Int, x: Int, y: Int, create: Bool) -> Int:
        if not name or w <= 0 or h <= 0 or w > 16384 or h > 16384 or w > 40_000_000 // h or len(pixels) != w*h:
            return -1
        ref ren = self.app.resources.get_ptr_mut[ScalableRenderer]().value()[]
        ref slots = self.app.resources.get_ptr_mut[StageStateResource]().value()[].paint_slots
        var old = slots.get(name)
        if ren.texture_bake.enabled:
            if create and not old:
                var slot = ren.texture_bake.add(pixels, w, h, editable=True)
                if slot >= 0:
                    slots[name] = (slot, UInt64(0))
                return slot
            if not create and old and ren.texture_bake.patch(old.value()[0], x, y, w, h, pixels):
                return old.value()[0]
            return -1
        if not ren.uses_vulkan():
            return -1
        ref gpu = ren.gpu_slot[0]
        var slot = -1
        if old:
            var entry = old.value()
            if entry[0] < len(gpu.bindless_slot_generations) and gpu.bindless_slot_generations[entry[0]] == entry[1]:
                slot = entry[0]
        if create == (slot >= 0):
            return -1
        var rgba = List[UInt8](capacity=w*h*4)
        for c in pixels:
            rgba.append(UInt8(c >> 16))
            rgba.append(UInt8(c >> 8))
            rgba.append(UInt8(c))
            rgba.append(UInt8(c >> 24))
        if create:
            slot = gpu.upload_rgba8_texture(rgba, w, h, max_slot=AAA_MAX_BINDLESS, srgb=True)
            if slot >= 0:
                slots[name] = (slot, gpu.bindless_slot_generations[slot])
        elif not gpu.update_rgba8_region(slot, x, y, w, h, rgba):
            return -1
        return slot

    def upload_procedural_texture(
        mut self,
        pixels_argb: List[UInt32],
        w: Int,
        h: Int,
        kind: Int,
        srgb: Bool = True,
        generate_mips: Bool = True,
    ) -> Int:
        var rend_opt = self.app.resources.get_ptr_mut[ScalableRenderer]()
        if not rend_opt:
            return -1
        return rend_opt.value()[unsafe_offset=0].upload_procedural_texture(
            pixels_argb, w, h, kind, srgb=srgb, generate_mips=generate_mips
        )

    def register_material(mut self, mut mat: StageMaterial) -> Int:
        """Registers `mat` onto `ScalableRenderer` (caching `mat.mat_id` and `mat.mat_stage_uid` in-place)."""
        if mat.mat_id >= 0 and mat.mat_stage_uid == self._stage_uid and self._stage_uid != 0:
            if mat.kind == STAGE_MAT_SURFACE_SHADER and mat.shader_id < 0:
                var rend_opt = self.app.resources.get_ptr[ScalableRenderer]()
                if rend_opt:
                    mat.shader_id = rend_opt.value()[unsafe_offset=0].surface_shader_id_for_material(mat.mat_id)
            return mat.mat_id
        var res = self._resolve_material_ex(mat)
        var id = res[0]
        var upload_degraded = res[1]
        mat.mat_id = id
        mat.mat_stage_uid = self._stage_uid if (id >= 0 and not upload_degraded) else UInt64(0)
        if id >= 0 and mat.kind == STAGE_MAT_SURFACE_SHADER:
            var rend_opt = self.app.resources.get_ptr[ScalableRenderer]()
            if rend_opt:
                mat.shader_id = rend_opt.value()[unsafe_offset=0].surface_shader_id_for_material(id)
        return id

    def hotswap_surface_shader(mut self, name: String, shader: SurfaceShader) -> Bool:
        """Compiles `shader` and hot-swaps every registered shader slot matching `name`."""
        var rend_opt = self.app.resources.get_ptr_mut[ScalableRenderer]()
        if not rend_opt:
            return False
        return rend_opt.value()[unsafe_offset=0].hotswap_surface_shader(name, shader)

    def hotswap_surface_shader(mut self, shader_id: Int, shader: SurfaceShader) -> Bool:
        """Compiles `shader` and hot-swaps registered shader slot `shader_id`."""
        var rend_opt = self.app.resources.get_ptr_mut[ScalableRenderer]()
        if not rend_opt:
            return False
        return rend_opt.value()[unsafe_offset=0].hotswap_surface_shader(shader_id, shader)

    def hotswap_surface_shader_spirv(
        mut self,
        name: String,
        shader_id: Int,
        spv_words: List[UInt32],
        spv_rt_words: List[UInt32] = List[UInt32](),
    ) -> Bool:
        """Hot-swaps a registered surface shader slot by `name` or `shader_id` from precompiled SPIR-V."""
        if shader_id == -1 and name == V6_CMD_SCATTER_BIOME:
            var st_opt = self.app.resources.get_ptr_mut[StageStateResource]()
            var r_opt = self.app.resources.get_ptr_mut[ScalableRenderer]()
            var rs_opt = self.app.resources.get_ptr[RenderPluginStateResource]()
            if not st_opt or not r_opt:
                return False
            var active_cam = (
                rs_opt.value()[unsafe_offset=0].editor_camera.eye
                if rs_opt
                else Vec3(0.0, 12.0, 36.0)
            )
            var parent_h = Int(spv_rt_words[0]) if len(spv_rt_words) > 0 else -1
            var parent_e = self.entity_of(parent_h) if parent_h >= 0 else Entity()
            ref st = st_opt.value()[unsafe_offset=0]
            ref ren_m = r_opt.value()[unsafe_offset=0]
            var res = unpack_and_apply_v6_scatter_biome_cmd(
                spv_words,
                parent_e,
                active_cam,
                st.next_stream_handle,
                st.ecology_streams,
                self.app.world,
                ren_m,
            )
            if not res[0]:
                return False
            st.stream_dirty = True
            st.state_i64["__flint_v6_eco_root_count"] = Int64(len(res[1]))
            for ri in range(len(res[1])):
                st.state_i64["__flint_v6_eco_root_" + String(ri)] = Int64(res[1][ri])
            return True
        if shader_id == -1 and name == V6_CMD_FIND_INDEXED:
            var st_opt = self.app.resources.get_ptr_mut[StageStateResource]()
            if not st_opt:
                return False
            var idx = Int(spv_rt_words[0]) if len(spv_rt_words) > 0 else 0
            var raw_name = _u32_words_to_bytes(spv_words)
            var target_name = String(unsafe_from_utf8=raw_name) if len(raw_name) > 0 else String("")
            var found = self.find(target_name, idx)
            st_opt.value()[unsafe_offset=0].state_i64["__flint_v6_find_res"] = Int64(found)
            return True
        var rend_opt = self.app.resources.get_ptr_mut[ScalableRenderer]()
        if not rend_opt:
            return False
        ref ren = rend_opt.value()[unsafe_offset=0]
        if shader_id >= 0:
            return ren.hotswap_surface_shader_spirv(shader_id, spv_words, spv_rt_words)
        if name.byte_length() > 0:
            var ok = False
            if ren.uses_vulkan() and len(ren.gpu_slot) > 0:
                ref gpu = ren.gpu_slot[0]
                for sid in range(len(gpu.surface_shaders)):
                    if gpu.surface_shaders[sid].name == name:
                        if ren.hotswap_surface_shader_spirv(sid, spv_words, spv_rt_words):
                            ok = True
            else:
                for sid in range(len(ren.cpu_surface_shaders)):
                    if ren.cpu_surface_shaders[sid][0] == name:
                        if ren.hotswap_surface_shader_spirv(sid, spv_words, spv_rt_words):
                            ok = True
            return ok
        return False

    def _renew_material_owner(mut self):
        self._stage_uid = _next_stage_uid()
        self._state().stage_uid = self._stage_uid

    def load_texture(mut self, path: String, role: String = "albedo") -> Int:
        """Loads PNG/JPEG color, normal, or packed ORM pixels into a renderer texture slot.
        Color maps use sRGB, data maps use linear sampling. Returns -1 on failure
        or on the untextured Tier-0 renderer.
        """
        if role != "albedo" and role != "normal" and role != "orm":
            return -1
        ref files = self.app.resources.get_ptr_mut[StageStateResource]().value()[].asset_files
        var server = self.app.resources.get_ptr[AssetServer]()
        if server:
            var loc = packed_entry(server.value()[], path, 0)
            if loc[0] >= 0:
                ref renderer = self.app.resources.get_ptr_mut[ScalableRenderer]().value()[]
                return files.load_packed_texture(server.value()[], role, renderer, loc)
        files.track(path)
        if not self.uses_vulkan() and not self.app.resources.get_ptr[ScalableRenderer]().value()[].texture_bake.enabled:
            return -1
        var image = decode_image_auto(read_bytes(path), 4096)
        if not image.valid:
            return -1
        var kind = 0 if role == "albedo" else (1 if role == "normal" else 2)
        return self.upload_procedural_texture(image.pixels, image.width, image.height, kind, srgb=kind == 0)

    def set_shader_parameters(
        mut self, material_id: Int, color: Vec3, values: Vec3, texture: Int = -1,
    ) -> Bool:
        """Change a registered custom material's inputs while keeping its shader program."""
        ref ren = self.app.resources.get_ptr_mut[ScalableRenderer]().value()[]
        if ren.surface_shader_id_for_material(material_id) < 0 or texture < -1 or texture >= AAA_MAT_MAX_TEX_ID:
            return False
        if texture >= 0 and (not ren.uses_vulkan() or texture >= len(ren.gpu_slot[0].bindless_images)):
            return False
        var asset = ren.materials[material_id].copy()
        asset.base_color = color
        asset.sheen_color = values
        asset.set_albedo_slot(texture)
        ren.update_material_asset_deferred(material_id, asset)
        self._forget_cached_material(material_id)
        return True

    def set_surface_shader_params_by_id(mut self, shader_id: Int, params: ShaderParamBlock) -> Bool:
        """Streams updated typed 16-float `ShaderParamBlock` UBO values into `ring_globals[3839..4095]`."""
        var rend_opt = self.app.resources.get_ptr_mut[ScalableRenderer]()
        if not rend_opt:
            return False
        return rend_opt.value()[unsafe_offset=0].set_surface_shader_params(shader_id, params)

    def set_surface_shader_params(mut self, mat: StageMaterial, params: ShaderParamBlock) -> Bool:
        """Streams updated typed 16-float `ShaderParamBlock` UBO values for a registered `StageMaterial`."""
        var sh_id = mat.shader_id
        if sh_id < 0 and mat.mat_id >= 0:
            var rend_opt = self.app.resources.get_ptr[ScalableRenderer]()
            if rend_opt:
                sh_id = rend_opt.value()[unsafe_offset=0].surface_shader_id_for_material(mat.mat_id)
        return self.set_surface_shader_params_by_id(sh_id, params)

    def set_audio_telemetry(mut self, telem: AudioReactiveTelemetry):
        """Uploads live `AudioReactiveTelemetry` into `BIND_AAA_GLOBALS[3816..3831]` (`u_audio[4]`)."""
        var rend_opt = self.app.resources.get_ptr_mut[ScalableRenderer]()
        if rend_opt:
            rend_opt.value()[unsafe_offset=0].set_audio_telemetry(telem)

    def sync_audio_telemetry(mut self, server: AudioServer):
        """Reads live `AudioReactiveTelemetry` from `AudioServer` and streams it into `u_audio[4]`."""
        self.set_audio_telemetry(server.reactive_telemetry())

    def enable_audio(
        mut self,
        start_rt: Bool = False,
        sample_rate: Int = 48000,
        quantum_frames: Int = 256,
    ) -> Bool:
        """Installs a managed `AudioServer` on `Stage3D` that automatically drives live FOA/UPOLA/Cycles
        DSP and streams real `AudioReactiveTelemetry` into `u_audio[4]` every frame."""
        if not self.app.resources.has[AudioServer]():
            self.app.insert_resource[AudioServer](
                AudioServer(sample_rate=sample_rate, quantum_frames=quantum_frames)
            )
        var srv_opt = self.app.resources.get_ptr_mut[AudioServer]()
        if not srv_opt:
            return False
        var st_opt = self.app.resources.get_ptr[StageStateResource]()
        var shots_or_headless = (
            st_opt.value()[unsafe_offset=0].shots_mode
            or st_opt.value()[unsafe_offset=0].headless_smoke
            or st_opt.value()[unsafe_offset=0].effective_headless
        ) if st_opt else True
        if start_rt and not shots_or_headless and not srv_opt.value()[unsafe_offset=0].rt_running:
            if not srv_opt.value()[unsafe_offset=0].start_realtime_thread():
                _ = srv_opt.value()[unsafe_offset=0].start_headless_rt_thread()
        return True

    def play_cycles(
        mut self,
        code: String,
        gain: Float32 = 0.85,
        bus_id: Int = BUS_MUSIC,
    ) -> Int:
        """Compiles and plays a live `flint.cycles` pattern stem on `Stage3D`'s managed `AudioServer`."""
        _ = self.enable_audio()
        var srv_opt = self.app.resources.get_ptr_mut[AudioServer]()
        if not srv_opt:
            return -1
        var sid = srv_opt.value()[unsafe_offset=0].add_cycles_stem(code, bus_id)
        if sid >= 0:
            _ = srv_opt.value()[unsafe_offset=0].set_cycles_stem_params(sid, gain=gain)
        return sid

    def set_biome_weather(
        mut self,
        weather: BiomeWeatherState,
        enabled: Bool = True,
        gain: Float32 = 0.85,
    ) -> Bool:
        """Drives `Stage3D`'s live zero-WAV FOA biome weather soundscape (wind, rain, foliage)."""
        _ = self.enable_audio()
        var srv_opt = self.app.resources.get_ptr_mut[AudioServer]()
        if not srv_opt:
            return False
        return srv_opt.value()[unsafe_offset=0].set_biome_weather(weather, enabled, gain)

    def set_room_convolution(
        mut self,
        rt60_sec: Float32 = 1.4,
        predelay_ms: Float32 = 12.0,
        wet_mix: Float32 = 0.22,
    ) -> Bool:
        """Installs a deterministic procedural Sabine `RT60` room IR into `Stage3D`'s UPOLA convolver."""
        _ = self.enable_audio()
        var srv_opt = self.app.resources.get_ptr_mut[AudioServer]()
        if not srv_opt:
            return False
        return srv_opt.value()[unsafe_offset=0].install_procedural_room_ir(rt60_sec, predelay_ms, wet_mix)

    def latest_audio_telemetry(self) -> AudioReactiveTelemetry:
        """Returns the latest live `AudioReactiveTelemetry` from `Stage3D`'s managed `AudioServer`."""
        var srv_opt = self.app.resources.get_ptr[AudioServer]()
        if srv_opt:
            return srv_opt.value()[unsafe_offset=0].reactive_telemetry()
        return AudioReactiveTelemetry()

    def set_lut3d(mut self, lut: CubeLut3D, intensity: Float32 = 1.0) -> Int:
        """Uploads a `32^3` `.cube` 3D LUT and enables opt-in post-OETF display grading."""
        var rend_opt = self.app.resources.get_ptr_mut[ScalableRenderer]()
        if not rend_opt:
            return -1
        return rend_opt.value()[unsafe_offset=0].set_lut3d(lut, intensity)

    def set_lut3d_preset(mut self, preset_name: String, intensity: Float32 = 1.0) -> Int:
        """Enables a built-in `.cube` 3D LUT preset (`kodak_2383`, `fuji_eterna`, `amber_teal`, `nordic_frost`, `noir_gold`)."""
        return self.set_lut3d(make_lut3d_preset(preset_name), intensity)

    def clear_lut3d(mut self):
        """Disables post-OETF `.cube` 3D LUT grading."""
        var rend_opt = self.app.resources.get_ptr_mut[ScalableRenderer]()
        if rend_opt:
            rend_opt.value()[unsafe_offset=0].clear_lut3d()

    def set_cdl_grade(
        mut self,
        slope: Vec3 = Vec3(1.0, 1.0, 1.0),
        offset: Vec3 = Vec3(0.0, 0.0, 0.0),
        power: Vec3 = Vec3(1.0, 1.0, 1.0),
        enabled: Bool = True,
    ):
        """Configures opt-in pre-tonemap ASC-CDL primary color grading."""
        var rend_opt = self.app.resources.get_ptr_mut[ScalableRenderer]()
        if rend_opt:
            rend_opt.value()[unsafe_offset=0].set_cdl_grade(slope, offset, power, enabled)

    def set_stylized_lookdev(mut self, cfg: StylizedLookdevConfig):
        """Configures opt-in stylized post-process passes (`flags=0` keeps default renders bit-exact)."""
        var rend_opt = self.app.resources.get_ptr_mut[ScalableRenderer]()
        if rend_opt:
            rend_opt.value()[unsafe_offset=0].set_stylized_lookdev(cfg)

    def set_foliage_field(mut self, disp: FoliageFieldDispatch, sys: FoliageFieldSystem) -> Int:
        """Uploads GPU-driven indirect foliage blades & trample stamps for live rendering on `Stage3D`."""
        var rend_opt = self.app.resources.get_ptr_mut[ScalableRenderer]()
        if not rend_opt:
            return 0
        return rend_opt.value()[unsafe_offset=0].upload_foliage_dispatch(disp, sys)

    def update_foliage_tramples(mut self, sys: FoliageFieldSystem):
        """Updates dynamic `TrampleStamp` world positions on the live GPU foliage buffer."""
        var rend_opt = self.app.resources.get_ptr_mut[ScalableRenderer]()
        if rend_opt:
            rend_opt.value()[unsafe_offset=0].update_foliage_tramples(sys)
        var st_opt = self.app.resources.get_ptr_mut[StageStateResource]()
        if st_opt:
            ref st = st_opt.value()[unsafe_offset=0]
            st.foliage_trample_updates += 1
            st.foliage_trample_count = len(sys.trample_stamps)

    def clear_foliage_field(mut self):
        """Disables the live GPU foliage field pass."""
        var rend_opt = self.app.resources.get_ptr_mut[ScalableRenderer]()
        if rend_opt:
            rend_opt.value()[unsafe_offset=0].clear_foliage_field()
        var st_opt = self.app.resources.get_ptr_mut[StageStateResource]()
        if st_opt:
            st_opt.value()[unsafe_offset=0].foliage_trample_count = 0

    def add_normal_decal(mut self, desc: DecalNormalBlendDesc):
        """Queues a normal-blended (RNM) and/or emissive OBB decal for the current frame."""
        var rend_opt = self.app.resources.get_ptr_mut[ScalableRenderer]()
        if rend_opt:
            rend_opt.value()[unsafe_offset=0].add_normal_decal(desc)

    def update_material(mut self, mat: StageMaterial) -> Bool:
        """Edits a shared PBR or glass material in place, including its painted surface and glass optics."""
        if (mat.kind != STAGE_MAT_PBR and mat.kind != STAGE_MAT_GLASS) or mat.mat_id < 0 or mat.mat_stage_uid != self._stage_uid:
            return False
        var st_opt = self.app.resources.get_ptr_mut[StageStateResource]()
        var ren_opt = self.app.resources.get_ptr_mut[ScalableRenderer]()
        if not st_opt or not ren_opt:
            return False
        ref st = st_opt.value()[unsafe_offset=0]
        ref ren = ren_opt.value()[unsafe_offset=0]
        if mat.mat_id >= len(ren.materials):
            return False
        var resolved = _sketch_material_asset(mat, ren)
        if resolved[1] and ren.uses_vulkan():
            return False
        if mat.kind == STAGE_MAT_GLASS:
            if not ren.update_glass_material_asset_deferred(mat.mat_id, resolved[0], mat.glass_params):
                return False
        else:
            ren.update_material_asset_deferred(mat.mat_id, resolved[0])
            if ren.uses_vulkan():
                ren.gpu_slot[0].set_material_alpha_blend(
                    mat.mat_id, resolved[0].opacity if (resolved[0].flags & MAT_FLAG_ALPHA_BLEND) != 0 else Float32(-1.0)
                )
        # Re-interning the previous descriptor must no longer find this edited slot.
        self._forget_cached_material(mat.mat_id)
        st.material_cache[stage_material_signature(mat)] = mat.mat_id
        return True

    def _forget_cached_material(mut self, material_id: Int):
        ref st = self._state()
        var old_keys = List[UInt64]()
        for kv in st.material_cache.items():
            if kv.value == material_id:
                old_keys.append(kv.key)
        for key in old_keys:
            _ = st.material_cache.pop(key, -1)

    def set_material(mut self, handle: Int, mat: StageMaterial) -> Bool:
        """Rebinds the material of an individual mesh or an imported multi-primitive mesh node."""
        var entity = self.entity_of(handle)
        var component = self.app.world.get_ptr_mut[MeshRendererComponent](entity)
        if not component:
            return False
        var id = self._resolve_material(mat)
        if id < 0:
            return False
        component.value()[unsafe_offset=0].material_id = id
        var st = self.app.resources.get_ptr[StageStateResource]()
        if st:
            ref extra = st.value()[unsafe_offset=0].model_parts
            var parts = extra.get(handle)
            if parts:
                for child in parts.value():
                    var part = self.app.world.get_ptr_mut[MeshRendererComponent](child)
                    if part:
                        part.value()[unsafe_offset=0].material_id = id
        return True

    def load_model(mut self, path: String, parent: Int = -1) -> Int:
        """Instantiates the active scene of a .glb or local .gltf file. Returns its group handle, or -1."""
        var st_opt = self.app.resources.get_ptr_mut[StageStateResource]()
        var ren_opt = self.app.resources.get_ptr_mut[ScalableRenderer]()
        if not st_opt or not ren_opt or (parent >= 0 and not self.app.world.is_alive(self.entity_of(parent))):
            return -1
        ref st = st_opt.value()[unsafe_offset=0]
        ref ren = ren_opt.value()[unsafe_offset=0]
        var server = self.app.resources.get_ptr[AssetServer]()
        if st.asset_files.watching and (not server or packed_model_entry(server.value()[], path)[0] < 0):
            st.asset_files.track(path, model=True)
        var dependencies = List[String]()
        var slot = st.models.load(path, ren, dependencies, server)
        if st.asset_files.watching and len(dependencies):
            st.asset_files.track_dependencies(path, dependencies)
        if slot < 0:
            return -1
        ref asset = st.models.assets[slot]
        var root = self.group(name=path, parent=parent)
        var instance = ModelInstance(root, self.entity_of(root), asset)
        for node_index in instance.pose.topo_order:
            ref node = instance.pose.nodes[node_index]
            var parent_index = instance.pose.parents[node_index]
            var node_parent = root
            if node_index not in instance.pose.roots:
                if parent_index < 0 or instance.handles[parent_index] < 0:
                    continue
                node_parent = instance.handles[parent_index]
            var handle = self.group(name=node.name, parent=node_parent)
            var entity = self.entity_of(handle)
            instance.handles[node_index] = handle
            instance.entities[node_index] = entity
            var lt = self.app.world.get_ptr_mut[LocalTransform](entity)
            lt.value()[unsafe_offset=0] = node_transform(node)
            for p in range(len(node.mesh_indices)):
                var mi = node.mesh_indices[p]
                if mi < 0 or mi >= len(asset.meshes):
                    continue
                ref source = asset.model.meshes[mi]
                var mat_id = asset.materials[mi]
                var mesh_id = asset.meshes[mi]
                var primitive = entity
                if p > 0:
                    var sub = self.group(name=node.name + "#" + String(p), parent=handle)
                    primitive = self.entity_of(sub)
                    var parts = st.model_parts.pop(handle, List[Entity]())
                    parts.append(primitive)
                    st.model_parts[handle] = parts^
                var skin = node.skin
                var rigged = skin >= 0 and skin < len(instance.pose.skins) and len(source.joints) >= source.vertex_count() * 4 and len(source.weights) >= source.vertex_count() * 4
                if rigged or source.morph_count > 0:
                    if not rigged:
                        skin = -1
                    var entry = ren.add_skinned_mesh(source, mat_id, len(instance.pose.skins[skin].joints)) if rigged else ren.add_morph_mesh(source, mat_id)
                    if entry.mesh_entry.mesh_id < 0 or entry.vertex_count <= 0:
                        instance.release(ren)
                        _ = self.remove(root)
                        return -1
                    mesh_id = entry.mesh_entry.mesh_id
                    instance.skins.append(ModelSkin(entry^, skin, node_index, primitive, List[DualQuat]()))
                _ = self.app.world.insert[MeshRendererComponent](
                    primitive, MeshRendererComponent(mesh_id=mesh_id, material_id=mat_id)
                )
                var bounds = _mesh_local_aabb(source)
                st.mesh_bounds.append(_StageMeshBound(primitive, bounds[0], bounds[1]))
        self._sync_subtree_visibility(instance.root_entity)
        instance.sync_skin(self.app.world, ren)
        st.models.instances.append(instance^)
        return root

    def model_node(self, root: Int, name: String) -> Int:
        """Looks up a named node in this model instance (duplicate names return the first live match)."""
        var st = self.app.resources.get_ptr[StageStateResource]()
        if not st or not self.app.world.is_alive(self.entity_of(root)):
            return -1
        ref models = st.value()[unsafe_offset=0].models
        var i = models.find(root)
        if i < 0:
            return -1
        ref instance = models.instances[i]
        for n in range(len(instance.handles)):
            if instance.pose.nodes[n].name == name and self.app.world.is_alive(instance.entities[n]):
                return instance.handles[n]
        return -1

    def play_clip(mut self, root: Int, name: String, loop: Bool = True) -> Bool:
        """Starts a named GLB animation at time zero for this instance."""
        return self.crossfade_clip(root, name, 0, loop)

    def crossfade_clip(mut self, root: Int, name: String, seconds: Float32, loop: Bool = True) -> Bool:
        """Blend two advancing clips in seconds, including their morph weights."""
        if not isfinite(seconds) or seconds < 0:
            return False
        var st = self.app.resources.get_ptr_mut[StageStateResource]()
        var ren = self.app.resources.get_ptr_mut[ScalableRenderer]()
        if not st or not ren or not self.app.world.is_alive(self.entity_of(root)):
            return False
        ref models = st.value()[unsafe_offset=0].models
        var i = models.find(root)
        if i < 0:
            return False
        ref instance = models.instances[i]
        for n in range(len(instance.pose.animations)):
            if instance.pose.animations[n].name == name:
                instance.change_clip(n, loop, seconds, self.app.world, ren.value()[])
                return True
        return False

    def _set_clip_playing(mut self, root: Int, playing: Bool) -> Bool:
        var st = self.app.resources.get_ptr_mut[StageStateResource]()
        if not st or not self.app.world.is_alive(self.entity_of(root)):
            return False
        ref models = st.value()[unsafe_offset=0].models
        var i = models.find(root)
        if i < 0 or models.instances[i].clip < 0:
            return False
        models.instances[i].playing = playing
        return True

    def seek_clip(mut self, root: Int, seconds: Float32) -> Bool:
        """Sample the active clip immediately. Seeking ends any transition and preserves pause."""
        ref models = self._state().models
        var i = models.find(root)
        if not isfinite(seconds) or i < 0 or models.instances[i].clip < 0 or self.entity_of(root).is_null():
            return False
        ref instance = models.instances[i]
        instance.time = max(Float32(0), min(seconds, instance.pose.animations[instance.clip].duration))
        instance.fade_elapsed = instance.fade_duration
        instance.sample(self.app.world, self.app.resources.get_ptr_mut[ScalableRenderer]().value()[])
        return True

    def set_clip_rate(mut self, root: Int, rate: Float32) -> Bool:
        """Set signed clip speed. Negative values play backwards."""
        ref models = self._state().models
        var i = models.find(root)
        if not isfinite(rate) or i < 0 or self.entity_of(root).is_null():
            return False
        models.instances[i].rate = rate
        return True

    def pause_clip(mut self, root: Int) -> Bool:
        return self._set_clip_playing(root, False)

    def resume_clip(mut self, root: Int) -> Bool:
        return self._set_clip_playing(root, True)

    def clip_time(self, root: Int) -> Float32:
        var st = self.app.resources.get_ptr[StageStateResource]()
        if st and self.app.world.is_alive(self.entity_of(root)):
            ref models = st.value()[unsafe_offset=0].models
            var i = models.find(root)
            if i >= 0:
                return models.instances[i].time
        return -1

    def _resolve_material(mut self, mat: StageMaterial) -> Int:
        return self._resolve_material_ex(mat)[0]

    def _resolve_material_ex(mut self, mat: StageMaterial) -> Tuple[Int, Bool]:
        if mat.mat_id >= 0 and mat.mat_stage_uid == self._stage_uid and self._stage_uid != 0:
            return (mat.mat_id, False)
        var st_opt = self.app.resources.get_ptr_mut[StageStateResource]()
        var rend_opt = self.app.resources.get_ptr_mut[ScalableRenderer]()
        if not st_opt or not rend_opt:
            return (-1, False)
        ref st = st_opt.value()[unsafe_offset=0]
        ref ren = rend_opt.value()[unsafe_offset=0]
        var sig = stage_material_signature(mat)
        var cached = st.material_cache.get(sig)
        if cached:
            return (cached.value(), False)
        var resolved = _sketch_material_asset(mat, ren)
        var eff_asset = resolved[0].copy()
        var upload_failed = resolved[1]
        var upload_degraded = ren.uses_vulkan() and upload_failed
        var mat_id: Int
        if mat.kind == STAGE_MAT_GLASS:
            mat_id = ren.register_glass_material(eff_asset, mat.glass_params)
        elif mat.kind == STAGE_MAT_CEL:
            mat_id = ren.register_cel_material(eff_asset, mat.cel_params)
        elif mat.kind == STAGE_MAT_SURFACE_SHADER:
            mat_id = ren.register_surface_shader_material_spirv(
                mat.shader_name,
                mat.pending_shader_spv,
                mat.pending_shader_spv_rt,
                eff_asset,
                mat.shader_params,
                mat.pending_shader_glsl,
                mat.pending_shader_wgsl,
            )[0]
        else:
            mat_id = ren.register_material(eff_asset)
        if mat_id >= 0 and not upload_degraded:
            st.material_cache[sig] = mat_id
            var has_ext = (
                mat.pending_bent_normal_w > 0
                or mat.pending_aux_w > 0
                or mat.pending_heights_w > 0
                or mat.pending_weather_mask_w > 0
            )
            if has_ext:
                st.extended_pbr_slots[mat_id] = upload_extended_pbr_maps(mat, ren)
        return (mat_id, upload_degraded)

    def line(mut self, points: List[Vec3], mat: StageMaterial, width: Float32 = 0.025, parent: Int = -1) -> Int:
        """Add a connected, depth-tested polyline. Width is in world units."""
        var mesh = line_geometry(points, width)
        if mesh.vertex_count() == 0:
            return -1
        return self.add(mesh, mat, parent=parent)

    def stroke(
        mut self, points: List[Vec3], mat: StageMaterial, width_px: Float32 = 2.0,
        tip_width_px: Float32 = 1.0, parent: Int = -1,
    ) -> Int:
        """Draw a depth-tested ribbon tapering from width_px to tip_width_px along its world arc length."""
        var cam = self.app.resources.get_ptr[RenderPluginStateResource]().value()[].editor_camera
        var view = StrokeView(_compute_world_matrix(self.app.world, self.entity_of(parent)), cam, self.height())
        var mesh = stroke_geometry(points, width_px, tip_width_px, view)
        if mesh.vertex_count() == 0:
            return -1
        var handle = self.add(mesh, mat, parent=parent, cast_shadows=False)
        if handle >= 0:
            var entity = self.entity_of(handle)
            self._state().strokes.append(StrokePath(entity, points.copy(), width_px, tip_width_px, view^))
        return handle

    def update_stroke(
        mut self, handle: Int, points: List[Vec3], width_px: Float32 = 2.0, tip_width_px: Float32 = 1.0,
    ) -> Bool:
        """Replace the control points and taper of a stroke with the same point count."""
        var entity = self.entity_of(handle)
        ref state = self.app.resources.get_ptr_mut[StageStateResource]().value()[]
        ref ren = self.app.resources.get_ptr_mut[ScalableRenderer]().value()[]
        var cam = self.app.resources.get_ptr[RenderPluginStateResource]().value()[].editor_camera
        for i in range(len(state.strokes)):
            ref stroke = state.strokes[i]
            if stroke.entity != entity:
                continue
            var view = StrokeView(_compute_world_matrix(self.app.world, entity), cam, ren.height)
            var mesh = stroke_geometry(points, width_px, tip_width_px, view)
            var mr = self.app.world.get_ptr_mut[MeshRendererComponent](entity)
            if not mr or not _update_mesh_vertices(state.mesh_bounds, state.dynamic_geometry, ren, entity, mr.value()[], mesh):
                return False
            stroke = StrokePath(entity, points.copy(), width_px, tip_width_px, view^)
            return True
        return False

    def points(mut self, positions: List[Vec3], mat: StageMaterial, size: Float32 = 0.05, parent: Int = -1) -> Int:
        """Add a cloud of world-space markers as one scene object."""
        var mesh = point_geometry(positions, size)
        if mesh.vertex_count() == 0:
            return -1
        return self.add(mesh, mat, parent=parent)

    def update_line(mut self, handle: Int, points: List[Vec3], width: Float32 = 0.025) -> Bool:
        return self.update_geometry(handle, line_geometry(points, width))

    def update_points(mut self, handle: Int, positions: List[Vec3], size: Float32 = 0.05) -> Bool:
        return self.update_geometry(handle, point_geometry(positions, size))

    def update_geometry(mut self, handle: Int, mesh: NativeMesh) -> Bool:
        """Replace positions and optional normals for one fixed-topology object.
        First edit detaches its shared geometry. Later edits retain the CPU/GPU mesh slot."""
        var entity = self.entity_of(handle)
        if entity.is_null() or not self.app.world.is_alive(entity):
            return False
        var mr = self.app.world.get_ptr_mut[MeshRendererComponent](entity)
        var rs = self.app.resources.get_ptr_mut[ScalableRenderer]()
        var ss = self.app.resources.get_ptr_mut[StageStateResource]()
        if not mr or not rs or not ss:
            return False
        ref renderer = rs.value()[unsafe_offset=0]
        ref state = ss.value()[unsafe_offset=0]
        if not _update_mesh_vertices(state.mesh_bounds, state.dynamic_geometry, renderer, entity, mr.value()[], mesh):
            return False
        for i in range(len(state.strokes)):
            if state.strokes[i].entity == entity:
                _ = state.strokes.pop(i)
                break
        return True

    def _resolve_mesh(mut self, mesh: NativeMesh, mat_id: Int) -> Int:
        var st_opt = self.app.resources.get_ptr_mut[StageStateResource]()
        var rend_opt = self.app.resources.get_ptr_mut[ScalableRenderer]()
        if not st_opt or not rend_opt:
            return -1
        ref st = st_opt.value()[unsafe_offset=0]
        ref ren = rend_opt.value()[unsafe_offset=0]
        var sig = _mesh_signature(mesh)
        if len(mesh.positions) >= 3:
            var cached = st.mesh_cache.get(sig)
            if cached:
                return cached.value()
        var mesh_id = ren.register_mesh(mesh, max(0, mat_id), build_lods=False)
        if mesh_id >= 0 and len(mesh.positions) >= 3:
            st.mesh_cache[sig] = mesh_id
        return mesh_id

    def group(
        mut self,
        name: String = "group",
        pos: Vec3 = Vec3(0.0, 0.0, 0.0),
        rot_deg: Vec3 = Vec3(0.0, 0.0, 0.0),
        scale: Vec3 = Vec3(1.0, 1.0, 1.0),
        parent: Int = -1,
    ) -> Int:
        """Spawns a hierarchy transform group entity and returns its `Stage3D` handle."""
        var safe_pos = _finite_v3(pos, Vec3(0.0, 0.0, 0.0))
        var safe_rot = _finite_v3(rot_deg, Vec3(0.0, 0.0, 0.0))
        var q = _safe_quat_from_euler_deg(safe_rot, Quat.identity())
        var safe_scale = _safe_scale_v3(scale, Vec3(1.0, 1.0, 1.0))
        var lt = LocalTransform(safe_pos, q, safe_scale)
        var e = self.app.world.spawn()
        _ = self.app.world.insert[LocalTransform](e, lt)
        _ = self.app.world.insert[GlobalTransform](e, GlobalTransform.from_local(lt))

        var st_opt = self.app.resources.get_ptr_mut[StageStateResource]()
        if not st_opt:
            return -1
        ref st = st_opt.value()[unsafe_offset=0]
        var p_ent = self.entity_of(parent)
        if not p_ent.is_null():
            _ = set_parent(self.app.world, e, p_ent)
        return st.objects.append(st.handles, e, name)

    def add_sdf(
        mut self,
        graph: SdfGraph,
        cfg: SdfDcConfig,
        mat: StageMaterial,
        pos: Vec3 = Vec3(0.0, 0.0, 0.0),
        rot_deg: Vec3 = Vec3(0.0, 0.0, 0.0),
        scale: Vec3 = Vec3(1.0, 1.0, 1.0),
        parent: Int = -1,
        cast_shadows: Bool = True,
        name: String = "sdf_mesh",
        apply_weathering: Bool = False,
        weathering_cfg: WeatheringConfig = WeatheringConfig.default(),
    ) -> Int:
        """Extracts a watertight QEF Dual-Contoured mesh from `graph` and adds it to the stage
        (optionally applying curvature/cavity/moss weathering splat weights)."""
        var mesh = contour_sdf(graph, cfg)
        if mesh.vertex_count() < 3 or mesh.triangle_count() <= 0:
            return -1
        if apply_weathering:
            var analysis = analyze_mesh_weathering(mesh, weathering_cfg)
            var splats = analysis.to_splat_weights_u24()
            return self.add_splat_mesh(
                mesh, splats, mat, pos=pos, rot_deg=rot_deg, scale=scale, parent=parent, cast_shadows=cast_shadows, name=name
            )
        return self.add(mesh, mat, pos=pos, rot_deg=rot_deg, scale=scale, parent=parent, cast_shadows=cast_shadows, name=name)

    def add_terrain_field(
        mut self,
        tf: TerrainField,
        mat: StageMaterial,
        pos: Vec3 = Vec3(0.0, 0.0, 0.0),
        name: String = "terrain_field",
    ) -> Int:
        """Uploads an eroded `TerrainField` with its 4-layer `splat_u24` weights and natural albedo colors."""
        var mesh = tf.to_native_mesh()
        if mesh.vertex_count() < 3 or mesh.triangle_count() <= 0:
            return -1
        return self.add_splat_mesh(mesh, tf.splat_u24, mat, pos=pos, name=name)

    def add_wfc_settlement(
        mut self,
        grid: WfcGrid3D,
        res: WfcSolveResult,
        mat: StageMaterial,
        origin: Vec3 = Vec3(),
        cell_size: Float32 = 6.0,
        story_height: Float32 = 4.0,
        name: String = "wfc_settlement",
    ) -> Int:
        """Synthesizes and adds a `WfcGrid3D` architectural settlement with weathering splat weights."""
        var mesh = build_wfc_settlement_mesh(grid, res, origin, cell_size, story_height)
        if mesh.vertex_count() < 3 or mesh.triangle_count() <= 0:
            return -1
        var w_an = analyze_mesh_weathering(mesh, WeatheringConfig.default(origin.y))
        return self.add_splat_mesh(mesh, w_an.to_splat_weights_u24(), mat, name=name)

    def add_wfc_settlement_on_terrain(
        mut self,
        grid: WfcGrid3D,
        res: WfcSolveResult,
        terrain: TerrainField,
        mat: StageMaterial,
        origin: Vec3 = Vec3(),
        cell_size: Float32 = 6.0,
        story_height: Float32 = 4.0,
        max_slope: Float32 = 0.72,
        name: String = "wfc_settlement",
    ) -> Int:
        """Synthesizes and adds a terrain-grounded `WfcGrid3D` settlement conforming to `terrain`."""
        var mesh = build_wfc_settlement_mesh_on_terrain(
            grid, res, terrain, origin, cell_size, story_height, max_slope
        )
        if mesh.vertex_count() < 3 or mesh.triangle_count() <= 0:
            return -1
        var w_an = analyze_mesh_weathering(mesh, WeatheringConfig.default(origin.y))
        return self.add_splat_mesh(mesh, w_an.to_splat_weights_u24(), mat, name=name)

    def add_world_recipe(
        mut self,
        mut recipe: WorldRecipeGraph,
        terrain_mat: StageMaterial,
        road_mat: StageMaterial,
        river_mat: StageMaterial,
        bridge_mat: StageMaterial,
        settlement_mat: StageMaterial,
        sdf_mat: StageMaterial,
        sdf_pos: Vec3 = Vec3(),
    ) -> WorldRecipeOutput:
        """Evaluates `WorldRecipeGraph` and spawns live `PagedTerrainStreamer` CDLOD tiles + AOI
        `HeightfieldCollider`s, roads, rivers, bridges, WFC settlement, urban blocks, brush levels,
        weathered SDF props, and camera-classified `SpeciesAssetCache` ecology batches onto `Stage3D`."""
        var out = recipe.evaluate()
        var active_cam = self.camera_eye()

        # 1. Live per-tile CDLOD streaming + GPU ShaderIR morph uniforms + AOI HeightfieldCollider sync
        if len(out.paged_terrain_atlas.tiles) > 0:
            var t_mat_id = self._resolve_material(terrain_mat)
            if not self.app.resources.has[PhysicsWorld]():
                self.app.insert_resource[PhysicsWorld](PhysicsWorld())
            var st_opt = self.app.resources.get_ptr_mut[StageStateResource]()
            var rend_opt = self.app.resources.get_ptr_mut[ScalableRenderer]()
            var phys_opt = self.app.resources.get_ptr_mut[PhysicsWorld]()
            if st_opt and rend_opt and phys_opt:
                ref st = st_opt.value()[unsafe_offset=0]
                ref ren = rend_opt.value()[unsafe_offset=0]
                ref phys = phys_opt.value()[unsafe_offset=0]
                var h = st.next_stream_handle
                st.next_stream_handle += 1
                var base_t_asset = (
                    ren.materials[t_mat_id].copy()
                    if (t_mat_id >= 0 and t_mat_id < len(ren.materials))
                    else terrain_mat.asset.copy()
                )
                var entry = _PagedTerrainStreamEntry(
                    h,
                    max(0, t_mat_id),
                    out.paged_terrain_atlas.copy(),
                    out.terrain_streamer.copy(),
                    Float32(3.0),
                    base_t_asset,
                )
                _update_paged_terrain_stream(entry, active_cam, self.app.world, ren, phys)
                st.paged_terrains.append(entry^)
                st.stream_dirty = True
        elif out.terrain_mesh.vertex_count() >= 3 and out.terrain_mesh.triangle_count() > 0:
            if len(out.terrain_splats) == out.terrain_mesh.vertex_count():
                _ = self.add_splat_mesh(out.terrain_mesh, out.terrain_splats, terrain_mat, name="recipe_terrain")
            else:
                _ = self.add(out.terrain_mesh, terrain_mat, name="recipe_terrain")

        if out.road_mesh.vertex_count() >= 3 and out.road_mesh.triangle_count() > 0:
            _ = self.add(out.road_mesh, road_mat, name="recipe_road")
        if out.river_mesh.vertex_count() >= 3 and out.river_mesh.triangle_count() > 0:
            _ = self.add(out.river_mesh, river_mat, name="recipe_river")
        if out.bridge_mesh.vertex_count() >= 3 and out.bridge_mesh.triangle_count() > 0:
            _ = self.add(out.bridge_mesh, bridge_mat, name="recipe_bridge")
        if out.settlement_mesh.vertex_count() >= 3 and out.settlement_mesh.triangle_count() > 0:
            if len(out.settlement_splats) == out.settlement_mesh.vertex_count():
                _ = self.add_splat_mesh(out.settlement_mesh, out.settlement_splats, settlement_mat, name="recipe_settlement")
            else:
                _ = self.add(out.settlement_mesh, settlement_mat, name="recipe_settlement")
        if out.urban_block_mesh.vertex_count() >= 3 and out.urban_block_mesh.triangle_count() > 0:
            _ = self.add(out.urban_block_mesh, settlement_mat, name="recipe_urban_block")
        if out.urban_block.windowbox_facade_mesh.triangle_count() > 0 and len(out.urban_block.windowbox_albedo_512) >= 512 * 512:
            var wb_mat = StageMaterial.pbr(Vec3(0.85, 0.88, 0.92), roughness=Float32(0.24), metallic=Float32(0.12))
            wb_mat.pending_albedo_px = out.urban_block.windowbox_albedo_512.copy()
            wb_mat.pending_albedo_w = 512
            wb_mat.pending_albedo_h = 512
            if len(out.urban_block.windowbox_normal_512) >= 512 * 512:
                wb_mat.pending_normal_px = out.urban_block.windowbox_normal_512.copy()
                wb_mat.pending_normal_w = 512
                wb_mat.pending_normal_h = 512
            if len(out.urban_block.windowbox_orm_512) >= 512 * 512:
                wb_mat.pending_orm_px = out.urban_block.windowbox_orm_512.copy()
                wb_mat.pending_orm_w = 512
                wb_mat.pending_orm_h = 512
            if len(out.urban_block.windowbox_emissive_512) >= 512 * 512:
                wb_mat.pending_emissive_px = out.urban_block.windowbox_emissive_512.copy()
                wb_mat.pending_emissive_w = 512
                wb_mat.pending_emissive_h = 512
                wb_mat.asset.emissive = Vec3(1.0, 0.92, 0.78) * Float32(1.4)
                wb_mat.asset.flags |= MAT_FLAG_EMISSIVE_BLOOM
            _ = self.add(out.urban_block.windowbox_facade_mesh, wb_mat, name="recipe_urban_windowboxes")
        if out.urban_block.billboard_sign_mesh.triangle_count() > 0 and len(out.urban_block.billboard_rgba_512) >= 512 * 512:
            var bb_mat = StageMaterial.pbr(Vec3(1.0, 1.0, 1.0), roughness=Float32(0.30), metallic=Float32(0.20))
            bb_mat.pending_albedo_px = out.urban_block.billboard_rgba_512.copy()
            bb_mat.pending_albedo_w = 512
            bb_mat.pending_albedo_h = 512
            bb_mat.pending_emissive_px = out.urban_block.billboard_rgba_512.copy()
            bb_mat.pending_emissive_w = 512
            bb_mat.pending_emissive_h = 512
            bb_mat.asset.emissive = Vec3(1.0, 1.0, 1.0) * Float32(1.8)
            bb_mat.asset.flags |= MAT_FLAG_EMISSIVE_BLOOM
            _ = self.add(out.urban_block.billboard_sign_mesh, bb_mat, name="recipe_urban_billboards")
        if out.city_program_mesh.vertex_count() >= 3 and out.city_program_mesh.triangle_count() > 0:
            _ = self.add(out.city_program_mesh, settlement_mat, name="recipe_city_program")
        if len(out.brush_level_material_meshes) > 0:
            for bi in range(len(out.brush_level_material_meshes)):
                ref bm = out.brush_level_material_meshes[bi]
                if bm.vertex_count() >= 3 and bm.triangle_count() > 0:
                    var mname = (
                        out.brush_level_material_names[bi]
                        if bi < len(out.brush_level_material_names)
                        else String(bi)
                    )
                    _ = self.add(bm, settlement_mat, name="recipe_brush_" + mname)
        elif out.brush_level_mesh.vertex_count() >= 3 and out.brush_level_mesh.triangle_count() > 0:
            _ = self.add(out.brush_level_mesh, settlement_mat, name="recipe_brush_level")
        if out.sdf_prop_mesh.vertex_count() >= 3 and out.sdf_prop_mesh.triangle_count() > 0:
            if len(out.sdf_splats) == out.sdf_prop_mesh.vertex_count():
                _ = self.add_splat_mesh(out.sdf_prop_mesh, out.sdf_splats, sdf_mat, pos=sdf_pos, name="recipe_sdf_prop")
            else:
                _ = self.add(out.sdf_prop_mesh, sdf_mat, pos=sdf_pos, name="recipe_sdf_prop")

        # 2. Per-frame `StageStateResource` ecology LOD streamer consuming exclusion-filtered `BiomeScatterResult`
        var eco_scatter = out.scatter_result.copy()
        var eco_biome = out.ecology_result.biome_name if out.ecology_result.biome_name.byte_length() > 0 else String("temperate")
        if len(eco_scatter.instances) == 0 and len(out.ecology_result.plants) > 0:
            eco_scatter = BiomeScatterResult(4)
            var eco_profs = List[BotanySpeciesProfile](capacity=4)
            for ri in range(4):
                eco_profs.append(species_profile_for_biome_role(eco_biome, ri))
            for pi in range(len(out.ecology_result.plants)):
                ref p = out.ecology_result.plants[pi]
                var role = max(0, min(3, p.species_role))
                ref prof = eco_profs[role]
                var light = max(Float32(0.05), min(Float32(1.0), p.light_exposure))
                var shade_tint = prof.leaf_inner_color * (Float32(1.0) - light) + prof.leaf_outer_color * light
                eco_scatter.instances.append(
                    BiomeInstance(
                        Vec3(p.x, p.y, p.z),
                        Quat.from_axis_angle(Vec3(0.0, 1.0, 0.0), p.yaw_rad),
                        Vec3(p.scale, p.scale, p.scale),
                        prof.species_id,
                        role,
                        -1,
                        shade_tint,
                        Vec3(0.0, 1.0, 0.0),
                        p.age_years,
                        p.canopy_radius,
                        light,
                        role,
                    )
                )
        if len(eco_scatter.instances) > 0:
            var st_opt = self.app.resources.get_ptr_mut[StageStateResource]()
            var rend_opt = self.app.resources.get_ptr_mut[ScalableRenderer]()
            if st_opt and rend_opt:
                ref st = st_opt.value()[unsafe_offset=0]
                ref ren = rend_opt.value()[unsafe_offset=0]
                var eh = st.next_stream_handle
                st.next_stream_handle += 1
                var entry = _EcologyStreamEntry(
                    eh,
                    eco_biome,
                    eco_scatter^,
                    out.ecology_batches.copy(),
                    Float32(80.0),
                    Float32(120.0),
                    42,
                )
                _update_ecology_stream(entry, active_cam, self.app.world, ren)
                out.ecology_batches = entry.batches.copy()
                st.ecology_streams.append(entry^)
                st.stream_dirty = True
        return out^

    def submit_impostor_visbuffer(
        mut self,
        transforms: List[Mat4],
        radius: Float32,
        grid_n: Int,
        albedo_px: List[UInt32],
        normal_px: List[UInt32],
        depth_px: List[UInt32],
        atlas_dim: Int,
        center: Vec3 = Vec3(),
        meshlet_id_base: Int = 0,
    ) -> Int:
        """Uploads a 3-channel octahedral impostor atlas (`albedo`, `normal`, `depth`) and queues
        an instanced `PLANT_LOD_IMPOSTOR` batch into `FlintAaaVulkanRenderer.submit_impostor_visbuffer`
        (with automatic CPU fallback card rendering on Tier-0 headless)."""
        if len(transforms) == 0:
            return -1
        var st_opt = self.app.resources.get_ptr_mut[StageStateResource]()
        var rend_opt = self.app.resources.get_ptr_mut[ScalableRenderer]()
        if not st_opt or not rend_opt:
            return -1
        ref st = st_opt.value()[unsafe_offset=0]
        ref ren = rend_opt.value()[unsafe_offset=0]
        var n_px = atlas_dim * atlas_dim if atlas_dim > 0 else 0
        var s_alb = (
            ren.upload_procedural_texture(albedo_px, atlas_dim, atlas_dim, 0, srgb=True, generate_mips=True)
            if (n_px > 0 and len(albedo_px) >= n_px)
            else -1
        )
        var s_nrm = (
            ren.upload_procedural_texture(normal_px, atlas_dim, atlas_dim, 1, srgb=False, generate_mips=True)
            if (n_px > 0 and len(normal_px) >= n_px)
            else -1
        )
        var s_dep = (
            ren.upload_procedural_texture(depth_px, atlas_dim, atlas_dim, 0, srgb=False, generate_mips=False)
            if (n_px > 0 and len(depth_px) >= n_px)
            else -1
        )

        var imp_mat = StageMaterial.pbr(Vec3(0.34, 0.50, 0.26), roughness=Float32(0.82), metallic=Float32(0.0))
        if n_px > 0 and len(albedo_px) >= n_px:
            imp_mat.pending_albedo_px = albedo_px.copy()
            imp_mat.pending_albedo_w = atlas_dim
            imp_mat.pending_albedo_h = atlas_dim
        if n_px > 0 and len(normal_px) >= n_px:
            imp_mat.pending_normal_px = normal_px.copy()
            imp_mat.pending_normal_w = atlas_dim
            imp_mat.pending_normal_h = atlas_dim
        var imp_mat_id = max(0, ren.register_material(_sketch_material_asset(imp_mat, ren)[0]))

        var eff_grid = max(2, min(16, grid_n))
        var eff_rad = max(Float32(0.5), radius)
        var imp_mesh = _build_octa_impostor_card_mesh(eff_rad, center, Vec3(0.0, 0.35, 1.0), eff_grid)
        var imp_mid = ren.register_mesh(imp_mesh, imp_mat_id, build_lods=False)
        if imp_mid < 0:
            return -1

        var use_gpu_imp = ren.uses_vulkan() and s_alb >= 0
        var scales = List[Float32](capacity=len(transforms))
        var first_handle = -1
        for k in range(len(transforms)):
            ref m = transforms[k]
            var sx = sqrt(
                m.values[0] * m.values[0] + m.values[1] * m.values[1] + m.values[2] * m.values[2]
            )
            var sc = max(Float32(0.25), sx)
            scales.append(sc)
            var pos = Vec3(m.values[12], m.values[13], m.values[14])
            var e = self.app.world.spawn()
            var lt = LocalTransform(pos, Quat.identity(), Vec3(sc, sc, sc))
            var gt = GlobalTransform(m.copy(), pos, Quat.identity(), Vec3(sc, sc, sc))
            _ = self.app.world.insert[LocalTransform](e, lt)
            _ = self.app.world.insert[GlobalTransform](e, gt^)
            _ = self.app.world.insert[MeshRendererComponent](
                e,
                MeshRendererComponent(
                    mesh_id=imp_mid,
                    material_id=imp_mat_id,
                    cast_shadows=False,
                    visible=not use_gpu_imp,
                ),
            )
            var h = len(st.handles)
            st.handles.append(e)
            if first_handle < 0:
                first_handle = h

        st.direct_impostor_draws.append(
            _EcologyImpostorDraw(
                imp_mid,
                imp_mat_id,
                eff_grid,
                eff_rad,
                s_alb,
                s_nrm,
                s_dep,
                Int(AAA_IMPOSTOR_MESHLET_SENTINEL),
                transforms.copy(),
                scales^,
                lod_start=Float32(0.0),
                lod_end=Float32(0.0),
            )
        )
        return first_handle if first_handle >= 0 else 0

    def bind_foliage_to_terrain_field(
        mut self,
        tf: TerrainField,
        mut fsys: FoliageFieldSystem,
        cam_pos: Vec3,
        cam_fwd: Vec3,
        frustum_cos_limit: Float32 = -0.25,
        min_normal_y: Float32 = 0.65,
        exclusion_threshold: Float32 = 0.15,
    ) -> Int:
        """Generates & uploads indirect GPU grass conforming to `tf` while automatically masking out
        carved roads and rivers via `tf.exclusion_mask`."""
        var disp = fsys.generate_and_cull_on_terrain_field(
            tf,
            cam_pos,
            cam_fwd,
            frustum_cos_limit=frustum_cos_limit,
            min_normal_y=min_normal_y,
            exclusion_threshold=exclusion_threshold,
        )
        var uploaded = self.set_foliage_field(disp, fsys)
        return uploaded if uploaded > 0 else disp.total_visible_blades

    def add_splat_mesh(
        mut self,
        mesh: NativeMesh,
        splat_weights_u24: List[UInt32],
        mat: StageMaterial,
        pos: Vec3 = Vec3(0.0, 0.0, 0.0),
        rot_deg: Vec3 = Vec3(0.0, 0.0, 0.0),
        scale: Vec3 = Vec3(1.0, 1.0, 1.0),
        parent: Int = -1,
        cast_shadows: Bool = True,
        name: String = "splat_mesh",
    ) -> Int:
        """Uploads a 4-layer splat-weighted `NativeMesh` (e.g. `WeatheringAnalysis.to_splat_weights_u24()`) and spawns it."""
        var mat_id = self._resolve_material(mat)
        var rend_opt = self.app.resources.get_ptr_mut[ScalableRenderer]()
        var st_opt = self.app.resources.get_ptr_mut[StageStateResource]()
        if not rend_opt or not st_opt:
            return -1
        var mesh_id = rend_opt.value()[unsafe_offset=0].add_splat_mesh(
            mesh, max(0, mat_id), splat_weights_u24, build_lods=False
        )
        if mesh_id < 0:
            return -1
        var safe_pos = _finite_v3(pos, Vec3(0.0, 0.0, 0.0))
        var safe_rot = _finite_v3(rot_deg, Vec3(0.0, 0.0, 0.0))
        var q = _safe_quat_from_euler_deg(safe_rot, Quat.identity())
        var safe_scale = _safe_scale_v3(scale, Vec3(1.0, 1.0, 1.0))
        var lt = LocalTransform(safe_pos, q, safe_scale)
        var e = self.app.world.spawn()
        _ = self.app.world.insert[LocalTransform](e, lt)
        _ = self.app.world.insert[GlobalTransform](e, GlobalTransform.from_local(lt))
        _ = self.app.world.insert[MeshRendererComponent](
            e, MeshRendererComponent(mesh_id=mesh_id, material_id=mat_id, cast_shadows=cast_shadows, visible=True)
        )
        ref st = st_opt.value()[unsafe_offset=0]
        var p_ent = self.entity_of(parent)
        if not p_ent.is_null():
            _ = set_parent(self.app.world, e, p_ent)
        if not p_ent.is_null() and not st.objects.visible(self.app.world, p_ent):
            self.app.world.get_ptr_mut[MeshRendererComponent](e).value()[].visible = False
        var bounds = _mesh_local_aabb(mesh)
        st.mesh_bounds.append(_StageMeshBound(e, bounds[0], bounds[1]))
        return st.objects.append(st.handles, e, name)

    def add_gaussian_splats(
        mut self,
        splats: List[GaussianSplat3D],
        max_sh_degree: Int = 3,
        pos: Vec3 = Vec3(0.0, 0.0, 0.0),
        rot_deg: Vec3 = Vec3(0.0, 0.0, 0.0),
        scale: Vec3 = Vec3(1.0, 1.0, 1.0),
        parent: Int = -1,
        name: String = "gaussian_splats",
    ) -> Int:
        """Register a `GaussianSplat3D` cloud on `Stage3D` and return its scene object handle (`>= 0`)."""
        if len(splats) == 0:
            return -1
        var rend_opt = self.app.resources.get_ptr_mut[ScalableRenderer]()
        var st_opt = self.app.resources.get_ptr_mut[StageStateResource]()
        if not rend_opt or not st_opt:
            return -1
        var eff_name = name if name.byte_length() > 0 else String("gaussian_splats")
        var eff_deg = max(0, min(3, max_sh_degree))
        var cloud_id = rend_opt.value()[unsafe_offset=0].register_3dgs_cloud(
            splats, max_sh_degree=eff_deg, name=eff_name
        )
        if cloud_id < 0:
            return -1
        var safe_pos = _finite_v3(pos, Vec3(0.0, 0.0, 0.0))
        var safe_rot = _finite_v3(rot_deg, Vec3(0.0, 0.0, 0.0))
        var q = _safe_quat_from_euler_deg(safe_rot, Quat.identity())
        var safe_scale = _safe_scale_v3(scale, Vec3(1.0, 1.0, 1.0))
        var lt = LocalTransform(safe_pos, q, safe_scale)
        var e = self.app.world.spawn()
        _ = self.app.world.insert[LocalTransform](e, lt)
        _ = self.app.world.insert[GlobalTransform](e, GlobalTransform.from_local(lt))
        _ = self.app.world.insert[GaussianSplatComponent](
            e, GaussianSplatComponent(cloud_id=cloud_id, max_sh_degree=eff_deg, visible=True)
        )
        ref st = st_opt.value()[unsafe_offset=0]
        var p_ent = self.entity_of(parent)
        if not p_ent.is_null():
            _ = set_parent(self.app.world, e, p_ent)
        if not p_ent.is_null() and not st.objects.visible(self.app.world, p_ent):
            self.app.world.get_ptr_mut[GaussianSplatComponent](e).value()[].visible = False
        var bounds = compute_3dgs_bounds(splats)
        st.mesh_bounds.append(_StageMeshBound(e, bounds[0], bounds[1]))
        return st.objects.append(st.handles, e, eff_name)

    def load_splats(
        mut self,
        path: String,
        max_sh_degree: Int = 3,
        pos: Vec3 = Vec3(0.0, 0.0, 0.0),
        rot_deg: Vec3 = Vec3(0.0, 0.0, 0.0),
        scale: Vec3 = Vec3(1.0, 1.0, 1.0),
        parent: Int = -1,
        name: String = "",
    ) -> Int:
        """Load a `.ply` (binary LE or ASCII), `.splat` or core `.spz` 3DGS asset and spawn it on `Stage3D`."""
        var st_opt = self.app.resources.get_ptr_mut[StageStateResource]()
        if not st_opt:
            return -1
        ref files = st_opt.value()[unsafe_offset=0].asset_files
        var raw = read_sketch_bytes(path, self.app.resources.get_ptr[AssetServer](), files)
        if len(raw) == 0:
            return -1
        var splats = parse_3dgs_auto(path, raw, max_sh_degree)
        if len(splats) == 0:
            return -1
        var eff_name = name if name.byte_length() > 0 else path
        return self.add_gaussian_splats(
            splats,
            max_sh_degree=max_sh_degree,
            pos=pos,
            rot_deg=rot_deg,
            scale=scale,
            parent=parent,
            name=eff_name,
        )

    def scatter_biome(
        mut self,
        graph: BiomeScatterGraph,
        surface_mesh: NativeMesh,
        layer_meshes: List[NativeMesh],
        layer_mats: List[StageMaterial],
        parent: Int = -1,
        cast_shadows: Bool = True,
        biome_name: String = "temperate",
        mesh_dist_m: Float32 = Float32(80.0),
        dissolve_dist_m: Float32 = Float32(120.0),
        seed: Int = 42,
    ) -> Tuple[List[Int], BiomeScatterResult]:
        """Evaluates `BiomeScatterGraph` on `surface_mesh` and routes every non-empty layer through
        the unified camera-driven `_EcologyStreamEntry` LOD/impostor streamer (`#079`)."""
        var res = graph.evaluate(surface_mesh)
        var roots = List[Int]()
        var st_opt = self.app.resources.get_ptr_mut[StageStateResource]()
        var rend_opt = self.app.resources.get_ptr_mut[ScalableRenderer]()
        var rs_opt = self.app.resources.get_ptr[RenderPluginStateResource]()
        if not st_opt or not rend_opt:
            return (roots^, res^)
        var active_cam = (
            rs_opt.value()[unsafe_offset=0].editor_camera.eye
            if rs_opt
            else Vec3(0.0, 12.0, 36.0)
        )
        var parent_e = self.entity_of(parent) if parent >= 0 else Entity()
        ref st = st_opt.value()[unsafe_offset=0]
        ref ren = rend_opt.value()[unsafe_offset=0]
        var n_layers = min(len(graph.layers), min(len(layer_meshes), len(layer_mats)))
        if n_layers == 0:
            if len(res.instances) > 0:
                var eh = st.next_stream_handle
                st.next_stream_handle += 1
                var entry = _EcologyStreamEntry(
                    eh,
                    biome_name,
                    res.copy(),
                    EcologyBatchRenderer(),
                    mesh_dist_m,
                    dissolve_dist_m,
                    seed,
                    cast_shadows=cast_shadows,
                    parent_entity=parent_e,
                )
                _update_ecology_stream(entry, active_cam, self.app.world, ren)
                st.ecology_streams.append(entry^)
                st.stream_dirty = True
                roots.append(eh)
            return (roots^, res^)
        for li in range(n_layers):
            var layer_scatter = BiomeScatterResult(max(1, len(graph.layers)))
            for ii in range(len(res.instances)):
                if res.instances[ii].layer_id == li:
                    layer_scatter.instances.append(res.instances[ii].copy())
            if len(layer_scatter.instances) > 0:
                var mat_id = max(0, ren.register_material(_sketch_material_asset(layer_mats[li], ren)[0]))
                var eh = st.next_stream_handle
                st.next_stream_handle += 1
                var entry = _EcologyStreamEntry(
                    eh,
                    biome_name,
                    layer_scatter^,
                    EcologyBatchRenderer(),
                    mesh_dist_m,
                    dissolve_dist_m,
                    seed + li,
                    custom_mesh=layer_meshes[li].copy(),
                    custom_mat_id=mat_id,
                    cast_shadows=cast_shadows,
                    parent_entity=parent_e,
                )
                _update_ecology_stream(entry, active_cam, self.app.world, ren)
                st.ecology_streams.append(entry^)
                st.stream_dirty = True
                roots.append(eh)
            else:
                roots.append(-1)
        return (roots^, res^)

    def _update_dynamic_mesh_or_retopology(mut self, handle: Int, nm: NativeMesh) -> Bool:
        """Updates fixed-topology dynamic geometry in place, or re-registers the mesh when
        tearing changes vertex/triangle topology (#043)."""
        if self.update_geometry(handle, nm):
            return True
        var entity = self.entity_of(handle)
        if entity.is_null() or not self.app.world.is_alive(entity):
            return False
        var mr = self.app.world.get_ptr_mut[MeshRendererComponent](entity)
        var rs = self.app.resources.get_ptr_mut[ScalableRenderer]()
        var ss = self.app.resources.get_ptr_mut[StageStateResource]()
        if not mr or not rs or not ss:
            return False
        ref renderer = rs.value()[unsafe_offset=0]
        ref state = ss.value()[unsafe_offset=0]
        var old_mid = mr.value()[unsafe_offset=0].mesh_id
        var mat_id = max(0, mr.value()[unsafe_offset=0].material_id)
        var new_mid = renderer.register_mesh(nm, mat_id, build_lods=False)
        if new_mid < 0:
            return False
        mr.value()[unsafe_offset=0].mesh_id = new_mid
        var ekey = entity.to_bits()
        var prev_dyn = state.dynamic_geometry.get(ekey)
        if prev_dyn and prev_dyn.value() >= 0 and prev_dyn.value() != new_mid:
            _ = renderer.remove_mesh(prev_dyn.value())
        elif old_mid >= 0 and old_mid != new_mid:
            _ = old_mid
        state.dynamic_geometry[ekey] = new_mid
        var bounds = _mesh_local_aabb(nm)
        var bmin = bounds[0]
        var bmax = bounds[1]
        var updated_bound = False
        for bi in range(len(state.mesh_bounds)):
            if state.mesh_bounds[bi].entity == entity:
                state.mesh_bounds[bi].local_min = bmin
                state.mesh_bounds[bi].local_max = bmax
                updated_bound = True
                break
        if not updated_bound:
            state.mesh_bounds.append(_StageMeshBound(entity, bmin, bmax))
        return True

    def add_cloth(
        mut self,
        cloth: TearableClothComponent,
        mat: StageMaterial,
        parent: Int = -1,
        cast_shadows: Bool = True,
        name: String = "tearable_cloth",
    ) -> Int:
        """Meshes a canonical `TearableClothComponent` (`TearableCloth.to_native_mesh`) and spawns it on `Stage3D` (#043)."""
        var nm = cloth.cloth.to_native_mesh()
        if nm.vertex_count() < 3 or nm.triangle_count() <= 0:
            return -1
        var h = self.add(nm, mat, parent=parent, cast_shadows=cast_shadows, name=name)
        if h >= 0:
            var e = self.entity_of(h)
            if not e.is_null() and self.app.world.is_alive(e):
                _ = self.app.world.insert[TearableClothComponent](e, cloth.copy())
        return h

    def update_cloth(mut self, handle: Int, cloth: TearableClothComponent) -> Bool:
        """Updates a `Stage3D` tearable cloth object from a simulated `TearableClothComponent` (including post-tear topology splits)."""
        var nm = cloth.cloth.to_native_mesh()
        if nm.vertex_count() < 3 or nm.triangle_count() <= 0:
            return False
        var ok = self._update_dynamic_mesh_or_retopology(handle, nm)
        if ok:
            var e = self.entity_of(handle)
            if not e.is_null() and self.app.world.is_alive(e):
                _ = self.app.world.insert[TearableClothComponent](e, cloth.copy())
        return ok

    def add_rope(
        mut self,
        rope: TearableRopeComponent,
        mat: StageMaterial,
        sides: Int = 6,
        parent: Int = -1,
        cast_shadows: Bool = True,
        name: String = "tearable_rope",
    ) -> Int:
        """Sweeps a canonical `TearableRopeComponent` (`TearableGrappleRope.to_native_mesh`) and spawns it on `Stage3D` (#043)."""
        var nm = rope.rope.to_native_mesh(sides)
        if nm.vertex_count() < 3 or nm.triangle_count() <= 0:
            return -1
        var h = self.add(nm, mat, parent=parent, cast_shadows=cast_shadows, name=name)
        if h >= 0:
            var e = self.entity_of(h)
            if not e.is_null() and self.app.world.is_alive(e):
                _ = self.app.world.insert[TearableRopeComponent](e, rope.copy())
        return h

    def update_rope(mut self, handle: Int, rope: TearableRopeComponent, sides: Int = 6) -> Bool:
        """Updates a `Stage3D` tearable rope object from a simulated `TearableRopeComponent` (including snapped strands)."""
        var nm = rope.rope.to_native_mesh(sides)
        if nm.vertex_count() < 3 or nm.triangle_count() <= 0:
            return False
        var ok = self._update_dynamic_mesh_or_retopology(handle, nm)
        if ok:
            var e = self.entity_of(handle)
            if not e.is_null() and self.app.world.is_alive(e):
                _ = self.app.world.insert[TearableRopeComponent](e, rope.copy())
        return ok

    def add_xpbd_cloth(
        mut self,
        cloth: TearableClothComponent,
        mat: StageMaterial,
        parent: Int = -1,
        cast_shadows: Bool = True,
        name: String = "xpbd_cloth",
    ) -> Int:
        """Spawns a canonical `TearableClothComponent` on `Stage3D` (#043)."""
        return self.add_cloth(cloth, mat, parent=parent, cast_shadows=cast_shadows, name=name)

    def update_xpbd_cloth(mut self, handle: Int, cloth: TearableClothComponent) -> Bool:
        """Updates a `Stage3D` cloth object from a simulated `TearableClothComponent` (#043)."""
        return self.update_cloth(handle, cloth)

    def add_xpbd_rope(
        mut self,
        rope: TearableRopeComponent,
        mat: StageMaterial,
        sides: Int = 6,
        parent: Int = -1,
        cast_shadows: Bool = True,
        name: String = "xpbd_rope",
    ) -> Int:
        """Spawns a canonical `TearableRopeComponent` on `Stage3D` (#043)."""
        return self.add_rope(rope, mat, sides=sides, parent=parent, cast_shadows=cast_shadows, name=name)

    def update_xpbd_rope(mut self, handle: Int, rope: TearableRopeComponent, sides: Int = 6) -> Bool:
        """Updates a `Stage3D` rope object from a simulated `TearableRopeComponent` (#043)."""
        return self.update_rope(handle, rope, sides=sides)

    def add(
        mut self,
        mesh: NativeMesh,
        mat: StageMaterial,
        pos: Vec3 = Vec3(0.0, 0.0, 0.0),
        rot_deg: Vec3 = Vec3(0.0, 0.0, 0.0),
        scale: Vec3 = Vec3(1.0, 1.0, 1.0),
        parent: Int = -1,
        cast_shadows: Bool = True,
        name: String = "",
    ) -> Int:
        """Registers `mesh` + `mat`, spawns an entity under optional `parent`, and returns its handle."""
        var mat_id = self._resolve_material(mat)
        var mesh_id = self._resolve_mesh(mesh, mat_id)
        var safe_pos = _finite_v3(pos, Vec3(0.0, 0.0, 0.0))
        var safe_rot = _finite_v3(rot_deg, Vec3(0.0, 0.0, 0.0))
        var q = _safe_quat_from_euler_deg(safe_rot, Quat.identity())
        var safe_scale = _safe_scale_v3(scale, Vec3(1.0, 1.0, 1.0))
        var lt = LocalTransform(safe_pos, q, safe_scale)
        var e = self.app.world.spawn()
        _ = self.app.world.insert[LocalTransform](e, lt)
        _ = self.app.world.insert[GlobalTransform](e, GlobalTransform.from_local(lt))
        _ = self.app.world.insert[MeshRendererComponent](
            e, MeshRendererComponent(mesh_id=mesh_id, material_id=mat_id, cast_shadows=cast_shadows, visible=True)
        )

        var st_opt = self.app.resources.get_ptr_mut[StageStateResource]()
        if not st_opt:
            return -1
        ref st = st_opt.value()[unsafe_offset=0]
        var p_ent = self.entity_of(parent)
        if not p_ent.is_null():
            _ = set_parent(self.app.world, e, p_ent)
        if not p_ent.is_null() and not st.objects.visible(self.app.world, p_ent):
            self.app.world.get_ptr_mut[MeshRendererComponent](e).value()[].visible = False
        var bounds = _mesh_local_aabb(mesh)
        st.mesh_bounds.append(_StageMeshBound(e, bounds[0], bounds[1]))
        return st.objects.append(st.handles, e, name)

    def instances(
        mut self, mesh: NativeMesh, mat: StageMaterial, transforms: List[Mat4],
        materials: List[Int] = List[Int](), parent: Int = -1, cast_shadows: Bool = True,
    ) -> Int:
        """One root and shared mesh. Each local matrix can select its own registered material/color."""
        ref ren = self.app.resources.get_ptr[ScalableRenderer]().value()[]
        if not transforms or not valid_instances(transforms, materials, len(ren.materials)):
            return -1
        if mesh.vertex_count() == 0 or mesh.triangle_count() == 0 or (parent >= 0 and self.entity_of(parent).is_null()):
            return -1
        var root = self.add(mesh, mat, parent=parent, cast_shadows=cast_shadows)
        if root >= 0:
            var key = self.entity_of(root).to_bits()
            self.app.resources.get_ptr_mut[RenderPluginStateResource]().value()[].instance_batches[key] = InstanceBatch(transforms, materials)
        return root

    def update_instances(
        mut self, root: Int, first: Int, transforms: List[Mat4], materials: List[Int] = List[Int](),
    ) -> Bool:
        """Update a consecutive range. Omit materials to preserve the existing colors."""
        ref batches = self.app.resources.get_ptr_mut[RenderPluginStateResource]().value()[].instance_batches
        ref ren = self.app.resources.get_ptr[ScalableRenderer]().value()[]
        var key = self.entity_of(root).to_bits()
        if not valid_instances(transforms, materials, len(ren.materials)):
            return False
        try:
            return batches[key].update(first, transforms, materials)
        except:
            return False

    def set_instance_materials(mut self, root: Int, first: Int, materials: List[Int]) -> Bool:
        """Recolor a consecutive range from a registered palette without uploading transforms."""
        ref batches = self.app.resources.get_ptr_mut[RenderPluginStateResource]().value()[].instance_batches
        ref ren = self.app.resources.get_ptr[ScalableRenderer]().value()[]
        var key = self.entity_of(root).to_bits()
        try:
            ref batch = batches[key]
            if first < 0 or first > len(batch.materials) - len(materials):
                return False
            for slot in materials:
                if slot < -1 or slot >= len(ren.materials):
                    return False
            for i in range(len(materials)):
                batch.materials[first+i] = materials[i]
            return True
        except:
            return False

    def scatter(
        mut self,
        mesh_proto: NativeMesh,
        mat: StageMaterial,
        surface_mesh: NativeMesh,
        count: Int = 64,
        min_dist: Float32 = 1.0,
        seed: Int = 1,
        yaw_jitter: Float32 = 180.0,
        scale_min: Float32 = 0.85,
        scale_max: Float32 = 1.15,
        tilt_max_deg: Float32 = 0.0,
        noise_mask_threshold: Float32 = 0.0,
        align_normal: Bool = True,
        parent: Int = -1,
        cast_shadows: Bool = True,
    ) -> List[Int]:
        """Deterministically scatters `mesh_proto` instances onto `surface_mesh` and returns their handles."""
        var out_handles = List[Int]()
        if (
            count <= 0
            or mesh_proto.vertex_count() < 3
            or mesh_proto.triangle_count() <= 0
            or surface_mesh.vertex_count() < 3
            or surface_mesh.triangle_count() <= 0
        ):
            return out_handles^

        var target_total = min(count, 262144)
        var placements = List[ScatterPlacement]()
        var remaining = target_total
        var batch_idx = 0
        while remaining > 0:
            var batch_n = min(remaining, 16384)
            var batch_seed = seed if batch_idx == 0 else (seed + batch_idx * 104729)
            var batch_p = sample_surface_scatter(
                surface_mesh,
                count=batch_n,
                min_dist=min_dist,
                seed=batch_seed,
                yaw_jitter=yaw_jitter,
                scale_min=scale_min,
                scale_max=scale_max,
                tilt_max_deg=tilt_max_deg,
                noise_mask_threshold=noise_mask_threshold,
                align_normal=align_normal,
            )
            if len(batch_p) == 0:
                break
            for bi in range(len(batch_p)):
                placements.append(batch_p[bi].copy())
            remaining -= batch_n
            batch_idx += 1
        if len(placements) == 0:
            return out_handles^

        var mat_id = self._resolve_material(mat)
        var mesh_id = self._resolve_mesh(mesh_proto, mat_id)
        var bounds = _mesh_local_aabb(mesh_proto)

        var st_opt = self.app.resources.get_ptr_mut[StageStateResource]()
        if not st_opt:
            return out_handles^
        ref st = st_opt.value()[unsafe_offset=0]

        var parent_ent = self.entity_of(parent)
        var has_parent = not parent_ent.is_null()
        var show = not has_parent or st.objects.visible(self.app.world, parent_ent)

        out_handles.reserve(len(placements))
        for i in range(len(placements)):
            ref p = placements[i]
            var safe_pos = _finite_v3(p.pos, Vec3(0.0, 0.0, 0.0))
            var safe_rot = p.rot if _is_finite_quat(p.rot) else Quat.identity()
            var safe_scale = _safe_scale_v3(Vec3(p.scale, p.scale, p.scale), Vec3(1.0, 1.0, 1.0))
            var lt = LocalTransform(safe_pos, safe_rot, safe_scale)
            var e = self.app.world.spawn()
            _ = self.app.world.insert[LocalTransform](e, lt)
            _ = self.app.world.insert[GlobalTransform](e, GlobalTransform.from_local(lt))
            _ = self.app.world.insert[MeshRendererComponent](
                e,
                MeshRendererComponent(
                    mesh_id=mesh_id,
                    material_id=mat_id,
                    cast_shadows=cast_shadows,
                    visible=show,
                ),
            )
            if has_parent:
                _ = set_parent(self.app.world, e, parent_ent)
            st.mesh_bounds.append(_StageMeshBound(e, bounds[0], bounds[1]))
            out_handles.append(st.objects.append(st.handles, e))

        return out_handles^

    def set_pos(mut self, handle: Int, pos: Vec3):
        var e = self.entity_of(handle)
        if e.is_null() or not self.app.world.is_alive(e):
            return
        var lt_opt = self.app.world.get_ptr_mut[LocalTransform](e)
        if lt_opt:
            ref lt = lt_opt.value()[unsafe_offset=0]
            var prev = _finite_v3(lt.translation, Vec3(0.0, 0.0, 0.0))
            lt.translation = _finite_v3(pos, prev)

    def set_rot(mut self, handle: Int, rot_deg: Vec3):
        var e = self.entity_of(handle)
        if e.is_null() or not self.app.world.is_alive(e):
            return
        var lt_opt = self.app.world.get_ptr_mut[LocalTransform](e)
        if lt_opt:
            ref lt = lt_opt.value()[unsafe_offset=0]
            var prev = lt.rotation if _is_finite_quat(lt.rotation) else Quat.identity()
            lt.rotation = _safe_quat_from_euler_deg(rot_deg, prev)

    def set_scale(mut self, handle: Int, scale: Vec3):
        var e = self.entity_of(handle)
        if e.is_null() or not self.app.world.is_alive(e):
            return
        var lt_opt = self.app.world.get_ptr_mut[LocalTransform](e)
        if lt_opt:
            ref lt = lt_opt.value()[unsafe_offset=0]
            var prev = _safe_scale_v3(lt.scale, Vec3(1.0, 1.0, 1.0))
            lt.scale = _safe_scale_v3(scale, prev)

    def _apply_env_and_sun(
        mut self,
        sun_dir: Vec3,
        sun_rad: Vec3,
        ibl_intensity: Float32,
        exposure: Float32,
        turbidity: Float32,
    ):
        var st_opt = self.app.resources.get_ptr_mut[StageStateResource]()
        if st_opt:
            ref st = st_opt.value()[unsafe_offset=0]
            var env_e = st.env_entity
            var exp = st.cam_exposure
            var az = st.sun_az_deg
            var el = st.sun_el_deg
            apply_env_and_sun(
                self.app.world, self.app.resources, env_e, exp, az, el,
                sun_dir, sun_rad, ibl_intensity, exposure, turbidity,
            )
            st.cam_exposure = exp
            st.sun_az_deg = az
            st.sun_el_deg = el
        self._sync_camera_now()

    def sun(
        mut self,
        azimuth_deg: Float32,
        elevation_deg: Float32,
        color: Vec3 = Vec3(1.0, 0.96, 0.88),
        intensity: Float32 = 3.2,
    ):
        """Sets the directional sun angle (`azimuth_deg`, `elevation_deg`) and HDR radiance."""
        var st_opt = self.app.resources.get_ptr_mut[StageStateResource]()
        if st_opt:
            ref st = st_opt.value()[unsafe_offset=0]
            var env_e = st.env_entity
            var exp = st.cam_exposure
            var az = st.sun_az_deg
            var el = st.sun_el_deg
            apply_sun_angles(
                self.app.world, self.app.resources, env_e, exp, az, el,
                azimuth_deg, elevation_deg, color, intensity,
            )
            st.cam_exposure = exp
            st.sun_az_deg = az
            st.sun_el_deg = el
        self._sync_camera_now()

    def sun_direction(mut self, azimuth_deg: Float32, elevation_deg: Float32):
        """Updates only the sun direction while preserving active mood sun color, intensity, IBL, and exposure."""
        var st_opt = self.app.resources.get_ptr_mut[StageStateResource]()
        if st_opt:
            ref st = st_opt.value()[unsafe_offset=0]
            var env_e = st.env_entity
            var exp = st.cam_exposure
            var az = st.sun_az_deg
            var el = st.sun_el_deg
            apply_sun_direction_only(
                self.app.world, self.app.resources, env_e, exp, az, el,
                azimuth_deg, elevation_deg,
            )
            st.cam_exposure = exp
            st.sun_az_deg = az
            st.sun_el_deg = el
        self._sync_camera_now()

    def mood(mut self, preset: String):
        """Applies one of 6 curated lighting/atmosphere/post-FX mood presets:
        `golden_hour`, `overcast_studio`, `neon_rain`, `moonlit_fog`, `stylized_meadow`, `void_gallery`."""
        var st_opt = self.app.resources.get_ptr_mut[StageStateResource]()
        if not st_opt:
            return
        ref st = st_opt.value()[unsafe_offset=0]
        var env_e = st.env_entity
        var has_probe = st.probe_revision > 0
        var active = st.active_mood
        var exp = st.cam_exposure
        var az = st.sun_az_deg
        var el = st.sun_el_deg
        var was_hdri = st.hdri_active
        var saved_hdri_rot = st.hdri_rotation_deg
        var saved_hdri_int = st.hdri_intensity
        var saved_hdri_show_bg = st.hdri_show_background
        var was_clouds = st.clouds_explicitly_set
        var saved_cloud_cov = st.cloud_coverage
        var saved_cloud_vel = st.cloud_wind_velocity
        var saved_cloud_off = st.cloud_wind_offset
        var saved_cloud_alt = st.cloud_altitude_km
        if was_hdri:
            var r_pre = self.app.resources.get_ptr_mut[ScalableRenderer]()
            if r_pre:
                r_pre.value()[unsafe_offset=0]._preserving_hdri_in_mood = True
        apply_mood_preset(
            self.app.world,
            self.app.resources,
            env_e,
            st.environment_probe,
            has_probe,
            active,
            exp,
            az,
            el,
            preset,
        )
        var r_post = self.app.resources.get_ptr_mut[ScalableRenderer]()
        if r_post:
            r_post.value()[unsafe_offset=0]._preserving_hdri_in_mood = False
        st.active_mood = active^
        st.cam_exposure = exp
        st.sun_az_deg = az
        st.sun_el_deg = el
        if was_hdri:
            st.hdri_active = True
            st.hdri_rotation_deg = saved_hdri_rot
            st.hdri_intensity = saved_hdri_int
            st.hdri_show_background = saved_hdri_show_bg
            if r_post:
                ref ren = r_post.value()[unsafe_offset=0]
                ren.hdri_active = True
                ren.hdri_rotation_deg = saved_hdri_rot
                ren.hdri_intensity = saved_hdri_int
                ren.hdri_show_background = saved_hdri_show_bg
                if saved_hdri_show_bg:
                    ren.sky_top_rgb = ren.hdri_sky_top_rgb
                    ren.sky_bottom_rgb = ren.hdri_sky_bottom_rgb
                if ren.uses_vulkan():
                    ren.gpu_slot[0].hdri_active = True
                    ren.gpu_slot[0].hdri_show_background = saved_hdri_show_bg
                    ren.gpu_slot[0].hdri_rotation_deg = saved_hdri_rot
                    if saved_hdri_show_bg:
                        ren.gpu_slot[0].sky_zenith_clear = Vec3(0.0, 0.0, 0.0)
                        ren.gpu_slot[0].sky_horizon_clear = Vec3(0.0, 0.0, 0.0)
            self.set_environment_intensity(saved_hdri_int)
        if was_clouds:
            st.clouds_explicitly_set = True
            st.cloud_coverage = saved_cloud_cov
            st.cloud_wind_velocity = saved_cloud_vel
            st.cloud_wind_offset = saved_cloud_off
            st.cloud_altitude_km = saved_cloud_alt
            if r_post:
                ref ren = r_post.value()[unsafe_offset=0]
                ren.cloud_wind_offset = saved_cloud_off
                _ = ren.set_clouds(saved_cloud_cov, saved_cloud_vel, saved_cloud_alt)
        elif was_hdri and saved_hdri_show_bg:
            st.cloud_coverage = Float32(0.0)
            if r_post:
                ref ren = r_post.value()[unsafe_offset=0]
                ren.cloud_coverage = Float32(0.0)
                if ren.uses_vulkan():
                    ren.gpu_slot[0].cloud_coverage = Float32(0.0)
                    ren.gpu_slot[0].star_intensity = Float32(0.0)
        elif st.active_mood == "void_gallery":
            st.cloud_coverage = Float32(0.0)
            st.cloud_wind_velocity = Vec3(0.0, 0.0, 0.0)
            st.cloud_wind_offset = Vec3(0.0, 0.0, 0.0)
            if r_post:
                ref ren = r_post.value()[unsafe_offset=0]
                ren.cloud_coverage = Float32(0.0)
                ren.cloud_wind_velocity = Vec3(0.0, 0.0, 0.0)
                ren.cloud_wind_offset = Vec3(0.0, 0.0, 0.0)
        elif r_post:
            ref ren = r_post.value()[unsafe_offset=0]
            if ren.uses_vulkan():
                st.cloud_coverage = ren.gpu_slot[0].cloud_coverage
                st.cloud_wind_offset = ren.gpu_slot[0].cloud_wind_offset
                ren.cloud_coverage = st.cloud_coverage
                ren.cloud_wind_offset = st.cloud_wind_offset
            else:
                st.cloud_coverage = ren.cloud_coverage
                st.cloud_wind_offset = ren.cloud_wind_offset
            st.cloud_wind_velocity = Vec3(0.0, 0.0, 0.0)
            st.cloud_altitude_km = Float32(1.65)
        self._sync_camera_now()

    def point_light(
        mut self,
        pos: Vec3,
        color: Vec3,
        intensity: Float32 = 10.0,
        radius: Float32 = 8.0,
    ) -> Int:
        """Spawns a clustered point light at `pos` with HDR radiance `color * intensity`."""
        var safe_pos = _finite_v3(pos, Vec3(0.0, 0.0, 0.0))
        var safe_col = _finite_nonneg_v3(color, Vec3(1.0, 1.0, 1.0))
        var safe_int = max(Float32(0.0), intensity) if isfinite(intensity) else Float32(10.0)
        var safe_rad = max(Float32(0.1), radius) if isfinite(radius) else Float32(8.0)
        var rad = _finite_nonneg_v3(safe_col * safe_int, Vec3(10.0, 10.0, 10.0))
        var e = self.app.world.spawn()
        var lt = LocalTransform(safe_pos, Quat.identity(), Vec3(1.0, 1.0, 1.0))
        _ = self.app.world.insert[LocalTransform](e, lt)
        _ = self.app.world.insert[GlobalTransform](e, GlobalTransform.from_local(lt))
        _ = self.app.world.insert[PointLightComponent](e, PointLightComponent(radiance=rad, radius=safe_rad, enabled=True))
        var st_opt = self.app.resources.get_ptr_mut[StageStateResource]()
        if not st_opt:
            return -1
        ref st = st_opt.value()[]
        return st.objects.append(st.handles, e)

    def spot_light(
        mut self,
        pos: Vec3,
        target: Vec3,
        color: Vec3,
        intensity: Float32 = 20.0,
        radius: Float32 = 12.0,
        inner_deg: Float32 = 20.0,
        outer_deg: Float32 = 35.0,
    ) -> Int:
        """Spawns a clustered spotlight at `pos` aimed at `target`."""
        var safe_pos = _finite_v3(pos, Vec3(0.0, 3.0, 0.0))
        var safe_tgt = _finite_v3(target, Vec3(0.0, 0.0, 0.0))
        var d = safe_tgt - safe_pos
        var dir = _safe_dir_v3(d, Vec3(0.0, -1.0, 0.0))
        var safe_col = _finite_nonneg_v3(color, Vec3(1.0, 1.0, 1.0))
        var safe_int = max(Float32(0.0), intensity) if isfinite(intensity) else Float32(20.0)
        var safe_range = max(Float32(0.1), radius) if isfinite(radius) else Float32(12.0)
        var rad = _finite_nonneg_v3(safe_col * safe_int, Vec3(20.0, 20.0, 20.0))
        var safe_in = inner_deg if isfinite(inner_deg) else Float32(20.0)
        var safe_out = outer_deg if isfinite(outer_deg) else Float32(35.0)
        var inn = max(Float32(1.0), min(Float32(85.0), safe_in))
        var out_d = max(inn + Float32(0.5), min(Float32(89.0), safe_out))
        var e = self.app.world.spawn()
        var lt = LocalTransform(safe_pos, Quat.identity(), Vec3(1.0, 1.0, 1.0))
        _ = self.app.world.insert[LocalTransform](e, lt)
        _ = self.app.world.insert[GlobalTransform](e, GlobalTransform.from_local(lt))
        _ = self.app.world.insert[SpotLightComponent](
            e,
            SpotLightComponent(
                radiance=rad,
                range=safe_range,
                inner_deg=inn,
                outer_deg=out_d,
                direction=dir,
                enabled=True,
            ),
        )
        var st_opt = self.app.resources.get_ptr_mut[StageStateResource]()
        if not st_opt:
            return -1
        ref st = st_opt.value()[]
        return st.objects.append(st.handles, e)

    def area_light(
        mut self,
        pos: Vec3,
        target: Vec3,
        width: Float32,
        height: Float32,
        color: Vec3 = Vec3(1.0, 1.0, 1.0),
        intensity: Float32 = 5.0,
        two_sided: Bool = False,
    ) -> Int:
        """Adds a rectangular softbox of radiance `color * intensity` facing `target` and returns its index, or
        -1 for an invalid size or direction. Path-traced glass and metal reflect its shape."""
        var d = target - pos
        var bad = not (isfinite(d.x) and isfinite(d.y) and isfinite(d.z) and isfinite(width) and isfinite(height))
        if bad or not isfinite(intensity) or width <= 0 or height <= 0 or d.length() < Float32(1.0e-5):
            return -1
        var state = self.app.resources.get_ptr_mut[RenderPluginStateResource]()
        if not state:
            return -1
        var n = d.normalized()
        var right = n.cross(Vec3(0.0, 0.0, 1.0) if abs(n.y) > Float32(0.999) else Vec3(0.0, 1.0, 0.0)).normalized()
        var radiance = _finite_nonneg_v3(color, Vec3(1.0, 1.0, 1.0)) * max(Float32(0.0), intensity)
        ref lights = state.value()[unsafe_offset=0].stage_lights
        # right x (n x right) = n, the emitting side
        lights.append(
            AaaClusterLight.rect_ltc(
                pos, right, n.cross(right), width * Float32(0.5), height * Float32(0.5), radiance,
                range_radius=Float32(1.0e6), two_sided=two_sided,
            )
        )
        return len(lights) - 1

    def clear_area_lights(mut self):
        var state = self.app.resources.get_ptr_mut[RenderPluginStateResource]()
        if state:
            state.value()[unsafe_offset=0].stage_lights.clear()

    def water_plane(
        mut self,
        y: Float32 = 0.0,
        absorption: Vec3 = Vec3(0.35, 0.08, 0.04),
        wave_scale: Float32 = 1.0,
        foam: Float32 = 0.25,
        bounds_min_xz: Tuple[Float32, Float32] = (Float32(-200.0), Float32(-200.0)),
        bounds_max_xz: Tuple[Float32, Float32] = (Float32(200.0), Float32(200.0)),
    ):
        """Enables the Tier-2 refractive water plane (and Tier-0 water mesh fallback) without
        spawning an opaque VisBuffer water mesh that would occlude `z_bed`."""
        var safe_y = _finite_f32(y, Float32(0.0))
        var safe_abs = _finite_nonneg_v3(absorption, Vec3(0.35, 0.08, 0.04))
        var safe_wave = max(Float32(0.0), wave_scale) if isfinite(wave_scale) else Float32(1.0)
        var safe_foam = max(Float32(0.0), min(Float32(1.0), foam)) if isfinite(foam) else Float32(0.25)
        var safe_min = (
            _finite_f32(bounds_min_xz[0], Float32(-200.0)),
            _finite_f32(bounds_min_xz[1], Float32(-200.0)),
        )
        var safe_max = (
            _finite_f32(bounds_max_xz[0], Float32(200.0)),
            _finite_f32(bounds_max_xz[1], Float32(200.0)),
        )
        var rend_opt = self.app.resources.get_ptr_mut[ScalableRenderer]()
        if rend_opt:
            rend_opt.value()[unsafe_offset=0].set_water_plane(
                enabled=True,
                level_y=safe_y,
                absorption_rgb=safe_abs,
                min_xz=safe_min,
                max_xz=safe_max,
                wave_scale=safe_wave,
                foam=safe_foam,
            )

    def particles(
        mut self,
        preset: String,
        pos: Vec3 = Vec3(0.0, 0.0, 0.0),
        rate: Float32 = 24.0,
        scale: Float32 = 1.0,
    ) -> Int:
        """Registers a persistent particle emitter (`sparks`, `smoke`, `spray`, `plasma`, `fire`, `fireflies`)."""
        var st_opt = self.app.resources.get_ptr_mut[StageStateResource]()
        if not st_opt:
            return -1
        var safe_pos = _finite_v3(pos, Vec3(0.0, 0.0, 0.0))
        var safe_rate = max(Float32(0.0), min(Float32(500000.0), rate)) if isfinite(rate) else Float32(24.0)
        var safe_scale = max(Float32(0.05), min(Float32(1000.0), scale)) if isfinite(scale) else Float32(1.0)
        ref ps = st_opt.value()[unsafe_offset=0].particles
        ps.append(_StageParticleEntry(preset, safe_pos, safe_rate, safe_scale, Float32(0.0), True))
        return len(ps) - 1

    def frame_all(mut self, padding: Float32 = 1.15):
        """Auto-frames the orbit camera around the world AABB of all added scene meshes."""
        if not self.app.resources.has[PhysicsWorld]():
            self.app.insert_resource[PhysicsWorld](PhysicsWorld())
        var st_opt = self.app.resources.get_ptr_mut[StageStateResource]()
        var rs_opt = self.app.resources.get_ptr_mut[RenderPluginStateResource]()
        var rend_opt = self.app.resources.get_ptr[ScalableRenderer]()
        var phys_opt = self.app.resources.get_ptr_mut[PhysicsWorld]()
        if not st_opt or not rs_opt or not rend_opt or not phys_opt:
            return
        _frame_all_state(
            st_opt.value()[unsafe_offset=0],
            phys_opt.value()[unsafe_offset=0],
            self.app.world,
            rs_opt.value()[unsafe_offset=0],
            rend_opt.value()[unsafe_offset=0].width,
            rend_opt.value()[unsafe_offset=0].height,
            padding=padding,
        )

    def set_camera(mut self, eye: Vec3, target: Vec3, fov_deg: Float32 = 55.0):
        """Explicitly positions and aims the camera from `eye` toward `target`."""
        if not self.app.resources.has[PhysicsWorld]():
            self.app.insert_resource[PhysicsWorld](PhysicsWorld())
        var st_opt = self.app.resources.get_ptr_mut[StageStateResource]()
        var rs_opt = self.app.resources.get_ptr_mut[RenderPluginStateResource]()
        var phys_opt = self.app.resources.get_ptr_mut[PhysicsWorld]()
        if not st_opt or not rs_opt or not phys_opt:
            return
        ref st = st_opt.value()[unsafe_offset=0]
        set_camera_pose(
            st.cam_rig,
            phys_opt.value()[unsafe_offset=0],
            st.cam_target,
            st.camera_explicitly_set,
            st.cam_near_z,
            st.cam_far_z,
            st.ortho_height,
            st.cam_exposure,
            st.camera_entity,
            self.app.world,
            rs_opt.value()[unsafe_offset=0],
            eye,
            target,
            fov_deg=fov_deg,
        )

    def camera_texture(mut self, view: StageCamera, width: Int, height: Int) -> Int:
        """Create a live secondary view for use as a material texture. Uses Vulkan ray queries or depth-tested rasterization."""
        return self._configure_camera_texture(-1, view, width, height)

    def update_camera_texture(mut self, slot: Int, view: StageCamera, width: Int = 0, height: Int = 0) -> Bool:
        """Move or resize the secondary view in its existing material slot."""
        return slot >= 0 and self._configure_camera_texture(slot, view, width, height) == slot

    def _configure_camera_texture(mut self, slot: Int, view: StageCamera, w: Int, h: Int) -> Int:
        if not self.uses_vulkan() or not isfinite(view.fov_deg) or view.fov_deg <= 0 or view.fov_deg >= 179:
            return -1
        var distance = (view.target-view.eye).length_squared()
        if not isfinite(distance) or distance < 1e-10 or not isfinite(view.ortho_height) or view.ortho_height < 0:
            return -1
        ref ren = self.app.resources.get_ptr_mut[ScalableRenderer]().value()[]
        return ren.gpu_slot[0].configure_camera_feed(slot, CameraFeed(slot, view.eye, view.target, view.fov_deg, view.ortho_height), w, h)

    def add_image_effect(mut self, effect: ImageEffectFn, name: String = "effect") -> Bool:
        """Run an HDR pixel shader after the preceding effects and before bloom and display mapping."""
        var words = compile_image_effect(effect)
        var ir = compile_image_effect_ir(effect, name)
        var wgsl = emit_image_effect_wgsl(ir)
        var glsl = emit_image_effect_glsl_es300(ir, include_version_header=True)
        return self._add_image_effect_ex(name, words, wgsl, glsl, ir.params)

    def _add_image_effect(mut self, words: List[UInt32]) -> Bool:
        return self._add_image_effect_ex(String("effect"), words, String(), String(), ShaderParamBlock())

    def _add_image_effect_ex(
        mut self,
        name: String,
        words: List[UInt32],
        wgsl: String,
        glsl_es300: String,
        params: ShaderParamBlock = ShaderParamBlock(),
    ) -> Bool:
        var rend_opt = self.app.resources.get_ptr_mut[ScalableRenderer]()
        if not rend_opt:
            return False
        return rend_opt.value()[unsafe_offset=0].add_image_effect_entry(name, words, wgsl, glsl_es300, params)

    def clear_image_effects(mut self):
        var rend_opt = self.app.resources.get_ptr_mut[ScalableRenderer]()
        if rend_opt:
            rend_opt.value()[unsafe_offset=0].clear_image_effects()

    def set_camera_spline(
        mut self,
        path: DroneSplinePath,
        duration_s: Float32 = 10.0,
        loop: Bool = True,
    ) -> Bool:
        """Drives the stage camera along a smooth Catmull-Rom `DroneSplinePath` and exports it to `--web-hosted`."""
        var n = len(path.keyframes)
        if n == 0 or not isfinite(duration_s) or duration_s <= Float32(0.0):
            return False
        for i in range(n):
            ref kf = path.keyframes[i]
            if (
                not isfinite(kf.time_sec)
                or not _is_finite_v3(kf.pos)
                or not _is_finite_v3(kf.look_at)
                or not isfinite(kf.roll_deg)
                or not isfinite(kf.fov_deg)
            ):
                return False

        var norm_path = DroneSplinePath(path.name if path.name.byte_length() > 0 else String("flyover"))
        if n == 1:
            ref k0 = path.keyframes[0]
            norm_path.keyframes.append(
                DroneKeyframe(Float32(0.0), k0.pos, k0.look_at, k0.roll_deg, k0.fov_deg)
            )
        else:
            var t0 = path.keyframes[0].time_sec
            var t1 = path.keyframes[n - 1].time_sec
            var span = t1 - t0
            for i in range(n):
                ref k = path.keyframes[i]
                var nt = (
                    ((k.time_sec - t0) / span) * duration_s
                    if span > Float32(1e-5)
                    else (Float32(i) / Float32(n - 1)) * duration_s
                )
                norm_path.keyframes.append(
                    DroneKeyframe(nt, k.pos, k.look_at, k.roll_deg, k.fov_deg)
                )

        if not self.app.resources.has[PhysicsWorld]():
            self.app.insert_resource[PhysicsWorld](PhysicsWorld())
        var st_opt = self.app.resources.get_ptr_mut[StageStateResource]()
        var rs_opt = self.app.resources.get_ptr_mut[RenderPluginStateResource]()
        var phys_opt = self.app.resources.get_ptr_mut[PhysicsWorld]()
        if not st_opt or not rs_opt or not phys_opt:
            return False
        ref st = st_opt.value()[unsafe_offset=0]
        ref rs = rs_opt.value()[unsafe_offset=0]
        st.camera_spline_active = True
        st.camera_spline_path = norm_path^
        st.camera_spline_duration_s = duration_s
        st.camera_spline_loop = loop
        st.camera_spline_elapsed = Float32(0.0)

        var cs0 = evaluate_drone_spline(st.camera_spline_path, Float32(0.0))
        var look_dist = Float32(50.0)
        if n == 1:
            look_dist = max(Float32(0.5), (st.camera_spline_path.keyframes[0].look_at - cs0.pos).length())
        set_camera_pose(
            st.cam_rig,
            phys_opt.value()[unsafe_offset=0],
            st.cam_target,
            st.camera_explicitly_set,
            st.cam_near_z,
            st.cam_far_z,
            st.ortho_height,
            st.cam_exposure,
            st.camera_entity,
            self.app.world,
            rs,
            cs0.pos,
            cs0.pos + cs0.forward * look_dist,
            fov_deg=cs0.fov_deg,
        )
        rs.editor_camera.up = cs0.up
        return True

    def clear_camera_spline(mut self):
        """Disables any active `DroneSplinePath` camera animation and restores manual controls."""
        var st_opt = self.app.resources.get_ptr_mut[StageStateResource]()
        if st_opt:
            ref st = st_opt.value()[unsafe_offset=0]
            st.camera_spline_active = False
            st.camera_spline_elapsed = Float32(0.0)
            st.camera_spline_path.keyframes.clear()

    def camera_view(self) -> StageCamera:
        var st = self.app.resources.get_ptr[StageStateResource]().value()
        return StageCamera(self.camera_eye(), self.camera_target(), st[].cam_rig.fov_deg, st[].ortho_height)

    def use_camera(mut self, view: StageCamera):
        self.set_camera(view.eye, view.target, view.fov_deg)
        if view.ortho_height > 0:
            _ = self.set_orthographic(view.ortho_height)
        else:
            self.set_perspective(view.fov_deg)

    def set_orthographic(mut self, height: Float32) -> Bool:
        """Switch to parallel projection. Height is the visible vertical span in world units."""
        if not isfinite(height) or height <= 0:
            return False
        self._state().ortho_height = max(Float32(0.001), min(Float32(1e7), height))
        self._sync_camera_now()
        return True

    def set_perspective(mut self, fov_deg: Float32 = 55.0):
        self._state().ortho_height = 0
        self._state().cam_rig.fov_deg = max(Float32(15), min(Float32(120), _finite_f32(fov_deg, 55)))
        self._sync_camera_now()

    def set_camera_controls(mut self, enabled: Bool):
        self._state().camera_controls = enabled

    def set_light(mut self, handle: Int, color: Vec3, intensity: Float32) -> Bool:
        """Edit the emitted radiance of an existing point or spot light."""
        var e = self.entity_of(handle)
        if not self.app.world.is_alive(e) or not _is_finite_v3(color) or not isfinite(intensity):
            return False
        var radiance = _finite_nonneg_v3(color, Vec3()) * max(Float32(0), intensity)
        var point = self.app.world.get_ptr_mut[PointLightComponent](e)
        if point:
            point.value()[].radiance = radiance
            return True
        var spot = self.app.world.get_ptr_mut[SpotLightComponent](e)
        if spot:
            spot.value()[].radiance = radiance
            return True
        return False

    def set_background(mut self, color: Vec3):
        """Use a solid linear RGB background, retaining the environment for reflections."""
        var renderer = self.app.resources.get_ptr_mut[ScalableRenderer]()
        if renderer and _is_finite_v3(color):
            renderer.value()[].solid_background = _finite_nonneg_v3(color, Vec3())

    def add_3dtiles_tileset(
        mut self,
        tileset_path: String,
        sse_threshold_px: Float32 = 16.0,
        max_resident_tiles: Int = 32,
    ) -> Int:
        """Registers an OGC 3D Tiles `tileset.json` (local or remote `http://`/`https://`) for lazy SSE streaming inside `Stage3D`."""
        var st_opt = self.app.resources.get_ptr_mut[StageStateResource]()
        if not st_opt:
            return -1
        ref st = st_opt.value()[unsafe_offset=0]
        var local_json_path = tileset_path
        var is_remote = _http_is_remote_uri(tileset_path)
        if is_remote:
            var fetched = _fetch_3dtiles_http_range(tileset_path, 0, -1, st.tileset_http_cache)
            if not fetched[0] or fetched[2].byte_length() == 0:
                return -1
            local_json_path = fetched[2]
        var tree = load_3dtiles_tileset(local_json_path)
        if not tree.valid or tree.root < 0 or len(tree.nodes) == 0:
            return -1
        if is_remote:
            var remote_base = _http_parent_url(tileset_path)
            for ni in range(len(tree.nodes)):
                if tree.nodes[ni].raw_uri.byte_length() > 0:
                    tree.nodes[ni].resolved_uri = _http_resolve_url(remote_base, tree.nodes[ni].raw_uri)
        _expand_3dtiles_1_1_features(tileset_path, tree, st.tileset_http_cache, local_json_path)

        var has_b = False
        var bmin = Vec3(-10.0, -10.0, -10.0)
        var bmax = Vec3(10.0, 10.0, 10.0)
        if tree.nodes[tree.root].bounds_valid:
            bmin = tree.nodes[tree.root].enu_aabb_min
            bmax = tree.nodes[tree.root].enu_aabb_max
            has_b = True
        else:
            for ni in range(len(tree.nodes)):
                if tree.nodes[ni].bounds_valid:
                    if not has_b:
                        bmin = tree.nodes[ni].enu_aabb_min
                        bmax = tree.nodes[ni].enu_aabb_max
                        has_b = True
                    else:
                        var nmn = tree.nodes[ni].enu_aabb_min
                        var nmx = tree.nodes[ni].enu_aabb_max
                        bmin = Vec3(min(bmin.x, nmn.x), min(bmin.y, nmn.y), min(bmin.z, nmn.z))
                        bmax = Vec3(max(bmax.x, nmx.x), max(bmax.y, nmx.y), max(bmax.z, nmx.z))

        var anchor = self.app.world.spawn()
        _ = self.app.world.insert[LocalTransform](anchor, LocalTransform())
        _ = self.app.world.insert[GlobalTransform](anchor, GlobalTransform.from_local(LocalTransform()))

        st.mesh_bounds.append(_StageMeshBound(anchor, bmin, bmax))
        st.cam_far_z = max(st.cam_far_z, Float32(25000.0))
        var rs_opt = self.app.resources.get_ptr_mut[RenderPluginStateResource]()
        if rs_opt:
            rs_opt.value()[unsafe_offset=0].editor_camera.far_z = max(
                rs_opt.value()[unsafe_offset=0].editor_camera.far_z, st.cam_far_z
            )
        var hid = st.next_stream_handle
        st.next_stream_handle += 1
        var safe_thresh = sse_threshold_px if (isfinite(sse_threshold_px) and sse_threshold_px > Float32(1e-4)) else Float32(16.0)
        st.tilesets.append(
            _TilesetStreamEntry(
                hid,
                tileset_path,
                safe_thresh,
                max(1, max_resident_tiles),
                tree^,
                anchor,
                st.tileset_http_cache,
            )
        )
        st.stream_dirty = True
        return hid

    def add_virtual_mesh(
        mut self,
        flvm_path: String,
        budget_bytes: Int = 64 * 1024 * 1024,
        error_threshold_px: Float32 = 2.0,
    ) -> Int:
        """Registers a `.flvm` virtual mesh for lazy `read_at` cluster streaming without reading payloads upfront."""
        var st_opt = self.app.resources.get_ptr_mut[StageStateResource]()
        if not st_opt:
            return -1
        var parsed = parse_flvm_toc_from_file(flvm_path)
        if not parsed[0] or len(parsed[1].entries) == 0:
            return -1

        var mat_id = self._resolve_material(
            StageMaterial.pbr(color=Vec3(0.76, 0.74, 0.70), roughness=0.55, metallic=0.05)
        )
        var bmin = parsed[1].bounds_min
        var bmax = parsed[1].bounds_max
        var streamer = VirtualMeshStreamer(parsed[1], max(4096, budget_bytes))

        var anchor = self.app.world.spawn()
        _ = self.app.world.insert[LocalTransform](anchor, LocalTransform())
        _ = self.app.world.insert[GlobalTransform](anchor, GlobalTransform.from_local(LocalTransform()))

        ref st = st_opt.value()[unsafe_offset=0]
        st.mesh_bounds.append(_StageMeshBound(anchor, bmin, bmax))
        var hid = st.next_stream_handle
        st.next_stream_handle += 1
        var safe_err = error_threshold_px if (isfinite(error_threshold_px) and error_threshold_px > Float32(1e-3)) else Float32(2.0)
        st.virtual_meshes.append(
            _VirtualMeshStreamEntry(
                hid, flvm_path, max(4096, budget_bytes), safe_err, max(0, mat_id), anchor, streamer^
            )
        )
        st.stream_dirty = True
        return hid

    def streaming_stats(self) -> StageStreamingStats:
        """Returns deterministic telemetry for all registered OGC 3D Tiles and `.flvm` virtual-mesh streams."""
        var stats = StageStreamingStats()
        var st_opt = self.app.resources.get_ptr[StageStateResource]()
        if not st_opt:
            return stats^
        ref st = st_opt.value()[unsafe_offset=0]
        stats.tileset_count = len(st.tilesets)
        stats.virtual_mesh_count = len(st.virtual_meshes)
        stats.last_cut_frame = st.stream_cut_frame
        for ti in range(len(st.tilesets)):
            ref ts = st.tilesets[ti]
            stats.resident_tile_count += len(ts.resident_tiles)
            stats.total_tile_loads += ts.total_loads
            stats.total_tile_evictions += ts.total_evictions
            stats.bytes_resident += ts.bytes_resident
            for ri in range(len(ts.resident_tiles)):
                stats.active_draw_meshes += len(ts.resident_tiles[ri].mesh_ids)
        for vi in range(len(st.virtual_meshes)):
            ref vm = st.virtual_meshes[vi]
            stats.resident_cluster_count += vm.streamer.resident_cluster_count()
            stats.total_cluster_loads += vm.streamer.total_loads
            stats.total_cluster_evictions += vm.streamer.total_evictions
            stats.bytes_resident += vm.streamer.resident_gpu_bytes
            stats.active_draw_meshes += vm.streamer.last_draw_count()
        return stats^

    def resident_tile_uris(self, tileset_handle: Int) -> List[String]:
        var out = List[String]()
        var st_opt = self.app.resources.get_ptr[StageStateResource]()
        if not st_opt:
            return out^
        ref st = st_opt.value()[unsafe_offset=0]
        for ti in range(len(st.tilesets)):
            if st.tilesets[ti].handle_id == tileset_handle:
                ref res = st.tilesets[ti].resident_tiles
                for ri in range(len(res)):
                    out.append(res[ri].uri)
                break
        return out^

    def _set_tileset_commit_budget(mut self, tileset_handle: Int, max_commits_per_frame: Int):
        """Sets per-frame GPU commit budget for a streaming 3D Tileset (0 = unlimited)."""
        var st_opt = self.app.resources.get_ptr_mut[StageStateResource]()
        if not st_opt:
            return
        ref st = st_opt.value()[unsafe_offset=0]
        for ti in range(len(st.tilesets)):
            if st.tilesets[ti].handle_id == tileset_handle:
                st.tilesets[ti].async_streamer.max_commits_per_frame = max(0, max_commits_per_frame)
                break

    def _query_resident_tile_metadata(
        self, tileset_handle: Int, batch_id: Int, property_name: String
    ) -> String:
        """Queries retained Batch Table / `EXT_structural_metadata` across ALL resident tiles and `.cmpt` children."""
        var st_opt = self.app.resources.get_ptr[StageStateResource]()
        if not st_opt:
            return ""
        ref st = st_opt.value()[unsafe_offset=0]
        for ti in range(len(st.tilesets)):
            if st.tilesets[ti].handle_id == tileset_handle:
                ref res = st.tilesets[ti].resident_tiles
                for ri in range(len(res)):
                    for ci in range(len(res[ri].child_metadata)):
                        var val = res[ri].child_metadata[ci].query_feature_metadata(batch_id, property_name)
                        if val.byte_length() > 0:
                            return val^
                    var val0 = res[ri].metadata.query_feature_metadata(batch_id, property_name)
                    if val0.byte_length() > 0:
                        return val0^
                break
        return ""

    def _pick_3dtiles_feature_ray(self, ray_origin: Vec3, ray_dir: Vec3) -> TileFeaturePickHit:
        """Ray-picks all visible resident 3D Tiles entities, resolving `_BATCHID` & `.cmpt`/`.i3dm` metadata."""
        var st_opt = self.app.resources.get_ptr[StageStateResource]()
        var ren_opt = self.app.resources.get_ptr[ScalableRenderer]()
        if not st_opt or not ren_opt:
            return TileFeaturePickHit()
        return pick_3dtiles_feature_ray_impl(
            st_opt.value()[unsafe_offset=0].tilesets,
            self.app.world,
            ren_opt.value()[unsafe_offset=0],
            ray_origin,
            ray_dir,
        )
    def pick_3dtiles_feature_at(self, x: Int, y: Int) -> TileFeaturePickHit:
        """Picks a 3D Tiles 1.1 feature at screen pixel `(x, y)` using `_BATCHID` & retained child Batch Tables."""
        var rs_opt = self.app.resources.get_ptr[RenderPluginStateResource]()
        var ren_opt = self.app.resources.get_ptr[ScalableRenderer]()
        if not rs_opt or not ren_opt:
            return TileFeaturePickHit()
        ref cam = rs_opt.value()[unsafe_offset=0].editor_camera
        ref ren = ren_opt.value()[unsafe_offset=0]
        var vp_w = max(1, ren.width)
        var vp_h = max(1, ren.height)
        var aspect = Float32(vp_w) / Float32(vp_h)
        var ndc_x = (Float32(x) + Float32(0.5)) / Float32(vp_w) * Float32(2.0) - Float32(1.0)
        var ndc_y = Float32(1.0) - (Float32(y) + Float32(0.5)) / Float32(vp_h) * Float32(2.0)
        var fwd = (cam.target - cam.eye).normalized()
        var basis = aaa_camera_basis(fwd)
        var right = basis[0]
        var up = basis[1]
        var half_h = tan(cam.fov_y_deg * (PI / Float32(360.0)))
        var half_w = half_h * aspect
        var ray_dir = (fwd + right * (ndc_x * half_w) + up * (ndc_y * half_h)).normalized()
        return self._pick_3dtiles_feature_ray(cam.eye, ray_dir)

    def resident_cluster_ids(self, vm_handle: Int) -> List[Int]:
        var out = List[Int]()
        var st_opt = self.app.resources.get_ptr[StageStateResource]()
        if not st_opt:
            return out^
        ref st = st_opt.value()[unsafe_offset=0]
        for vi in range(len(st.virtual_meshes)):
            if st.virtual_meshes[vi].handle_id == vm_handle:
                ref s = st.virtual_meshes[vi].streamer
                for i in range(len(s.cluster_mesh_ids)):
                    if s.cluster_mesh_ids[i] >= 0 and i < len(s.toc.entries):
                        out.append(s.toc.entries[i].cluster_id)
                break
        return out^

    def streaming_loaded_mesh_ids(self) -> List[Int]:
        var out = List[Int]()
        var st_opt = self.app.resources.get_ptr[StageStateResource]()
        if not st_opt:
            return out^
        ref st = st_opt.value()[unsafe_offset=0]
        for ti in range(len(st.tilesets)):
            ref res = st.tilesets[ti].resident_tiles
            for ri in range(len(res)):
                for mi in range(len(res[ri].mesh_ids)):
                    out.append(res[ri].mesh_ids[mi])
        for vi in range(len(st.virtual_meshes)):
            ref s = st.virtual_meshes[vi].streamer
            for i in range(len(s.cluster_mesh_ids)):
                if s.cluster_mesh_ids[i] >= 0:
                    out.append(s.cluster_mesh_ids[i])
        return out^

    def clear(mut self):
        """Clears all scene objects, models, and live streaming tilesets/virtual meshes."""
        if not self.app.resources.has[PhysicsWorld]():
            self.app.insert_resource[PhysicsWorld](PhysicsWorld())
        var st_opt = self.app.resources.get_ptr_mut[StageStateResource]()
        var ren_opt = self.app.resources.get_ptr_mut[ScalableRenderer]()
        var rs_opt = self.app.resources.get_ptr_mut[RenderPluginStateResource]()
        var phys_opt = self.app.resources.get_ptr_mut[PhysicsWorld]()
        if not st_opt or not ren_opt or not phys_opt:
            return
        ref st = st_opt.value()[unsafe_offset=0]
        ref ren = ren_opt.value()[unsafe_offset=0]
        _clear_stage_streaming(self.app.world, st, ren, phys_opt.value()[unsafe_offset=0])
        for i in range(len(st.handles)):
            var e = st.handles[i]
            if self.app.world.is_alive(e):
                _ = despawn_recursive(self.app.world, e)
        st.handles.clear()
        st.mesh_bounds.clear()
        st.models.clear(ren)
        st.model_parts.clear()
        st.objects = StageObjects()
        st.paint_slots.clear()
        st.material_cache.clear()
        st.dynamic_geometry.clear()
        st.strokes.clear()
        st.mesh_cache.clear()
        st.particles.clear()
        st.camera_explicitly_set = False
        if rs_opt:
            rs_opt.value()[unsafe_offset=0].instance_batches.clear()
            rs_opt.value()[unsafe_offset=0].stage_lights.clear()
        ren.reset_sketch_resources()

    def use_sky_background(mut self):
        var renderer = self.app.resources.get_ptr_mut[ScalableRenderer]()
        if renderer:
            renderer.value()[].solid_background = Vec3(-1, -1, -1)

    def set_environment_map(mut self, path: String) -> Bool:
        """Bake linear HDR reflections and diffuse irradiance for Vulkan and web export."""
        ref files = self._state().asset_files
        var image = files.read_environment(path, self.app.resources.get_ptr[AssetServer]())
        if not image.valid: return False
        ref renderer = self.app.resources.get_ptr_mut[ScalableRenderer]().value()[]
        if renderer.hdri_active:
            renderer.clear_hdri_environment()
        var dim = 64
        var levels = 5
        if renderer.uses_vulkan():
            dim = renderer.gpu_slot[0].env_cube_dim
            levels = renderer.gpu_slot[0].env_mip_levels
        var probe = bake_hdr_image_ibl_cubemap_and_sh9(image,dim,levels)
        if renderer.uses_vulkan(): renderer.gpu_slot[0].upload_ibl_environment(probe)
        ref st = self._state()
        st.environment_probe = probe^
        st.probe_revision += 1
        st.hdri_active = False
        return True

    def set_hdri(
        mut self,
        path: String,
        rotation_deg: Float32 = 0.0,
        intensity: Float32 = 1.0,
        show_background: Bool = True,
    ) -> Bool:
        """Loads an equirectangular `.hdr`/`.exr` HDRI, bakes rotated `SH9` + `BC6H` GGX IBL,
        and uploads a full-resolution sanitized `RGBA16F` skydome texture."""
        ref files = self._state().asset_files
        var image = files.read_environment(path, self.app.resources.get_ptr[AssetServer]())
        if (
            not image.valid
            or image.width <= 0
            or image.height <= 0
            or len(image.pixels) < image.width * image.height
        ):
            return False
        var rot = rotation_deg if isfinite(rotation_deg) else Float32(0.0)
        var safe_int = max(Float32(0.0), intensity) if isfinite(intensity) else Float32(1.0)
        var dim = 64
        var levels = 5
        var rend_opt = self.app.resources.get_ptr_mut[ScalableRenderer]()
        if not rend_opt:
            return False
        ref renderer = rend_opt.value()[unsafe_offset=0]
        if renderer.uses_vulkan():
            dim = renderer.gpu_slot[0].env_cube_dim
            levels = renderer.gpu_slot[0].env_mip_levels
        if show_background:
            renderer.solid_background = Vec3(-1.0, -1.0, -1.0)
        if not renderer.set_hdri_environment(
            image, rotation_deg=rot, intensity=safe_int, show_background=show_background
        ):
            return False
        var clouds_explicit = self._state().clouds_explicitly_set
        if show_background and not clouds_explicit:
            self._state().cloud_coverage = Float32(0.0)
            renderer.cloud_coverage = Float32(0.0)
            if renderer.uses_vulkan():
                renderer.gpu_slot[0].cloud_coverage = Float32(0.0)
                renderer.gpu_slot[0].star_intensity = Float32(0.0)
        var probe = bake_hdr_image_ibl_cubemap_and_sh9(
            image, base_dim=dim, mip_levels=levels, ggx_samples=32, rotation_deg=rot
        )
        ref st = self._state()
        st.environment_probe = probe^
        st.probe_revision += 1
        st.hdri_active = True
        st.hdri_rotation_deg = rot
        st.hdri_intensity = safe_int
        st.hdri_show_background = show_background
        self.set_environment_intensity(safe_int)
        return True

    def set_clouds(
        mut self,
        coverage: Float32,
        wind_velocity: Vec3 = Vec3(12.0, 0.0, 4.0),
        altitude_km: Float32 = 1.8,
    ) -> Bool:
        """Configures volumetric 3D Nubis clouds (`coverage` in `[0, 1]`, `wind_velocity` m/s, `altitude_km` in `[0.3, 12.0]`)."""
        if (
            not isfinite(coverage)
            or not isfinite(altitude_km)
            or not isfinite(wind_velocity.x)
            or not isfinite(wind_velocity.y)
            or not isfinite(wind_velocity.z)
        ):
            return False
        var safe_cov = max(Float32(0.0), min(Float32(1.0), coverage))
        var safe_alt = max(Float32(0.3), min(Float32(12.0), altitude_km))
        var rend_opt = self.app.resources.get_ptr_mut[ScalableRenderer]()
        if not rend_opt:
            return False
        ref st = self._state()
        st.clouds_explicitly_set = True
        st.cloud_coverage = safe_cov
        st.cloud_wind_velocity = wind_velocity
        st.cloud_altitude_km = safe_alt
        ref ren = rend_opt.value()[unsafe_offset=0]
        ren.cloud_wind_offset = st.cloud_wind_offset
        return ren.set_clouds(safe_cov, wind_velocity, safe_alt)

    def set_path_tracer(
        mut self,
        enabled: Bool,
        samples_per_pixel: Int = 16,
        max_bounces: Int = 4,
        aperture_fstop: Float32 = 2.8,
        focus_distance_m: Float32 = 10.0,
        shutter_seconds: Float32 = 0.02,
    ) -> Bool:
        """Configures the offline multi-bounce Monte Carlo path tracer with thin-lens DOF & shutter."""
        if (
            not isfinite(aperture_fstop)
            or not isfinite(focus_distance_m)
            or not isfinite(shutter_seconds)
        ):
            return False
        var rend_opt = self.app.resources.get_ptr_mut[ScalableRenderer]()
        if not rend_opt:
            return False
        ref ren = rend_opt.value()[unsafe_offset=0]
        return ren.set_path_tracer(
            enabled,
            samples_per_pixel,
            max_bounces,
            aperture_fstop,
            focus_distance_m,
            shutter_seconds,
        )

    def set_environment_intensity(mut self, intensity: Float32):
        if not isfinite(intensity):
            return
        var safe_int = max(Float32(0.0), intensity)
        var env = self.app.world.get_ptr_mut[EnvironmentComponent](self._state().env_entity)
        if env:
            env.value()[].ibl_intensity = safe_int
        var rw_opt = self.app.resources.get_ptr_mut[RenderWorld]()
        if rw_opt:
            rw_opt.value()[unsafe_offset=0].ibl_intensity = safe_int
        var rend_opt = self.app.resources.get_ptr_mut[ScalableRenderer]()
        if rend_opt:
            ref ren = rend_opt.value()[unsafe_offset=0]
            if ren.hdri_active:
                ren.hdri_intensity = safe_int
            if ren.uses_vulkan():
                ren.gpu_slot[0].ibl_intensity = safe_int
        ref st = self._state()
        if st.hdri_active:
            st.hdri_intensity = safe_int

    def set_exposure(mut self, exposure: Float32):
        if not isfinite(exposure):
            return
        var value = max(Float32(0.05), min(Float32(16), exposure))
        self._state().cam_exposure = value
        var env = self.app.world.get_ptr_mut[EnvironmentComponent](self._state().env_entity)
        if env:
            env.value()[].exposure = value
        self._sync_camera_now()

    def set_bloom(mut self, intensity: Float32, threshold: Float32 = 1.0) -> Bool:
        var renderer = self.app.resources.get_ptr_mut[ScalableRenderer]()
        if not renderer:
            return False
        return renderer.value()[].set_bloom(intensity, threshold)

    def tweaks(mut self) -> ref [self] TweakPanel:
        return Pointer[TweakPanel, origin_of(self)](
            unsafe_from_address=Int(self.app.resources.get_ptr_mut[TweakPanel]().value())
        )[]

    def tweak_number(
        mut self,
        name: String,
        default: Float32,
        min_value: Float32,
        max_value: Float32,
        step: Float32 = 0,
    ) -> Int:
        var tw = self.app.resources.get_ptr_mut[TweakPanel]()
        return tw.value()[unsafe_offset=0].number(name, default, min_value, max_value, step) if tw else -1

    def tweak_int(mut self, name: String, default: Int, min_value: Int, max_value: Int) -> Int:
        var tw = self.app.resources.get_ptr_mut[TweakPanel]()
        return tw.value()[unsafe_offset=0].integer(name, default, min_value, max_value) if tw else -1

    def tweak_toggle(mut self, name: String, default: Bool = False) -> Int:
        var tw = self.app.resources.get_ptr_mut[TweakPanel]()
        return tw.value()[unsafe_offset=0].toggle(name, default) if tw else -1

    def tweak_choice(mut self, name: String, var options: List[String], default: Int = 0) -> Int:
        var tw = self.app.resources.get_ptr_mut[TweakPanel]()
        return tw.value()[unsafe_offset=0].choice(name, options^, default) if tw else -1

    def tweak_action(mut self, name: String) -> Int:
        var tw = self.app.resources.get_ptr_mut[TweakPanel]()
        return tw.value()[unsafe_offset=0].action(name) if tw else -1

    def tweak_color(mut self, name: String, default_rgb: Vec3) -> Int:
        var tw = self.app.resources.get_ptr_mut[TweakPanel]()
        return tw.value()[unsafe_offset=0].color(name, default_rgb) if tw else -1

    def tweak_vec3(
        mut self,
        name: String,
        default_v3: Vec3,
        min_v: Float32 = -10.0,
        max_v: Float32 = 10.0,
        step: Float32 = 0.0,
    ) -> Int:
        var tw = self.app.resources.get_ptr_mut[TweakPanel]()
        return tw.value()[unsafe_offset=0].vec3(name, default_v3, min_v, max_v, step) if tw else -1

    def tweak_get(self, name: String) -> Float32:
        var tw = self.app.resources.get_ptr[TweakPanel]()
        return tw.value()[unsafe_offset=0].get(name) if tw else Float32(0.0)

    def tweak_get_int(self, name: String) -> Int:
        var tw = self.app.resources.get_ptr[TweakPanel]()
        return tw.value()[unsafe_offset=0].get_int(name) if tw else 0

    def tweak_get_color(self, name: String) -> Vec3:
        var tw = self.app.resources.get_ptr[TweakPanel]()
        return tw.value()[unsafe_offset=0].get_color(name) if tw else Vec3()

    def tweak_set_color(mut self, name: String, rgb: Vec3) -> Bool:
        var tw = self.app.resources.get_ptr_mut[TweakPanel]()
        return tw.value()[unsafe_offset=0].set_color(name, rgb) if tw else False

    def tweak_get_vec3(self, name: String) -> Vec3:
        var tw = self.app.resources.get_ptr[TweakPanel]()
        return tw.value()[unsafe_offset=0].get_vec3(name) if tw else Vec3()

    def tweak_set_vec3(mut self, name: String, v: Vec3) -> Bool:
        var tw = self.app.resources.get_ptr_mut[TweakPanel]()
        return tw.value()[unsafe_offset=0].set_vec3(name, v) if tw else False

    def tweak_changed(mut self, name: String) -> Bool:
        var tw = self.app.resources.get_ptr_mut[TweakPanel]()
        return tw.value()[unsafe_offset=0].changed(name) if tw else False

    def tweak_on(self, name: String) -> Bool:
        var tw = self.app.resources.get_ptr[TweakPanel]()
        return tw.value()[unsafe_offset=0].on(name) if tw else False

    def tweak_option(self, name: String) -> String:
        var tw = self.app.resources.get_ptr[TweakPanel]()
        return tw.value()[unsafe_offset=0].option(name) if tw else String()

    def tweak_fired(mut self, name: String) -> Bool:
        var tw = self.app.resources.get_ptr_mut[TweakPanel]()
        return tw.value()[unsafe_offset=0].fired(name) if tw else False

    def tweak_press(mut self, name: String):
        var tw = self.app.resources.get_ptr_mut[TweakPanel]()
        if tw:
            tw.value()[unsafe_offset=0].press(name)

    def tweak_set(mut self, name: String, value: Float32) -> Bool:
        var tw = self.app.resources.get_ptr_mut[TweakPanel]()
        return tw.value()[unsafe_offset=0].set(name, value) if tw else False

    def tweak_load(mut self) -> Int:
        var tw = self.app.resources.get_ptr_mut[TweakPanel]()
        return tw.value()[unsafe_offset=0].load() if tw else 0

    def tweak_save(mut self) -> Bool:
        var tw = self.app.resources.get_ptr_mut[TweakPanel]()
        return tw.value()[unsafe_offset=0].save() if tw else False

    def export_web_tweaks_json(self) -> String:
        """Exports all registered `TweakPanel` controls (sliders, toggles, choices, colors, vec3s) as declarative JSON."""
        var tw_opt = self.app.resources.get_ptr[TweakPanel]()
        if not tw_opt:
            return String('{"version": 1, "controls": []}')
        return export_web_tweaks_json_impl(tw_opt.value()[unsafe_offset=0])

    def _build_art_env_json(self) -> String:
        """Formats a `StudioArtEnvState`-compatible JSON object without importing `flint.studio`."""
        var st_opt = self.app.resources.get_ptr[StageStateResource]()
        var mood_name = st_opt.value()[unsafe_offset=0].active_mood if st_opt else String("golden_hour")
        var env_e = st_opt.value()[unsafe_offset=0].env_entity if st_opt else NULL_ENTITY
        var hdri_active = st_opt.value()[unsafe_offset=0].hdri_active if st_opt else False
        var hdri_show_bg = st_opt.value()[unsafe_offset=0].hdri_show_background if st_opt else True
        var rend_opt = self.app.resources.get_ptr[ScalableRenderer]()
        return build_art_env_json_impl(
            mood_name, env_e, hdri_active, hdri_show_bg, self.app.world, rend_opt
        )

    def export_flscn(mut self, path: String) raises -> Bool:
        """Serializes this `Stage3D` ECS world, entity names, mood/atmosphere (`art_env`), and camera (`art_camera`) into a Studio-loadable `.flscn` file."""
        if path.byte_length() == 0:
            return False
        self._sync_camera_now()
        var st_opt = self.app.resources.get_ptr[StageStateResource]()
        if not st_opt:
            return False
        return export_flscn_impl(
            self.app.config.title,
            path,
            self.app.world,
            st_opt.value()[unsafe_offset=0].objects,
            self.camera_view(),
            self._build_art_env_json(),
        )
    def on_frame(mut self, cb: StageFrameFn):
        """Registers a per-frame callback `def(mut stage: Stage3D, dt: Float32)` invoked during `run()` / `step()`."""
        self._frame_cb = cb
        self._has_frame_cb = True

    def step_callback(mut self, cb: StageFrameFn):
        self.on_frame(cb)

    def _advance_cloud_wind(mut self, step_dt: Float32):
        if not isfinite(step_dt) or step_dt <= Float32(0.0):
            return
        var st_opt = self.app.resources.get_ptr_mut[StageStateResource]()
        if not st_opt:
            return
        ref st = st_opt.value()[unsafe_offset=0]
        var wv = st.cloud_wind_velocity
        if wv.x != Float32(0.0) or wv.y != Float32(0.0) or wv.z != Float32(0.0):
            st.cloud_wind_offset = st.cloud_wind_offset + wv * step_dt
            var rend_opt = self.app.resources.get_ptr_mut[ScalableRenderer]()
            if rend_opt:
                ref ren = rend_opt.value()[unsafe_offset=0]
                ren.cloud_wind_offset = st.cloud_wind_offset
                if ren.uses_vulkan():
                    ren.gpu_slot[0].cloud_wind_offset = st.cloud_wind_offset

    def _sync_time_to_renderer(mut self):
        self.time_sec = sync_stage_time_to_renderer(self.app.resources, self.time_sec, self.dt)

    def step(mut self, dt: Float32 = -1.0) -> Bool:
        """Advances the stage by one frame. Returns `False` when the window has been closed."""
        var st_opt = self.app.resources.get_ptr_mut[StageStateResource]()
        if not st_opt:
            return False
        if not self.app.started:
            if not st_opt.value()[unsafe_offset=0].camera_explicitly_set:
                self.frame_all()
            self.app.startup()
            self._last_time_s = get_time()

        var eff_headless = st_opt.value()[unsafe_offset=0].effective_headless
        if not eff_headless:
            var win_opt = self.app.resources.get_ptr[WindowStateResource]()
            if not win_opt or not win_opt.value()[unsafe_offset=0].is_open():
                return False

        var step_dt = dt
        if step_dt < Float32(0.0) or not isfinite(step_dt):
            var now = get_time()
            step_dt = Float32(min(0.05, max(0.001, now - self._last_time_s)))
            self._last_time_s = now
        elif step_dt > Float32(10.0):
            step_dt = Float32(10.0)

        var next_time_64 = Float64(_finite_f32(self.time_sec, Float32(0.0))) + Float64(step_dt)
        if not isfinite(next_time_64) or next_time_64 > 1.0e12:
            next_time_64 = 1.0e12
        self.dt = step_dt
        self.time_sec = Float32(next_time_64)
        st_opt.value()[unsafe_offset=0].dt = step_dt
        st_opt.value()[unsafe_offset=0].time_sec = self.time_sec

        if self._has_frame_cb:
            st_opt.value()[].frame_context = Int(Pointer(to=self))
            st_opt.value()[].frame_dispatch = _stage_frame_dispatch

        self._advance_cloud_wind(step_dt)
        self._sync_time_to_renderer()
        self.app.step_one_frame(step_dt)
        st_opt.value()[].frame_context = 0
        st_opt.value()[unsafe_offset=0].frame_count += 1

        if not eff_headless:
            var win_opt = self.app.resources.get_ptr[WindowStateResource]()
            if not win_opt or not win_opt.value()[unsafe_offset=0].is_open():
                return False
        return True

    def capture_shot(mut self, out_path: String) -> Bool:
        """Renders and writes a PNG screenshot to `out_path` (`5` TSR subframes on Vulkan, `1` on Tier 0)."""
        return self._capture_at(out_path, 1.0 / 60.0, -1.0)

    def capture_pixels(mut self, dt: Float32 = 1.0 / 60.0) -> Tuple[Bool, List[UInt32], Int, Int]:
        """Renders 5 TSR subframes on Vulkan (or 1 on Tier 0) and returns `(ok, argb_pixels, width, height)`."""
        var st_opt = self.app.resources.get_ptr_mut[StageStateResource]()
        if not st_opt:
            return (False, List[UInt32](), 0, 0)
        ref st = st_opt.value()[unsafe_offset=0]
        if not st.camera_explicitly_set:
            self.frame_all()
        if not self.app.started:
            self.app.startup()
        var step_pair = resolve_capture_step_time(self.time_sec, dt, -1.0)
        var step_dt = step_pair[0]
        self.dt = step_dt
        self.time_sec = step_pair[1]
        st.dt = step_dt
        st.time_sec = step_pair[1]
        if self._has_frame_cb:
            st.frame_context = Int(Pointer(to=self))
            st.frame_dispatch = _stage_frame_dispatch
        var cap_ctx = self.app.resources.get_ptr_mut[StageCaptureContextResource]()
        if cap_ctx:
            cap_ctx.value()[unsafe_offset=0].stage_ctx = Int(Pointer(to=self))
            cap_ctx.value()[unsafe_offset=0].prepare_substep = _stage_prepare_shutter_substep
        self._advance_cloud_wind(step_dt)
        self._sync_time_to_renderer()
        var cap = execute_capture_subframes_pixels(self.app, step_dt)
        if cap_ctx:
            cap_ctx.value()[unsafe_offset=0].stage_ctx = 0
        self.dt = step_dt
        st.dt = step_dt
        st.frame_context = 0
        st.frame_count += 1
        return cap^

    def capture_turntable_gif(
        mut self,
        gif_path: String,
        cfg: TurntableConfig = TurntableConfig.default(),
        out_dir: String = "",
    ) -> Bool:
        """Captures a deterministic multi-angle TSR orbit burst and writes a pure-Mojo animated GIF89a."""
        var st_opt = self.app.resources.get_ptr_mut[StageStateResource]()
        if not st_opt:
            return False
        if not st_opt.value()[unsafe_offset=0].camera_explicitly_set:
            self.frame_all()
        if not self.app.started:
            self.app.startup()
        if self._has_frame_cb:
            st_opt.value()[unsafe_offset=0].frame_context = Int(Pointer(to=self))
            st_opt.value()[unsafe_offset=0].frame_dispatch = _stage_frame_dispatch
        self._sync_time_to_renderer()
        var res = capture_turntable_frames(self.app, cfg, out_dir=out_dir, gif_path=gif_path)
        st_opt.value()[unsafe_offset=0].frame_context = 0
        return res[0]

    def capture_ab_comparison(
        mut self,
        out_path: String,
        pixels_a: List[UInt32],
        pixels_b: List[UInt32],
        split_ratio: Float32 = 0.5,
        divider_width: Int = 2,
    ) -> Bool:
        """Writes a side-by-side A/B split-wipe comparison PNG (`left=A`, `right=B`)."""
        return write_ab_comparison_png(
            out_path,
            pixels_a,
            pixels_b,
            self.width(),
            self.height(),
            split_ratio=split_ratio,
            divider_width=divider_width,
        )

    def _capture_at(mut self, out_path: String, dt: Float32, sample_time: Float32) -> Bool:
        """Advance once by dt. A nonnegative timeline sample overrides the accumulated stage time."""
        var st_opt = self.app.resources.get_ptr_mut[StageStateResource]()
        if not st_opt:
            return False
        ref st = st_opt.value()[unsafe_offset=0]
        if not st.camera_explicitly_set:
            self.frame_all()
        if not self.app.started:
            self.app.startup()

        var step_pair = resolve_capture_step_time(self.time_sec, dt, sample_time)
        var step_dt = step_pair[0]
        self.dt = step_dt
        self.time_sec = step_pair[1]
        st.dt = step_dt
        st.time_sec = self.time_sec

        if self._has_frame_cb:
            st.frame_context = Int(Pointer(to=self))
            st.frame_dispatch = _stage_frame_dispatch

        var cap_ctx = self.app.resources.get_ptr_mut[StageCaptureContextResource]()
        if cap_ctx:
            cap_ctx.value()[unsafe_offset=0].stage_ctx = Int(Pointer(to=self))
            cap_ctx.value()[unsafe_offset=0].prepare_substep = _stage_prepare_shutter_substep
        self._advance_cloud_wind(step_dt)
        self._sync_time_to_renderer()
        var ok = execute_capture_subframes(self.app, step_dt, out_path)
        if cap_ctx:
            cap_ctx.value()[unsafe_offset=0].stage_ctx = 0
        self.dt = step_dt
        st.dt = step_dt
        st.frame_context = 0
        st.frame_count += 1
        st.shot_written = ok
        return ok

    def run(mut self, max_frames: Int = 0):
        """Runs `--shots`/`--headless-smoke` capture, bounded headless steps, or the interactive window loop."""
        var st_opt = self.app.resources.get_ptr_mut[StageStateResource]()
        if not st_opt:
            return
        var shots_mode = st_opt.value()[unsafe_offset=0].shots_mode
        var headless_smoke = st_opt.value()[unsafe_offset=0].headless_smoke
        var eff_headless = st_opt.value()[unsafe_offset=0].effective_headless
        var shot_path = st_opt.value()[unsafe_offset=0].shot_out_path

        if shots_mode or headless_smoke:
            _ = self.capture_shot(shot_path)
            self.app.shutdown()
            return

        if eff_headless:
            var n = max(1, max_frames)
            for _ in range(n):
                if not self.step(Float32(1.0 / 60.0)):
                    break
            self.app.shutdown()
            return

        if not st_opt.value()[unsafe_offset=0].camera_explicitly_set:
            self.frame_all()
        if not self.app.started:
            self.app.startup()

        var win_opt = self.app.resources.get_ptr[WindowStateResource]()
        if not win_opt or not win_opt.value()[unsafe_offset=0].is_open():
            print("[Flint] No interactive window opened. Run with '--shots' for headless PNG output.")
            self.app.shutdown()
            return

        self._last_time_s = get_time()
        var f = 0
        while max_frames <= 0 or f < max_frames:
            if not self.step():
                break
            f += 1
        self.app.shutdown()
