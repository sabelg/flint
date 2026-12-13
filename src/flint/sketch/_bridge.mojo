"""POD C-ABI Bridge Types Shared Between `flint.sketch.guest` and `flint.sketch.host` (`flint.sketch._bridge`).

Kept free of heavy engine/renderer/ECS imports so guest `.so` sketches compile in ~1.6-2.1s.
"""
from std.sys import size_of
from flint.core.math import Mat4
from flint.app.hot_reload import (
    FLINT_PLUGIN_API_V2_MAGIC,
    FLINT_PLUGIN_API_VERSION,
    FlintPluginApiV2,
)
from flint.render.aaa_glass import AaaGlassParams
from flint.render.aaa_npr_cel import AaaCelParams
from flint.render.material_graph import MaterialAsset

comptime SKETCH_HOST_BRIDGE_RES_ID: UInt64 = UInt64(0x534B4842_52494447)  # "SKHBRIDG"
comptime SKETCH_HOST_API_MAGIC: UInt32 = 0x534B4831  # "SKH1"
comptime SKETCH_HOST_API_VERSION: UInt32 = 6
comptime GUEST_3DGS_STRIDE_FLOATS: Int = 60


@fieldwise_init
struct GuestMeshSpan(Copyable, ImplicitlyCopyable, Movable):
    """POD view of a guest `NativeMesh` read synchronously by `SketchHostContext`."""

    var pos_ptr: Int
    var pos_count: Int
    var nrm_ptr: Int
    var nrm_count: Int
    var uv_ptr: Int
    var uv_count: Int
    var uv1_ptr: Int
    var uv1_count: Int
    var idx_ptr: Int
    var idx_count: Int
    var tan_ptr: Int
    var tan_count: Int
    var col_ptr: Int
    var col_count: Int
    var ao_ptr: Int
    var ao_count: Int
    var base_color: UInt32
    var roughness: Float32
    var metallic: Float32
    var double_sided: Int32
    var alpha_mode: Int32
    var alpha_cutoff: Float32
    var bounds_verts: Int
    var bounds_cx: Float32
    var bounds_cy: Float32
    var bounds_cz: Float32
    var bounds_r: Float32

    def __init__(out self):
        self.pos_ptr = 0
        self.pos_count = 0
        self.nrm_ptr = 0
        self.nrm_count = 0
        self.uv_ptr = 0
        self.uv_count = 0
        self.uv1_ptr = 0
        self.uv1_count = 0
        self.idx_ptr = 0
        self.idx_count = 0
        self.tan_ptr = 0
        self.tan_count = 0
        self.col_ptr = 0
        self.col_count = 0
        self.ao_ptr = 0
        self.ao_count = 0
        self.base_color = UInt32(0xFFFFFFFF)
        self.roughness = Float32(0.5)
        self.metallic = Float32(0.0)
        self.double_sided = Int32(0)
        self.alpha_mode = Int32(0)
        self.alpha_cutoff = Float32(0.5)
        self.bounds_verts = 0
        self.bounds_cx = Float32(0.0)
        self.bounds_cy = Float32(0.0)
        self.bounds_cz = Float32(0.0)
        self.bounds_r = Float32(0.0)


@fieldwise_init
struct GuestMaterialDesc(Copyable, ImplicitlyCopyable, Movable):
    """POD view of a guest `StageMaterial` read synchronously by `SketchHostContext`."""

    var kind: Int
    var asset_ptr: Int
    var glass_ptr: Int
    var cel_ptr: Int
    var mat_id: Int
    var mat_stage_uid: UInt64
    var shader_name_ptr: Int
    var shader_name_len: Int
    var shader_id: Int
    var shader_spv_ptr: Int
    var shader_spv_len: Int
    var shader_spv_rt_ptr: Int
    var shader_spv_rt_len: Int
    var shader_glsl_ptr: Int
    var shader_glsl_len: Int
    var shader_wgsl_ptr: Int
    var shader_wgsl_len: Int
    var shader_params_ptr: Int
    var alb_px_ptr: Int
    var alb_w: Int
    var alb_h: Int
    var nrm_px_ptr: Int
    var nrm_w: Int
    var nrm_h: Int
    var orm_px_ptr: Int
    var orm_w: Int
    var orm_h: Int
    var emi_px_ptr: Int
    var emi_w: Int
    var emi_h: Int

    def __init__(out self):
        self.kind = 0
        self.asset_ptr = 0
        self.glass_ptr = 0
        self.cel_ptr = 0
        self.mat_id = -1
        self.mat_stage_uid = 0
        self.shader_name_ptr = 0
        self.shader_name_len = 0
        self.shader_id = -1
        self.shader_spv_ptr = 0
        self.shader_spv_len = 0
        self.shader_spv_rt_ptr = 0
        self.shader_spv_rt_len = 0
        self.shader_glsl_ptr = 0
        self.shader_glsl_len = 0
        self.shader_wgsl_ptr = 0
        self.shader_wgsl_len = 0
        self.shader_params_ptr = 0
        self.alb_px_ptr = 0
        self.alb_w = 0
        self.alb_h = 0
        self.nrm_px_ptr = 0
        self.nrm_w = 0
        self.nrm_h = 0
        self.orm_px_ptr = 0
        self.orm_w = 0
        self.orm_h = 0
        self.emi_px_ptr = 0
        self.emi_w = 0
        self.emi_h = 0


@fieldwise_init
struct GuestImageEffectDesc(Copyable, ImplicitlyCopyable, Movable):
    """POD view of a guest `ImageEffectFn` compiled payload read synchronously by `SketchHostContext`."""

    var name_ptr: Int
    var name_len: Int
    var spv_ptr: Int
    var spv_len: Int
    var wgsl_ptr: Int
    var wgsl_len: Int
    var glsl_ptr: Int
    var glsl_len: Int
    var params_ptr: Int


@fieldwise_init
struct GuestDroneKeyframe(Copyable, ImplicitlyCopyable, Movable):
    """POD view of a guest `DroneKeyframe` for `set_camera_spline`."""

    var time_sec: Float32
    var px: Float32
    var py: Float32
    var pz: Float32
    var lx: Float32
    var ly: Float32
    var lz: Float32
    var roll_deg: Float32
    var fov_deg: Float32


comptime SketchBeginStageFn = def(
    Int,
    Pointer[UInt8, ImmutAnyOrigin],
    Int,
    Int,
    Int,
    Pointer[UInt8, ImmutAnyOrigin],
    Int,
    Int32,
    Int32,
) thin abi("C") -> Int32
comptime SketchFinishRunFn = def(Int) thin abi("C") -> None
comptime SketchCaptureShotFn = def(Int, Pointer[UInt8, ImmutAnyOrigin], Int) thin abi("C") -> Int32
comptime SketchSetMoodFn = def(Int, Pointer[UInt8, ImmutAnyOrigin], Int) thin abi("C") -> None
comptime SketchGetMoodFn = def(Int, Pointer[UInt8, MutAnyOrigin], Int) thin abi("C") -> Int
comptime SketchGetIntFn = def(Int) thin abi("C") -> Int
comptime SketchGetI32Fn = def(Int) thin abi("C") -> Int32
comptime SketchGetU32Fn = def(Int) thin abi("C") -> UInt32
comptime SketchGetU64Fn = def(Int) thin abi("C") -> UInt64
comptime SketchGetF32Fn = def(Int) thin abi("C") -> Float32

comptime SketchGroupFn = def(
    Int,
    Pointer[UInt8, ImmutAnyOrigin],
    Int,
    Float32,
    Float32,
    Float32,
    Float32,
    Float32,
    Float32,
    Float32,
    Float32,
    Float32,
    Int,
) thin abi("C") -> Int
comptime SketchAddFn = def(
    Int,
    Pointer[GuestMeshSpan, MutAnyOrigin],
    Pointer[GuestMaterialDesc, MutAnyOrigin],
    Float32,
    Float32,
    Float32,
    Float32,
    Float32,
    Float32,
    Float32,
    Float32,
    Float32,
    Int,
    Int32,
) thin abi("C") -> Int
comptime SketchUpdateGeometryFn = def(Int, Int, Pointer[GuestMeshSpan, MutAnyOrigin]) thin abi("C") -> Int32
comptime SketchScatterFn = def(
    Int,
    Pointer[GuestMeshSpan, MutAnyOrigin],
    Pointer[GuestMaterialDesc, MutAnyOrigin],
    Pointer[GuestMeshSpan, MutAnyOrigin],
    Int,
    Float32,
    Int,
    Float32,
    Float32,
    Float32,
    Float32,
    Float32,
    Int32,
    Int,
    Int32,
    Pointer[Int, MutAnyOrigin],
    Int,
) thin abi("C") -> Int
comptime SketchSetVec3Fn = def(Int, Int, Float32, Float32, Float32) thin abi("C") -> None
comptime SketchEntityOfFn = def(Int, Int) thin abi("C") -> UInt64
comptime SketchRegisterMatFn = def(Int, Pointer[GuestMaterialDesc, MutAnyOrigin]) thin abi("C") -> Int
comptime SketchHotswapShaderFn = def(
    Int,
    Pointer[UInt8, ImmutAnyOrigin],
    Int,
    Int,
    Pointer[UInt32, ImmutAnyOrigin],
    Int,
    Pointer[UInt32, ImmutAnyOrigin],
    Int,
) thin abi("C") -> Int32
comptime SketchUploadTexFn = def(
    Int, Pointer[UInt32, ImmutAnyOrigin], Int, Int, Int, Int, Int32, Int32
) thin abi("C") -> Int

comptime SketchSunFn = def(Int, Float32, Float32, Float32, Float32, Float32, Float32) thin abi("C") -> None
comptime SketchSunDirFn = def(Int, Float32, Float32) thin abi("C") -> None
comptime SketchPointLightFn = def(Int, Float32, Float32, Float32, Float32, Float32, Float32, Float32, Float32) thin abi("C") -> Int
comptime SketchSpotLightFn = def(
    Int, Float32, Float32, Float32, Float32, Float32, Float32, Float32, Float32, Float32, Float32, Float32, Float32, Float32
) thin abi("C") -> Int
comptime SketchWaterPlaneFn = def(
    Int, Float32, Float32, Float32, Float32, Float32, Float32, Float32, Float32, Float32, Float32
) thin abi("C") -> None
comptime SketchParticlesFn = def(
    Int, Pointer[UInt8, ImmutAnyOrigin], Int, Float32, Float32, Float32, Float32, Float32
) thin abi("C") -> Int
comptime SketchFrameAllFn = def(Int, Float32) thin abi("C") -> None
comptime SketchSetCameraFn = def(Int, Float32, Float32, Float32, Float32, Float32, Float32, Float32) thin abi("C") -> None
comptime SketchGetVec3OutFn = def(Int, Pointer[Float32, MutAnyOrigin]) thin abi("C") -> None

comptime SketchTweakNumberFn = def(
    Int, Pointer[UInt8, ImmutAnyOrigin], Int, Float32, Float32, Float32, Float32
) thin abi("C") -> Int
comptime SketchTweakIntFn = def(Int, Pointer[UInt8, ImmutAnyOrigin], Int, Int, Int, Int) thin abi("C") -> Int
comptime SketchTweakToggleFn = def(Int, Pointer[UInt8, ImmutAnyOrigin], Int, Int32) thin abi("C") -> Int
comptime SketchTweakChoiceFn = def(
    Int, Pointer[UInt8, ImmutAnyOrigin], Int, Pointer[UInt8, ImmutAnyOrigin], Int, Int
) thin abi("C") -> Int
comptime SketchTweakStrIntFn = def(Int, Pointer[UInt8, ImmutAnyOrigin], Int) thin abi("C") -> Int
comptime SketchTweakStrF32Fn = def(Int, Pointer[UInt8, ImmutAnyOrigin], Int) thin abi("C") -> Float32
comptime SketchTweakStrI32Fn = def(Int, Pointer[UInt8, ImmutAnyOrigin], Int) thin abi("C") -> Int32
comptime SketchTweakOptionFn = def(
    Int, Pointer[UInt8, ImmutAnyOrigin], Int, Pointer[UInt8, MutAnyOrigin], Int
) thin abi("C") -> Int
comptime SketchTweakPressFn = def(Int, Pointer[UInt8, ImmutAnyOrigin], Int) thin abi("C") -> None
comptime SketchTweakSetFn = def(Int, Pointer[UInt8, ImmutAnyOrigin], Int, Float32) thin abi("C") -> Int32


from flint.core.math import Vec3
from flint.sketch._objects_bridge import SketchObjectsBridge, StageHit


# BEGIN GENERATED SKETCH BRIDGE V6 (tools/gen_sketch_bridge.py)
@fieldwise_init
struct GuestStreamingStats(Copyable, ImplicitlyCopyable, Movable):
    """POD mirror of `StageStreamingStats` returned across `SketchHostBridgeV6Ext`."""

    var tileset_count: Int
    var virtual_mesh_count: Int
    var resident_tile_count: Int
    var resident_cluster_count: Int
    var total_tile_loads: Int
    var total_tile_evictions: Int
    var total_cluster_loads: Int
    var total_cluster_evictions: Int
    var bytes_resident: Int
    var active_draw_meshes: Int
    var last_cut_frame: Int

    def __init__(out self):
        self.tileset_count = 0
        self.virtual_mesh_count = 0
        self.resident_tile_count = 0
        self.resident_cluster_count = 0
        self.total_tile_loads = 0
        self.total_tile_evictions = 0
        self.total_cluster_loads = 0
        self.total_cluster_evictions = 0
        self.bytes_resident = 0
        self.active_draw_meshes = 0
        self.last_cut_frame = 0


@fieldwise_init
struct GuestStylizedLookdevDesc(Copyable, ImplicitlyCopyable, Movable):
    """POD mirror of `StylizedLookdevConfig` passed across `SketchHostBridgeV6Ext`."""

    var flags: UInt32
    var ink_color: Vec3
    var ink_thickness_px: Float32
    var ink_depth_thresh: Float32
    var ink_normal_thresh: Float32
    var ink_strength: Float32
    var ink_use_visbuffer_id: Int32
    var kuwahara_radius_px: Int
    var kuwahara_anisotropy: Float32
    var kuwahara_sharpness: Float32
    var kuwahara_strength: Float32
    var hatch_density: Float32
    var hatch_strength: Float32
    var halftone_dot_scale: Float32
    var halftone_strength: Float32
    var paper_tint: Vec3
    var lut_slot: Int
    var lut_intensity: Float32


@fieldwise_init
struct GuestTurntableConfig(Copyable, ImplicitlyCopyable, Movable):
    """POD mirror of `TurntableConfig` for lightweight guest `.so` sketches."""

    var frame_count: Int
    var fps: Int
    var target: Vec3
    var radius: Float32
    var elevation_rad: Float32
    var start_yaw_rad: Float32
    var sweep_rad: Float32
    var fov_deg: Float32
    var near_z: Float32
    var far_z: Float32
    var exposure: Float32
    var step_dt: Float32

    @staticmethod
    def default(
        frame_count: Int = 24,
        fps: Int = 12,
        target: Vec3 = Vec3(0.0, 0.0, 0.0),
        radius: Float32 = 4.0,
        elevation_rad: Float32 = 0.35,
    ) -> GuestTurntableConfig:
        var safe_frames = frame_count if frame_count >= 1 else 1
        var safe_fps = fps if fps >= 1 else 1
        if safe_fps > 60:
            safe_fps = 60
        return GuestTurntableConfig(
            frame_count=safe_frames,
            fps=safe_fps,
            target=target,
            radius=radius if radius >= Float32(0.1) else Float32(0.1),
            elevation_rad=elevation_rad,
            start_yaw_rad=Float32(0.0),
            sweep_rad=Float32(6.283185307179586),
            fov_deg=Float32(45.0),
            near_z=Float32(0.05),
            far_z=Float32(500.0),
            exposure=Float32(1.0),
            step_dt=Float32(1.0) / Float32(safe_fps),
        )


@fieldwise_init
struct SketchHostBridgeV6Ext(Copyable, ImplicitlyCopyable, Movable):
    """Auto-generated v6/v7 C-ABI vtable extension closing Stage3D <-> guest parity gaps."""

    var set_hdri: def(Int, Pointer[UInt8, ImmutAnyOrigin], Int, Float32, Float32, Int32) thin abi("C") -> Int32
    var set_clouds: def(Int, Float32, Vec3, Float32) thin abi("C") -> Int32
    var set_path_tracer: def(Int, Int32, Int, Int, Float32, Float32, Float32) thin abi("C") -> Int32
    var add_3dtiles_tileset: def(Int, Pointer[UInt8, ImmutAnyOrigin], Int, Float32, Int) thin abi("C") -> Int
    var add_virtual_mesh: def(Int, Pointer[UInt8, ImmutAnyOrigin], Int, Int, Float32) thin abi("C") -> Int
    var streaming_stats: def(Int, Pointer[GuestStreamingStats, MutAnyOrigin]) thin abi("C") -> None
    var streaming_loaded_mesh_ids: def(Int, Pointer[Int, MutAnyOrigin], Int) thin abi("C") -> Int
    var resident_cluster_ids: def(Int, Int, Pointer[Int, MutAnyOrigin], Int) thin abi("C") -> Int
    var resident_tile_uris: def(Int, Int, Pointer[UInt8, MutAnyOrigin], Int) thin abi("C") -> Int
    var clear: def(Int) thin abi("C") -> None
    var set_cdl_grade: def(Int, Vec3, Vec3, Vec3, Int32) thin abi("C") -> None
    var set_lut3d_preset: def(Int, Pointer[UInt8, ImmutAnyOrigin], Int, Float32) thin abi("C") -> Int
    var clear_lut3d: def(Int) thin abi("C") -> None
    var export_flscn: def(Int, Pointer[UInt8, ImmutAnyOrigin], Int) thin abi("C") -> Int32
    var export_web_tweaks_json: def(Int, Pointer[UInt8, MutAnyOrigin], Int) thin abi("C") -> Int
    var enable_audio: def(Int, Int32, Int, Int) thin abi("C") -> Int32
    var play_cycles: def(Int, Pointer[UInt8, ImmutAnyOrigin], Int, Float32, Int) thin abi("C") -> Int
    var set_room_convolution: def(Int, Float32, Float32, Float32) thin abi("C") -> Int32
    var hotswap_surface_shader_spirv: def(
        Int,
        Pointer[UInt8, ImmutAnyOrigin],
        Int,
        Int,
        Pointer[UInt32, ImmutAnyOrigin],
        Int,
        Pointer[UInt32, ImmutAnyOrigin],
        Int,
    ) thin abi("C") -> Int32
    var set_surface_shader_params_by_id: def(Int, Int, Pointer[Float32, ImmutAnyOrigin]) thin abi("C") -> Int32
    var clear_foliage_field: def(Int) thin abi("C") -> None
    var add_splat_mesh: def(
        Int,
        Pointer[GuestMeshSpan, MutAnyOrigin],
        Pointer[UInt32, ImmutAnyOrigin],
        Int,
        Pointer[GuestMaterialDesc, MutAnyOrigin],
        Vec3,
        Vec3,
        Vec3,
        Int,
        Int32,
        Pointer[UInt8, ImmutAnyOrigin],
        Int,
    ) thin abi("C") -> Int
    var set_stylized_lookdev: def(
        Int,
        Pointer[GuestStylizedLookdevDesc, ImmutAnyOrigin],
        Pointer[UInt8, ImmutAnyOrigin],
        Int,
    ) thin abi("C") -> None
    var capture_turntable_gif: def(
        Int,
        Pointer[UInt8, ImmutAnyOrigin],
        Int,
        Pointer[GuestTurntableConfig, ImmutAnyOrigin],
        Pointer[UInt8, ImmutAnyOrigin],
        Int,
    ) thin abi("C") -> Int32
    var add_tearable_cloth: def(
        Int,
        Pointer[UInt8, ImmutAnyOrigin],
        Int,
        Pointer[GuestMaterialDesc, MutAnyOrigin],
        Int,
        Int32,
        Pointer[UInt8, ImmutAnyOrigin],
        Int,
    ) thin abi("C") -> Int
    var update_tearable_cloth: def(
        Int,
        Int,
        Pointer[UInt8, ImmutAnyOrigin],
        Int,
    ) thin abi("C") -> Int32
    var add_tearable_rope: def(
        Int,
        Pointer[UInt8, ImmutAnyOrigin],
        Int,
        Pointer[GuestMaterialDesc, MutAnyOrigin],
        Int,
        Int,
        Int32,
        Pointer[UInt8, ImmutAnyOrigin],
        Int,
    ) thin abi("C") -> Int
    var update_tearable_rope: def(
        Int,
        Int,
        Pointer[UInt8, ImmutAnyOrigin],
        Int,
        Int,
    ) thin abi("C") -> Int32
    var add_xpbd_cloth: def(
        Int,
        Pointer[Vec3, ImmutAnyOrigin],
        Int,
        Pointer[Int, ImmutAnyOrigin],
        Pointer[Int, ImmutAnyOrigin],
        Int,
        Int,
        Int,
        Pointer[GuestMaterialDesc, MutAnyOrigin],
        Int,
        Int32,
        Pointer[UInt8, ImmutAnyOrigin],
        Int,
    ) thin abi("C") -> Int
    var update_xpbd_cloth: def(
        Int,
        Int,
        Pointer[Vec3, ImmutAnyOrigin],
        Int,
        Pointer[Int, ImmutAnyOrigin],
        Pointer[Int, ImmutAnyOrigin],
        Int,
        Int,
        Int,
    ) thin abi("C") -> Int32
    var add_xpbd_rope: def(
        Int,
        Pointer[Vec3, ImmutAnyOrigin],
        Int,
        Float32,
        Pointer[GuestMaterialDesc, MutAnyOrigin],
        Int,
        Int,
        Int32,
        Pointer[UInt8, ImmutAnyOrigin],
        Int,
    ) thin abi("C") -> Int
    var update_xpbd_rope: def(
        Int,
        Int,
        Pointer[Vec3, ImmutAnyOrigin],
        Int,
        Float32,
        Int,
    ) thin abi("C") -> Int32
    var submit_impostor_visbuffer: def(
        Int,
        Pointer[Mat4, ImmutAnyOrigin],
        Int,
        Float32,
        Int,
        Pointer[UInt32, ImmutAnyOrigin],
        Int,
        Pointer[UInt32, ImmutAnyOrigin],
        Int,
        Pointer[UInt32, ImmutAnyOrigin],
        Int,
        Int,
        Vec3,
        Int,
    ) thin abi("C") -> Int
# END GENERATED SKETCH BRIDGE V6


@always_inline
def _abi_mix64(h: UInt64, v: UInt64) -> UInt64:
    return (h ^ v) * UInt64(0x100000001B3)


@always_inline
def compute_sketch_abi_layout_hash() -> UInt64:
    """Computes a compile-time/runtime ABI layout fingerprint across all bridge and marshaled POD structs."""
    var h = UInt64(0xCBF29CE484222325)
    h = _abi_mix64(h, UInt64(SKETCH_HOST_API_MAGIC))
    h = _abi_mix64(h, UInt64(SKETCH_HOST_API_VERSION))
    h = _abi_mix64(h, UInt64(size_of[SketchHostBridge]()))
    h = _abi_mix64(h, UInt64(size_of[SketchHostBridgeV6Ext]()))
    h = _abi_mix64(h, UInt64(size_of[GuestStreamingStats]()))
    h = _abi_mix64(h, UInt64(size_of[SketchObjectsBridge]()))
    h = _abi_mix64(h, UInt64(size_of[GuestMeshSpan]()))
    h = _abi_mix64(h, UInt64(size_of[GuestMaterialDesc]()))
    h = _abi_mix64(h, UInt64(size_of[GuestImageEffectDesc]()))
    h = _abi_mix64(h, UInt64(size_of[GuestDroneKeyframe]()))
    h = _abi_mix64(h, UInt64(size_of[StageHit]()))
    h = _abi_mix64(h, UInt64(size_of[MaterialAsset]()))
    h = _abi_mix64(h, UInt64(size_of[AaaGlassParams]()))
    h = _abi_mix64(h, UInt64(size_of[AaaCelParams]()))
    h = _abi_mix64(h, UInt64(size_of[FlintPluginApiV2]()))
    return h


@always_inline
def validate_plugin_api_v2(api: FlintPluginApiV2) -> Bool:
    """Validates `FlintPluginApiV2` magic, version, and struct size across the host/guest `.so` boundary."""
    return (
        api.magic == FLINT_PLUGIN_API_V2_MAGIC
        and api.version == FLINT_PLUGIN_API_VERSION
        and Int(api.struct_size) == size_of[FlintPluginApiV2]()
    )


@fieldwise_init
struct SketchHostBridge(Copyable, ImplicitlyCopyable, Movable):
    """POD C-ABI vtable stored as a POD `Resource` on `EngineApp.resources` for sub-second guest `.so` sketches."""

    var magic: UInt32
    var version: UInt32
    var struct_size: UInt64
    var abi_layout_hash: UInt64
    var host_ctx_addr: Int

    var begin_stage: SketchBeginStageFn
    var finish_run: SketchFinishRunFn
    var step_frame: def(Int, Float32) thin abi("C") -> Int32
    var capture_shot: SketchCaptureShotFn
    var set_mood: SketchSetMoodFn
    var get_mood: SketchGetMoodFn
    var get_width: SketchGetIntFn
    var get_height: SketchGetIntFn
    var uses_vulkan: SketchGetI32Fn
    var renderer_tier: SketchGetU32Fn
    var get_stage_uid: SketchGetU64Fn
    var get_time_sec: SketchGetF32Fn
    var get_dt: SketchGetF32Fn

    var group: SketchGroupFn
    var add: SketchAddFn
    var update_geometry: SketchUpdateGeometryFn
    var scatter: SketchScatterFn
    var scatter_read_handles: def(Int, Int, Pointer[Int, MutAnyOrigin], Int) thin abi("C") -> Int
    var set_pos: SketchSetVec3Fn
    var set_rot: SketchSetVec3Fn
    var set_scale: SketchSetVec3Fn
    var entity_of: SketchEntityOfFn
    var load_model: def(Int, Pointer[UInt8, ImmutAnyOrigin], Int, Int) thin abi("C") -> Int
    var model_node: def(Int, Int, Pointer[UInt8, ImmutAnyOrigin], Int) thin abi("C") -> Int
    var play_clip: def(Int, Int, Pointer[UInt8, ImmutAnyOrigin], Int, Int32) thin abi("C") -> Int32
    var clip_playing: def(Int, Int, Int32) thin abi("C") -> Int32
    var clip_time: def(Int, Int) thin abi("C") -> Float32
    var load_texture: def(Int, Pointer[UInt8, ImmutAnyOrigin], Int, Pointer[UInt8, ImmutAnyOrigin], Int) thin abi("C") -> Int
    var update_material: def(Int, Pointer[GuestMaterialDesc, MutAnyOrigin]) thin abi("C") -> Int32
    var set_material: def(Int, Int, Pointer[GuestMaterialDesc, MutAnyOrigin]) thin abi("C") -> Int32
    var register_material: SketchRegisterMatFn
    var hotswap_surface_shader: SketchHotswapShaderFn
    var upload_procedural_texture: SketchUploadTexFn

    var sun: SketchSunFn
    var sun_direction: SketchSunDirFn
    var sun_azimuth: SketchGetF32Fn
    var sun_elevation: SketchGetF32Fn
    var point_light: SketchPointLightFn
    var spot_light: SketchSpotLightFn
    var water_plane: SketchWaterPlaneFn
    var particles: SketchParticlesFn
    var frame_all: SketchFrameAllFn
    var set_orthographic: def(Int, Float32) thin abi("C") -> Int32
    var set_perspective: def(Int, Float32) thin abi("C") -> None
    var set_camera_controls: def(Int, Int32) thin abi("C") -> None
    var set_light: def(Int, Int, Float32, Float32, Float32, Float32) thin abi("C") -> Int32
    var set_background: def(Int, Float32, Float32, Float32) thin abi("C") -> None
    var use_sky_background: def(Int) thin abi("C") -> None
    var set_environment_intensity: def(Int, Float32) thin abi("C") -> None
    var set_exposure: def(Int, Float32) thin abi("C") -> None
    var set_bloom: def(Int, Float32, Float32) thin abi("C") -> Int32
    var set_camera: SketchSetCameraFn
    var camera_fov: def(Int) thin abi("C") -> Float32
    var camera_ortho_height: def(Int) thin abi("C") -> Float32
    var camera_eye: SketchGetVec3OutFn
    var camera_target: SketchGetVec3OutFn

    var tweak_number: SketchTweakNumberFn
    var tweak_int: SketchTweakIntFn
    var tweak_toggle: SketchTweakToggleFn
    var tweak_choice: SketchTweakChoiceFn
    var tweak_action: SketchTweakStrIntFn
    var tweak_get: SketchTweakStrF32Fn
    var tweak_get_int: SketchTweakStrIntFn
    var tweak_on: SketchTweakStrI32Fn
    var tweak_option: SketchTweakOptionFn
    var tweak_fired: SketchTweakStrI32Fn
    var tweak_press: SketchTweakPressFn
    var tweak_set: SketchTweakSetFn
    var tweak_changed: SketchTweakStrI32Fn
    var tweak_load: SketchGetIntFn
    var tweak_save: SketchGetI32Fn
    var state_get_i64: def(Int, Pointer[UInt8, ImmutAnyOrigin], Int, Int64) thin abi("C") -> Int64
    var state_set_i64: def(Int, Pointer[UInt8, ImmutAnyOrigin], Int, Int64) thin abi("C") -> None
    var state_get_bytes: def(Int, Pointer[UInt8, MutAnyOrigin], Int) thin abi("C") -> Int
    var state_set_bytes: def(Int, Pointer[UInt8, ImmutAnyOrigin], Int) thin abi("C") -> None
    var stroke: def(Int, Int, Int, Int, Float32, Float32, Int, Int) thin abi("C") -> Int
    var instances: def(Int, Int, Int, Int, Int, Int, Int, Int, Int32) thin abi("C") -> Int
    var crossfade_clip: def(Int, Int, Pointer[UInt8, ImmutAnyOrigin], Int, Float32, Int32) thin abi("C") -> Int32
    var seek_clip: def(Int, Int, Float32) thin abi("C") -> Int32
    var set_clip_rate: def(Int, Int, Float32) thin abi("C") -> Int32
    var objects: SketchObjectsBridge
    var camera_feed: def(Int, Int, Vec3, Vec3, Float32, Float32, Int, Int) thin abi("C") -> Int
    var image_effect: def(Int, Int, Int) thin abi("C") -> Int32
    var image_effect_desc: def(Int, Pointer[GuestImageEffectDesc, ImmutAnyOrigin]) thin abi("C") -> Int32
    var set_camera_spline: def(
        Int,
        Pointer[UInt8, ImmutAnyOrigin],
        Int,
        Pointer[GuestDroneKeyframe, ImmutAnyOrigin],
        Int,
        Float32,
        Int32,
    ) thin abi("C") -> Int32
    var shader_parameters: def(Int, Int, Vec3, Vec3, Int) thin abi("C") -> Int32
    var paint: def(Int, Int32, Int, Int, Int, Int, Int, Int, Int, Int) thin abi("C") -> Int

    var set_environment_map: def(Int, Pointer[UInt8, ImmutAnyOrigin], Int) thin abi("C") -> Int32
    var load_splats: def(
        Int,
        Pointer[UInt8, ImmutAnyOrigin],
        Int,
        Int,
        Vec3,
        Vec3,
        Vec3,
        Int,
        Pointer[UInt8, ImmutAnyOrigin],
        Int,
    ) thin abi("C") -> Int
    var add_gaussian_splats: def(
        Int,
        Pointer[Float32, ImmutAnyOrigin],
        Int,
        Int,
        Int,
        Vec3,
        Vec3,
        Vec3,
        Int,
        Pointer[UInt8, ImmutAnyOrigin],
        Int,
    ) thin abi("C") -> Int
    var v6_ext: SketchHostBridgeV6Ext

    @always_inline
    def is_valid(self) -> Bool:
        return (
            self.magic == SKETCH_HOST_API_MAGIC
            and self.version == SKETCH_HOST_API_VERSION
            and Int(self.struct_size) == size_of[Self]()
            and self.abi_layout_hash == compute_sketch_abi_layout_hash()
            and self.host_ctx_addr != 0
        )
