"""Persistent Hot-Reload Host for Sub-Second `.so` Sketches (`flint.sketch.host`).

Owns a persistent `Stage3D` (Vulkan device, OS window, `CameraRig`, `TweakPanel`) and
`HotReloadHost`, exposing `SketchHostBridge` as a POD `Resource` so guest sketches
compiled via `--emit shared-lib` reload in ~1.6-2.1s while preserving window, camera pose,
and `TweakPanel` overrides (`tweaks.cfg` + runtime `tweak_set` + UI edits).
"""
from std.collections import Dict, List
from std.ffi import external_call, _Global
from std.math import abs, isfinite, max, min
from std.memory import bitcast
from std.sys import size_of
from std.sys.info import CompilationTarget
from flint.app.engine_app import FrameTime, Resource, Resources
from flint.app.hot_reload import HotReloadHost, HotReloadTrustPolicy
from flint.app.window_plugin import WindowStateResource
from flint.assets.model import NativeMesh
from flint.camera.spline_sequencer import DroneKeyframe, DroneSplinePath
from flint.core.math import Mat4, Quat, Vec2, Vec3
from flint.core.serial import BlobReader
from flint.render.aaa_3dgs import GS3D_GPU_WORDS, GaussianSplat3D, ShRest45
from flint.render.aaa_foliage_field import (
    FOLIAGE_INSTANCE_WORDS,
    FOLIAGE_TRAMPLE_WORDS,
    FoliageFieldDispatch,
    FoliageFieldSystem,
    FoliageInstanceGpu,
    TrampleStamp,
    WindFieldState,
)
from flint.devtools.tweaks import TWEAK_CHOICE, TweakPanel
from flint.ecs.world import Entity, NULL_ENTITY, World
from flint.platform.os import close_fd, env_value, get_time, last_errno, read_bytes
from flint.render.aaa_ibl import BakedIblEnvironment
from flint.render.aaa_glass import AaaGlassParams
from flint.render.aaa_npr_cel import AaaCelParams
from flint.render.material_graph import MaterialAsset
from flint.render.plugin import RenderPluginStateResource
from flint.render.render_world import (
    RENDER_TIER_2_AAA_VISBUFFER_RT,
    RenderExtractor,
    RenderWorld,
    ScalableRenderer,
)
from flint.physics.plugin import (
    TearableClothComponent,
    TearableRopeComponent,
)
from flint.procedural.world_recipe import WorldRecipeGraph, WorldRecipeOutput
from flint.render.shader_dsl import ShaderParamBlock
from flint.render.sketch_effects import StylizedLookdevConfig
from flint.render.stage_material import StageMaterial
from flint.sketch._objects_bridge import SketchObjectsBridge, StageHit
from flint.sketch._bridge import (
    GUEST_3DGS_STRIDE_FLOATS,
    GuestDroneKeyframe,
    GuestImageEffectDesc,
    GuestMaterialDesc,
    GuestMeshSpan,
    GuestStreamingStats,
    GuestStylizedLookdevDesc,
    GuestTurntableConfig,
    SKETCH_HOST_API_MAGIC,
    SKETCH_HOST_API_VERSION,
    SKETCH_HOST_BRIDGE_RES_ID,
    SketchHostBridge,
    SketchHostBridgeV6Ext,
    compute_sketch_abi_layout_hash,
)
from flint.sketch._models import ModelPlayback
from flint.sketch.camera import StageCamera
from flint.sketch.stage import Stage3D, StageStateResource
from flint.sketch.stage_capture import TurntableConfig


@fieldwise_init
struct SketchHostBridgeResource(Resource, Copyable, ImplicitlyCopyable, Movable):
    """POD `Resource` wrapping `SketchHostBridge` at offset 0 for guest `.so` lookup."""

    comptime RESOURCE_ID: UInt64 = SKETCH_HOST_BRIDGE_RES_ID
    var bridge: SketchHostBridge


def _host_sketch_ctx_on_exit(ctrl: Int) abi("C"):
    if ctrl != 0:
        external_call["free", NoneType](ctrl)


def _init_host_sketch_ctx_slot() -> Int:
    var ctrl = external_call["aligned_alloc", Int](Int(64), Int(64))
    if ctrl == 0:
        return 0
    var p = Pointer[Int, MutAnyOrigin](unsafe_from_address=ctrl)
    for i in range(8):
        p[unsafe_offset=i] = 0
    _ = external_call["__cxa_atexit", Int32](_host_sketch_ctx_on_exit, ctrl, Int(0))
    return ctrl


comptime _HOST_SKETCH_CTX_GLOBAL = _Global[
    "FLINT_HOST_SKETCH_ACTIVE_CTX", _init_host_sketch_ctx_slot
]


def _host_sketch_ctx_words() -> Int:
    try:
        return _HOST_SKETCH_CTX_GLOBAL.get_or_create_ptr()[unsafe_offset=0]
    except:
        return 0


def _read_c_str(ptr: Pointer[UInt8, ImmutAnyOrigin], length: Int) -> String:
    if Int(ptr) == 0 or length <= 0:
        return String()
    var buf = List[UInt8](length=length, fill=0)
    for i in range(length):
        buf[i] = ptr[unsafe_offset=i]
    return String(unsafe_from_utf8=buf)


def _write_c_str(s: String, out_ptr: Pointer[UInt8, MutAnyOrigin], out_cap: Int) -> Int:
    if Int(out_ptr) == 0 or out_cap <= 0:
        return 0
    var bytes = s.as_bytes()
    var n = min(len(bytes), out_cap)
    for i in range(n):
        out_ptr[unsafe_offset=i] = bytes[i]
    return n


def _mesh_from_span(span_ptr: Pointer[GuestMeshSpan, MutAnyOrigin]) -> NativeMesh:
    var out = NativeMesh()
    if Int(span_ptr) == 0:
        return out^
    ref sp = span_ptr[unsafe_offset=0]
    if sp.pos_ptr != 0 and sp.pos_count > 0:
        var p = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=sp.pos_ptr)
        out.positions.reserve(sp.pos_count)
        for i in range(sp.pos_count):
            out.positions.append(p[unsafe_offset=i])
    if sp.nrm_ptr != 0 and sp.nrm_count > 0:
        var p = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=sp.nrm_ptr)
        out.normals.reserve(sp.nrm_count)
        for i in range(sp.nrm_count):
            out.normals.append(p[unsafe_offset=i])
    if sp.uv_ptr != 0 and sp.uv_count > 0:
        var p = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=sp.uv_ptr)
        out.texcoords.reserve(sp.uv_count)
        for i in range(sp.uv_count):
            out.texcoords.append(p[unsafe_offset=i])
    if sp.uv1_ptr != 0 and sp.uv1_count > 0:
        var p = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=sp.uv1_ptr)
        out.texcoords1.reserve(sp.uv1_count)
        for i in range(sp.uv1_count):
            out.texcoords1.append(p[unsafe_offset=i])
    if sp.idx_ptr != 0 and sp.idx_count > 0:
        var p = Pointer[Int, ImmutAnyOrigin](unsafe_from_address=sp.idx_ptr)
        out.indices.reserve(sp.idx_count)
        for i in range(sp.idx_count):
            out.indices.append(p[unsafe_offset=i])
    if sp.tan_ptr != 0 and sp.tan_count > 0:
        var p = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=sp.tan_ptr)
        out.tangents.reserve(sp.tan_count)
        for i in range(sp.tan_count):
            out.tangents.append(p[unsafe_offset=i])
    if sp.col_ptr != 0 and sp.col_count > 0:
        var p = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=sp.col_ptr)
        out.colors.reserve(sp.col_count)
        for i in range(sp.col_count):
            out.colors.append(p[unsafe_offset=i])
    if sp.ao_ptr != 0 and sp.ao_count > 0:
        var p = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=sp.ao_ptr)
        out.ao.reserve(sp.ao_count)
        for i in range(sp.ao_count):
            out.ao.append(p[unsafe_offset=i])
    out.base_color = sp.base_color
    out.roughness = sp.roughness
    out.metallic = sp.metallic
    out.double_sided = sp.double_sided != 0
    out.alpha_mode = Int(sp.alpha_mode)
    out.alpha_cutoff = sp.alpha_cutoff
    out.bounds_verts = sp.bounds_verts
    out.bounds_center = Vec3(sp.bounds_cx, sp.bounds_cy, sp.bounds_cz)
    out.bounds_radius = sp.bounds_r
    return out^


def _mat_from_desc(desc_ptr: Pointer[GuestMaterialDesc, MutAnyOrigin]) -> StageMaterial:
    var out = StageMaterial()
    if Int(desc_ptr) == 0:
        return out^
    ref d = desc_ptr[unsafe_offset=0]
    out.kind = d.kind
    out.mat_id = d.mat_id
    out.mat_stage_uid = d.mat_stage_uid
    if d.asset_ptr != 0:
        out.asset = Pointer[MaterialAsset, ImmutAnyOrigin](unsafe_from_address=d.asset_ptr)[unsafe_offset=0].copy()
    if d.glass_ptr != 0:
        out.glass_params = Pointer[AaaGlassParams, ImmutAnyOrigin](unsafe_from_address=d.glass_ptr)[unsafe_offset=0].copy()
    if d.cel_ptr != 0:
        out.cel_params = Pointer[AaaCelParams, ImmutAnyOrigin](unsafe_from_address=d.cel_ptr)[unsafe_offset=0].copy()
    if d.shader_name_ptr != 0 and d.shader_name_len > 0:
        out.shader_name = _read_c_str(
            Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=d.shader_name_ptr),
            d.shader_name_len,
        )
    out.shader_id = d.shader_id
    if d.shader_spv_ptr != 0 and d.shader_spv_len > 0:
        var sp = Pointer[UInt32, ImmutAnyOrigin](unsafe_from_address=d.shader_spv_ptr)
        out.pending_shader_spv.reserve(d.shader_spv_len)
        for i in range(d.shader_spv_len):
            out.pending_shader_spv.append(sp[unsafe_offset=i])
    if d.shader_spv_rt_ptr != 0 and d.shader_spv_rt_len > 0:
        var rp = Pointer[UInt32, ImmutAnyOrigin](unsafe_from_address=d.shader_spv_rt_ptr)
        out.pending_shader_spv_rt.reserve(d.shader_spv_rt_len)
        for i in range(d.shader_spv_rt_len):
            out.pending_shader_spv_rt.append(rp[unsafe_offset=i])
    if d.shader_glsl_ptr != 0 and d.shader_glsl_len > 0:
        out.pending_shader_glsl = _read_c_str(
            Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=d.shader_glsl_ptr),
            d.shader_glsl_len,
        )
    if d.shader_wgsl_ptr != 0 and d.shader_wgsl_len > 0:
        out.pending_shader_wgsl = _read_c_str(
            Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=d.shader_wgsl_ptr),
            d.shader_wgsl_len,
        )
    if d.shader_params_ptr != 0:
        out.shader_params = Pointer[ShaderParamBlock, ImmutAnyOrigin](
            unsafe_from_address=d.shader_params_ptr
        )[unsafe_offset=0].copy()
        out.has_shader_params = True
    if d.alb_px_ptr != 0 and d.alb_w > 0 and d.alb_h > 0:
        var n = d.alb_w * d.alb_h
        var p = Pointer[UInt32, ImmutAnyOrigin](unsafe_from_address=d.alb_px_ptr)
        out.pending_albedo_px.reserve(n)
        for i in range(n):
            out.pending_albedo_px.append(p[unsafe_offset=i])
        out.pending_albedo_w = d.alb_w
        out.pending_albedo_h = d.alb_h
    if d.nrm_px_ptr != 0 and d.nrm_w > 0 and d.nrm_h > 0:
        var n = d.nrm_w * d.nrm_h
        var p = Pointer[UInt32, ImmutAnyOrigin](unsafe_from_address=d.nrm_px_ptr)
        out.pending_normal_px.reserve(n)
        for i in range(n):
            out.pending_normal_px.append(p[unsafe_offset=i])
        out.pending_normal_w = d.nrm_w
        out.pending_normal_h = d.nrm_h
    if d.orm_px_ptr != 0 and d.orm_w > 0 and d.orm_h > 0:
        var n = d.orm_w * d.orm_h
        var p = Pointer[UInt32, ImmutAnyOrigin](unsafe_from_address=d.orm_px_ptr)
        out.pending_orm_px.reserve(n)
        for i in range(n):
            out.pending_orm_px.append(p[unsafe_offset=i])
        out.pending_orm_w = d.orm_w
        out.pending_orm_h = d.orm_h
    if d.emi_px_ptr != 0 and d.emi_w > 0 and d.emi_h > 0:
        var n = d.emi_w * d.emi_h
        var p = Pointer[UInt32, ImmutAnyOrigin](unsafe_from_address=d.emi_px_ptr)
        out.pending_emissive_px.reserve(n)
        for i in range(n):
            out.pending_emissive_px.append(p[unsafe_offset=i])
        out.pending_emissive_w = d.emi_w
        out.pending_emissive_h = d.emi_h
    return out^


@always_inline
def _ctx_ptr(host_ctx: Int) -> Pointer[SketchHostContext, MutAnyOrigin]:
    return Pointer[SketchHostContext, MutAnyOrigin](unsafe_from_address=host_ctx)


def _c_begin_stage(
    host_ctx: Int,
    title_ptr: Pointer[UInt8, ImmutAnyOrigin],
    title_len: Int,
    width: Int,
    height: Int,
    mood_ptr: Pointer[UInt8, ImmutAnyOrigin],
    mood_len: Int,
    headless: Int32,
    is_reload: Int32,
) abi("C") -> Int32:
    _ = headless
    if host_ctx == 0:
        return Int32(-1)
    ref ctx = _ctx_ptr(host_ctx)[unsafe_offset=0]
    var title = _read_c_str(title_ptr, title_len)
    var mood = _read_c_str(mood_ptr, mood_len)
    var doing_reload = (is_reload != 0) or ctx.loaded_once
    ctx.in_reload = doing_reload
    ctx.building_scene = True
    # A rejected guest is followed by the previous guest's on_load. Give its
    # rebuilt scene the state it had before the attempted replacement.
    if ctx.initialized_guest_in_load:
        ctx.stage._state().objects.frame_values = ctx.frame_values_before_load.copy()
        ctx.stage._state().state_i64 = ctx.state_i64_before_load.copy()
        ctx.stage._state().state_blob = ctx.state_blob_before_load.copy()
    ctx.initialized_guest_in_load = True

    if not doing_reload:
        ctx.loaded_once = True
        if width >= 64 and height >= 64 and (width != ctx.stage.width() or height != ctx.stage.height()):
            var rend_opt = ctx.stage.app.resources.get_ptr_mut[ScalableRenderer]()
            if rend_opt:
                _ = rend_opt.value()[unsafe_offset=0].resize(width, height)
            var win_opt = ctx.stage.app.resources.get_ptr_mut[WindowStateResource]()
            if win_opt:
                win_opt.value()[unsafe_offset=0].width = width
                win_opt.value()[unsafe_offset=0].height = height
            var tw_opt = ctx.stage.app.resources.get_ptr_mut[TweakPanel]()
            if tw_opt:
                tw_opt.value()[unsafe_offset=0].canvas_w = max(64, width)
                tw_opt.value()[unsafe_offset=0].canvas_h = max(64, height)
        if title.byte_length() > 0:
            var win_opt = ctx.stage.app.resources.get_ptr_mut[WindowStateResource]()
            if win_opt:
                win_opt.value()[unsafe_offset=0].title = title
        if mood.byte_length() > 0:
            ctx.stage.mood(mood)
    else:
        ctx._reset_scene_and_renderer()
        if mood.byte_length() > 0:
            ctx.stage.mood(mood)

    var tw_opt = ctx.stage.app.resources.get_ptr[TweakPanel]()
    if tw_opt:
        ctx.last_tweak_revision = tw_opt.value()[unsafe_offset=0].revision
    return Int32(0)


def _c_finish_run(host_ctx: Int) abi("C") -> None:
    if host_ctx != 0:
        _ctx_ptr(host_ctx)[].in_reload = False
        _ctx_ptr(host_ctx)[].building_scene = False


def _c_step_frame(host_ctx: Int, dt: Float32) abi("C") -> Int32:
    if host_ctx == 0:
        return Int32(0)
    ref ctx = _ctx_ptr(host_ctx)[unsafe_offset=0]
    var ok = ctx.stage.step(dt)
    ctx._sync_ui_tweak_overrides()
    return Int32(1) if ok else Int32(0)


def _c_capture_shot(host_ctx: Int, path_ptr: Pointer[UInt8, ImmutAnyOrigin], path_len: Int) abi("C") -> Int32:
    if host_ctx == 0:
        return Int32(0)
    var p = _read_c_str(path_ptr, path_len)
    return Int32(1) if _ctx_ptr(host_ctx)[unsafe_offset=0].stage.capture_shot(p) else Int32(0)


def _c_set_mood(host_ctx: Int, preset_ptr: Pointer[UInt8, ImmutAnyOrigin], preset_len: Int) abi("C") -> None:
    if host_ctx != 0:
        _ctx_ptr(host_ctx)[unsafe_offset=0].stage.mood(_read_c_str(preset_ptr, preset_len))


def _c_get_mood(host_ctx: Int, out_ptr: Pointer[UInt8, MutAnyOrigin], out_cap: Int) abi("C") -> Int:
    if host_ctx == 0:
        return 0
    return _write_c_str(_ctx_ptr(host_ctx)[unsafe_offset=0].stage.active_mood(), out_ptr, out_cap)


def _c_get_width(host_ctx: Int) abi("C") -> Int:
    return _ctx_ptr(host_ctx)[unsafe_offset=0].stage.width() if host_ctx != 0 else 0


def _c_get_height(host_ctx: Int) abi("C") -> Int:
    return _ctx_ptr(host_ctx)[unsafe_offset=0].stage.height() if host_ctx != 0 else 0


def _c_uses_vulkan(host_ctx: Int) abi("C") -> Int32:
    if host_ctx == 0:
        return Int32(0)
    return Int32(1) if _ctx_ptr(host_ctx)[unsafe_offset=0].stage.uses_vulkan() else Int32(0)


def _c_renderer_tier(host_ctx: Int) abi("C") -> UInt32:
    return _ctx_ptr(host_ctx)[unsafe_offset=0].stage.renderer_tier() if host_ctx != 0 else UInt32(0)


def _c_get_stage_uid(host_ctx: Int) abi("C") -> UInt64:
    return _ctx_ptr(host_ctx)[unsafe_offset=0].stage._stage_uid if host_ctx != 0 else UInt64(0)


def _c_get_time_sec(host_ctx: Int) abi("C") -> Float32:
    return _ctx_ptr(host_ctx)[unsafe_offset=0].stage.time_sec if host_ctx != 0 else Float32(0.0)


def _c_get_dt(host_ctx: Int) abi("C") -> Float32:
    return _ctx_ptr(host_ctx)[unsafe_offset=0].stage.dt if host_ctx != 0 else Float32(1.0 / 60.0)


def _c_group(
    host_ctx: Int,
    name_ptr: Pointer[UInt8, ImmutAnyOrigin],
    name_len: Int,
    px: Float32,
    py: Float32,
    pz: Float32,
    rx: Float32,
    ry: Float32,
    rz: Float32,
    sx: Float32,
    sy: Float32,
    sz: Float32,
    parent: Int,
) abi("C") -> Int:
    if host_ctx == 0:
        return -1
    var name = _read_c_str(name_ptr, name_len)
    return _ctx_ptr(host_ctx)[unsafe_offset=0].stage.group(
        name=name,
        pos=Vec3(px, py, pz),
        rot_deg=Vec3(rx, ry, rz),
        scale=Vec3(sx, sy, sz),
        parent=parent,
    )


def _c_add(
    host_ctx: Int,
    mesh_span_ptr: Pointer[GuestMeshSpan, MutAnyOrigin],
    mat_desc_ptr: Pointer[GuestMaterialDesc, MutAnyOrigin],
    px: Float32,
    py: Float32,
    pz: Float32,
    rx: Float32,
    ry: Float32,
    rz: Float32,
    sx: Float32,
    sy: Float32,
    sz: Float32,
    parent: Int,
    cast_shadows: Int32,
) abi("C") -> Int:
    if host_ctx == 0:
        return -1
    var mesh = _mesh_from_span(mesh_span_ptr)
    var mat = _mat_from_desc(mat_desc_ptr)
    return _ctx_ptr(host_ctx)[unsafe_offset=0].stage.add(
        mesh,
        mat,
        pos=Vec3(px, py, pz),
        rot_deg=Vec3(rx, ry, rz),
        scale=Vec3(sx, sy, sz),
        parent=parent,
        cast_shadows=(cast_shadows != 0),
    )


def _c_stroke(
    host_ctx: Int, handle: Int, path_addr: Int, count: Int, width_px: Float32,
    tip_width_px: Float32, parent: Int, mat_addr: Int,
) abi("C") -> Int:
    if host_ctx == 0 or path_addr == 0 or count < 2:
        return -1
    var ptr = Pointer[Vec3, ImmutAnyOrigin](unsafe_from_address=path_addr)
    var path = List[Vec3](capacity=count)
    for i in range(count):
        path.append(ptr[unsafe_offset=i])
    ref stage = _ctx_ptr(host_ctx)[].stage
    if mat_addr != 0:
        var mat = _mat_from_desc(Pointer[GuestMaterialDesc, MutAnyOrigin](unsafe_from_address=mat_addr))
        return stage.stroke(path, mat, width_px, tip_width_px, parent)
    return handle if stage.update_stroke(handle, path, width_px, tip_width_px) else -1


def _c_update_geometry(host_ctx: Int, handle: Int, span: Pointer[GuestMeshSpan, MutAnyOrigin]) abi("C") -> Int32:
    if host_ctx == 0:
        return 0
    var mesh = _mesh_from_span(span)
    return Int32(_ctx_ptr(host_ctx)[unsafe_offset=0].stage.update_geometry(handle, mesh))


def _c_instances(
    ctx: Int, root_or_parent: Int, first: Int, mesh_addr: Int, material_addr: Int,
    matrices_addr: Int, slots_addr: Int, count: Int, shadows: Int32,
) abi("C") -> Int:
    if ctx == 0 or count < 0 or (count > 0 and matrices_addr == 0 and (slots_addr == 0 or mesh_addr != 0)):
        return -1
    var matrices = List[Mat4](capacity=count)
    var slots = List[Int]()
    var ptr = Pointer[Mat4, ImmutAnyOrigin](unsafe_from_address=matrices_addr)
    var material_ptr = Pointer[Int, ImmutAnyOrigin](unsafe_from_address=slots_addr)
    for i in range(count):
        if matrices_addr != 0:
            matrices.append(ptr[unsafe_offset=i].copy())
        if slots_addr != 0:
            slots.append(material_ptr[unsafe_offset=i])
    ref stage = _ctx_ptr(ctx)[].stage
    if matrices_addr == 0 and mesh_addr == 0:
        return root_or_parent if stage.set_instance_materials(root_or_parent, first, slots) else -1
    if mesh_addr != 0 and material_addr != 0:
        var mesh = _mesh_from_span(Pointer[GuestMeshSpan, MutAnyOrigin](unsafe_from_address=mesh_addr))
        var mat = _mat_from_desc(Pointer[GuestMaterialDesc, MutAnyOrigin](unsafe_from_address=material_addr))
        return stage.instances(mesh, mat, matrices, slots, parent=root_or_parent, cast_shadows=shadows != 0)
    return root_or_parent if stage.update_instances(root_or_parent, first, matrices, slots) else -1


def _c_scatter(
    host_ctx: Int,
    proto_span_ptr: Pointer[GuestMeshSpan, MutAnyOrigin],
    mat_desc_ptr: Pointer[GuestMaterialDesc, MutAnyOrigin],
    surf_span_ptr: Pointer[GuestMeshSpan, MutAnyOrigin],
    count: Int,
    min_dist: Float32,
    seed: Int,
    yaw_jitter: Float32,
    scale_min: Float32,
    scale_max: Float32,
    tilt_max_deg: Float32,
    noise_mask_threshold: Float32,
    align_normal: Int32,
    parent: Int,
    cast_shadows: Int32,
    out_handles_ptr: Pointer[Int, MutAnyOrigin],
    out_cap: Int,
) abi("C") -> Int:
    if host_ctx == 0:
        return 0
    var proto = _mesh_from_span(proto_span_ptr)
    var surf = _mesh_from_span(surf_span_ptr)
    var mat = _mat_from_desc(mat_desc_ptr)
    ref ctx = _ctx_ptr(host_ctx)[unsafe_offset=0]
    ctx.pending_scatter_handles.clear()
    var hs = ctx.stage.scatter(
        proto,
        mat,
        surf,
        count=count,
        min_dist=min_dist,
        seed=seed,
        yaw_jitter=yaw_jitter,
        scale_min=scale_min,
        scale_max=scale_max,
        tilt_max_deg=tilt_max_deg,
        noise_mask_threshold=noise_mask_threshold,
        align_normal=(align_normal != 0),
        parent=parent,
        cast_shadows=(cast_shadows != 0),
    )
    var total = len(hs)
    var n = min(total, max(0, out_cap))
    if Int(out_handles_ptr) != 0 and n > 0:
        for i in range(n):
            out_handles_ptr[unsafe_offset=i] = hs[i]
    if total > n:
        ctx.pending_scatter_handles = hs^
    return total


def _c_scatter_read_handles(
    host_ctx: Int,
    offset: Int,
    out_ptr: Pointer[Int, MutAnyOrigin],
    max_count: Int,
) abi("C") -> Int:
    if host_ctx == 0 or Int(out_ptr) == 0 or offset < 0 or max_count <= 0:
        return 0
    ref ctx = _ctx_ptr(host_ctx)[unsafe_offset=0]
    var total = len(ctx.pending_scatter_handles)
    if offset >= total:
        ctx.pending_scatter_handles.clear()
        return 0
    var n = min(max_count, total - offset)
    for i in range(n):
        out_ptr[unsafe_offset=i] = ctx.pending_scatter_handles[offset + i]
    if offset + n >= total:
        ctx.pending_scatter_handles.clear()
    return n


def _c_set_pos(host_ctx: Int, handle: Int, x: Float32, y: Float32, z: Float32) abi("C") -> None:
    if host_ctx != 0:
        _ctx_ptr(host_ctx)[unsafe_offset=0].stage.set_pos(handle, Vec3(x, y, z))


def _c_set_rot(host_ctx: Int, handle: Int, rx: Float32, ry: Float32, rz: Float32) abi("C") -> None:
    if host_ctx != 0:
        _ctx_ptr(host_ctx)[unsafe_offset=0].stage.set_rot(handle, Vec3(rx, ry, rz))


def _c_set_scale(host_ctx: Int, handle: Int, sx: Float32, sy: Float32, sz: Float32) abi("C") -> None:
    if host_ctx != 0:
        _ctx_ptr(host_ctx)[unsafe_offset=0].stage.set_scale(handle, Vec3(sx, sy, sz))


def _c_entity_of(host_ctx: Int, handle: Int) abi("C") -> UInt64:
    if host_ctx == 0:
        return UInt64(0)
    return _ctx_ptr(host_ctx)[unsafe_offset=0].stage.entity_of(handle).to_bits()


def _c_load_model(ctx: Int, path: Pointer[UInt8, ImmutAnyOrigin], n: Int, parent: Int) abi("C") -> Int:
    if ctx == 0:
        return -1
    return _ctx_ptr(ctx)[unsafe_offset=0].stage.load_model(_read_c_str(path, n), parent)


def _c_model_node(ctx: Int, root: Int, name: Pointer[UInt8, ImmutAnyOrigin], n: Int) abi("C") -> Int:
    if ctx == 0:
        return -1
    return _ctx_ptr(ctx)[unsafe_offset=0].stage.model_node(root, _read_c_str(name, n))


def _c_play_clip(ctx: Int, root: Int, name: Pointer[UInt8, ImmutAnyOrigin], n: Int, loop: Int32) abi("C") -> Int32:
    if ctx == 0:
        return 0
    return Int32(_ctx_ptr(ctx)[unsafe_offset=0].stage.play_clip(root, _read_c_str(name, n), loop != 0))


def _c_crossfade_clip(ctx: Int, root: Int, name: Pointer[UInt8, ImmutAnyOrigin], n: Int, seconds: Float32, loop: Int32) abi("C") -> Int32:
    if ctx == 0:
        return 0
    return Int32(_ctx_ptr(ctx)[].stage.crossfade_clip(root, _read_c_str(name, n), seconds, loop != 0))


def _c_seek_clip(ctx: Int, root: Int, seconds: Float32) abi("C") -> Int32:
    return Int32(ctx != 0 and _ctx_ptr(ctx)[].stage.seek_clip(root, seconds))


def _c_set_clip_rate(ctx: Int, root: Int, rate: Float32) abi("C") -> Int32:
    return Int32(ctx != 0 and _ctx_ptr(ctx)[].stage.set_clip_rate(root, rate))


def _c_clip_playing(ctx: Int, root: Int, playing: Int32) abi("C") -> Int32:
    if ctx == 0:
        return 0
    return Int32(_ctx_ptr(ctx)[unsafe_offset=0].stage._set_clip_playing(root, playing != 0))


def _c_clip_time(ctx: Int, root: Int) abi("C") -> Float32:
    return _ctx_ptr(ctx)[unsafe_offset=0].stage.clip_time(root) if ctx != 0 else Float32(-1)


def _c_load_texture(
    ctx: Int, path: Pointer[UInt8, ImmutAnyOrigin], n: Int,
    role: Pointer[UInt8, ImmutAnyOrigin], role_n: Int,
) abi("C") -> Int:
    if ctx == 0:
        return -1
    return _ctx_ptr(ctx)[unsafe_offset=0].stage.load_texture(_read_c_str(path, n), _read_c_str(role, role_n))


def _c_camera_feed(ctx: Int, slot: Int, eye: Vec3, target: Vec3, fov: Float32, ortho: Float32, w: Int, h: Int) abi("C") -> Int:
    if ctx == 0:
        return -1
    return _ctx_ptr(ctx)[].stage._configure_camera_texture(slot, StageCamera(eye, target, fov, ortho), w, h)


def _c_image_effect(ctx: Int, address: Int, count: Int) abi("C") -> Int32:
    if ctx == 0 or count < 0 or (count > 0 and address == 0):
        return 0
    if count == 0:
        _ctx_ptr(ctx)[].stage.clear_image_effects()
        return 1
    var words = List[UInt32](capacity=count)
    var data = Pointer[UInt32, ImmutAnyOrigin](unsafe_from_address=address)
    for i in range(count):
        words.append(data[unsafe_offset=i])
    return Int32(_ctx_ptr(ctx)[].stage._add_image_effect(words))


def _c_image_effect_desc(ctx: Int, desc_ptr: Pointer[GuestImageEffectDesc, ImmutAnyOrigin]) abi("C") -> Int32:
    if ctx == 0:
        return 0
    if Int(desc_ptr) == 0:
        _ctx_ptr(ctx)[].stage.clear_image_effects()
        return 1
    ref d = desc_ptr[unsafe_offset=0]
    if d.spv_len <= 0 or d.spv_ptr == 0:
        return 0
    var words = List[UInt32](capacity=d.spv_len)
    var sp = Pointer[UInt32, ImmutAnyOrigin](unsafe_from_address=d.spv_ptr)
    for i in range(d.spv_len):
        words.append(sp[unsafe_offset=i])
    var name = _read_c_str(
        Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=d.name_ptr),
        d.name_len,
    ) if (d.name_ptr != 0 and d.name_len > 0) else String("effect")
    var wgsl = _read_c_str(
        Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=d.wgsl_ptr),
        d.wgsl_len,
    ) if (d.wgsl_ptr != 0 and d.wgsl_len > 0) else String()
    var glsl = _read_c_str(
        Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=d.glsl_ptr),
        d.glsl_len,
    ) if (d.glsl_ptr != 0 and d.glsl_len > 0) else String()
    var fx_params = Pointer[ShaderParamBlock, ImmutAnyOrigin](
        unsafe_from_address=d.params_ptr
    )[unsafe_offset=0].copy() if d.params_ptr != 0 else ShaderParamBlock()
    return Int32(_ctx_ptr(ctx)[].stage._add_image_effect_ex(name, words, wgsl, glsl, fx_params))


def _c_set_camera_spline(
    ctx: Int,
    name_ptr: Pointer[UInt8, ImmutAnyOrigin],
    name_len: Int,
    kfs_ptr: Pointer[GuestDroneKeyframe, ImmutAnyOrigin],
    kf_count: Int,
    duration_s: Float32,
    loop: Int32,
) abi("C") -> Int32:
    if ctx == 0:
        return 0
    if kf_count <= 0 or Int(kfs_ptr) == 0:
        _ctx_ptr(ctx)[].stage.clear_camera_spline()
        return 1
    var name = _read_c_str(name_ptr, name_len) if (Int(name_ptr) != 0 and name_len > 0) else String("flyover")
    var path = DroneSplinePath(name)
    path.keyframes.reserve(kf_count)
    for i in range(kf_count):
        ref gk = kfs_ptr[unsafe_offset=i]
        path.keyframes.append(
            DroneKeyframe(
                gk.time_sec,
                Vec3(gk.px, gk.py, gk.pz),
                Vec3(gk.lx, gk.ly, gk.lz),
                gk.roll_deg,
                gk.fov_deg,
            )
        )
    return Int32(_ctx_ptr(ctx)[].stage.set_camera_spline(path, duration_s, loop != 0))


def _c_shader_parameters(ctx: Int, mat: Int, color: Vec3, values: Vec3, texture: Int) abi("C") -> Int32:
    if ctx == 0:
        return 0
    return Int32(_ctx_ptr(ctx)[].stage.set_shader_parameters(mat, color, values, texture))


def _c_update_material(ctx: Int, ptr: Pointer[GuestMaterialDesc, MutAnyOrigin]) abi("C") -> Int32:
    if ctx == 0 or Int(ptr) == 0:
        return 0
    return Int32(_ctx_ptr(ctx)[unsafe_offset=0].stage.update_material(_mat_from_desc(ptr)))


def _c_set_material(ctx: Int, handle: Int, ptr: Pointer[GuestMaterialDesc, MutAnyOrigin]) abi("C") -> Int32:
    if ctx == 0 or Int(ptr) == 0:
        return 0
    return Int32(_ctx_ptr(ctx)[unsafe_offset=0].stage.set_material(handle, _mat_from_desc(ptr)))


def _c_register_material(host_ctx: Int, mat_desc_ptr: Pointer[GuestMaterialDesc, MutAnyOrigin]) abi("C") -> Int:
    if host_ctx == 0:
        return -1
    var mat = _mat_from_desc(mat_desc_ptr)
    var mat_id = _ctx_ptr(host_ctx)[unsafe_offset=0].stage.register_material(mat)
    if Int(mat_desc_ptr) != 0:
        mat_desc_ptr[unsafe_offset=0].shader_id = mat.shader_id
        mat_desc_ptr[unsafe_offset=0].mat_stage_uid = mat.mat_stage_uid
    return mat_id


def _c_hotswap_surface_shader(
    host_ctx: Int,
    name_ptr: Pointer[UInt8, ImmutAnyOrigin],
    name_len: Int,
    shader_id: Int,
    spv_ptr: Pointer[UInt32, ImmutAnyOrigin],
    spv_len: Int,
    spv_rt_ptr: Pointer[UInt32, ImmutAnyOrigin],
    spv_rt_len: Int,
) abi("C") -> Int32:
    if host_ctx == 0:
        return 0
    var name = _read_c_str(name_ptr, name_len) if Int(name_ptr) != 0 and name_len > 0 else String("")
    var spv = List[UInt32]()
    if Int(spv_ptr) != 0 and spv_len > 0:
        spv.reserve(spv_len)
        for i in range(spv_len):
            spv.append(spv_ptr[unsafe_offset=i])
    var spv_rt = List[UInt32]()
    if Int(spv_rt_ptr) != 0 and spv_rt_len > 0:
        spv_rt.reserve(spv_rt_len)
        for i in range(spv_rt_len):
            spv_rt.append(spv_rt_ptr[unsafe_offset=i])
    var ok = _ctx_ptr(host_ctx)[unsafe_offset=0].stage.hotswap_surface_shader_spirv(
        name,
        shader_id,
        spv,
        spv_rt,
    )
    return 1 if ok else 0


def _c_paint(ctx: Int, create: Int32, chars: Int, length: Int, x: Int, y: Int,
             w: Int, h: Int, data: Int, count: Int) abi("C") -> Int:
    if ctx == 0 or data == 0 or chars == 0 or w <= 0 or h <= 0 or w > 16384 or h > 16384 or w > 40_000_000 // h or count != w*h:
        return -1
    var name = _read_c_str(Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=chars), length)
    var p = Pointer[UInt32, ImmutAnyOrigin](unsafe_from_address=data)
    var pixels = List[UInt32](capacity=count)
    for i in range(count):
        pixels.append(p[unsafe_offset=i])
    return _ctx_ptr(ctx)[].stage._paint_pixels(name, pixels, w, h, x, y, create != 0)


def _c_upload_procedural_texture(
    host_ctx: Int,
    px_ptr: Pointer[UInt32, ImmutAnyOrigin],
    px_len: Int,
    w: Int,
    h: Int,
    kind: Int,
    srgb: Int32,
    generate_mips: Int32,
) abi("C") -> Int:
    if host_ctx == 0 or Int(px_ptr) == 0 or px_len <= 0 or w <= 0 or h <= 0 or px_len < w * h:
        return -1
    var pixels = List[UInt32](capacity=px_len)
    for i in range(px_len):
        pixels.append(px_ptr[unsafe_offset=i])
    return _ctx_ptr(host_ctx)[unsafe_offset=0].stage.upload_procedural_texture(
        pixels, w, h, kind, srgb=(srgb != 0), generate_mips=(generate_mips != 0)
    )


def _c_sun(
    host_ctx: Int, az: Float32, el: Float32, r: Float32, g: Float32, b: Float32, intensity: Float32
) abi("C") -> None:
    if host_ctx != 0:
        _ctx_ptr(host_ctx)[unsafe_offset=0].stage.sun(az, el, Vec3(r, g, b), intensity)


def _c_sun_direction(host_ctx: Int, az: Float32, el: Float32) abi("C") -> None:
    if host_ctx != 0:
        _ctx_ptr(host_ctx)[unsafe_offset=0].stage.sun_direction(az, el)


def _c_sun_azimuth(host_ctx: Int) abi("C") -> Float32:
    return _ctx_ptr(host_ctx)[unsafe_offset=0].stage.sun_azimuth() if host_ctx != 0 else Float32(38.0)


def _c_sun_elevation(host_ctx: Int) abi("C") -> Float32:
    return _ctx_ptr(host_ctx)[unsafe_offset=0].stage.sun_elevation() if host_ctx != 0 else Float32(22.0)


def _c_point_light(
    host_ctx: Int, px: Float32, py: Float32, pz: Float32, r: Float32, g: Float32, b: Float32, intensity: Float32, radius: Float32
) abi("C") -> Int:
    if host_ctx == 0:
        return -1
    return _ctx_ptr(host_ctx)[unsafe_offset=0].stage.point_light(Vec3(px, py, pz), Vec3(r, g, b), intensity, radius)


def _c_spot_light(
    host_ctx: Int,
    px: Float32,
    py: Float32,
    pz: Float32,
    tx: Float32,
    ty: Float32,
    tz: Float32,
    r: Float32,
    g: Float32,
    b: Float32,
    intensity: Float32,
    radius: Float32,
    inner_deg: Float32,
    outer_deg: Float32,
) abi("C") -> Int:
    if host_ctx == 0:
        return -1
    return _ctx_ptr(host_ctx)[unsafe_offset=0].stage.spot_light(
        Vec3(px, py, pz), Vec3(tx, ty, tz), Vec3(r, g, b), intensity, radius, inner_deg, outer_deg
    )


def _c_water_plane(
    host_ctx: Int,
    y: Float32,
    ar: Float32,
    ag: Float32,
    ab: Float32,
    wave_scale: Float32,
    foam: Float32,
    min_x: Float32,
    min_z: Float32,
    max_x: Float32,
    max_z: Float32,
) abi("C") -> None:
    if host_ctx != 0:
        _ctx_ptr(host_ctx)[unsafe_offset=0].stage.water_plane(
            y=y,
            absorption=Vec3(ar, ag, ab),
            wave_scale=wave_scale,
            foam=foam,
            bounds_min_xz=(min_x, min_z),
            bounds_max_xz=(max_x, max_z),
        )


def _c_particles(
    host_ctx: Int,
    preset_ptr: Pointer[UInt8, ImmutAnyOrigin],
    preset_len: Int,
    px: Float32,
    py: Float32,
    pz: Float32,
    rate: Float32,
    scale: Float32,
) abi("C") -> Int:
    if host_ctx == 0:
        return -1
    return _ctx_ptr(host_ctx)[unsafe_offset=0].stage.particles(_read_c_str(preset_ptr, preset_len), Vec3(px, py, pz), rate, scale)


def _c_frame_all(host_ctx: Int, padding: Float32) abi("C") -> None:
    if host_ctx == 0:
        return
    ref ctx = _ctx_ptr(host_ctx)[unsafe_offset=0]
    var st_opt = ctx.stage.app.resources.get_ptr[StageStateResource]()
    if ctx.in_reload and st_opt and st_opt.value()[unsafe_offset=0].camera_explicitly_set:
        return
    ctx.stage.frame_all(padding)


def _c_set_orthographic(host_ctx: Int, height: Float32) abi("C") -> Int32:
    if host_ctx == 0:
        return 0
    ref ctx = _ctx_ptr(host_ctx)[]
    if ctx.in_reload and height > 0 and height == ctx.authored_projection:
        return 1
    var ok = ctx.stage.set_orthographic(height)
    if ok and ctx.building_scene:
        ctx.authored_projection = height
    return Int32(ok)


def _c_set_perspective(host_ctx: Int, fov_deg: Float32) abi("C") -> None:
    if host_ctx != 0:
        ref ctx = _ctx_ptr(host_ctx)[]
        if ctx.in_reload and -fov_deg == ctx.authored_projection:
            return
        ctx.stage.set_perspective(fov_deg)
        if ctx.building_scene:
            ctx.authored_projection = -fov_deg


def _c_set_camera_controls(host_ctx: Int, enabled: Int32) abi("C") -> None:
    if host_ctx != 0:
        _ctx_ptr(host_ctx)[].stage.set_camera_controls(enabled != 0)


def _c_set_light(host_ctx: Int, handle: Int, r: Float32, g: Float32, b: Float32, intensity: Float32) abi("C") -> Int32:
    if host_ctx == 0:
        return 0
    return Int32(_ctx_ptr(host_ctx)[].stage.set_light(handle, Vec3(r, g, b), intensity))


def _c_set_background(host_ctx: Int, r: Float32, g: Float32, b: Float32) abi("C") -> None:
    if host_ctx != 0:
        _ctx_ptr(host_ctx)[].stage.set_background(Vec3(r, g, b))


def _c_use_sky_background(host_ctx: Int) abi("C") -> None:
    if host_ctx != 0:
        _ctx_ptr(host_ctx)[].stage.use_sky_background()


def _c_set_environment_map(ctx: Int, path: Pointer[UInt8, ImmutAnyOrigin], n: Int) abi("C") -> Int32:
    return Int32(_ctx_ptr(ctx)[].stage.set_environment_map(_read_c_str(path,n))) if ctx != 0 else 0


def _c_set_environment_intensity(host_ctx: Int, intensity: Float32) abi("C") -> None:
    if host_ctx != 0:
        _ctx_ptr(host_ctx)[].stage.set_environment_intensity(intensity)


def _c_set_exposure(host_ctx: Int, exposure: Float32) abi("C") -> None:
    if host_ctx != 0:
        _ctx_ptr(host_ctx)[].stage.set_exposure(exposure)


def _c_set_bloom(host_ctx: Int, intensity: Float32, threshold: Float32) abi("C") -> Int32:
    if host_ctx == 0:
        return 0
    return Int32(_ctx_ptr(host_ctx)[].stage.set_bloom(intensity, threshold))


def _c_set_camera(
    host_ctx: Int, ex: Float32, ey: Float32, ez: Float32, tx: Float32, ty: Float32, tz: Float32, fov_deg: Float32
) abi("C") -> None:
    if host_ctx != 0:
        ref ctx = _ctx_ptr(host_ctx)[]
        var eye = Vec3(ex, ey, ez)
        var target = Vec3(tx, ty, tz)
        # Rebuilding an unchanged camera declaration must retain the artist's orbit.
        if ctx.in_reload and fov_deg == ctx.authored_fov and (eye - ctx.authored_eye).length_squared() == 0 and (target - ctx.authored_target).length_squared() == 0:
            return
        ctx.stage.set_camera(eye, target, fov_deg)
        if ctx.building_scene:
            ctx.authored_eye = eye
            ctx.authored_target = target
            ctx.authored_fov = fov_deg


def _c_camera_fov(host_ctx: Int) abi("C") -> Float32:
    return _ctx_ptr(host_ctx)[].stage.camera_view().fov_deg if host_ctx != 0 else Float32(55)


def _c_camera_ortho_height(host_ctx: Int) abi("C") -> Float32:
    return _ctx_ptr(host_ctx)[].stage.camera_view().ortho_height if host_ctx != 0 else Float32(0)


def _c_camera_eye(host_ctx: Int, out_xyz_ptr: Pointer[Float32, MutAnyOrigin]) abi("C") -> None:
    if host_ctx == 0 or Int(out_xyz_ptr) == 0:
        return
    var v = _ctx_ptr(host_ctx)[unsafe_offset=0].stage.camera_eye()
    out_xyz_ptr[unsafe_offset=0] = v.x
    out_xyz_ptr[unsafe_offset=1] = v.y
    out_xyz_ptr[unsafe_offset=2] = v.z


def _c_camera_target(host_ctx: Int, out_xyz_ptr: Pointer[Float32, MutAnyOrigin]) abi("C") -> None:
    if host_ctx == 0 or Int(out_xyz_ptr) == 0:
        return
    var v = _ctx_ptr(host_ctx)[unsafe_offset=0].stage.camera_target()
    out_xyz_ptr[unsafe_offset=0] = v.x
    out_xyz_ptr[unsafe_offset=1] = v.y
    out_xyz_ptr[unsafe_offset=2] = v.z


def _c_tweak_number(
    host_ctx: Int,
    name_ptr: Pointer[UInt8, ImmutAnyOrigin],
    name_len: Int,
    default: Float32,
    min_value: Float32,
    max_value: Float32,
    step: Float32,
) abi("C") -> Int:
    if host_ctx == 0:
        return -1
    ref ctx = _ctx_ptr(host_ctx)[unsafe_offset=0]
    ctx._sync_ui_tweak_overrides()
    var name = _read_c_str(name_ptr, name_len)
    var tw_opt = ctx.stage.app.resources.get_ptr_mut[TweakPanel]()
    if not tw_opt:
        return -1
    ref tw = tw_opt.value()[unsafe_offset=0]
    var idx = tw.find(name)
    if idx >= 0:
        var lo = min(min_value, max_value)
        var hi = max(min_value, max_value)
        var new_def = max(lo, min(hi, default))
        var keep_override = ctx._is_overridden(name) or abs(tw.tweaks[idx].value - tw.tweaks[idx].default) > Float32(1e-6)
        tw.tweaks[idx].min_value = lo
        tw.tweaks[idx].max_value = hi
        tw.tweaks[idx].step = max(Float32(0), step)
        tw.tweaks[idx].default = new_def
        if keep_override:
            tw.tweaks[idx].value = max(lo, min(hi, tw.tweaks[idx].value))
        else:
            tw.tweaks[idx].value = new_def
        return idx
    return tw.number(name, default, min_value, max_value, step)


def _c_tweak_int(
    host_ctx: Int, name_ptr: Pointer[UInt8, ImmutAnyOrigin], name_len: Int, default: Int, min_value: Int, max_value: Int
) abi("C") -> Int:
    if host_ctx == 0:
        return -1
    ref ctx = _ctx_ptr(host_ctx)[unsafe_offset=0]
    ctx._sync_ui_tweak_overrides()
    var name = _read_c_str(name_ptr, name_len)
    var tw_opt = ctx.stage.app.resources.get_ptr_mut[TweakPanel]()
    if not tw_opt:
        return -1
    ref tw = tw_opt.value()[unsafe_offset=0]
    var idx = tw.find(name)
    if idx >= 0:
        var lo = Float32(min(min_value, max_value))
        var hi = Float32(max(min_value, max_value))
        var new_def = max(lo, min(hi, Float32(default)))
        var keep_override = ctx._is_overridden(name) or abs(tw.tweaks[idx].value - tw.tweaks[idx].default) > Float32(1e-6)
        tw.tweaks[idx].min_value = lo
        tw.tweaks[idx].max_value = hi
        tw.tweaks[idx].step = Float32(1)
        tw.tweaks[idx].default = new_def
        if keep_override:
            tw.tweaks[idx].value = max(lo, min(hi, tw.tweaks[idx].value))
        else:
            tw.tweaks[idx].value = new_def
        return idx
    return tw.integer(name, default, min_value, max_value)


def _c_tweak_toggle(host_ctx: Int, name_ptr: Pointer[UInt8, ImmutAnyOrigin], name_len: Int, default: Int32) abi("C") -> Int:
    if host_ctx == 0:
        return -1
    ref ctx = _ctx_ptr(host_ctx)[unsafe_offset=0]
    ctx._sync_ui_tweak_overrides()
    var name = _read_c_str(name_ptr, name_len)
    var tw_opt = ctx.stage.app.resources.get_ptr_mut[TweakPanel]()
    if not tw_opt:
        return -1
    ref tw = tw_opt.value()[unsafe_offset=0]
    var idx = tw.find(name)
    if idx >= 0:
        var new_def = Float32(1) if default != 0 else Float32(0)
        var keep_override = ctx._is_overridden(name) or abs(tw.tweaks[idx].value - tw.tweaks[idx].default) > Float32(1e-6)
        tw.tweaks[idx].default = new_def
        if not keep_override:
            tw.tweaks[idx].value = new_def
        return idx
    return tw.toggle(name, default != 0)


def _c_tweak_choice(
    host_ctx: Int,
    name_ptr: Pointer[UInt8, ImmutAnyOrigin],
    name_len: Int,
    opts_ptr: Pointer[UInt8, ImmutAnyOrigin],
    opts_len: Int,
    default: Int,
) abi("C") -> Int:
    if host_ctx == 0:
        return -1
    ref ctx = _ctx_ptr(host_ctx)[unsafe_offset=0]
    ctx._sync_ui_tweak_overrides()
    var name = _read_c_str(name_ptr, name_len)
    var options = List[String]()
    if Int(opts_ptr) != 0 and opts_len > 0:
        var cur = List[UInt8]()
        for i in range(opts_len):
            var b = opts_ptr[unsafe_offset=i]
            if b == 0:
                options.append(String(unsafe_from_utf8=cur))
                cur = List[UInt8]()
            else:
                cur.append(b)
        if len(cur) > 0:
            options.append(String(unsafe_from_utf8=cur))
    var tw_opt = ctx.stage.app.resources.get_ptr_mut[TweakPanel]()
    if not tw_opt:
        return -1
    ref tw = tw_opt.value()[unsafe_offset=0]
    var idx = tw.find(name)
    if idx >= 0:
        var n = max(1, len(options))
        var new_def = Float32(max(0, min(n - 1, default)))
        var keep_override = ctx._is_overridden(name) or abs(tw.tweaks[idx].value - tw.tweaks[idx].default) > Float32(1e-6)
        tw.tweaks[idx].options = options^
        tw.tweaks[idx].min_value = Float32(0)
        tw.tweaks[idx].max_value = Float32(n - 1)
        tw.tweaks[idx].default = new_def
        if keep_override:
            tw.tweaks[idx].value = max(Float32(0), min(Float32(n - 1), tw.tweaks[idx].value))
        else:
            tw.tweaks[idx].value = new_def
        return idx
    return tw.choice(name, options^, default)


def _c_tweak_action(host_ctx: Int, name_ptr: Pointer[UInt8, ImmutAnyOrigin], name_len: Int) abi("C") -> Int:
    if host_ctx == 0:
        return -1
    return _ctx_ptr(host_ctx)[unsafe_offset=0].stage.tweak_action(_read_c_str(name_ptr, name_len))


def _c_tweak_get(host_ctx: Int, name_ptr: Pointer[UInt8, ImmutAnyOrigin], name_len: Int) abi("C") -> Float32:
    if host_ctx == 0:
        return Float32(0.0)
    return _ctx_ptr(host_ctx)[unsafe_offset=0].stage.tweak_get(_read_c_str(name_ptr, name_len))


def _c_tweak_get_int(host_ctx: Int, name_ptr: Pointer[UInt8, ImmutAnyOrigin], name_len: Int) abi("C") -> Int:
    if host_ctx == 0:
        return 0
    return _ctx_ptr(host_ctx)[unsafe_offset=0].stage.tweak_get_int(_read_c_str(name_ptr, name_len))


def _c_tweak_on(host_ctx: Int, name_ptr: Pointer[UInt8, ImmutAnyOrigin], name_len: Int) abi("C") -> Int32:
    if host_ctx == 0:
        return Int32(0)
    return Int32(1) if _ctx_ptr(host_ctx)[unsafe_offset=0].stage.tweak_on(_read_c_str(name_ptr, name_len)) else Int32(0)


def _c_tweak_option(
    host_ctx: Int, name_ptr: Pointer[UInt8, ImmutAnyOrigin], name_len: Int, out_ptr: Pointer[UInt8, MutAnyOrigin], out_cap: Int
) abi("C") -> Int:
    if host_ctx == 0:
        return 0
    return _write_c_str(_ctx_ptr(host_ctx)[unsafe_offset=0].stage.tweak_option(_read_c_str(name_ptr, name_len)), out_ptr, out_cap)


def _c_tweak_fired(host_ctx: Int, name_ptr: Pointer[UInt8, ImmutAnyOrigin], name_len: Int) abi("C") -> Int32:
    if host_ctx == 0:
        return Int32(0)
    return Int32(1) if _ctx_ptr(host_ctx)[unsafe_offset=0].stage.tweak_fired(_read_c_str(name_ptr, name_len)) else Int32(0)


def _c_tweak_press(host_ctx: Int, name_ptr: Pointer[UInt8, ImmutAnyOrigin], name_len: Int) abi("C") -> None:
    if host_ctx != 0:
        _ctx_ptr(host_ctx)[unsafe_offset=0].stage.tweak_press(_read_c_str(name_ptr, name_len))


def _c_tweak_set(host_ctx: Int, name_ptr: Pointer[UInt8, ImmutAnyOrigin], name_len: Int, value: Float32) abi("C") -> Int32:
    if host_ctx == 0:
        return Int32(0)
    ref ctx = _ctx_ptr(host_ctx)[unsafe_offset=0]
    var name = _read_c_str(name_ptr, name_len)
    var ok = ctx.stage.tweak_set(name, value)
    if ok:
        ctx.overridden_tweaks[name] = True
        var tw_opt = ctx.stage.app.resources.get_ptr[TweakPanel]()
        if tw_opt:
            ctx.last_tweak_revision = tw_opt.value()[unsafe_offset=0].revision
    return Int32(1) if ok else Int32(0)


def _c_tweak_load(host_ctx: Int) abi("C") -> Int:
    if host_ctx == 0:
        return 0
    ref ctx = _ctx_ptr(host_ctx)[unsafe_offset=0]
    var n = ctx.stage.tweak_load()
    var tw_opt = ctx.stage.app.resources.get_ptr[TweakPanel]()
    if tw_opt:
        ref tw = tw_opt.value()[unsafe_offset=0]
        var raw = read_bytes(tw.path)
        if len(raw) > 0:
            var text = String(unsafe_from_utf8=raw)
            for raw_line in text.split("\n"):
                var line = String(String(raw_line).strip())
                if line.byte_length() == 0 or line.startswith("#"):
                    continue
                var eq = line.find("=")
                if eq > 0:
                    var key = String(String(line[byte=0:eq]).strip())
                    if tw.find(key) >= 0:
                        ctx.overridden_tweaks[key] = True
        ctx.last_tweak_revision = tw.revision
    return n


def _obj_name_of(ctx: Int, handle: Int, out_ptr: Pointer[UInt8, MutAnyOrigin], capacity: Int) abi("C") -> Int:
    var name = _ctx_ptr(ctx)[].stage.name_of(handle)
    if capacity <= 0:
        return name.byte_length()
    return _write_c_str(name, out_ptr, capacity)


def _obj_set_name(ctx: Int, handle: Int, name_ptr: Pointer[UInt8, ImmutAnyOrigin], name_len: Int) abi("C") -> Int32:
    return Int32(_ctx_ptr(ctx)[].stage.set_name(handle, _read_c_str(name_ptr, name_len)))


def _obj_find(ctx: Int, name_ptr: Pointer[UInt8, ImmutAnyOrigin], name_len: Int) abi("C") -> Int:
    return _ctx_ptr(ctx)[].stage.find(_read_c_str(name_ptr, name_len))


def _obj_parent_of(ctx: Int, handle: Int) abi("C") -> Int:
    return _ctx_ptr(ctx)[].stage.parent_of(handle)


def _obj_children(ctx: Int, handle: Int, out_ptr: Pointer[Int, MutAnyOrigin], capacity: Int) abi("C") -> Int:
    var children = _ctx_ptr(ctx)[].stage.children(handle)
    for i in range(min(capacity, len(children))):
        out_ptr[unsafe_offset=i] = children[i]
    return len(children)


def _obj_position(ctx: Int, handle: Int, out_ptr: Pointer[Vec3, MutAnyOrigin]) abi("C") -> None:
    out_ptr[] = _ctx_ptr(ctx)[].stage.position(handle)


def _obj_rotation(ctx: Int, handle: Int, out_ptr: Pointer[Vec3, MutAnyOrigin]) abi("C") -> None:
    out_ptr[] = _ctx_ptr(ctx)[].stage.rotation(handle)


def _obj_scale(ctx: Int, handle: Int, out_ptr: Pointer[Vec3, MutAnyOrigin]) abi("C") -> None:
    out_ptr[] = _ctx_ptr(ctx)[].stage.scale(handle)


def _obj_world_position(ctx: Int, handle: Int, out_ptr: Pointer[Vec3, MutAnyOrigin]) abi("C") -> None:
    out_ptr[] = _ctx_ptr(ctx)[].stage.world_position(handle)


def _obj_visible(ctx: Int, handle: Int) abi("C") -> Int32:
    return Int32(_ctx_ptr(ctx)[].stage.visible(handle))


def _obj_set_visible(ctx: Int, handle: Int, value: Int32) abi("C") -> Int32:
    return Int32(_ctx_ptr(ctx)[].stage.set_visible(handle, value != 0))


def _obj_reparent(ctx: Int, handle: Int, new_parent: Int) abi("C") -> Int32:
    return Int32(_ctx_ptr(ctx)[].stage.reparent(handle, new_parent))


def _obj_remove(ctx: Int, handle: Int) abi("C") -> Int32:
    return Int32(_ctx_ptr(ctx)[].stage.remove(handle))


def _obj_state_get(ctx: Int, name_ptr: Pointer[UInt8, ImmutAnyOrigin], name_len: Int, default: Float32) abi("C") -> Float32:
    return _ctx_ptr(ctx)[].stage.state_get(_read_c_str(name_ptr, name_len), default)


def _obj_state_set(ctx: Int, name_ptr: Pointer[UInt8, ImmutAnyOrigin], name_len: Int, value: Float32) abi("C") -> None:
    _ctx_ptr(ctx)[].stage.state_set(_read_c_str(name_ptr, name_len), value)


def _obj_pointer_x(ctx: Int) abi("C") -> Float32:
    return _ctx_ptr(ctx)[].stage.pointer_x()


def _obj_pointer_y(ctx: Int) abi("C") -> Float32:
    return _ctx_ptr(ctx)[].stage.pointer_y()


def _obj_pointer_clicked(ctx: Int, button: Int) abi("C") -> Int32:
    return Int32(_ctx_ptr(ctx)[].stage.pointer_clicked(button))


def _obj_pointer_down(ctx: Int, button: Int) abi("C") -> Int32:
    return Int32(_ctx_ptr(ctx)[].stage.pointer_down(button))


def _obj_key_pressed(ctx: Int, key: Int) abi("C") -> Int32:
    return Int32(_ctx_ptr(ctx)[].stage.key_pressed(key))


def _obj_key_down(ctx: Int, key: Int) abi("C") -> Int32:
    return Int32(_ctx_ptr(ctx)[].stage.key_down(key))


def _obj_pick(ctx: Int, x: Float32, y: Float32, out_ptr: Pointer[StageHit, MutAnyOrigin]) abi("C") -> None:
    out_ptr[] = _ctx_ptr(ctx)[].stage.pick(x, y)

def _c_tweak_save(host_ctx: Int) abi("C") -> Int32:
    if host_ctx == 0:
        return Int32(0)
    return Int32(1) if _ctx_ptr(host_ctx)[unsafe_offset=0].stage.tweak_save() else Int32(0)


def _c_tweak_changed(
    host_ctx: Int, name_ptr: Pointer[UInt8, ImmutAnyOrigin], name_len: Int
) abi("C") -> Int32:
    if host_ctx == 0:
        return Int32(0)
    var name = _read_c_str(name_ptr, name_len)
    return Int32(1) if _ctx_ptr(host_ctx)[unsafe_offset=0].stage.tweak_changed(name) else Int32(0)


def _c_state_get_i64(
    host_ctx: Int, name_ptr: Pointer[UInt8, ImmutAnyOrigin], name_len: Int, default: Int64
) abi("C") -> Int64:
    if host_ctx == 0:
        return default
    return _ctx_ptr(host_ctx)[unsafe_offset=0].stage.state_get_i64(_read_c_str(name_ptr, name_len), default)


def _c_state_set_i64(
    host_ctx: Int, name_ptr: Pointer[UInt8, ImmutAnyOrigin], name_len: Int, value: Int64
) abi("C") -> None:
    if host_ctx != 0:
        _ctx_ptr(host_ctx)[unsafe_offset=0].stage.state_set_i64(_read_c_str(name_ptr, name_len), value)


def _c_state_get_bytes(
    host_ctx: Int, out_ptr: Pointer[UInt8, MutAnyOrigin], out_cap: Int
) abi("C") -> Int:
    if host_ctx == 0:
        return 0
    ref blob = _ctx_ptr(host_ctx)[unsafe_offset=0].stage._state().state_blob
    var total = len(blob)
    if Int(out_ptr) == 0 or out_cap <= 0:
        return total
    var n = min(total, out_cap)
    for i in range(n):
        out_ptr[unsafe_offset=i] = blob[i]
    return n


def _c_state_set_bytes(
    host_ctx: Int, data_ptr: Pointer[UInt8, ImmutAnyOrigin], data_len: Int
) abi("C") -> None:
    if host_ctx == 0:
        return
    var buf = List[UInt8](capacity=max(0, data_len))
    if Int(data_ptr) != 0 and data_len > 0:
        for i in range(data_len):
            buf.append(data_ptr[unsafe_offset=i])
    _ctx_ptr(host_ctx)[unsafe_offset=0].stage._state().state_blob = buf^


def _c_load_splats(
    host_ctx: Int,
    path_ptr: Pointer[UInt8, ImmutAnyOrigin],
    path_len: Int,
    max_sh_degree: Int,
    pos: Vec3,
    rot_deg: Vec3,
    scale: Vec3,
    parent: Int,
    name_ptr: Pointer[UInt8, ImmutAnyOrigin],
    name_len: Int,
) abi("C") -> Int:
    if host_ctx == 0 or Int(path_ptr) == 0 or path_len <= 0:
        return -1
    var path = _read_c_str(path_ptr, path_len)
    var name = _read_c_str(name_ptr, name_len) if (Int(name_ptr) != 0 and name_len > 0) else String("")
    return _ctx_ptr(host_ctx)[unsafe_offset=0].stage.load_splats(
        path,
        max_sh_degree=max_sh_degree,
        pos=pos,
        rot_deg=rot_deg,
        scale=scale,
        parent=parent,
        name=name,
    )


def _c_add_gaussian_splats(
    host_ctx: Int,
    flat_ptr: Pointer[Float32, ImmutAnyOrigin],
    splat_count: Int,
    floats_per_splat: Int,
    max_sh_degree: Int,
    pos: Vec3,
    rot_deg: Vec3,
    scale: Vec3,
    parent: Int,
    name_ptr: Pointer[UInt8, ImmutAnyOrigin],
    name_len: Int,
) abi("C") -> Int:
    if host_ctx == 0 or Int(flat_ptr) == 0 or splat_count <= 0 or floats_per_splat < GUEST_3DGS_STRIDE_FLOATS:
        return -1
    var splats = List[GaussianSplat3D](capacity=splat_count)
    for i in range(splat_count):
        var base = i * floats_per_splat
        var sp_pos = Vec3(
            flat_ptr[unsafe_offset=base + 0],
            flat_ptr[unsafe_offset=base + 1],
            flat_ptr[unsafe_offset=base + 2],
        )
        var op = flat_ptr[unsafe_offset=base + 3]
        var rot = Quat(
            flat_ptr[unsafe_offset=base + 4],
            flat_ptr[unsafe_offset=base + 5],
            flat_ptr[unsafe_offset=base + 6],
            flat_ptr[unsafe_offset=base + 7],
        )
        var sp_scale = Vec3(
            flat_ptr[unsafe_offset=base + 8],
            flat_ptr[unsafe_offset=base + 9],
            flat_ptr[unsafe_offset=base + 10],
        )
        var deg = Int(bitcast[DType.uint32](flat_ptr[unsafe_offset=base + 11]) & UInt32(3))
        var dc = Vec3(
            flat_ptr[unsafe_offset=base + 12],
            flat_ptr[unsafe_offset=base + 13],
            flat_ptr[unsafe_offset=base + 14],
        )
        var rest = ShRest45(Float32(0.0))
        for k in range(45):
            rest[k] = flat_ptr[unsafe_offset=base + 15 + k]
        splats.append(GaussianSplat3D(sp_pos, sp_scale, rot, op, dc, rest, deg))
    var name = _read_c_str(name_ptr, name_len) if (Int(name_ptr) != 0 and name_len > 0) else String("gaussian_splats")
    return _ctx_ptr(host_ctx)[unsafe_offset=0].stage.add_gaussian_splats(
        splats,
        max_sh_degree=max_sh_degree,
        pos=pos,
        rot_deg=rot_deg,
        scale=scale,
        parent=parent,
        name=name,
    )


# BEGIN GENERATED SKETCH BRIDGE V6 (tools/gen_sketch_bridge.py)
def _c_v6_set_hdri(
    host_ctx: Int,
    path_ptr: Pointer[UInt8, ImmutAnyOrigin],
    path_len: Int,
    rotation_deg: Float32,
    intensity: Float32,
    show_background: Int32,
) abi("C") -> Int32:
    var p = _read_c_str(path_ptr, path_len)
    return Int32(1) if _ctx_ptr(host_ctx)[unsafe_offset=0].stage.set_hdri(
        p, rotation_deg=rotation_deg, intensity=intensity, show_background=show_background != 0
    ) else Int32(0)


def _c_v6_set_clouds(
    host_ctx: Int, coverage: Float32, wind_velocity: Vec3, altitude_km: Float32
) abi("C") -> Int32:
    return Int32(1) if _ctx_ptr(host_ctx)[unsafe_offset=0].stage.set_clouds(
        coverage, wind_velocity=wind_velocity, altitude_km=altitude_km
    ) else Int32(0)


def _c_v6_set_path_tracer(
    host_ctx: Int,
    enabled: Int32,
    samples_per_pixel: Int,
    max_bounces: Int,
    aperture_fstop: Float32,
    focus_distance_m: Float32,
    shutter_seconds: Float32,
) abi("C") -> Int32:
    return Int32(1) if _ctx_ptr(host_ctx)[unsafe_offset=0].stage.set_path_tracer(
        enabled != 0,
        samples_per_pixel=samples_per_pixel,
        max_bounces=max_bounces,
        aperture_fstop=aperture_fstop,
        focus_distance_m=focus_distance_m,
        shutter_seconds=shutter_seconds,
    ) else Int32(0)


def _c_v6_add_3dtiles_tileset(
    host_ctx: Int,
    path_ptr: Pointer[UInt8, ImmutAnyOrigin],
    path_len: Int,
    sse_threshold_px: Float32,
    max_resident_tiles: Int,
) abi("C") -> Int:
    var p = _read_c_str(path_ptr, path_len)
    return _ctx_ptr(host_ctx)[unsafe_offset=0].stage.add_3dtiles_tileset(
        p, sse_threshold_px=sse_threshold_px, max_resident_tiles=max_resident_tiles
    )


def _c_v6_add_virtual_mesh(
    host_ctx: Int,
    path_ptr: Pointer[UInt8, ImmutAnyOrigin],
    path_len: Int,
    budget_bytes: Int,
    error_threshold_px: Float32,
) abi("C") -> Int:
    var p = _read_c_str(path_ptr, path_len)
    return _ctx_ptr(host_ctx)[unsafe_offset=0].stage.add_virtual_mesh(
        p, budget_bytes=budget_bytes, error_threshold_px=error_threshold_px
    )


def _c_v6_streaming_stats(host_ctx: Int, out_ptr: Pointer[GuestStreamingStats, MutAnyOrigin]) abi("C") -> None:
    if Int(out_ptr) == 0:
        return
    var st = _ctx_ptr(host_ctx)[unsafe_offset=0].stage.streaming_stats()
    out_ptr[unsafe_offset=0] = GuestStreamingStats(
        tileset_count=st.tileset_count,
        virtual_mesh_count=st.virtual_mesh_count,
        resident_tile_count=st.resident_tile_count,
        resident_cluster_count=st.resident_cluster_count,
        total_tile_loads=st.total_tile_loads,
        total_tile_evictions=st.total_tile_evictions,
        total_cluster_loads=st.total_cluster_loads,
        total_cluster_evictions=st.total_cluster_evictions,
        bytes_resident=st.bytes_resident,
        active_draw_meshes=st.active_draw_meshes,
        last_cut_frame=st.last_cut_frame,
    )


def _c_v6_streaming_loaded_mesh_ids(
    host_ctx: Int, out_ptr: Pointer[Int, MutAnyOrigin], out_cap: Int
) abi("C") -> Int:
    var ids = _ctx_ptr(host_ctx)[unsafe_offset=0].stage.streaming_loaded_mesh_ids()
    if Int(out_ptr) == 0 or out_cap <= 0:
        return len(ids)
    var n = min(len(ids), out_cap)
    for i in range(n):
        out_ptr[unsafe_offset=i] = ids[i]
    return n


def _c_v6_resident_cluster_ids(
    host_ctx: Int, vm_handle: Int, out_ptr: Pointer[Int, MutAnyOrigin], out_cap: Int
) abi("C") -> Int:
    var ids = _ctx_ptr(host_ctx)[unsafe_offset=0].stage.resident_cluster_ids(vm_handle)
    if Int(out_ptr) == 0 or out_cap <= 0:
        return len(ids)
    var n = min(len(ids), out_cap)
    for i in range(n):
        out_ptr[unsafe_offset=i] = ids[i]
    return n


def _c_v6_clear(host_ctx: Int) abi("C") -> None:
    _ctx_ptr(host_ctx)[unsafe_offset=0].stage.clear()


def _c_v6_set_cdl_grade(
    host_ctx: Int, slope: Vec3, offset: Vec3, power: Vec3, enabled: Int32
) abi("C") -> None:
    _ctx_ptr(host_ctx)[unsafe_offset=0].stage.set_cdl_grade(
        slope=slope, offset=offset, power=power, enabled=enabled != 0
    )


def _c_v6_set_lut3d_preset(
    host_ctx: Int, name_ptr: Pointer[UInt8, ImmutAnyOrigin], name_len: Int, intensity: Float32
) abi("C") -> Int:
    var name = _read_c_str(name_ptr, name_len)
    return _ctx_ptr(host_ctx)[unsafe_offset=0].stage.set_lut3d_preset(name, intensity=intensity)


def _c_v6_clear_lut3d(host_ctx: Int) abi("C") -> None:
    _ctx_ptr(host_ctx)[unsafe_offset=0].stage.clear_lut3d()


def _c_v6_export_flscn(
    host_ctx: Int, path_ptr: Pointer[UInt8, ImmutAnyOrigin], path_len: Int
) abi("C") -> Int32:
    var p = _read_c_str(path_ptr, path_len)
    try:
        return Int32(1) if _ctx_ptr(host_ctx)[unsafe_offset=0].stage.export_flscn(p) else Int32(0)
    except:
        return Int32(0)


def _c_v6_export_web_tweaks_json(
    host_ctx: Int, out_ptr: Pointer[UInt8, MutAnyOrigin], out_cap: Int
) abi("C") -> Int:
    var js = _ctx_ptr(host_ctx)[unsafe_offset=0].stage.export_web_tweaks_json()
    var b = js.as_bytes()
    if Int(out_ptr) == 0 or out_cap <= 0:
        return len(b)
    var n = min(len(b), out_cap)
    for i in range(n):
        out_ptr[unsafe_offset=i] = b[i]
    return n


def _c_v6_enable_audio(
    host_ctx: Int, start_rt: Int32, sample_rate: Int, quantum_frames: Int
) abi("C") -> Int32:
    return Int32(1) if _ctx_ptr(host_ctx)[unsafe_offset=0].stage.enable_audio(
        start_rt=start_rt != 0, sample_rate=sample_rate, quantum_frames=quantum_frames
    ) else Int32(0)


def _c_v6_play_cycles(
    host_ctx: Int,
    code_ptr: Pointer[UInt8, ImmutAnyOrigin],
    code_len: Int,
    gain: Float32,
    bus_id: Int,
) abi("C") -> Int:
    var code = _read_c_str(code_ptr, code_len)
    return _ctx_ptr(host_ctx)[unsafe_offset=0].stage.play_cycles(code, gain=gain, bus_id=bus_id)


def _c_v6_set_room_convolution(
    host_ctx: Int, rt60_sec: Float32, predelay_ms: Float32, wet_mix: Float32
) abi("C") -> Int32:
    return Int32(1) if _ctx_ptr(host_ctx)[unsafe_offset=0].stage.set_room_convolution(
        rt60_sec=rt60_sec, predelay_ms=predelay_ms, wet_mix=wet_mix
    ) else Int32(0)


def _c_v6_hotswap_surface_shader_spirv(
    host_ctx: Int,
    name_ptr: Pointer[UInt8, ImmutAnyOrigin],
    name_len: Int,
    shader_id: Int,
    spv_ptr: Pointer[UInt32, ImmutAnyOrigin],
    spv_len: Int,
    rt_ptr: Pointer[UInt32, ImmutAnyOrigin],
    rt_len: Int,
) abi("C") -> Int32:
    var name = _read_c_str(name_ptr, name_len)
    var spv = List[UInt32](capacity=max(0, spv_len))
    if Int(spv_ptr) != 0 and spv_len > 0:
        for i in range(spv_len):
            spv.append(spv_ptr[unsafe_offset=i])
    var rt = List[UInt32](capacity=max(0, rt_len))
    if Int(rt_ptr) != 0 and rt_len > 0:
        for i in range(rt_len):
            rt.append(rt_ptr[unsafe_offset=i])
    return Int32(1) if _ctx_ptr(host_ctx)[unsafe_offset=0].stage.hotswap_surface_shader_spirv(
        name, shader_id, spv, rt
    ) else Int32(0)


def _c_v6_set_surface_shader_params_by_id(
    host_ctx: Int, shader_id: Int, params_ptr: Pointer[Float32, ImmutAnyOrigin]
) abi("C") -> Int32:
    if Int(params_ptr) == 0:
        return Int32(0)
    var block = ShaderParamBlock()
    for i in range(16):
        block.values[i] = params_ptr[unsafe_offset=i]
    return Int32(1) if _ctx_ptr(host_ctx)[unsafe_offset=0].stage.set_surface_shader_params_by_id(
        shader_id, block
    ) else Int32(0)


def _unpack_foliage_wind_and_tramples(
    wind_ptr: Pointer[UInt32, ImmutAnyOrigin],
    trample_ptr: Pointer[UInt32, ImmutAnyOrigin],
    trample_word_len: Int,
) -> FoliageFieldSystem:
    var sys = FoliageFieldSystem()
    if Int(wind_ptr) != 0:
        sys.wind = WindFieldState(
            direction_xz=Vec2(
                bitcast[DType.float32](wind_ptr[unsafe_offset=0]),
                bitcast[DType.float32](wind_ptr[unsafe_offset=1]),
            ),
            speed_mps=bitcast[DType.float32](wind_ptr[unsafe_offset=2]),
            gust_strength=bitcast[DType.float32](wind_ptr[unsafe_offset=3]),
            gust_frequency_hz=bitcast[DType.float32](wind_ptr[unsafe_offset=4]),
            gust_wavelength_m=bitcast[DType.float32](wind_ptr[unsafe_offset=5]),
            turbulence=bitcast[DType.float32](wind_ptr[unsafe_offset=6]),
            time_s=bitcast[DType.float32](wind_ptr[unsafe_offset=7]),
            prev_time_s=bitcast[DType.float32](wind_ptr[unsafe_offset=8]),
        )
    if Int(trample_ptr) != 0 and trample_word_len >= 1:
        var n_stamps = Int(trample_ptr[unsafe_offset=0])
        var max_fit = (trample_word_len - 1) // FOLIAGE_TRAMPLE_WORDS
        var count = min(max(0, n_stamps), max_fit)
        for i in range(count):
            var off = 1 + i * FOLIAGE_TRAMPLE_WORDS
            var cx = bitcast[DType.float32](trample_ptr[unsafe_offset=off + 0])
            var cy = bitcast[DType.float32](trample_ptr[unsafe_offset=off + 1])
            var cz = bitcast[DType.float32](trample_ptr[unsafe_offset=off + 2])
            var rad = bitcast[DType.float32](trample_ptr[unsafe_offset=off + 3])
            var vx = bitcast[DType.float32](trample_ptr[unsafe_offset=off + 4])
            var vz = bitcast[DType.float32](trample_ptr[unsafe_offset=off + 5])
            var strength = bitcast[DType.float32](trample_ptr[unsafe_offset=off + 6])
            sys.trample_stamps.append(TrampleStamp.make(Vec3(cx, cy, cz), rad, strength, Vec2(vx, vz)))
    return sys^


def _c_v6_set_foliage_field(
    host_ctx: Int,
    lod0_ptr: Pointer[UInt32, ImmutAnyOrigin],
    lod0_count: Int,
    lod1_ptr: Pointer[UInt32, ImmutAnyOrigin],
    lod1_count: Int,
    wind_ptr: Pointer[UInt32, ImmutAnyOrigin],
    trample_ptr: Pointer[UInt32, ImmutAnyOrigin],
    trample_word_len: Int,
) abi("C") -> Int:
    if host_ctx == 0:
        return 0
    var disp = FoliageFieldDispatch()
    if Int(lod0_ptr) != 0 and lod0_count > 0:
        var w0 = List[UInt32](capacity=lod0_count * FOLIAGE_INSTANCE_WORDS)
        for i in range(lod0_count * FOLIAGE_INSTANCE_WORDS):
            w0.append(lod0_ptr[unsafe_offset=i])
        for i in range(lod0_count):
            disp.lod0_instances.append(FoliageInstanceGpu.unpack_words(w0, i * FOLIAGE_INSTANCE_WORDS))
    if Int(lod1_ptr) != 0 and lod1_count > 0:
        var w1 = List[UInt32](capacity=lod1_count * FOLIAGE_INSTANCE_WORDS)
        for i in range(lod1_count * FOLIAGE_INSTANCE_WORDS):
            w1.append(lod1_ptr[unsafe_offset=i])
        for i in range(lod1_count):
            disp.lod1_instances.append(FoliageInstanceGpu.unpack_words(w1, i * FOLIAGE_INSTANCE_WORDS))
    disp.total_visible_blades = len(disp.lod0_instances) + len(disp.lod1_instances)
    var sys = _unpack_foliage_wind_and_tramples(wind_ptr, trample_ptr, trample_word_len)
    return _ctx_ptr(host_ctx)[unsafe_offset=0].stage.set_foliage_field(disp, sys)


def _c_v6_update_foliage_tramples(
    host_ctx: Int,
    wind_ptr: Pointer[UInt32, ImmutAnyOrigin],
    trample_ptr: Pointer[UInt32, ImmutAnyOrigin],
    trample_word_len: Int,
) abi("C") -> None:
    if host_ctx == 0:
        return
    var sys = _unpack_foliage_wind_and_tramples(wind_ptr, trample_ptr, trample_word_len)
    _ctx_ptr(host_ctx)[unsafe_offset=0].stage.update_foliage_tramples(sys)


def _c_v6_clear_foliage_field(host_ctx: Int) abi("C") -> None:
    _ctx_ptr(host_ctx)[unsafe_offset=0].stage.clear_foliage_field()


def _c_v6_resident_tile_uris(
    host_ctx: Int, tileset_handle: Int, out_ptr: Pointer[UInt8, MutAnyOrigin], out_cap: Int
) abi("C") -> Int:
    var uris = _ctx_ptr(host_ctx)[unsafe_offset=0].stage.resident_tile_uris(tileset_handle)
    var joined = String("")
    for i in range(len(uris)):
        if i > 0:
            joined += "\n"
        joined += uris[i]
    var b = joined.as_bytes()
    if Int(out_ptr) == 0 or out_cap <= 0:
        return len(b)
    var n = min(len(b), out_cap)
    for i in range(n):
        out_ptr[unsafe_offset=i] = b[i]
    return n


def _c_v6_add_splat_mesh(
    host_ctx: Int,
    mesh_span_ptr: Pointer[GuestMeshSpan, MutAnyOrigin],
    splat_ptr: Pointer[UInt32, ImmutAnyOrigin],
    splat_len: Int,
    mat_desc_ptr: Pointer[GuestMaterialDesc, MutAnyOrigin],
    pos: Vec3,
    rot_deg: Vec3,
    scale: Vec3,
    parent: Int,
    cast_shadows: Int32,
    name_ptr: Pointer[UInt8, ImmutAnyOrigin],
    name_len: Int,
) abi("C") -> Int:
    if host_ctx == 0:
        return -1
    var mesh = _mesh_from_span(mesh_span_ptr)
    var mat = _mat_from_desc(mat_desc_ptr)
    var splats = List[UInt32](capacity=max(0, splat_len))
    if Int(splat_ptr) != 0 and splat_len > 0:
        for i in range(splat_len):
            splats.append(splat_ptr[unsafe_offset=i])
    var name = _read_c_str(name_ptr, name_len)
    return _ctx_ptr(host_ctx)[unsafe_offset=0].stage.add_splat_mesh(
        mesh,
        splats,
        mat,
        pos=pos,
        rot_deg=rot_deg,
        scale=scale,
        parent=parent,
        cast_shadows=(cast_shadows != 0),
        name=name,
    )


def _c_v6_set_stylized_lookdev(
    host_ctx: Int,
    desc_ptr: Pointer[GuestStylizedLookdevDesc, ImmutAnyOrigin],
    lut_preset_ptr: Pointer[UInt8, ImmutAnyOrigin],
    lut_preset_len: Int,
) abi("C") -> None:
    if host_ctx == 0 or Int(desc_ptr) == 0:
        return
    var d = desc_ptr[unsafe_offset=0]
    var cfg = StylizedLookdevConfig()
    cfg.flags = d.flags
    cfg.ink_color = d.ink_color
    cfg.ink_thickness_px = d.ink_thickness_px
    cfg.ink_depth_thresh = d.ink_depth_thresh
    cfg.ink_normal_thresh = d.ink_normal_thresh
    cfg.ink_strength = d.ink_strength
    cfg.ink_use_visbuffer_id = d.ink_use_visbuffer_id != 0
    cfg.kuwahara_radius_px = d.kuwahara_radius_px
    cfg.kuwahara_anisotropy = d.kuwahara_anisotropy
    cfg.kuwahara_sharpness = d.kuwahara_sharpness
    cfg.kuwahara_strength = d.kuwahara_strength
    cfg.hatch_density = d.hatch_density
    cfg.hatch_strength = d.hatch_strength
    cfg.halftone_dot_scale = d.halftone_dot_scale
    cfg.halftone_strength = d.halftone_strength
    cfg.paper_tint = d.paper_tint
    cfg.lut_slot = d.lut_slot
    cfg.lut_intensity = d.lut_intensity
    cfg.lut_preset = _read_c_str(lut_preset_ptr, lut_preset_len)
    _ctx_ptr(host_ctx)[unsafe_offset=0].stage.set_stylized_lookdev(cfg)


def _c_v6_capture_turntable_gif(
    host_ctx: Int,
    gif_path_ptr: Pointer[UInt8, ImmutAnyOrigin],
    gif_path_len: Int,
    cfg_ptr: Pointer[GuestTurntableConfig, ImmutAnyOrigin],
    out_dir_ptr: Pointer[UInt8, ImmutAnyOrigin],
    out_dir_len: Int,
) abi("C") -> Int32:
    if host_ctx == 0 or Int(cfg_ptr) == 0:
        return Int32(0)
    var gif_path = _read_c_str(gif_path_ptr, gif_path_len)
    var out_dir = _read_c_str(out_dir_ptr, out_dir_len)
    var g = cfg_ptr[unsafe_offset=0]
    var cfg = TurntableConfig(
        frame_count=g.frame_count,
        fps=g.fps,
        target=g.target,
        radius=g.radius,
        elevation_rad=g.elevation_rad,
        start_yaw_rad=g.start_yaw_rad,
        sweep_rad=g.sweep_rad,
        fov_deg=g.fov_deg,
        near_z=g.near_z,
        far_z=g.far_z,
        exposure=g.exposure,
        step_dt=g.step_dt,
    )
    return Int32(1) if _ctx_ptr(host_ctx)[unsafe_offset=0].stage.capture_turntable_gif(
        gif_path, cfg=cfg, out_dir=out_dir
    ) else Int32(0)


def _c_v6_add_tearable_cloth(
    host_ctx: Int,
    blob_ptr: Pointer[UInt8, ImmutAnyOrigin],
    blob_len: Int,
    mat_desc_ptr: Pointer[GuestMaterialDesc, MutAnyOrigin],
    parent: Int,
    cast_shadows: Int32,
    name_ptr: Pointer[UInt8, ImmutAnyOrigin],
    name_len: Int,
) abi("C") -> Int:
    if host_ctx == 0 or Int(blob_ptr) == 0 or blob_len <= 0:
        return -1
    var buf = List[UInt8](capacity=blob_len)
    for i in range(blob_len):
        buf.append(blob_ptr[unsafe_offset=i])
    var br = BlobReader(buf^)
    try:
        var comp = TearableClothComponent.read_bin(br, TearableClothComponent.SCHEMA_VERSION)
        var mat = _mat_from_desc(mat_desc_ptr)
        var name = _read_c_str(name_ptr, name_len)
        return _ctx_ptr(host_ctx)[unsafe_offset=0].stage.add_cloth(
            comp, mat, parent=parent, cast_shadows=(cast_shadows != 0), name=name
        )
    except:
        return -1


def _c_v6_update_tearable_cloth(
    host_ctx: Int,
    handle: Int,
    blob_ptr: Pointer[UInt8, ImmutAnyOrigin],
    blob_len: Int,
) abi("C") -> Int32:
    if host_ctx == 0 or Int(blob_ptr) == 0 or blob_len <= 0:
        return Int32(0)
    var buf = List[UInt8](capacity=blob_len)
    for i in range(blob_len):
        buf.append(blob_ptr[unsafe_offset=i])
    var br = BlobReader(buf^)
    try:
        var comp = TearableClothComponent.read_bin(br, TearableClothComponent.SCHEMA_VERSION)
        return Int32(1) if _ctx_ptr(host_ctx)[unsafe_offset=0].stage.update_cloth(handle, comp) else Int32(0)
    except:
        return Int32(0)


def _c_v6_add_tearable_rope(
    host_ctx: Int,
    blob_ptr: Pointer[UInt8, ImmutAnyOrigin],
    blob_len: Int,
    mat_desc_ptr: Pointer[GuestMaterialDesc, MutAnyOrigin],
    sides: Int,
    parent: Int,
    cast_shadows: Int32,
    name_ptr: Pointer[UInt8, ImmutAnyOrigin],
    name_len: Int,
) abi("C") -> Int:
    if host_ctx == 0 or Int(blob_ptr) == 0 or blob_len <= 0:
        return -1
    var buf = List[UInt8](capacity=blob_len)
    for i in range(blob_len):
        buf.append(blob_ptr[unsafe_offset=i])
    var br = BlobReader(buf^)
    try:
        var comp = TearableRopeComponent.read_bin(br, TearableRopeComponent.SCHEMA_VERSION)
        var mat = _mat_from_desc(mat_desc_ptr)
        var name = _read_c_str(name_ptr, name_len)
        return _ctx_ptr(host_ctx)[unsafe_offset=0].stage.add_rope(
            comp, mat, sides=sides, parent=parent, cast_shadows=(cast_shadows != 0), name=name
        )
    except:
        return -1


def _c_v6_update_tearable_rope(
    host_ctx: Int,
    handle: Int,
    blob_ptr: Pointer[UInt8, ImmutAnyOrigin],
    blob_len: Int,
    sides: Int,
) abi("C") -> Int32:
    if host_ctx == 0 or Int(blob_ptr) == 0 or blob_len <= 0:
        return Int32(0)
    var buf = List[UInt8](capacity=blob_len)
    for i in range(blob_len):
        buf.append(blob_ptr[unsafe_offset=i])
    var br = BlobReader(buf^)
    try:
        var comp = TearableRopeComponent.read_bin(br, TearableRopeComponent.SCHEMA_VERSION)
        return Int32(1) if _ctx_ptr(host_ctx)[unsafe_offset=0].stage.update_rope(handle, comp, sides=sides) else Int32(0)
    except:
        return Int32(0)


def _c_v6_submit_impostor_visbuffer(
    host_ctx: Int,
    transforms_ptr: Pointer[Mat4, ImmutAnyOrigin],
    transforms_len: Int,
    radius: Float32,
    grid_n: Int,
    albedo_ptr: Pointer[UInt32, ImmutAnyOrigin],
    albedo_len: Int,
    normal_ptr: Pointer[UInt32, ImmutAnyOrigin],
    normal_len: Int,
    depth_ptr: Pointer[UInt32, ImmutAnyOrigin],
    depth_len: Int,
    atlas_dim: Int,
    center: Vec3,
    meshlet_id_base: Int,
) abi("C") -> Int:
    if host_ctx == 0 or transforms_len <= 0:
        return -1
    var xforms = List[Mat4](capacity=transforms_len)
    for i in range(transforms_len):
        xforms.append(transforms_ptr[unsafe_offset=i].copy())
    var alb = List[UInt32](capacity=max(0, albedo_len))
    if albedo_len > 0 and Int(albedo_ptr) != 0:
        for i in range(albedo_len):
            alb.append(albedo_ptr[unsafe_offset=i])
    var nrm = List[UInt32](capacity=max(0, normal_len))
    if normal_len > 0 and Int(normal_ptr) != 0:
        for i in range(normal_len):
            nrm.append(normal_ptr[unsafe_offset=i])
    var dep = List[UInt32](capacity=max(0, depth_len))
    if depth_len > 0 and Int(depth_ptr) != 0:
        for i in range(depth_len):
            dep.append(depth_ptr[unsafe_offset=i])
    return _ctx_ptr(host_ctx)[unsafe_offset=0].stage.submit_impostor_visbuffer(
        xforms, radius, grid_n, alb, nrm, dep, atlas_dim, center, meshlet_id_base
    )


def _c_v6_add_world_recipe(
    host_ctx: Int,
    recipe_addr: Int,
    out_addr: Int,
    terrain_mat_ptr: Pointer[GuestMaterialDesc, MutAnyOrigin],
    road_mat_ptr: Pointer[GuestMaterialDesc, MutAnyOrigin],
    river_mat_ptr: Pointer[GuestMaterialDesc, MutAnyOrigin],
    bridge_mat_ptr: Pointer[GuestMaterialDesc, MutAnyOrigin],
    settlement_mat_ptr: Pointer[GuestMaterialDesc, MutAnyOrigin],
    sdf_mat_ptr: Pointer[GuestMaterialDesc, MutAnyOrigin],
    sdf_pos: Vec3,
) abi("C") -> Int32:
    if host_ctx == 0 or recipe_addr == 0 or out_addr == 0:
        return Int32(0)
    ref recipe = Pointer[WorldRecipeGraph, MutAnyOrigin](unsafe_from_address=recipe_addr)[unsafe_offset=0]
    ref out = Pointer[WorldRecipeOutput, MutAnyOrigin](unsafe_from_address=out_addr)[unsafe_offset=0]
    var res = _ctx_ptr(host_ctx)[unsafe_offset=0].stage.add_world_recipe(
        recipe,
        _mat_from_desc(terrain_mat_ptr),
        _mat_from_desc(road_mat_ptr),
        _mat_from_desc(river_mat_ptr),
        _mat_from_desc(bridge_mat_ptr),
        _mat_from_desc(settlement_mat_ptr),
        _mat_from_desc(sdf_mat_ptr),
        sdf_pos=sdf_pos,
    )
    out = res^
    return Int32(1)


def _build_v6_ext() -> SketchHostBridgeV6Ext:
    return SketchHostBridgeV6Ext(
        set_hdri=_c_v6_set_hdri,
        set_clouds=_c_v6_set_clouds,
        set_path_tracer=_c_v6_set_path_tracer,
        add_3dtiles_tileset=_c_v6_add_3dtiles_tileset,
        add_virtual_mesh=_c_v6_add_virtual_mesh,
        streaming_stats=_c_v6_streaming_stats,
        streaming_loaded_mesh_ids=_c_v6_streaming_loaded_mesh_ids,
        resident_cluster_ids=_c_v6_resident_cluster_ids,
        resident_tile_uris=_c_v6_resident_tile_uris,
        clear=_c_v6_clear,
        set_cdl_grade=_c_v6_set_cdl_grade,
        set_lut3d_preset=_c_v6_set_lut3d_preset,
        clear_lut3d=_c_v6_clear_lut3d,
        export_flscn=_c_v6_export_flscn,
        export_web_tweaks_json=_c_v6_export_web_tweaks_json,
        enable_audio=_c_v6_enable_audio,
        play_cycles=_c_v6_play_cycles,
        set_room_convolution=_c_v6_set_room_convolution,
        hotswap_surface_shader_spirv=_c_v6_hotswap_surface_shader_spirv,
        set_surface_shader_params_by_id=_c_v6_set_surface_shader_params_by_id,
        set_foliage_field=_c_v6_set_foliage_field,
        update_foliage_tramples=_c_v6_update_foliage_tramples,
        clear_foliage_field=_c_v6_clear_foliage_field,
        add_splat_mesh=_c_v6_add_splat_mesh,
        set_stylized_lookdev=_c_v6_set_stylized_lookdev,
        capture_turntable_gif=_c_v6_capture_turntable_gif,
        add_tearable_cloth=_c_v6_add_tearable_cloth,
        update_tearable_cloth=_c_v6_update_tearable_cloth,
        add_tearable_rope=_c_v6_add_tearable_rope,
        update_tearable_rope=_c_v6_update_tearable_rope,
        submit_impostor_visbuffer=_c_v6_submit_impostor_visbuffer,
        add_world_recipe=_c_v6_add_world_recipe,
    )
# END GENERATED SKETCH BRIDGE V6


def _build_bridge(host_ctx_addr: Int) -> SketchHostBridge:
    return SketchHostBridge(
        magic=SKETCH_HOST_API_MAGIC,
        version=SKETCH_HOST_API_VERSION,
        struct_size=UInt64(size_of[SketchHostBridge]()),
        abi_layout_hash=compute_sketch_abi_layout_hash(),
        host_ctx_addr=host_ctx_addr,
        begin_stage=_c_begin_stage,
        finish_run=_c_finish_run,
        step_frame=_c_step_frame,
        capture_shot=_c_capture_shot,
        set_mood=_c_set_mood,
        get_mood=_c_get_mood,
        get_width=_c_get_width,
        get_height=_c_get_height,
        uses_vulkan=_c_uses_vulkan,
        renderer_tier=_c_renderer_tier,
        get_stage_uid=_c_get_stage_uid,
        get_time_sec=_c_get_time_sec,
        get_dt=_c_get_dt,
        group=_c_group,
        add=_c_add,
        update_geometry=_c_update_geometry,
        scatter=_c_scatter,
        scatter_read_handles=_c_scatter_read_handles,
        instances=_c_instances,
        set_pos=_c_set_pos,
        set_rot=_c_set_rot,
        set_scale=_c_set_scale,
        entity_of=_c_entity_of,
        load_model=_c_load_model,
        model_node=_c_model_node,
        play_clip=_c_play_clip,
        crossfade_clip=_c_crossfade_clip,
        seek_clip=_c_seek_clip,
        set_clip_rate=_c_set_clip_rate,
        clip_playing=_c_clip_playing,
        clip_time=_c_clip_time,
        load_texture=_c_load_texture,
        update_material=_c_update_material,
        set_material=_c_set_material,
        register_material=_c_register_material,
        hotswap_surface_shader=_c_hotswap_surface_shader,
        upload_procedural_texture=_c_upload_procedural_texture,
        sun=_c_sun,
        sun_direction=_c_sun_direction,
        sun_azimuth=_c_sun_azimuth,
        sun_elevation=_c_sun_elevation,
        point_light=_c_point_light,
        spot_light=_c_spot_light,
        water_plane=_c_water_plane,
        particles=_c_particles,
        frame_all=_c_frame_all,
        set_orthographic=_c_set_orthographic,
        set_perspective=_c_set_perspective,
        set_camera_controls=_c_set_camera_controls,
        set_light=_c_set_light,
        set_background=_c_set_background,
        use_sky_background=_c_use_sky_background,
        set_environment_map=_c_set_environment_map,
        set_environment_intensity=_c_set_environment_intensity,
        set_exposure=_c_set_exposure,
        set_bloom=_c_set_bloom,
        set_camera=_c_set_camera,
        camera_fov=_c_camera_fov,
        camera_ortho_height=_c_camera_ortho_height,
        camera_eye=_c_camera_eye,
        camera_target=_c_camera_target,
        tweak_number=_c_tweak_number,
        tweak_int=_c_tweak_int,
        tweak_toggle=_c_tweak_toggle,
        tweak_choice=_c_tweak_choice,
        tweak_action=_c_tweak_action,
        tweak_get=_c_tweak_get,
        tweak_get_int=_c_tweak_get_int,
        tweak_on=_c_tweak_on,
        tweak_option=_c_tweak_option,
        tweak_fired=_c_tweak_fired,
        tweak_press=_c_tweak_press,
        tweak_set=_c_tweak_set,
        tweak_changed=_c_tweak_changed,
        tweak_load=_c_tweak_load,
        tweak_save=_c_tweak_save,
        state_get_i64=_c_state_get_i64,
        state_set_i64=_c_state_set_i64,
        state_get_bytes=_c_state_get_bytes,
        state_set_bytes=_c_state_set_bytes,
        stroke=_c_stroke,
        paint=_c_paint,
        camera_feed=_c_camera_feed,
        image_effect=_c_image_effect,
        image_effect_desc=_c_image_effect_desc,
        set_camera_spline=_c_set_camera_spline,
        shader_parameters=_c_shader_parameters,
        load_splats=_c_load_splats,
        add_gaussian_splats=_c_add_gaussian_splats,
        v6_ext=_build_v6_ext(),
        objects=SketchObjectsBridge(
            name_of=_obj_name_of,
            set_name=_obj_set_name,
            find=_obj_find,
            parent_of=_obj_parent_of,
            children=_obj_children,
            position=_obj_position,
            rotation=_obj_rotation,
            scale=_obj_scale,
            world_position=_obj_world_position,
            visible=_obj_visible,
            set_visible=_obj_set_visible,
            reparent=_obj_reparent,
            remove=_obj_remove,
            state_get=_obj_state_get,
            state_set=_obj_state_set,
            pointer_x=_obj_pointer_x,
            pointer_y=_obj_pointer_y,
            pointer_clicked=_obj_pointer_clicked,
            pointer_down=_obj_pointer_down,
            key_pressed=_obj_key_pressed,
            key_down=_obj_key_down,
            pick=_obj_pick,
        ),
    )


def _dispatch_guest_frame(addr: Int):
    ref host = _ctx_ptr(addr)[]
    host._guest_step_status = host.hot_reload.step(host.stage.app.world, host.stage.app.resources, host.stage.dt)
    host.stage._sync_time_to_renderer()


comptime _HR_AT_FDCWD: Int32 = -100
comptime _HR_O_RDONLY: Int32 = 0
comptime _HR_O_WRONLY: Int32 = 1
comptime _HR_O_CREAT: Int32 = 64
comptime _HR_O_EXCL: Int32 = 128
comptime _HR_O_DIRECTORY: Int32 = 0o200000 if CompilationTarget.is_x86() else 0o40000
comptime _HR_O_NOFOLLOW: Int32 = 0o400000 if CompilationTarget.is_x86() else 0o100000
comptime _HR_O_CLOEXEC: Int32 = 0o2000000
comptime _HR_STAT_MODE_OFF: Int = 24 if CompilationTarget.is_x86() else 16
comptime _HR_STAT_UID_OFF: Int = 28 if CompilationTarget.is_x86() else 24
comptime _HR_S_IFMT: UInt32 = 0o170000
comptime _HR_S_IFDIR: UInt32 = 0o040000


def _strip_trailing_slashes_hr(path: String) -> String:
    var b = path.as_bytes()
    var end = len(b)
    while end > 1 and b[end - 1] == 47:
        end -= 1
    if end == len(b):
        return path
    return String(path[byte=0:end])


def _fstat_mode_uid(fd: Int) -> Tuple[Bool, UInt32, UInt32]:
    var buf = List[UInt8](length=256, fill=0)
    if external_call["fstat", Int32](Int32(fd), buf.unsafe_ptr()) != 0:
        return (False, UInt32(0), UInt32(0))
    var mode = (
        UInt32(buf[_HR_STAT_MODE_OFF])
        | (UInt32(buf[_HR_STAT_MODE_OFF + 1]) << 8)
        | (UInt32(buf[_HR_STAT_MODE_OFF + 2]) << 16)
        | (UInt32(buf[_HR_STAT_MODE_OFF + 3]) << 24)
    )
    var uid = (
        UInt32(buf[_HR_STAT_UID_OFF])
        | (UInt32(buf[_HR_STAT_UID_OFF + 1]) << 8)
        | (UInt32(buf[_HR_STAT_UID_OFF + 2]) << 16)
        | (UInt32(buf[_HR_STAT_UID_OFF + 3]) << 24)
    )
    _ = len(buf)
    return (True, mode, uid)


def _ensure_private_sketch_dir(dir_path: String, expected_uid: UInt32, probe_exclusive: Bool) -> Bool:
    """Creates/verifies a `0700` user-owned directory without following symlinks, and optionally
    verifies exclusive `O_CREAT | O_EXCL | O_NOFOLLOW` mode `0o700` file creation inside it."""
    if dir_path.byte_length() == 0 or not dir_path.startswith("/") or dir_path.find("..") >= 0:
        return False
    var owned = dir_path
    var old_umask = external_call["umask", UInt32](UInt32(0o077))
    var mrc = external_call["mkdirat", Int32](_HR_AT_FDCWD, owned.as_c_string_span(), UInt32(0o700))
    _ = external_call["umask", UInt32](old_umask)
    if mrc != 0 and last_errno() != Int32(17):  # EEXIST = 17
        return False
    var dfd = Int(
        external_call["openat", Int32](
            _HR_AT_FDCWD,
            owned.as_c_string_span(),
            _HR_O_RDONLY | _HR_O_DIRECTORY | _HR_O_NOFOLLOW | _HR_O_CLOEXEC,
            Int32(0),
        )
    )
    if dfd < 0:
        return False
    var st = _fstat_mode_uid(dfd)
    if not st[0] or (st[1] & _HR_S_IFMT) != _HR_S_IFDIR or st[2] != expected_uid:
        close_fd(dfd)
        return False
    if external_call["fchmod", Int32](Int32(dfd), UInt32(0o700)) != 0:
        close_fd(dfd)
        return False
    var st2 = _fstat_mode_uid(dfd)
    if (
        not st2[0]
        or (st2[1] & _HR_S_IFMT) != _HR_S_IFDIR
        or st2[2] != expected_uid
        or (st2[1] & UInt32(0o077)) != 0
    ):
        close_fd(dfd)
        return False
    if probe_exclusive:
        var pid = Int(external_call["getpid", Int32]())
        var probed = False
        for attempt in range(8):
            var probe_name = String(".probe-") + String(pid) + "-" + String(attempt)
            var pfd = Int(
                external_call["openat", Int32](
                    Int32(dfd),
                    probe_name.as_c_string_span(),
                    _HR_O_WRONLY | _HR_O_CREAT | _HR_O_EXCL | _HR_O_NOFOLLOW | _HR_O_CLOEXEC,
                    Int32(0o700),
                )
            )
            if pfd >= 0:
                close_fd(pfd)
                _ = external_call["unlinkat", Int32](Int32(dfd), probe_name.as_c_string_span(), Int32(0))
                probed = True
                break
        if not probed:
            close_fd(dfd)
            return False
    close_fd(dfd)
    return True


def _private_sketch_stage_prefix() -> String:
    """Returns a `0700` user-private staging prefix under `$XDG_RUNTIME_DIR/flint-<uid>/sketch-hr`
    or `$HOME/.cache/flint/sketch-hr` (never world-writable `/tmp/flint-sketch-hr`)."""
    var uid = external_call["getuid", UInt32]()
    var uid_str = String(Int(uid))

    var xdg = env_value("XDG_RUNTIME_DIR")
    if xdg.byte_length() > 0 and xdg.startswith("/"):
        var xdg_clean = _strip_trailing_slashes_hr(xdg)
        var xdg_parent = xdg_clean + "/flint-" + uid_str
        var xdg_leaf = xdg_parent + "/sketch-hr"
        if _ensure_private_sketch_dir(xdg_parent, uid, False) and _ensure_private_sketch_dir(xdg_leaf, uid, True):
            return xdg_leaf + "/sketch"

    var home = env_value("HOME")
    if home.byte_length() > 0 and home.startswith("/"):
        var home_clean = _strip_trailing_slashes_hr(home)
        var cache_dir = home_clean + "/.cache"
        _ = external_call["mkdirat", Int32](_HR_AT_FDCWD, cache_dir.as_c_string_span(), UInt32(0o700))
        var flint_cache = cache_dir + "/flint"
        var cache_leaf = flint_cache + "/sketch-hr"
        if _ensure_private_sketch_dir(flint_cache, uid, False) and _ensure_private_sketch_dir(cache_leaf, uid, True):
            return cache_leaf + "/sketch"

    var td = env_value("TMPDIR")
    if td.byte_length() == 0 or not td.startswith("/"):
        td = String("/tmp")
    var td_clean = _strip_trailing_slashes_hr(td)
    var fb_parent = td_clean + "/flint-" + uid_str
    var fb_leaf = fb_parent + "/sketch-hr"
    _ = _ensure_private_sketch_dir(fb_parent, uid, False)
    _ = _ensure_private_sketch_dir(fb_leaf, uid, True)
    return fb_leaf + "/sketch"


def _sketch_workspace_root() -> String:
    """Resolves the current process working directory as the default trusted workspace root (#025)."""
    comptime if CompilationTarget.is_linux() or CompilationTarget.is_macos():
        var buf = List[UInt8](length=4096, fill=0)
        var res = external_call["getcwd", Int](buf.unsafe_ptr(), Int(4096))
        if res == 0:
            _ = len(buf)
            return String(".")
        var n = 0
        while n < 4095 and buf[n] != 0:
            n += 1
        var out = List[UInt8](capacity=n)
        for i in range(n):
            out.append(buf[i])
        return String(unsafe_from_utf8=out)
    else:
        return String(".")


def _sketch_parent_dir(path: String) -> String:
    var pb = path.as_bytes()
    var last_slash = -1
    for i in range(len(pb) - 1, -1, -1):
        if pb[i] == 47:
            last_slash = i
            break
    if last_slash <= 0:
        return String("/") if last_slash == 0 else String()
    return String(path[byte=0:last_slash])


struct SketchHostContext(Movable):
    """Persistent host runtime keeping Vulkan window, `Stage3D`, camera pose, and `TweakPanel` alive."""

    var stage: Stage3D
    var hot_reload: HotReloadHost
    var base_mesh_count: Int
    var base_material_count: Int
    var base_glass_count: Int
    var base_cel_count: Int
    var base_vfx_count: Int
    var base_bindless_min: Int
    var overridden_tweaks: Dict[String, Bool]
    var frame_values_before_load: Dict[String, Float32]
    var state_i64_before_load: Dict[String, Int64]
    var state_blob_before_load: List[UInt8]
    var pending_scatter_handles: List[Int]
    var initialized_guest_in_load: Bool
    var _guest_step_status: Int32
    var last_tweak_revision: Int
    var loaded_once: Bool
    var in_reload: Bool
    var building_scene: Bool
    var authored_eye: Vec3
    var authored_target: Vec3
    var authored_fov: Float32
    var authored_projection: Float32

    def __init__(
        out self,
        title: String = "Flint Sketch",
        width: Int = 1280,
        height: Int = 720,
        mood: String = "golden_hour",
        headless: Bool = False,
        tier: UInt32 = RENDER_TIER_2_AAA_VISBUFFER_RT,
        stage_prefix: String = "",
        trust_policy: HotReloadTrustPolicy = HotReloadTrustPolicy(),
    ):
        self.stage = Stage3D(
            title=title,
            width=width,
            height=height,
            mood=mood,
            headless=headless,
            tier=tier,
        )
        var pref = stage_prefix
        if pref.byte_length() == 0:
            pref = _private_sketch_stage_prefix()
        var eff_policy = trust_policy.copy()
        if not eff_policy.is_enforced():
            # Install workspace-scoped fail-closed HotReloadTrustPolicy by default (#025)
            eff_policy = HotReloadTrustPolicy(enabled=True)
            var ws_root = _sketch_workspace_root()
            if ws_root.byte_length() > 0:
                eff_policy.add_trusted_root(ws_root)
            var stage_dir = _sketch_parent_dir(pref)
            if stage_dir.byte_length() > 0:
                eff_policy.add_trusted_root(stage_dir)
        self.hot_reload = HotReloadHost(stage_prefix=pref, trust_policy=eff_policy)

        self.base_mesh_count = 0
        self.base_material_count = 0
        self.base_glass_count = 0
        self.base_cel_count = 0
        self.base_vfx_count = 0
        self.base_bindless_min = 1

        var rend_opt = self.stage.app.resources.get_ptr[ScalableRenderer]()
        if rend_opt:
            ref ren = rend_opt.value()[unsafe_offset=0]
            self.base_mesh_count = len(ren.cpu_meshes)
            self.base_material_count = len(ren.materials)
            if ren.uses_vulkan():
                ref gpu = ren.gpu_slot[0]
                self.base_glass_count = len(gpu.glass_materials)
                self.base_cel_count = len(gpu.cel_materials)
                self.base_vfx_count = len(gpu.vfx_materials)
                self.base_bindless_min = max(1, len(gpu.bindless_images))

        self.overridden_tweaks = Dict[String, Bool]()
        self.frame_values_before_load = Dict[String, Float32]()
        self.state_i64_before_load = Dict[String, Int64]()
        self.state_blob_before_load = List[UInt8]()
        self.pending_scatter_handles = List[Int]()
        self.initialized_guest_in_load = False
        self._guest_step_status = 0
        self.last_tweak_revision = 0
        self.loaded_once = False
        self.in_reload = False
        self.building_scene = False
        self.authored_eye = Vec3()
        self.authored_target = Vec3()
        self.authored_fov = -1
        self.authored_projection = 0

        self.stage.app.resources.insert[SketchHostBridgeResource](
            SketchHostBridgeResource(_build_bridge(0))
        )

    def set_trust_policy(mut self, policy: HotReloadTrustPolicy):
        """Replaces the fail-closed `HotReloadTrustPolicy` on the underlying `HotReloadHost` (#025)."""
        self.hot_reload.set_trust_policy(policy)

    def add_trusted_root(mut self, root_dir: String):
        """Appends a canonical directory root to the sketch host's `HotReloadTrustPolicy` allowlist (#025)."""
        self.hot_reload.trust_policy.add_trusted_root(root_dir)

    def _sync_bridge_addr(mut self):
        var res_opt = self.stage.app.resources.get_ptr_mut[SketchHostBridgeResource]()
        if res_opt:
            res_opt.value()[unsafe_offset=0].bridge.host_ctx_addr = Int(Pointer(to=self))
            var words = _host_sketch_ctx_words()
            if words != 0:
                Pointer[Int, MutAnyOrigin](unsafe_from_address=words)[unsafe_offset=0] = Int(
                    res_opt.value()
                )

    @always_inline
    def _is_overridden(self, name: String) -> Bool:
        return Bool(self.overridden_tweaks.get(name))

    def _sync_ui_tweak_overrides(mut self):
        var tw_opt = self.stage.app.resources.get_ptr[TweakPanel]()
        if not tw_opt:
            return
        ref tw = tw_opt.value()[unsafe_offset=0]
        if tw.revision == self.last_tweak_revision:
            return
        self.last_tweak_revision = tw.revision
        for i in range(len(tw.tweaks)):
            ref t = tw.tweaks[i]
            if abs(t.value - t.default) > Float32(1e-6):
                self.overridden_tweaks[t.name] = True

    def _reset_scene_and_renderer(mut self):
        self.pending_scatter_handles.clear()
        self.stage.clear_image_effects()
        self.stage.clear_camera_spline()
        self.stage.use_sky_background()
        self.stage.set_camera_controls(True)
        var st_opt = self.stage.app.resources.get_ptr_mut[StageStateResource]()
        if st_opt:
            ref st = st_opt.value()[unsafe_offset=0]
            for i in range(len(st.handles)):
                var e = st.handles[i]
                if not e.is_null() and self.stage.app.world.is_alive(e):
                    _ = self.stage.app.world.despawn(e)
            # Also sweep any non-env/non-camera entities restored across HotReloadHost rollback.
            var extra_despawn = List[Entity]()
            for idx in range(len(self.stage.app.world.entities)):
                if self.stage.app.world.entities[idx].alive:
                    var e = Entity(UInt32(idx), self.stage.app.world.entities[idx].generation)
                    if e != st.env_entity and e != st.camera_entity:
                        extra_despawn.append(e)
            for i in range(len(extra_despawn)):
                if self.stage.app.world.is_alive(extra_despawn[i]):
                    _ = self.stage.app.world.despawn(extra_despawn[i])
            st.objects.reset_scene()
            st.asset_files.clear()
            st.environment_probe = BakedIblEnvironment()
            st.probe_revision = 0
            st.handles.clear()
            st.mesh_bounds.clear()
            self.stage.app.resources.get_ptr_mut[RenderPluginStateResource]().value()[].instance_batches.clear()
            var renderer = self.stage.app.resources.get_ptr_mut[ScalableRenderer]()
            if renderer:
                st.models.clear(renderer.value()[unsafe_offset=0])
            st.model_parts.clear()
            self.stage._renew_material_owner()
            st.paint_slots.clear()
            st.material_cache.clear()
            st.dynamic_geometry.clear()
            st.strokes.clear()
            st.mesh_cache.clear()
            st.particles.clear()

        var rs_opt = self.stage.app.resources.get_ptr_mut[RenderPluginStateResource]()
        if rs_opt:
            ref rs = rs_opt.value()[unsafe_offset=0]
            rs.extra_lights.clear()
            rs.extra_particle_emitters.clear()
            rs.ui_draw_list.clear()
            rs.studio_override_mat_ids.clear()
            rs.entity_smear_scales.clear()
            rs.override_slots.clear()
            rs.free_override_slots.clear()
            rs.extractor = RenderExtractor()

        self.stage.app.world.update_removal_events()

        var rw_opt = self.stage.app.resources.get_ptr_mut[RenderWorld]()
        if rw_opt:
            rw_opt.value()[unsafe_offset=0].clear_frame()

        var rend_opt = self.stage.app.resources.get_ptr_mut[ScalableRenderer]()
        if rend_opt:
            rend_opt.value()[unsafe_offset=0].reset_sketch_resources(
                base_mesh_count=self.base_mesh_count,
                base_material_count=self.base_material_count,
                base_glass_count=self.base_glass_count,
                base_cel_count=self.base_cel_count,
                base_vfx_count=self.base_vfx_count,
                base_bindless_min=self.base_bindless_min,
            )

    def _snapshot_playback(mut self) -> Dict[String, ModelPlayback]:
        var clocks = Dict[String, ModelPlayback]()
        var counts = Dict[String, Int]()
        for i in range(len(self.stage._state().models.instances)):
            ref instance = self.stage._state().models.instances[i]
            var name = self.stage.name_of(instance.root)
            var occurrence = counts.get(name, 0)
            counts[name] = occurrence + 1
            if instance.clip >= 0:
                clocks[String(occurrence) + ":" + name] = instance.snapshot()
        return clocks^

    def _restore_playback(mut self, clocks: Dict[String, ModelPlayback]):
        var counts = Dict[String, Int]()
        ref renderer = self.stage.app.resources.get_ptr_mut[ScalableRenderer]().value()[]
        for i in range(len(self.stage._state().models.instances)):
            ref instance = self.stage._state().models.instances[i]
            var name = self.stage.name_of(instance.root)
            var occurrence = counts.get(name, 0)
            counts[name] = occurrence + 1
            var saved = clocks.get(String(occurrence) + ":" + name)
            if saved:
                instance.restore(saved.value(), self.stage.app.world, renderer)

    def reload_assets(mut self, so_path: String) -> Bool:
        """Rebuild the current guest, restoring its matching model timelines."""
        return self.load_or_reload(so_path, preserve_playback=True)

    def load_or_reload(mut self, so_path: String, preserve_playback: Bool = False) -> Bool:
        """A successful code reload uses the new guest's clip declarations. Rollback restores its predecessor."""
        var clocks = self._snapshot_playback()
        self._sync_ui_tweak_overrides()
        self._sync_bridge_addr()
        var previous_view = self.stage.camera_view()
        var previous_declaration = StageCamera(self.authored_eye, self.authored_target, self.authored_fov)
        var previous_projection = self.authored_projection
        self.frame_values_before_load = self.stage._state().objects.frame_values.copy()
        self.state_i64_before_load = self.stage._state().state_i64.copy()
        self.state_blob_before_load = self.stage._state().state_blob.copy()
        self.initialized_guest_in_load = False
        var ok = self.hot_reload.load_or_reload(so_path, self.stage.app.world, self.stage.app.resources)
        if not ok:
            self.stage.use_camera(previous_view)
            self.authored_eye = previous_declaration.eye
            self.authored_target = previous_declaration.target
            self.authored_fov = previous_declaration.fov_deg
            self.authored_projection = previous_projection
            self.stage._state().objects.frame_values = self.frame_values_before_load.copy()
            self.stage._state().state_i64 = self.state_i64_before_load.copy()
            self.stage._state().state_blob = self.state_blob_before_load.copy()
        if (preserve_playback or not ok) and self.initialized_guest_in_load and self.hot_reload.is_loaded():
            self._restore_playback(clocks)
        self.frame_values_before_load.clear()
        self.state_i64_before_load.clear()
        self.state_blob_before_load.clear()
        self.initialized_guest_in_load = False
        self.in_reload = False
        self.building_scene = False
        return ok

    def step_one_frame(mut self, dt: Float32 = -1.0) -> Bool:
        """Steps guest `on_frame` and host `EngineApp` by one frame. Returns `False` when closed."""
        self._sync_bridge_addr()
        var st_opt = self.stage.app.resources.get_ptr_mut[StageStateResource]()
        if not st_opt:
            return False
        if not self.stage.app.started:
            if not st_opt.value()[unsafe_offset=0].camera_explicitly_set:
                self.stage.frame_all()
            self.stage.app.startup()
            self.stage._last_time_s = get_time()

        var eff_headless = st_opt.value()[unsafe_offset=0].effective_headless
        if not eff_headless:
            var win_opt = self.stage.app.resources.get_ptr[WindowStateResource]()
            if not win_opt or not win_opt.value()[unsafe_offset=0].is_open():
                return False

        var step_dt = dt
        if step_dt < Float32(0.0) or not isfinite(step_dt):
            var now = get_time()
            step_dt = Float32(min(0.05, max(0.001, now - self.stage._last_time_s)))
            self.stage._last_time_s = now

        self.stage.dt = step_dt
        self.stage.time_sec += step_dt
        st_opt.value()[unsafe_offset=0].dt = step_dt
        st_opt.value()[unsafe_offset=0].time_sec = self.stage.time_sec

        if self.hot_reload.is_loaded():
            st_opt.value()[].frame_context = Int(Pointer(to=self))
            st_opt.value()[].frame_dispatch = _dispatch_guest_frame

        self.stage._sync_time_to_renderer()
        self.stage.app.step_one_frame(step_dt)
        st_opt.value()[].frame_context = 0
        st_opt.value()[unsafe_offset=0].frame_count += 1
        self._sync_ui_tweak_overrides()

        if not eff_headless:
            var win_opt = self.stage.app.resources.get_ptr[WindowStateResource]()
            if not win_opt or not win_opt.value()[unsafe_offset=0].is_open():
                return False
        return True

    def capture_shot(
        mut self, out_path: String, step_guest: Bool = True,
        dt: Float32 = 1.0 / 60.0, sample_time: Float32 = -1.0,
    ) -> Bool:
        """Optionally steps guest `on_frame` once, renders `5` TSR subframes on Vulkan, and writes PNG."""
        self._sync_bridge_addr()
        var st_opt = self.stage.app.resources.get_ptr_mut[StageStateResource]()
        if not st_opt:
            return False
        if not st_opt.value()[unsafe_offset=0].camera_explicitly_set:
            self.stage.frame_all()
        if not self.stage.app.started:
            self.stage.app.startup()
        var dispatch_guest = step_guest and self.hot_reload.is_loaded()
        if dispatch_guest:
            self._guest_step_status = -1
            st_opt.value()[].frame_context = Int(Pointer(to=self))
            st_opt.value()[].frame_dispatch = _dispatch_guest_frame
        self.stage._sync_time_to_renderer()
        var ok = self.stage._capture_at(out_path, dt, sample_time)
        self._sync_ui_tweak_overrides()
        if dispatch_guest and self._guest_step_status != 0:
            print("[Flint Sketch Host] ERROR: Guest frame callback returned", self._guest_step_status)
            return False
        return ok

    def shutdown(mut self):
        self._sync_bridge_addr()
        if self.hot_reload.is_loaded():
            _ = self.hot_reload.unload(self.stage.app.world, self.stage.app.resources, is_reload=False)
        var words = _host_sketch_ctx_words()
        if words != 0:
            var p = Pointer[Int, MutAnyOrigin](unsafe_from_address=words)
            p[unsafe_offset=0] = 0
            p[unsafe_offset=1] = 0
            p[unsafe_offset=2] = 0
        self.stage.app.shutdown()
