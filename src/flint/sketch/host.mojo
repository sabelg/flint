"""Persistent Hot-Reload Host for Sub-Second `.so` Sketches (`flint.sketch.host`).

Owns a persistent `Stage3D` (Vulkan device, OS window, `CameraRig`, `TweakPanel`) and
`HotReloadHost`, exposing `SketchHostBridge` as a POD `Resource` so guest sketches
compiled via `--emit shared-lib` reload in ~1.6-2.1s while preserving window, camera pose,
and `TweakPanel` overrides (`tweaks.cfg` + runtime `tweak_set` + UI edits).
"""
from std.collections import Dict, List
from std.ffi import external_call, _Global
from std.math import abs, isfinite, max, min
from std.sys import size_of
from flint.app.engine_app import FrameTime, Resource, Resources
from flint.app.hot_reload import HotReloadHost
from flint.app.window_plugin import WindowStateResource
from flint.assets.model import NativeMesh
from flint.core.math import Vec3
from flint.devtools.tweaks import TWEAK_CHOICE, TweakPanel
from flint.ecs.world import Entity, NULL_ENTITY, World
from flint.platform.os import env_value, get_time, read_bytes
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
from flint.render.stage_material import StageMaterial
from flint.sketch._bridge import (
    GuestMaterialDesc,
    GuestMeshSpan,
    SKETCH_HOST_API_MAGIC,
    SKETCH_HOST_API_VERSION,
    SKETCH_HOST_BRIDGE_RES_ID,
    SketchHostBridge,
)
from flint.sketch.stage import Stage3D, StageStateResource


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
        _ctx_ptr(host_ctx)[unsafe_offset=0].in_reload = False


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
    var hs = _ctx_ptr(host_ctx)[unsafe_offset=0].stage.scatter(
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
    var n = min(len(hs), max(0, out_cap))
    if Int(out_handles_ptr) != 0 and n > 0:
        for i in range(n):
            out_handles_ptr[unsafe_offset=i] = hs[i]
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


def _c_register_material(host_ctx: Int, mat_desc_ptr: Pointer[GuestMaterialDesc, MutAnyOrigin]) abi("C") -> Int:
    if host_ctx == 0:
        return -1
    var mat = _mat_from_desc(mat_desc_ptr)
    var mat_id = _ctx_ptr(host_ctx)[unsafe_offset=0].stage.register_material(mat)
    if Int(mat_desc_ptr) != 0:
        mat_desc_ptr[unsafe_offset=0].shader_id = mat.shader_id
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


def _c_set_camera(
    host_ctx: Int, ex: Float32, ey: Float32, ez: Float32, tx: Float32, ty: Float32, tz: Float32, fov_deg: Float32
) abi("C") -> None:
    if host_ctx != 0:
        _ctx_ptr(host_ctx)[unsafe_offset=0].stage.set_camera(Vec3(ex, ey, ez), Vec3(tx, ty, tz), fov_deg)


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


def _c_tweak_save(host_ctx: Int) abi("C") -> Int32:
    if host_ctx == 0:
        return Int32(0)
    return Int32(1) if _ctx_ptr(host_ctx)[unsafe_offset=0].stage.tweak_save() else Int32(0)


def _build_bridge(host_ctx_addr: Int) -> SketchHostBridge:
    return SketchHostBridge(
        magic=SKETCH_HOST_API_MAGIC,
        version=SKETCH_HOST_API_VERSION,
        struct_size=UInt64(size_of[SketchHostBridge]()),
        host_ctx_addr=host_ctx_addr,
        begin_stage=_c_begin_stage,
        finish_run=_c_finish_run,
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
        scatter=_c_scatter,
        set_pos=_c_set_pos,
        set_rot=_c_set_rot,
        set_scale=_c_set_scale,
        entity_of=_c_entity_of,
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
        set_camera=_c_set_camera,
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
        tweak_load=_c_tweak_load,
        tweak_save=_c_tweak_save,
    )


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
    var last_tweak_revision: Int
    var loaded_once: Bool
    var in_reload: Bool

    def __init__(
        out self,
        title: String = "Flint Sketch",
        width: Int = 1280,
        height: Int = 720,
        mood: String = "golden_hour",
        headless: Bool = False,
        tier: UInt32 = RENDER_TIER_2_AAA_VISBUFFER_RT,
        stage_prefix: String = "",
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
            var td = env_value("TMPDIR")
            if td.byte_length() == 0:
                td = String("/tmp")
            pref = td + "/flint-sketch-hr"
        self.hot_reload = HotReloadHost(stage_prefix=pref)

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
        self.last_tweak_revision = 0
        self.loaded_once = False
        self.in_reload = False

        self.stage.app.resources.insert[SketchHostBridgeResource](
            SketchHostBridgeResource(_build_bridge(0))
        )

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
            st.handles.clear()
            st.mesh_bounds.clear()
            st.material_cache.clear()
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

    def load_or_reload(mut self, so_path: String) -> Bool:
        """Loads or hot-swaps guest `.so` while preserving window, camera pose, and `TweakPanel` overrides."""
        self._sync_ui_tweak_overrides()
        self._sync_bridge_addr()
        var ok = self.hot_reload.load_or_reload(so_path, self.stage.app.world, self.stage.app.resources)
        self.in_reload = False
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
            _ = self.hot_reload.step(self.stage.app.world, self.stage.app.resources, step_dt)

        self.stage._sync_time_to_renderer()
        self.stage.app.step_one_frame(step_dt)
        st_opt.value()[unsafe_offset=0].frame_count += 1
        self._sync_ui_tweak_overrides()

        if not eff_headless:
            var win_opt = self.stage.app.resources.get_ptr[WindowStateResource]()
            if not win_opt or not win_opt.value()[unsafe_offset=0].is_open():
                return False
        return True

    def capture_shot(mut self, out_path: String, step_guest: Bool = True) -> Bool:
        """Optionally steps guest `on_frame` once, renders `5` TSR subframes on Vulkan, and writes PNG."""
        self._sync_bridge_addr()
        var st_opt = self.stage.app.resources.get_ptr_mut[StageStateResource]()
        if not st_opt:
            return False
        if not st_opt.value()[unsafe_offset=0].camera_explicitly_set:
            self.stage.frame_all()
        if not self.stage.app.started:
            self.stage.app.startup()
        if step_guest and self.hot_reload.is_loaded():
            var step_dt = Float32(1.0 / 60.0)
            self.stage.dt = step_dt
            self.stage.time_sec += step_dt
            st_opt.value()[unsafe_offset=0].dt = step_dt
            st_opt.value()[unsafe_offset=0].time_sec = self.stage.time_sec
            _ = self.hot_reload.step(self.stage.app.world, self.stage.app.resources, step_dt)
        self.stage._sync_time_to_renderer()
        var ok = self.stage.capture_shot(out_path)
        self._sync_ui_tweak_overrides()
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
