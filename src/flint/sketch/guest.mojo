"""Lightweight C-ABI Guest Proxy for Sub-Second Hot-Reloadable Sketches (`flint.sketch.guest`).

Provides identical public symbols to `flint.sketch` (`Stage3D`, `StageMaterial`, `scatter`,
`TexCanvas`, `mat_*`) while delegating all rendering, ECS, camera, and `TweakPanel` operations
to the pre-built `flint-sketch-host` via `SketchHostBridge`.
"""
from std.benchmark import keep
from std.collections import List
from std.ffi import external_call
from flint.assets.model import NativeMesh
from flint.core.math import Vec3
from flint.procedural.textures import (
    BakedPbrMaps,
    TexCanvas,
    bake_pbr_maps,
    height_to_normal,
    mat_clay,
    mat_clearcoat,
    mat_emissive,
    mat_glass,
    mat_iridescent,
    mat_pbr,
    mat_subsurface,
    mat_toon,
)
from flint.render.stage_material import (
    STAGE_MAT_CEL,
    STAGE_MAT_GLASS,
    STAGE_MAT_PBR,
    STAGE_MAT_SURFACE_SHADER,
    StageMaterial,
    TextureUploadTarget,
    hex_to_linear,
)
from flint.render.surface_shader import SurfaceShader
from flint.sketch._bridge import (
    GuestMaterialDesc,
    GuestMeshSpan,
    SKETCH_HOST_BRIDGE_RES_ID,
    SketchHostBridge,
)
from flint.sketch._scatter_sampler import ScatterPlacement, sample_surface_scatter

comptime _GUEST_PLUGIN_API_VERSION: UInt32 = 2
comptime _GUEST_PLUGIN_API_V2_MAGIC: UInt32 = 0x32415046  # "FPA2"
comptime _GUEST_DEFAULT_TIER: UInt32 = 2
comptime _MAX_GUEST_SCATTER: Int = 16384

comptime StageFrameFn = def(mut Stage3D, Float32) thin -> None


# Minimal ABI-mirror of FlintPluginApiV2 to look up `SKETCH_HOST_BRIDGE_RES_ID`
# without pulling `flint.app.hot_reload` / `World` / `EngineApp` into guest compiles.
comptime _HostGetResFn = def(Int, UInt64) thin abi("C") -> Int
comptime _HostDummyFn = def() thin abi("C") -> None


@fieldwise_init
struct _GuestPluginApiV2View(Copyable, ImplicitlyCopyable, Movable):
    var magic: UInt32
    var version: UInt32
    var struct_size: UInt64
    var _f0: _HostDummyFn
    var _f1: _HostDummyFn
    var _f2: _HostDummyFn
    var _f3: _HostDummyFn
    var _f4: _HostDummyFn
    var _f5: _HostDummyFn
    var _f6: _HostDummyFn
    var _f7: _HostDummyFn
    var _f8: _HostDummyFn
    var get_resource_ptr: _HostGetResFn


comptime _HOST_SKETCH_CTX_KEY: StaticString = "FLINT_HOST_SKETCH_ACTIVE_CTX"


@always_inline
def _ctx_addr() -> Int:
    var key = _HOST_SKETCH_CTX_KEY
    var slot = external_call["KGEN_CompilerRT_GetGlobalOrNull", Int](
        Int(key.unsafe_ptr()), key.byte_length()
    )
    keep(key)
    if slot == 0:
        return 0
    return Pointer[Int, MutAnyOrigin](unsafe_from_address=slot)[unsafe_offset=0]


@always_inline
def _fn_to_addr(cb: StageFrameFn) -> Int:
    var slot = cb
    return Pointer(to=slot).unsafe_bitcast[Int]()[unsafe_offset=0]


@always_inline
def _addr_to_fn(addr: Int) -> StageFrameFn:
    var slot = addr
    return Pointer(to=slot).unsafe_bitcast[StageFrameFn]()[unsafe_offset=0]


def _guest_bind_host(api_ptr: Int, res_ptr: Int, is_reload: Int32) -> Bool:
    if api_ptr == 0 or res_ptr == 0:
        return False
    ref api = Pointer[_GuestPluginApiV2View, ImmutAnyOrigin](unsafe_from_address=api_ptr)[unsafe_offset=0]
    if api.magic != _GUEST_PLUGIN_API_V2_MAGIC or api.version != _GUEST_PLUGIN_API_VERSION:
        return False
    var bridge_ptr = api.get_resource_ptr(res_ptr, SKETCH_HOST_BRIDGE_RES_ID)
    if bridge_ptr == 0:
        return False
    ref bridge = Pointer[SketchHostBridge, ImmutAnyOrigin](unsafe_from_address=bridge_ptr)[unsafe_offset=0]
    if not bridge.is_valid():
        return False
    var ctx_addr = _ctx_addr()
    if ctx_addr == 0:
        return False
    var ctx = Pointer[Int, MutAnyOrigin](unsafe_from_address=ctx_addr)
    ctx[unsafe_offset=0] = bridge_ptr
    ctx[unsafe_offset=1] = Int(is_reload)
    ctx[unsafe_offset=2] = 0  # clear frame_cb until sketch calls stage.on_frame(...)
    return True


def _guest_step_host(api_ptr: Int, res_ptr: Int, dt: Float32) -> Int32:
    var ctx_addr = _ctx_addr()
    if ctx_addr == 0:
        return Int32(-1)
    var ctx = Pointer[Int, MutAnyOrigin](unsafe_from_address=ctx_addr)
    var bridge_ptr = ctx[unsafe_offset=0]
    if bridge_ptr == 0 and api_ptr != 0 and res_ptr != 0:
        ref api = Pointer[_GuestPluginApiV2View, ImmutAnyOrigin](unsafe_from_address=api_ptr)[unsafe_offset=0]
        if api.magic == _GUEST_PLUGIN_API_V2_MAGIC and api.version == _GUEST_PLUGIN_API_VERSION:
            bridge_ptr = api.get_resource_ptr(res_ptr, SKETCH_HOST_BRIDGE_RES_ID)
            ctx[unsafe_offset=0] = bridge_ptr
    if bridge_ptr == 0:
        return Int32(-2)
    var cb_addr = ctx[unsafe_offset=2]
    if cb_addr != 0:
        ref bridge = Pointer[SketchHostBridge, ImmutAnyOrigin](unsafe_from_address=bridge_ptr)[unsafe_offset=0]
        var t = bridge.get_time_sec(bridge.host_ctx_addr)
        var step_dt = dt if dt > Float32(0.0) else bridge.get_dt(bridge.host_ctx_addr)
        var borrowed = Stage3D._borrowed(bridge_ptr, t, step_dt)
        var cb = _addr_to_fn(cb_addr)
        cb(borrowed, step_dt)
    return Int32(0)


def _guest_unload_host():
    var ctx_addr = _ctx_addr()
    if ctx_addr != 0:
        var ctx = Pointer[Int, MutAnyOrigin](unsafe_from_address=ctx_addr)
        ctx[unsafe_offset=2] = 0


def _fill_mesh_span(mesh: NativeMesh, mut span: GuestMeshSpan):
    span.pos_ptr = Int(mesh.positions.unsafe_ptr()) if len(mesh.positions) > 0 else 0
    span.pos_count = len(mesh.positions)
    span.nrm_ptr = Int(mesh.normals.unsafe_ptr()) if len(mesh.normals) > 0 else 0
    span.nrm_count = len(mesh.normals)
    span.uv_ptr = Int(mesh.texcoords.unsafe_ptr()) if len(mesh.texcoords) > 0 else 0
    span.uv_count = len(mesh.texcoords)
    span.uv1_ptr = Int(mesh.texcoords1.unsafe_ptr()) if len(mesh.texcoords1) > 0 else 0
    span.uv1_count = len(mesh.texcoords1)
    span.idx_ptr = Int(mesh.indices.unsafe_ptr()) if len(mesh.indices) > 0 else 0
    span.idx_count = len(mesh.indices)
    span.tan_ptr = Int(mesh.tangents.unsafe_ptr()) if len(mesh.tangents) > 0 else 0
    span.tan_count = len(mesh.tangents)
    span.col_ptr = Int(mesh.colors.unsafe_ptr()) if len(mesh.colors) > 0 else 0
    span.col_count = len(mesh.colors)
    span.ao_ptr = Int(mesh.ao.unsafe_ptr()) if len(mesh.ao) > 0 else 0
    span.ao_count = len(mesh.ao)
    span.base_color = mesh.base_color
    span.roughness = mesh.roughness
    span.metallic = mesh.metallic
    span.double_sided = Int32(1) if mesh.double_sided else Int32(0)
    span.alpha_mode = Int32(mesh.alpha_mode)
    span.alpha_cutoff = mesh.alpha_cutoff
    span.bounds_verts = mesh.bounds_verts
    span.bounds_cx = mesh.bounds_center.x
    span.bounds_cy = mesh.bounds_center.y
    span.bounds_cz = mesh.bounds_center.z
    span.bounds_r = mesh.bounds_radius


def _fill_mat_desc(mat: StageMaterial, mut desc: GuestMaterialDesc):
    desc.kind = mat.kind
    desc.asset_ptr = Int(Pointer(to=mat.asset))
    desc.glass_ptr = Int(Pointer(to=mat.glass_params))
    desc.cel_ptr = Int(Pointer(to=mat.cel_params))
    var sn = mat.shader_name.as_bytes()
    desc.shader_name_ptr = Int(sn.unsafe_ptr()) if len(sn) > 0 else 0
    desc.shader_name_len = len(sn)
    desc.shader_id = mat.shader_id
    desc.shader_spv_ptr = Int(mat.pending_shader_spv.unsafe_ptr()) if len(mat.pending_shader_spv) > 0 else 0
    desc.shader_spv_len = len(mat.pending_shader_spv)
    desc.shader_spv_rt_ptr = Int(mat.pending_shader_spv_rt.unsafe_ptr()) if len(mat.pending_shader_spv_rt) > 0 else 0
    desc.shader_spv_rt_len = len(mat.pending_shader_spv_rt)
    desc.alb_px_ptr = Int(mat.pending_albedo_px.unsafe_ptr()) if len(mat.pending_albedo_px) > 0 else 0
    desc.alb_w = mat.pending_albedo_w
    desc.alb_h = mat.pending_albedo_h
    desc.nrm_px_ptr = Int(mat.pending_normal_px.unsafe_ptr()) if len(mat.pending_normal_px) > 0 else 0
    desc.nrm_w = mat.pending_normal_w
    desc.nrm_h = mat.pending_normal_h
    desc.orm_px_ptr = Int(mat.pending_orm_px.unsafe_ptr()) if len(mat.pending_orm_px) > 0 else 0
    desc.orm_w = mat.pending_orm_w
    desc.orm_h = mat.pending_orm_h


@always_inline
def _str_span(s: String) -> Tuple[Pointer[UInt8, ImmutAnyOrigin], Int]:
    var b = s.as_bytes()
    var p = Pointer[UInt8, ImmutAnyOrigin](
        unsafe_from_address=Int(b.unsafe_ptr()) if len(b) > 0 else 0
    )
    return (p, len(b))


struct Stage3D(Movable, TextureUploadTarget):
    """Guest proxy `Stage3D` forwarding all calls across `SketchHostBridge` to `flint-sketch-host`."""

    var time_sec: Float32
    var dt: Float32
    var _bridge_ptr: Int
    var _host_ctx: Int
    var _stage_uid: UInt64

    def __init__(
        out self,
        title: String = "Flint Sketch",
        width: Int = 1280,
        height: Int = 720,
        mood: String = "golden_hour",
        headless: Bool = False,
        tier: UInt32 = _GUEST_DEFAULT_TIER,
    ):
        _ = tier
        self.time_sec = Float32(0.0)
        self.dt = Float32(1.0 / 60.0)
        self._bridge_ptr = 0
        self._host_ctx = 0
        self._stage_uid = UInt64(0)

        var ctx_addr = _ctx_addr()
        if ctx_addr != 0:
            var ctx = Pointer[Int, MutAnyOrigin](unsafe_from_address=ctx_addr)
            if ctx[unsafe_offset=0] != 0:
                self._bridge_ptr = ctx[unsafe_offset=0]
                ref bridge = self._bridge()[unsafe_offset=0]
                self._host_ctx = bridge.host_ctx_addr
                var is_reload = Int32(ctx[unsafe_offset=1])
                var t_sp = _str_span(title)
                var m_sp = _str_span(mood)
                _ = bridge.begin_stage(
                    self._host_ctx,
                    t_sp[0],
                    t_sp[1],
                    width,
                    height,
                    m_sp[0],
                    m_sp[1],
                    Int32(1) if headless else Int32(0),
                    is_reload,
                )
                keep(title)
                keep(mood)
                self._stage_uid = bridge.get_stage_uid(self._host_ctx)
                self.time_sec = bridge.get_time_sec(self._host_ctx)
                self.dt = bridge.get_dt(self._host_ctx)

    @staticmethod
    def _borrowed(bridge_ptr: Int, time_sec: Float32, dt: Float32) -> Stage3D:
        var out = Stage3D(_borrowed_marker=True)
        out._bridge_ptr = bridge_ptr
        if bridge_ptr != 0:
            ref b = Pointer[SketchHostBridge, ImmutAnyOrigin](unsafe_from_address=bridge_ptr)[unsafe_offset=0]
            out._host_ctx = b.host_ctx_addr
            out._stage_uid = b.get_stage_uid(out._host_ctx)
        out.time_sec = time_sec
        out.dt = dt
        return out^

    def __init__(out self, *, _borrowed_marker: Bool):
        _ = _borrowed_marker
        self.time_sec = Float32(0.0)
        self.dt = Float32(1.0 / 60.0)
        self._bridge_ptr = 0
        self._host_ctx = 0
        self._stage_uid = UInt64(0)

    @always_inline
    def _valid(self) -> Bool:
        return self._bridge_ptr != 0 and self._host_ctx != 0

    @always_inline
    def _bridge(self) -> Pointer[SketchHostBridge, ImmutAnyOrigin]:
        return Pointer[SketchHostBridge, ImmutAnyOrigin](unsafe_from_address=self._bridge_ptr)

    def uses_vulkan(self) -> Bool:
        if not self._valid():
            return False
        return self._bridge()[unsafe_offset=0].uses_vulkan(self._host_ctx) != 0

    def renderer_tier(self) -> UInt32:
        if not self._valid():
            return UInt32(0)
        return self._bridge()[unsafe_offset=0].renderer_tier(self._host_ctx)

    def width(self) -> Int:
        if not self._valid():
            return 0
        return self._bridge()[unsafe_offset=0].get_width(self._host_ctx)

    def height(self) -> Int:
        if not self._valid():
            return 0
        return self._bridge()[unsafe_offset=0].get_height(self._host_ctx)

    def active_mood(self) -> String:
        if not self._valid():
            return String("golden_hour")
        var buf = List[UInt8](length=128, fill=0)
        var n = self._bridge()[unsafe_offset=0].get_mood(
            self._host_ctx,
            Pointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(buf.unsafe_ptr())),
            len(buf),
        )
        keep(buf)
        if n <= 0:
            return String("golden_hour")
        buf.resize(n, 0)
        return String(unsafe_from_utf8=buf)

    def sun_azimuth(self) -> Float32:
        if not self._valid():
            return Float32(38.0)
        return self._bridge()[unsafe_offset=0].sun_azimuth(self._host_ctx)

    def sun_elevation(self) -> Float32:
        if not self._valid():
            return Float32(22.0)
        return self._bridge()[unsafe_offset=0].sun_elevation(self._host_ctx)

    def camera_eye(self) -> Vec3:
        if not self._valid():
            return Vec3()
        var out = List[Float32](length=3, fill=Float32(0.0))
        self._bridge()[unsafe_offset=0].camera_eye(
            self._host_ctx,
            Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(out.unsafe_ptr())),
        )
        keep(out)
        return Vec3(out[0], out[1], out[2])

    def camera_target(self) -> Vec3:
        if not self._valid():
            return Vec3()
        var out = List[Float32](length=3, fill=Float32(0.0))
        self._bridge()[unsafe_offset=0].camera_target(
            self._host_ctx,
            Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(out.unsafe_ptr())),
        )
        keep(out)
        return Vec3(out[0], out[1], out[2])

    def entity_of_bits(self, handle: Int) -> UInt64:
        if not self._valid():
            return UInt64(0)
        return self._bridge()[unsafe_offset=0].entity_of(self._host_ctx, handle)

    def upload_procedural_texture(
        mut self,
        pixels_argb: List[UInt32],
        w: Int,
        h: Int,
        kind: Int,
        srgb: Bool = True,
        generate_mips: Bool = True,
    ) -> Int:
        if not self._valid() or len(pixels_argb) == 0:
            return -1
        var slot = self._bridge()[unsafe_offset=0].upload_procedural_texture(
            self._host_ctx,
            Pointer[UInt32, ImmutAnyOrigin](unsafe_from_address=Int(pixels_argb.unsafe_ptr())),
            len(pixels_argb),
            w,
            h,
            kind,
            Int32(1) if srgb else Int32(0),
            Int32(1) if generate_mips else Int32(0),
        )
        keep(pixels_argb)
        return slot

    def register_material(mut self, mut mat: StageMaterial) -> Int:
        if mat.mat_id >= 0 and mat.mat_stage_uid == self._stage_uid and self._stage_uid != 0:
            return mat.mat_id
        if not self._valid():
            return -1
        var desc = GuestMaterialDesc()
        _fill_mat_desc(mat, desc)
        var id = self._bridge()[unsafe_offset=0].register_material(
            self._host_ctx,
            Pointer(to=desc).unsafe_origin_cast[MutAnyOrigin](),
        )
        keep(desc)
        keep(mat)
        mat.mat_id = id
        mat.mat_stage_uid = self._stage_uid if id >= 0 else UInt64(0)
        if id >= 0 and mat.kind == STAGE_MAT_SURFACE_SHADER:
            mat.shader_id = desc.shader_id
        return id

    def hotswap_surface_shader(mut self, name: String, shader: SurfaceShader) -> Bool:
        """Compiles `shader` and hot-swaps every registered shader slot matching `name`."""
        if not self._valid() or name.byte_length() == 0:
            return False
        var spv = shader.compile_spirv(enable_ray_query=False, use_tile_list=True)
        var spv_rt = shader.compile_spirv(enable_ray_query=True, use_tile_list=True)
        var nb = name.as_bytes()
        var _empty_u8 = UInt8(0)
        var _empty_u32 = UInt32(0)
        var n_ptr = Pointer[UInt8, ImmutAnyOrigin](
            unsafe_from_address=Int(nb.unsafe_ptr()) if len(nb) > 0 else Int(Pointer(to=_empty_u8))
        )
        var s_ptr = Pointer[UInt32, ImmutAnyOrigin](
            unsafe_from_address=Int(spv.unsafe_ptr()) if len(spv) > 0 else Int(Pointer(to=_empty_u32))
        )
        var r_ptr = Pointer[UInt32, ImmutAnyOrigin](
            unsafe_from_address=Int(spv_rt.unsafe_ptr()) if len(spv_rt) > 0 else Int(Pointer(to=_empty_u32))
        )
        var ok = self._bridge()[unsafe_offset=0].hotswap_surface_shader(
            self._host_ctx,
            n_ptr,
            len(nb),
            -1,
            s_ptr,
            len(spv),
            r_ptr,
            len(spv_rt),
        )
        keep(_empty_u8)
        keep(_empty_u32)
        keep(name)
        keep(spv)
        keep(spv_rt)
        return ok != 0

    def hotswap_surface_shader(mut self, shader_id: Int, shader: SurfaceShader) -> Bool:
        """Compiles `shader` and hot-swaps registered shader slot `shader_id`."""
        if not self._valid() or shader_id < 0:
            return False
        var spv = shader.compile_spirv(enable_ray_query=False, use_tile_list=True)
        var spv_rt = shader.compile_spirv(enable_ray_query=True, use_tile_list=True)
        var _empty_u8 = UInt8(0)
        var _empty_u32 = UInt32(0)
        var n_ptr = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=Int(Pointer(to=_empty_u8)))
        var s_ptr = Pointer[UInt32, ImmutAnyOrigin](
            unsafe_from_address=Int(spv.unsafe_ptr()) if len(spv) > 0 else Int(Pointer(to=_empty_u32))
        )
        var r_ptr = Pointer[UInt32, ImmutAnyOrigin](
            unsafe_from_address=Int(spv_rt.unsafe_ptr()) if len(spv_rt) > 0 else Int(Pointer(to=_empty_u32))
        )
        var ok = self._bridge()[unsafe_offset=0].hotswap_surface_shader(
            self._host_ctx,
            n_ptr,
            0,
            shader_id,
            s_ptr,
            len(spv),
            r_ptr,
            len(spv_rt),
        )
        keep(_empty_u8)
        keep(_empty_u32)
        keep(spv)
        keep(spv_rt)
        return ok != 0

    def group(
        mut self,
        name: String = "group",
        pos: Vec3 = Vec3(0.0, 0.0, 0.0),
        rot_deg: Vec3 = Vec3(0.0, 0.0, 0.0),
        scale: Vec3 = Vec3(1.0, 1.0, 1.0),
        parent: Int = -1,
    ) -> Int:
        if not self._valid():
            return -1
        var n_sp = _str_span(name)
        var h = self._bridge()[unsafe_offset=0].group(
            self._host_ctx,
            n_sp[0],
            n_sp[1],
            pos.x,
            pos.y,
            pos.z,
            rot_deg.x,
            rot_deg.y,
            rot_deg.z,
            scale.x,
            scale.y,
            scale.z,
            parent,
        )
        keep(name)
        return h

    def add(
        mut self,
        mesh: NativeMesh,
        mat: StageMaterial,
        pos: Vec3 = Vec3(0.0, 0.0, 0.0),
        rot_deg: Vec3 = Vec3(0.0, 0.0, 0.0),
        scale: Vec3 = Vec3(1.0, 1.0, 1.0),
        parent: Int = -1,
        cast_shadows: Bool = True,
    ) -> Int:
        if not self._valid():
            return -1
        var mspan = GuestMeshSpan()
        _fill_mesh_span(mesh, mspan)
        var mdesc = GuestMaterialDesc()
        _fill_mat_desc(mat, mdesc)
        var h = self._bridge()[unsafe_offset=0].add(
            self._host_ctx,
            Pointer(to=mspan).unsafe_origin_cast[MutAnyOrigin](),
            Pointer(to=mdesc).unsafe_origin_cast[MutAnyOrigin](),
            pos.x,
            pos.y,
            pos.z,
            rot_deg.x,
            rot_deg.y,
            rot_deg.z,
            scale.x,
            scale.y,
            scale.z,
            parent,
            Int32(1) if cast_shadows else Int32(0),
        )
        keep(mspan)
        keep(mdesc)
        keep(mesh)
        keep(mat)
        return h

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
        var out_handles = List[Int]()
        if not self._valid() or count <= 0:
            return out_handles^
        var cap = min(count, _MAX_GUEST_SCATTER)
        out_handles.resize(cap, -1)
        var pspan = GuestMeshSpan()
        _fill_mesh_span(mesh_proto, pspan)
        var sspan = GuestMeshSpan()
        _fill_mesh_span(surface_mesh, sspan)
        var mdesc = GuestMaterialDesc()
        _fill_mat_desc(mat, mdesc)
        var written = self._bridge()[unsafe_offset=0].scatter(
            self._host_ctx,
            Pointer(to=pspan).unsafe_origin_cast[MutAnyOrigin](),
            Pointer(to=mdesc).unsafe_origin_cast[MutAnyOrigin](),
            Pointer(to=sspan).unsafe_origin_cast[MutAnyOrigin](),
            count,
            min_dist,
            seed,
            yaw_jitter,
            scale_min,
            scale_max,
            tilt_max_deg,
            noise_mask_threshold,
            Int32(1) if align_normal else Int32(0),
            parent,
            Int32(1) if cast_shadows else Int32(0),
            Pointer[Int, MutAnyOrigin](unsafe_from_address=Int(out_handles.unsafe_ptr())),
            cap,
        )
        keep(pspan)
        keep(sspan)
        keep(mdesc)
        keep(mesh_proto)
        keep(surface_mesh)
        keep(mat)
        keep(out_handles)
        if written < 0:
            written = 0
        if written < len(out_handles):
            out_handles.resize(written, -1)
        return out_handles^

    def set_pos(mut self, handle: Int, pos: Vec3):
        if self._valid():
            self._bridge()[unsafe_offset=0].set_pos(self._host_ctx, handle, pos.x, pos.y, pos.z)

    def set_rot(mut self, handle: Int, rot_deg: Vec3):
        if self._valid():
            self._bridge()[unsafe_offset=0].set_rot(self._host_ctx, handle, rot_deg.x, rot_deg.y, rot_deg.z)

    def set_scale(mut self, handle: Int, scale: Vec3):
        if self._valid():
            self._bridge()[unsafe_offset=0].set_scale(self._host_ctx, handle, scale.x, scale.y, scale.z)

    def sun(
        mut self,
        azimuth_deg: Float32,
        elevation_deg: Float32,
        color: Vec3 = Vec3(1.0, 0.96, 0.88),
        intensity: Float32 = 3.2,
    ):
        if self._valid():
            self._bridge()[unsafe_offset=0].sun(
                self._host_ctx, azimuth_deg, elevation_deg, color.x, color.y, color.z, intensity
            )

    def sun_direction(mut self, azimuth_deg: Float32, elevation_deg: Float32):
        if self._valid():
            self._bridge()[unsafe_offset=0].sun_direction(self._host_ctx, azimuth_deg, elevation_deg)

    def mood(mut self, preset: String):
        if not self._valid():
            return
        var sp = _str_span(preset)
        self._bridge()[unsafe_offset=0].set_mood(self._host_ctx, sp[0], sp[1])
        keep(preset)

    def point_light(
        mut self,
        pos: Vec3,
        color: Vec3,
        intensity: Float32 = 10.0,
        radius: Float32 = 8.0,
    ) -> Int:
        if not self._valid():
            return -1
        return self._bridge()[unsafe_offset=0].point_light(
            self._host_ctx, pos.x, pos.y, pos.z, color.x, color.y, color.z, intensity, radius
        )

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
        if not self._valid():
            return -1
        return self._bridge()[unsafe_offset=0].spot_light(
            self._host_ctx,
            pos.x,
            pos.y,
            pos.z,
            target.x,
            target.y,
            target.z,
            color.x,
            color.y,
            color.z,
            intensity,
            radius,
            inner_deg,
            outer_deg,
        )

    def water_plane(
        mut self,
        y: Float32 = 0.0,
        absorption: Vec3 = Vec3(0.35, 0.08, 0.04),
        wave_scale: Float32 = 1.0,
        foam: Float32 = 0.25,
        bounds_min_xz: Tuple[Float32, Float32] = (Float32(-200.0), Float32(-200.0)),
        bounds_max_xz: Tuple[Float32, Float32] = (Float32(200.0), Float32(200.0)),
    ):
        if self._valid():
            self._bridge()[unsafe_offset=0].water_plane(
                self._host_ctx,
                y,
                absorption.x,
                absorption.y,
                absorption.z,
                wave_scale,
                foam,
                bounds_min_xz[0],
                bounds_min_xz[1],
                bounds_max_xz[0],
                bounds_max_xz[1],
            )

    def particles(
        mut self,
        preset: String,
        pos: Vec3 = Vec3(0.0, 0.0, 0.0),
        rate: Float32 = 24.0,
        scale: Float32 = 1.0,
    ) -> Int:
        if not self._valid():
            return -1
        var sp = _str_span(preset)
        var h = self._bridge()[unsafe_offset=0].particles(self._host_ctx, sp[0], sp[1], pos.x, pos.y, pos.z, rate, scale)
        keep(preset)
        return h

    def frame_all(mut self, padding: Float32 = 1.15):
        if self._valid():
            self._bridge()[unsafe_offset=0].frame_all(self._host_ctx, padding)

    def set_camera(mut self, eye: Vec3, target: Vec3, fov_deg: Float32 = 55.0):
        if self._valid():
            self._bridge()[unsafe_offset=0].set_camera(
                self._host_ctx, eye.x, eye.y, eye.z, target.x, target.y, target.z, fov_deg
            )

    def tweak_number(
        mut self,
        name: String,
        default: Float32,
        min_value: Float32,
        max_value: Float32,
        step: Float32 = 0,
    ) -> Int:
        if not self._valid():
            return -1
        var sp = _str_span(name)
        var h = self._bridge()[unsafe_offset=0].tweak_number(self._host_ctx, sp[0], sp[1], default, min_value, max_value, step)
        keep(name)
        return h

    def tweak_int(mut self, name: String, default: Int, min_value: Int, max_value: Int) -> Int:
        if not self._valid():
            return -1
        var sp = _str_span(name)
        var h = self._bridge()[unsafe_offset=0].tweak_int(self._host_ctx, sp[0], sp[1], default, min_value, max_value)
        keep(name)
        return h

    def tweak_toggle(mut self, name: String, default: Bool = False) -> Int:
        if not self._valid():
            return -1
        var sp = _str_span(name)
        var h = self._bridge()[unsafe_offset=0].tweak_toggle(self._host_ctx, sp[0], sp[1], Int32(1) if default else Int32(0))
        keep(name)
        return h

    def tweak_choice(mut self, name: String, var options: List[String], default: Int = 0) -> Int:
        if not self._valid():
            return -1
        var flat = List[UInt8]()
        for i in range(len(options)):
            for b in options[i].as_bytes():
                flat.append(b)
            flat.append(UInt8(0))
        var sp = _str_span(name)
        var opt_ptr = Pointer[UInt8, ImmutAnyOrigin](
            unsafe_from_address=Int(flat.unsafe_ptr()) if len(flat) > 0 else 0
        )
        var h = self._bridge()[unsafe_offset=0].tweak_choice(self._host_ctx, sp[0], sp[1], opt_ptr, len(flat), default)
        keep(name)
        keep(flat)
        return h

    def tweak_action(mut self, name: String) -> Int:
        if not self._valid():
            return -1
        var sp = _str_span(name)
        var h = self._bridge()[unsafe_offset=0].tweak_action(self._host_ctx, sp[0], sp[1])
        keep(name)
        return h

    def tweak_get(self, name: String) -> Float32:
        if not self._valid():
            return Float32(0.0)
        var sp = _str_span(name)
        var v = self._bridge()[unsafe_offset=0].tweak_get(self._host_ctx, sp[0], sp[1])
        keep(name)
        return v

    def tweak_get_int(self, name: String) -> Int:
        if not self._valid():
            return 0
        var sp = _str_span(name)
        var v = self._bridge()[unsafe_offset=0].tweak_get_int(self._host_ctx, sp[0], sp[1])
        keep(name)
        return v

    def tweak_on(self, name: String) -> Bool:
        if not self._valid():
            return False
        var sp = _str_span(name)
        var v = self._bridge()[unsafe_offset=0].tweak_on(self._host_ctx, sp[0], sp[1]) != 0
        keep(name)
        return v

    def tweak_option(self, name: String) -> String:
        if not self._valid():
            return String()
        var sp = _str_span(name)
        var buf = List[UInt8](length=256, fill=0)
        var n = self._bridge()[unsafe_offset=0].tweak_option(
            self._host_ctx,
            sp[0],
            sp[1],
            Pointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(buf.unsafe_ptr())),
            len(buf),
        )
        keep(name)
        keep(buf)
        if n <= 0:
            return String()
        buf.resize(n, 0)
        return String(unsafe_from_utf8=buf)

    def tweak_fired(mut self, name: String) -> Bool:
        if not self._valid():
            return False
        var sp = _str_span(name)
        var v = self._bridge()[unsafe_offset=0].tweak_fired(self._host_ctx, sp[0], sp[1]) != 0
        keep(name)
        return v

    def tweak_press(mut self, name: String):
        if self._valid():
            var sp = _str_span(name)
            self._bridge()[unsafe_offset=0].tweak_press(self._host_ctx, sp[0], sp[1])
            keep(name)

    def tweak_set(mut self, name: String, value: Float32) -> Bool:
        if not self._valid():
            return False
        var sp = _str_span(name)
        var ok = self._bridge()[unsafe_offset=0].tweak_set(self._host_ctx, sp[0], sp[1], value) != 0
        keep(name)
        return ok

    def tweak_load(mut self) -> Int:
        if not self._valid():
            return 0
        return self._bridge()[unsafe_offset=0].tweak_load(self._host_ctx)

    def tweak_save(mut self) -> Bool:
        if not self._valid():
            return False
        return self._bridge()[unsafe_offset=0].tweak_save(self._host_ctx) != 0

    def on_frame(mut self, cb: StageFrameFn):
        var ctx_addr = _ctx_addr()
        if ctx_addr != 0:
            var ctx = Pointer[Int, MutAnyOrigin](unsafe_from_address=ctx_addr)
            ctx[unsafe_offset=2] = _fn_to_addr(cb)

    def step_callback(mut self, cb: StageFrameFn):
        self.on_frame(cb)

    def capture_shot(mut self, out_path: String) -> Bool:
        if not self._valid():
            return False
        var sp = _str_span(out_path)
        var ok = self._bridge()[unsafe_offset=0].capture_shot(self._host_ctx, sp[0], sp[1]) != 0
        keep(out_path)
        return ok

    def run(mut self, max_frames: Int = 0):
        _ = max_frames
        if self._valid():
            self._bridge()[unsafe_offset=0].finish_run(self._host_ctx)


def scatter(
    mut stage: Stage3D,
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
    """Scatters `mesh_proto` instances over `surface_mesh` on `stage` and returns spawned handle IDs."""
    return stage.scatter(
        mesh_proto,
        mat,
        surface_mesh,
        count=count,
        min_dist=min_dist,
        seed=seed,
        yaw_jitter=yaw_jitter,
        scale_min=scale_min,
        scale_max=scale_max,
        tilt_max_deg=tilt_max_deg,
        noise_mask_threshold=noise_mask_threshold,
        align_normal=align_normal,
        parent=parent,
        cast_shadows=cast_shadows,
    )
