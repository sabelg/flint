"""Lightweight C-ABI Guest Proxy for Sub-Second Hot-Reloadable Sketches (`flint.sketch.guest`).

Provides identical public symbols to `flint.sketch` (`Stage3D`, `StageMaterial`, `scatter`,
`TexCanvas`, `mat_*`) while delegating all rendering, ECS, camera, and `TweakPanel` operations
to the pre-built `flint-sketch-host` via `SketchHostBridge`.
"""
from std.benchmark import keep
from std.collections import List
from std.ffi import external_call
from flint.sketch.stage_props import StagePropStore
from flint.assets.model import NativeMesh
from flint.core.math import Mat4, Quat, Vec3
from flint.core.serial import BlobWriter
from flint.core.transform import trs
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

comptime BUS_MUSIC: Int = 2
from flint.render.surface_shader import SurfaceShader
from flint.sketch.camera import StageCamera
from flint.camera.spline_sequencer import DroneSplinePath
from flint.render.shader_dsl import ShaderParamBlock
from flint.render.shader_transpile import emit_image_effect_glsl_es300, emit_image_effect_wgsl
from flint.render.sketch_effects import (
    ImageEffectFn,
    ImageEffectInputs,
    StylizedLookdevConfig,
    compile_image_effect,
    compile_image_effect_ir,
)
from flint.physics.plugin import (
    ClothMeshComponent,
    RopeChainComponent,
    TearableClothComponent,
    TearableRopeComponent,
)
from flint.procedural.biome_scatter import BiomeInstance, BiomeScatterGraph, BiomeScatterResult
from flint.procedural.botany import SPECIES_FOLIAGE_CONIFER, SPECIES_FOLIAGE_PALM
from flint.procedural.forest_succession import PLANT_LOD_IMPOSTOR
from flint.procedural.grammar_wfc import (
    WfcGrid3D,
    WfcSolveResult,
    build_wfc_settlement_mesh,
    build_wfc_settlement_mesh_on_terrain,
)
from flint.procedural.sdf import SdfDcConfig, SdfGraph, contour_sdf
from flint.procedural.terrain_graph import TerrainField
from flint.procedural.weathering import WeatheringConfig, analyze_mesh_weathering
from flint.procedural.world_recipe import WorldRecipeGraph, WorldRecipeOutput
from flint.render.aaa_3dgs import GaussianSplat3D, pack_3dgs_splats_flat
from flint.render.aaa_foliage_field import (
    FoliageFieldDispatch,
    FoliageFieldSystem,
    FoliageInstanceGpu,
    TrampleStamp,
)
from flint.app.hot_reload import FLINT_PLUGIN_API_VERSION, FlintPluginApiV2
from flint.sketch._objects_bridge import StageHit
from flint.sketch._bridge import (
    GUEST_3DGS_STRIDE_FLOATS,
    GuestDroneKeyframe,
    GuestImageEffectDesc,
    GuestMaterialDesc,
    GuestMeshSpan,
    GuestStreamingStats,
    GuestStylizedLookdevDesc,
    GuestTurntableConfig,
    SKETCH_HOST_BRIDGE_RES_ID,
    SketchHostBridge,
    SketchHostBridgeV6Ext,
    compute_sketch_abi_layout_hash,
    validate_plugin_api_v2,
)

comptime TurntableConfig = GuestTurntableConfig
from flint.sketch.geometry import line_geometry, point_geometry
from flint.sketch._scatter_sampler import ScatterPlacement, sample_surface_scatter

comptime _GUEST_PLUGIN_API_VERSION: UInt32 = FLINT_PLUGIN_API_VERSION
comptime _GUEST_DEFAULT_TIER: UInt32 = 2
comptime _GUEST_SCATTER_CHUNK: Int = 4096

comptime StageFrameFn = def(mut Stage3D, Float32) thin -> None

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


def _guest_foliage_blade_mesh() -> NativeMesh:
    """Compact unit arched grass blade mesh (`7` verts, `5` tris) for batched guest foliage instancing."""
    var m = NativeMesh()
    m.name = "foliage_blade"
    m.double_sided = True
    var ys: Array[Float32, 4] = [Float32(0.0), Float32(0.35), Float32(0.72), Float32(1.0)]
    var ws: Array[Float32, 4] = [Float32(0.5), Float32(0.42), Float32(0.24), Float32(0.0)]
    var zs: Array[Float32, 4] = [Float32(0.0), Float32(0.03), Float32(0.10), Float32(0.20)]
    for ri in range(3):
        var hw = ws[ri]
        var y = ys[ri]
        var z = zs[ri]
        m.positions.append(-hw); m.positions.append(y); m.positions.append(z)
        m.normals.append(Float32(0.0)); m.normals.append(Float32(0.25)); m.normals.append(Float32(0.968))
        m.texcoords.append(Float32(0.0)); m.texcoords.append(y)
        m.positions.append(hw); m.positions.append(y); m.positions.append(z)
        m.normals.append(Float32(0.0)); m.normals.append(Float32(0.25)); m.normals.append(Float32(0.968))
        m.texcoords.append(Float32(1.0)); m.texcoords.append(y)
    # Pointed tip (vertex 6)
    m.positions.append(Float32(0.0)); m.positions.append(ys[3]); m.positions.append(zs[3])
    m.normals.append(Float32(0.0)); m.normals.append(Float32(0.35)); m.normals.append(Float32(0.936))
    m.texcoords.append(Float32(0.5)); m.texcoords.append(Float32(1.0))
    var tris: Array[Int, 15] = [0, 1, 2, 1, 3, 2, 2, 3, 4, 3, 5, 4, 4, 5, 6]
    for i in range(15):
        m.indices.append(tris[i])
    return m^


def _guest_foliage_blade_mat4(b: FoliageInstanceGpu, stamps: List[TrampleStamp]) -> Mat4:
    var w = max(Float32(0.01), b.width)
    var h = max(Float32(0.05), b.height)
    var bend_rad = Float32(0.0)
    var yaw = b.yaw_rad
    for si in range(len(stamps)):
        var st = stamps[si]
        var r = max(Float32(0.05), st.radius)
        var dx = b.pos.x - st.center.x
        var dz = b.pos.z - st.center.z
        var d2 = dx * dx + dz * dz
        if d2 < r * r:
            var frac = Float32(1.0) - (d2 / (r * r))
            var push = frac * max(Float32(0.0), min(Float32(1.0), st.strength))
            if push > bend_rad:
                bend_rad = push * Float32(1.25)
    var q = Quat.from_axis_angle(Vec3(0.0, 1.0, 0.0), yaw)
    if bend_rad > Float32(1.0e-4):
        q = (q * Quat.from_axis_angle(Vec3(1.0, 0.0, 0.0), bend_rad)).normalized()
    return trs(b.pos, q, Vec3(w, h, w))


def _guest_bind_host(api_ptr: Int, res_ptr: Int, is_reload: Int32) -> Bool:
    if api_ptr == 0 or res_ptr == 0:
        return False
    ref api = Pointer[FlintPluginApiV2, ImmutAnyOrigin](unsafe_from_address=api_ptr)[unsafe_offset=0]
    if not validate_plugin_api_v2(api):
        print("[Flint Sketch Guest] ERROR: FlintPluginApiV2 ABI mismatch; rejecting guest load.")
        return False
    var bridge_ptr = api.get_resource_ptr(res_ptr, SKETCH_HOST_BRIDGE_RES_ID)
    if bridge_ptr == 0:
        return False
    ref bridge = Pointer[SketchHostBridge, ImmutAnyOrigin](unsafe_from_address=bridge_ptr)[unsafe_offset=0]
    if not bridge.is_valid():
        print(
            "[Flint Sketch Guest] ERROR: SketchHostBridge ABI layout hash mismatch (host=",
            bridge.abi_layout_hash,
            "guest=",
            compute_sketch_abi_layout_hash(),
            "); rejecting guest load.",
        )
        return False
    var ctx_addr = _ctx_addr()
    if ctx_addr == 0:
        return False
    var ctx = Pointer[Int, MutAnyOrigin](unsafe_from_address=ctx_addr)
    ctx[unsafe_offset=0] = bridge_ptr
    ctx[unsafe_offset=1] = Int(is_reload)
    ctx[unsafe_offset=2] = 0  # clear frame_cb until sketch calls stage.on_frame(...)
    ctx[unsafe_offset=3] = 0  # clear re-entrancy flag
    return True


def _guest_step_host(api_ptr: Int, res_ptr: Int, dt: Float32) -> Int32:
    var ctx_addr = _ctx_addr()
    if ctx_addr == 0:
        return Int32(-1)
    var ctx = Pointer[Int, MutAnyOrigin](unsafe_from_address=ctx_addr)
    var bridge_ptr = ctx[unsafe_offset=0]
    if bridge_ptr == 0 and api_ptr != 0 and res_ptr != 0:
        ref api = Pointer[FlintPluginApiV2, ImmutAnyOrigin](unsafe_from_address=api_ptr)[unsafe_offset=0]
        if validate_plugin_api_v2(api):
            bridge_ptr = api.get_resource_ptr(res_ptr, SKETCH_HOST_BRIDGE_RES_ID)
            ctx[unsafe_offset=0] = bridge_ptr
    if bridge_ptr == 0:
        return Int32(-2)
    ref bridge = Pointer[SketchHostBridge, ImmutAnyOrigin](unsafe_from_address=bridge_ptr)[unsafe_offset=0]
    if not bridge.is_valid():
        return Int32(-3)
    var cb_addr = ctx[unsafe_offset=2]
    if cb_addr != 0:
        var t = bridge.get_time_sec(bridge.host_ctx_addr)
        var step_dt = dt if dt > Float32(0.0) else bridge.get_dt(bridge.host_ctx_addr)
        var borrowed = Stage3D._borrowed(bridge_ptr, t, step_dt)
        var cb = _addr_to_fn(cb_addr)
        ctx[unsafe_offset=3] = 1
        cb(borrowed, step_dt)
        ctx[unsafe_offset=3] = 0
    return Int32(0)


def _guest_unload_host():
    var ctx_addr = _ctx_addr()
    if ctx_addr != 0:
        var ctx = Pointer[Int, MutAnyOrigin](unsafe_from_address=ctx_addr)
        ctx[unsafe_offset=2] = 0
        ctx[unsafe_offset=3] = 0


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
    desc.mat_id = mat.mat_id
    desc.mat_stage_uid = mat.mat_stage_uid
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
    var sg = mat.pending_shader_glsl.as_bytes()
    desc.shader_glsl_ptr = Int(sg.unsafe_ptr()) if len(sg) > 0 else 0
    desc.shader_glsl_len = len(sg)
    var sw = mat.pending_shader_wgsl.as_bytes()
    desc.shader_wgsl_ptr = Int(sw.unsafe_ptr()) if len(sw) > 0 else 0
    desc.shader_wgsl_len = len(sw)
    desc.shader_params_ptr = Int(Pointer(to=mat.shader_params)) if mat.has_shader_params else 0
    desc.alb_px_ptr = Int(mat.pending_albedo_px.unsafe_ptr()) if len(mat.pending_albedo_px) > 0 else 0
    desc.alb_w = mat.pending_albedo_w
    desc.alb_h = mat.pending_albedo_h
    desc.nrm_px_ptr = Int(mat.pending_normal_px.unsafe_ptr()) if len(mat.pending_normal_px) > 0 else 0
    desc.nrm_w = mat.pending_normal_w
    desc.nrm_h = mat.pending_normal_h
    desc.orm_px_ptr = Int(mat.pending_orm_px.unsafe_ptr()) if len(mat.pending_orm_px) > 0 else 0
    desc.orm_w = mat.pending_orm_w
    desc.orm_h = mat.pending_orm_h
    desc.emi_px_ptr = Int(mat.pending_emissive_px.unsafe_ptr()) if len(mat.pending_emissive_px) > 0 else 0
    desc.emi_w = mat.pending_emissive_w
    desc.emi_h = mat.pending_emissive_h


@always_inline
def _str_span(s: String) -> Tuple[Pointer[UInt8, ImmutAnyOrigin], Int]:
    var b = s.as_bytes()
    var p = Pointer[UInt8, ImmutAnyOrigin](
        unsafe_from_address=Int(b.unsafe_ptr()) if len(b) > 0 else 0
    )
    return (p, len(b))


struct Stage3D(Movable, TextureUploadTarget, StagePropStore):
    """Guest proxy `Stage3D` forwarding all calls across `SketchHostBridge` to `flint-sketch-host`."""

    var time_sec: Float32
    var dt: Float32
    var _bridge_ptr: Int
    var _host_ctx: Int
    var _stage_uid: UInt64
    var _foliage_handles: List[Int]
    var _foliage_blades: List[FoliageInstanceGpu]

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
        self._foliage_handles = List[Int]()
        self._foliage_blades = List[FoliageInstanceGpu]()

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
        self._foliage_handles = List[Int]()
        self._foliage_blades = List[FoliageInstanceGpu]()

    @always_inline
    def _valid(self) -> Bool:
        return self._bridge_ptr != 0 and self._host_ctx != 0

    @always_inline
    def _bridge(self) -> Pointer[SketchHostBridge, ImmutAnyOrigin]:
        return Pointer[SketchHostBridge, ImmutAnyOrigin](unsafe_from_address=self._bridge_ptr)

    def name_of(self, handle: Int) -> String:
        if not self._valid():
            return String()
        var scratch = UInt8(0)
        var n = self._bridge()[].objects.name_of(self._host_ctx, handle, Pointer(to=scratch).unsafe_origin_cast[MutAnyOrigin](), 0)
        var buf = List[UInt8](length=n, fill=0)
        if n > 0:
            _ = self._bridge()[].objects.name_of(self._host_ctx, handle, buf.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), n)
        return String(unsafe_from_utf8=buf)

    def set_name(mut self, handle: Int, name: String) -> Bool:
        if not self._valid():
            return False
        var sp = _str_span(name)
        var result = self._bridge()[].objects.set_name(self._host_ctx, handle, sp[0], sp[1]) != 0
        keep(name)
        return result

    def find(self, name: String) -> Int:
        if not self._valid():
            return -1
        var sp = _str_span(name)
        var result = self._bridge()[].objects.find(self._host_ctx, sp[0], sp[1])
        keep(name)
        return result

    def parent_of(self, handle: Int) -> Int:
        if not self._valid():
            return -1
        return self._bridge()[].objects.parent_of(self._host_ctx, handle)

    def children(self, handle: Int) -> List[Int]:
        if not self._valid():
            return List[Int]()
        var scratch = Int(0)
        var n = self._bridge()[].objects.children(self._host_ctx, handle, Pointer(to=scratch).unsafe_origin_cast[MutAnyOrigin](), 0)
        var buf = List[Int](length=n, fill=0)
        if n > 0:
            _ = self._bridge()[].objects.children(self._host_ctx, handle, buf.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), n)
        return buf^

    def position(self, handle: Int) -> Vec3:
        if not self._valid():
            return Vec3()
        var out = Vec3()
        self._bridge()[].objects.position(self._host_ctx, handle, Pointer(to=out).unsafe_origin_cast[MutAnyOrigin]())
        return out

    def rotation(self, handle: Int) -> Vec3:
        if not self._valid():
            return Vec3()
        var out = Vec3()
        self._bridge()[].objects.rotation(self._host_ctx, handle, Pointer(to=out).unsafe_origin_cast[MutAnyOrigin]())
        return out

    def scale(self, handle: Int) -> Vec3:
        if not self._valid():
            return Vec3()
        var out = Vec3()
        self._bridge()[].objects.scale(self._host_ctx, handle, Pointer(to=out).unsafe_origin_cast[MutAnyOrigin]())
        return out

    def world_position(self, handle: Int) -> Vec3:
        if not self._valid():
            return Vec3()
        var out = Vec3()
        self._bridge()[].objects.world_position(self._host_ctx, handle, Pointer(to=out).unsafe_origin_cast[MutAnyOrigin]())
        return out

    def visible(self, handle: Int) -> Bool:
        if not self._valid():
            return False
        return self._bridge()[].objects.visible(self._host_ctx, handle) != 0

    def set_visible(mut self, handle: Int, value: Bool) -> Bool:
        if not self._valid():
            return False
        return self._bridge()[].objects.set_visible(self._host_ctx, handle, Int32(value)) != 0

    def reparent(mut self, handle: Int, new_parent: Int = -1) -> Bool:
        if not self._valid():
            return False
        return self._bridge()[].objects.reparent(self._host_ctx, handle, new_parent) != 0

    def remove(mut self, handle: Int) -> Bool:
        if not self._valid():
            return False
        return self._bridge()[].objects.remove(self._host_ctx, handle) != 0

    def state_get(self, name: String, default: Float32 = 0.0) -> Float32:
        if not self._valid():
            return default
        var sp = _str_span(name)
        var result = self._bridge()[].objects.state_get(self._host_ctx, sp[0], sp[1], default)
        keep(name)
        return result

    def state_set(mut self, name: String, value: Float32):
        if not self._valid():
            return
        var sp = _str_span(name)
        self._bridge()[].objects.state_set(self._host_ctx, sp[0], sp[1], value)
        keep(name)

    def state_get_i64(self, name: String, default: Int64 = 0) -> Int64:
        if not self._valid():
            return default
        var sp = _str_span(name)
        var result = self._bridge()[unsafe_offset=0].state_get_i64(self._host_ctx, sp[0], sp[1], default)
        keep(name)
        return result

    def state_set_i64(mut self, name: String, value: Int64):
        if not self._valid():
            return
        var sp = _str_span(name)
        self._bridge()[unsafe_offset=0].state_set_i64(self._host_ctx, sp[0], sp[1], value)
        keep(name)

    def state_get_vec3(self, name: String, default: Vec3 = Vec3()) -> Vec3:
        return Vec3(
            self.state_get(name + ".x", default.x),
            self.state_get(name + ".y", default.y),
            self.state_get(name + ".z", default.z),
        )

    def state_set_vec3(mut self, name: String, value: Vec3):
        self.state_set(name + ".x", value.x)
        self.state_set(name + ".y", value.y)
        self.state_set(name + ".z", value.z)

    def get_state_bytes(self) -> List[UInt8]:
        var out = List[UInt8]()
        if not self._valid():
            return out^
        var dummy = UInt8(0)
        var total = self._bridge()[unsafe_offset=0].state_get_bytes(
            self._host_ctx, Pointer(to=dummy).unsafe_origin_cast[MutAnyOrigin](), 0
        )
        keep(dummy)
        if total <= 0:
            return out^
        out.resize(total, UInt8(0))
        var got = self._bridge()[unsafe_offset=0].state_get_bytes(
            self._host_ctx,
            Pointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(out.unsafe_ptr())),
            total,
        )
        keep(out)
        if got < total:
            out.resize(max(0, got), UInt8(0))
        return out^

    def set_state_bytes(mut self, data: List[UInt8]):
        if not self._valid():
            return
        var dummy = UInt8(0)
        var ptr = Pointer[UInt8, ImmutAnyOrigin](
            unsafe_from_address=Int(data.unsafe_ptr()) if len(data) > 0 else Int(Pointer(to=dummy))
        )
        self._bridge()[unsafe_offset=0].state_set_bytes(self._host_ctx, ptr, len(data))
        keep(data)
        keep(dummy)

    def pointer_x(self) -> Float32:
        if not self._valid():
            return -1
        return self._bridge()[].objects.pointer_x(self._host_ctx)

    def pointer_y(self) -> Float32:
        if not self._valid():
            return -1
        return self._bridge()[].objects.pointer_y(self._host_ctx)

    def pointer_clicked(self, button: Int = 0) -> Bool:
        if not self._valid():
            return False
        return self._bridge()[].objects.pointer_clicked(self._host_ctx, button) != 0

    def pointer_down(self, button: Int = 0) -> Bool:
        if not self._valid():
            return False
        return self._bridge()[].objects.pointer_down(self._host_ctx, button) != 0

    def key_pressed(self, key: Int) -> Bool:
        if not self._valid():
            return False
        return self._bridge()[].objects.key_pressed(self._host_ctx, key) != 0

    def key_down(self, key: Int) -> Bool:
        if not self._valid():
            return False
        return self._bridge()[].objects.key_down(self._host_ctx, key) != 0

    def pick(self, x: Float32, y: Float32) -> StageHit:
        if not self._valid():
            return StageHit()
        var out = StageHit()
        self._bridge()[].objects.pick(self._host_ctx, x, y, Pointer(to=out).unsafe_origin_cast[MutAnyOrigin]())
        return out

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

    def _paint_pixels(mut self, name: String, canvas: TexCanvas, x: Int, y: Int, create: Bool) -> Int:
        if not self._valid():
            return -1
        var span = _str_span(name)
        var result = self._bridge()[].paint(self._host_ctx, Int32(create), Int(span[0]), span[1], x, y,
            canvas.width, canvas.height, Int(canvas.pixels.unsafe_ptr()), len(canvas.pixels))
        keep(name)
        keep(canvas.pixels)
        return result

    def create_paint_texture(mut self, name: String, canvas: TexCanvas) -> Int:
        return self._paint_pixels(name, canvas, 0, 0, True)

    def paint_region(mut self, name: String, x: Int, y: Int, stamp: TexCanvas) -> Bool:
        return self._paint_pixels(name, stamp, x, y, False) >= 0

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

    def load_model(mut self, path: String, parent: Int = -1) -> Int:
        if not self._valid():
            return -1
        var p = _str_span(path)
        var root = self._bridge()[unsafe_offset=0].load_model(self._host_ctx, p[0], p[1], parent)
        keep(path)
        return root

    def model_node(self, root: Int, name: String) -> Int:
        if not self._valid():
            return -1
        var p = _str_span(name)
        var node = self._bridge()[unsafe_offset=0].model_node(self._host_ctx, root, p[0], p[1])
        keep(name)
        return node

    def play_clip(mut self, root: Int, name: String, loop: Bool = True) -> Bool:
        if not self._valid():
            return False
        var p = _str_span(name)
        var ok = self._bridge()[unsafe_offset=0].play_clip(self._host_ctx, root, p[0], p[1], Int32(loop))
        keep(name)
        return ok != 0

    def crossfade_clip(mut self, root: Int, name: String, seconds: Float32, loop: Bool = True) -> Bool:
        if not self._valid():
            return False
        var p = _str_span(name)
        var ok = self._bridge()[].crossfade_clip(self._host_ctx, root, p[0], p[1], seconds, Int32(loop))
        keep(name)
        return ok != 0

    def seek_clip(mut self, root: Int, seconds: Float32) -> Bool:
        return self._valid() and self._bridge()[].seek_clip(self._host_ctx, root, seconds) != 0

    def set_clip_rate(mut self, root: Int, rate: Float32) -> Bool:
        return self._valid() and self._bridge()[].set_clip_rate(self._host_ctx, root, rate) != 0

    def pause_clip(mut self, root: Int) -> Bool:
        return self._valid() and self._bridge()[unsafe_offset=0].clip_playing(self._host_ctx, root, 0) != 0

    def resume_clip(mut self, root: Int) -> Bool:
        return self._valid() and self._bridge()[unsafe_offset=0].clip_playing(self._host_ctx, root, 1) != 0

    def clip_time(self, root: Int) -> Float32:
        return self._bridge()[unsafe_offset=0].clip_time(self._host_ctx, root) if self._valid() else Float32(-1)

    def load_texture(mut self, path: String, role: String = "albedo") -> Int:
        if not self._valid():
            return -1
        var p = _str_span(path)
        var r = _str_span(role)
        var slot = self._bridge()[unsafe_offset=0].load_texture(self._host_ctx, p[0], p[1], r[0], r[1])
        keep(path)
        keep(role)
        return slot

    def set_shader_parameters(
        mut self, material_id: Int, color: Vec3, values: Vec3, texture: Int = -1,
    ) -> Bool:
        if not self._valid():
            return False
        return self._bridge()[].shader_parameters(self._host_ctx, material_id, color, values, texture) != 0

    def update_material(mut self, mat: StageMaterial) -> Bool:
        if not self._valid():
            return False
        var desc = GuestMaterialDesc()
        _fill_mat_desc(mat, desc)
        var ok = self._bridge()[unsafe_offset=0].update_material(self._host_ctx, Pointer(to=desc).unsafe_origin_cast[MutAnyOrigin]())
        keep(mat)
        return ok != 0

    def set_material(mut self, handle: Int, mat: StageMaterial) -> Bool:
        if not self._valid():
            return False
        var desc = GuestMaterialDesc()
        _fill_mat_desc(mat, desc)
        var ok = self._bridge()[unsafe_offset=0].set_material(self._host_ctx, handle, Pointer(to=desc).unsafe_origin_cast[MutAnyOrigin]())
        keep(mat)
        return ok != 0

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
        mat.mat_stage_uid = desc.mat_stage_uid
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
        name: String = "",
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
        if name and h >= 0:
            _ = self.set_name(h, name)
        return h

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
        """Register a `GaussianSplat3D` cloud via the host bridge and return its handle (`>= 0`)."""
        if not self._valid() or len(splats) == 0:
            return -1
        var flat = pack_3dgs_splats_flat(splats, cloud_id=0)
        var nb = name.as_bytes()
        var f_ptr = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=Int(flat.unsafe_ptr()))
        var n_ptr = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=Int(nb.unsafe_ptr()) if len(nb) > 0 else 0)
        var h = self._bridge()[unsafe_offset=0].add_gaussian_splats(
            self._host_ctx,
            f_ptr,
            len(splats),
            GUEST_3DGS_STRIDE_FLOATS,
            max_sh_degree,
            pos,
            rot_deg,
            scale,
            parent,
            n_ptr,
            len(nb),
        )
        keep(flat)
        keep(name)
        return h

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
        """Load a `.ply`, `.splat` or core `.spz` 3DGS asset via the host bridge and return its handle (`>= 0`)."""
        if not self._valid() or path.byte_length() == 0:
            return -1
        var sp = _str_span(path)
        var sn = _str_span(name)
        var h = self._bridge()[unsafe_offset=0].load_splats(
            self._host_ctx,
            sp[0],
            sp[1],
            max_sh_degree,
            pos,
            rot_deg,
            scale,
            parent,
            sn[0],
            sn[1],
        )
        keep(path)
        keep(name)
        return h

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
        if not self._valid() or len(points) < 2:
            return -1
        var desc = GuestMaterialDesc()
        _fill_mat_desc(mat, desc)
        var handle = self._bridge()[].stroke(
            self._host_ctx, -1, Int(points.unsafe_ptr()), len(points),
            width_px, tip_width_px, parent, Int(Pointer(to=desc)),
        )
        keep(mat)
        keep(desc)
        keep(points)
        return handle

    def update_stroke(
        mut self, handle: Int, points: List[Vec3], width_px: Float32 = 2.0, tip_width_px: Float32 = 1.0,
    ) -> Bool:
        if not self._valid() or len(points) < 2 or handle < 0:
            return False
        var result = self._bridge()[].stroke(
            self._host_ctx, handle, Int(points.unsafe_ptr()), len(points), width_px, tip_width_px, -1, 0,
        )
        keep(points)
        return result >= 0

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
        if not self._valid():
            return False
        var span = GuestMeshSpan()
        _fill_mesh_span(mesh, span)
        var ok = self._bridge()[unsafe_offset=0].update_geometry(
            self._host_ctx, handle, Pointer(to=span).unsafe_origin_cast[MutAnyOrigin](),
        ) != 0
        keep(span)
        keep(mesh)
        return ok

    def instances(
        mut self, mesh: NativeMesh, mat: StageMaterial, transforms: List[Mat4],
        materials: List[Int] = List[Int](), parent: Int = -1, cast_shadows: Bool = True,
    ) -> Int:
        if not self._valid() or not transforms or (materials and len(materials) != len(transforms)):
            return -1
        var span = GuestMeshSpan()
        _fill_mesh_span(mesh, span)
        var desc = GuestMaterialDesc()
        _fill_mat_desc(mat, desc)
        var root = self._bridge()[].instances(
            self._host_ctx, parent, 0, Int(Pointer(to=span)), Int(Pointer(to=desc)),
            Int(transforms.unsafe_ptr()), Int(materials.unsafe_ptr()) if materials else 0, len(transforms), Int32(cast_shadows),
        )
        keep(span)
        keep(desc)
        keep(mesh)
        keep(mat)
        keep(transforms)
        keep(materials)
        return root

    def update_instances(
        mut self, root: Int, first: Int, transforms: List[Mat4], materials: List[Int] = List[Int](),
    ) -> Bool:
        if not self._valid() or (materials and len(materials) != len(transforms)):
            return False
        var ok = self._bridge()[].instances(
            self._host_ctx, root, first, 0, 0, Int(transforms.unsafe_ptr()),
            Int(materials.unsafe_ptr()) if materials else 0, len(transforms), 0,
        )
        keep(transforms)
        keep(materials)
        return ok >= 0

    def set_instance_materials(mut self, root: Int, first: Int, materials: List[Int]) -> Bool:
        if not self._valid():
            return False
        var ok = self._bridge()[].instances(
            self._host_ctx, root, first, 0, 0, 0,
            Int(materials.unsafe_ptr()), len(materials), 0,
        )
        keep(materials)
        return ok >= 0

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
        var cap = min(count, _GUEST_SCATTER_CHUNK)
        out_handles.resize(cap, -1)
        var pspan = GuestMeshSpan()
        _fill_mesh_span(mesh_proto, pspan)
        var sspan = GuestMeshSpan()
        _fill_mesh_span(surface_mesh, sspan)
        var mdesc = GuestMaterialDesc()
        _fill_mat_desc(mat, mdesc)
        var total = self._bridge()[unsafe_offset=0].scatter(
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
        if total <= 0:
            out_handles.clear()
            return out_handles^
        if total <= cap:
            if total < len(out_handles):
                out_handles.resize(total, -1)
            keep(out_handles)
            return out_handles^
        out_handles.resize(total, -1)
        var offset = cap
        while offset < total:
            var chunk = min(_GUEST_SCATTER_CHUNK, total - offset)
            var got = self._bridge()[unsafe_offset=0].scatter_read_handles(
                self._host_ctx,
                offset,
                Pointer[Int, MutAnyOrigin](unsafe_from_address=Int(out_handles.unsafe_ptr()) + offset * 8),
                chunk,
            )
            if got <= 0:
                out_handles.resize(offset, -1)
                break
            offset += got
        keep(out_handles)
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

    def camera_texture(mut self, view: StageCamera, width: Int, height: Int) -> Int:
        """Create a live secondary view for use as a material texture. Uses Vulkan ray queries or depth-tested rasterization."""
        return self._configure_camera_texture(-1, view, width, height)

    def update_camera_texture(mut self, slot: Int, view: StageCamera, width: Int = 0, height: Int = 0) -> Bool:
        """Move or resize the secondary view in its existing material slot."""
        return slot >= 0 and self._configure_camera_texture(slot, view, width, height) == slot

    def _configure_camera_texture(mut self, slot: Int, view: StageCamera, w: Int, h: Int) -> Int:
        if not self._valid():
            return -1
        return self._bridge()[].camera_feed(self._host_ctx, slot, view.eye, view.target, view.fov_deg, view.ortho_height, w, h)

    def add_image_effect(mut self, effect: ImageEffectFn, name: String = "effect") -> Bool:
        if not self._valid():
            return False
        var words = compile_image_effect(effect)
        var ir = compile_image_effect_ir(effect, name)
        var wgsl = emit_image_effect_wgsl(ir)
        var glsl = emit_image_effect_glsl_es300(ir, include_version_header=True)
        var nb = name.as_bytes()
        var wb = wgsl.as_bytes()
        var gb = glsl.as_bytes()
        var desc = GuestImageEffectDesc(
            Int(nb.unsafe_ptr()) if len(nb) > 0 else 0,
            len(nb),
            Int(words.unsafe_ptr()) if len(words) > 0 else 0,
            len(words),
            Int(wb.unsafe_ptr()) if len(wb) > 0 else 0,
            len(wb),
            Int(gb.unsafe_ptr()) if len(gb) > 0 else 0,
            len(gb),
            Int(Pointer(to=ir.params)),
        )
        var ok = self._bridge()[].image_effect_desc(
            self._host_ctx,
            Pointer(to=desc).unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin](),
        )
        keep(desc)
        keep(ir)
        keep(words)
        keep(name)
        keep(wgsl)
        keep(glsl)
        return ok != 0

    def clear_image_effects(mut self):
        if self._valid():
            _ = self._bridge()[].image_effect_desc(
                self._host_ctx,
                Pointer[GuestImageEffectDesc, ImmutAnyOrigin](unsafe_from_address=0),
            )

    def set_camera_spline(
        mut self,
        path: DroneSplinePath,
        duration_s: Float32 = 10.0,
        loop: Bool = True,
    ) -> Bool:
        if not self._valid() or len(path.keyframes) == 0:
            return False
        var kfs = List[GuestDroneKeyframe](capacity=len(path.keyframes))
        for i in range(len(path.keyframes)):
            ref k = path.keyframes[i]
            kfs.append(
                GuestDroneKeyframe(
                    k.time_sec,
                    k.pos.x,
                    k.pos.y,
                    k.pos.z,
                    k.look_at.x,
                    k.look_at.y,
                    k.look_at.z,
                    k.roll_deg,
                    k.fov_deg,
                )
            )
        var nb = path.name.as_bytes()
        var name_ptr = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=Int(nb.unsafe_ptr()) if len(nb) > 0 else 0)
        var kf_ptr = Pointer[GuestDroneKeyframe, ImmutAnyOrigin](unsafe_from_address=Int(kfs.unsafe_ptr()))
        var ok = self._bridge()[].set_camera_spline(
            self._host_ctx,
            name_ptr,
            len(nb),
            kf_ptr,
            len(kfs),
            duration_s,
            Int32(1) if loop else Int32(0),
        )
        keep(kfs)
        keep(path)
        return ok != 0

    def clear_camera_spline(mut self):
        if self._valid():
            _ = self._bridge()[].set_camera_spline(
                self._host_ctx,
                Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=0),
                0,
                Pointer[GuestDroneKeyframe, ImmutAnyOrigin](unsafe_from_address=0),
                0,
                Float32(0.0),
                Int32(0),
            )

    def camera_view(self) -> StageCamera:
        if not self._valid():
            return StageCamera(Vec3(), Vec3())
        return StageCamera(self.camera_eye(), self.camera_target(),
                           self._bridge()[].camera_fov(self._host_ctx),
                           self._bridge()[].camera_ortho_height(self._host_ctx))

    def use_camera(mut self, view: StageCamera):
        self.set_camera(view.eye, view.target, view.fov_deg)
        if view.ortho_height > 0:
            _ = self.set_orthographic(view.ortho_height)
        else:
            self.set_perspective(view.fov_deg)

    def set_orthographic(mut self, height: Float32) -> Bool:
        return self._valid() and self._bridge()[].set_orthographic(self._host_ctx, height) != 0

    def set_perspective(mut self, fov_deg: Float32 = 55.0):
        if self._valid():
            self._bridge()[].set_perspective(self._host_ctx, fov_deg)

    def set_camera_controls(mut self, enabled: Bool):
        if self._valid():
            self._bridge()[].set_camera_controls(self._host_ctx, Int32(enabled))

    def set_light(mut self, handle: Int, color: Vec3, intensity: Float32) -> Bool:
        return self._valid() and self._bridge()[].set_light(self._host_ctx, handle, color.x, color.y, color.z, intensity) != 0

    def set_background(mut self, color: Vec3):
        if self._valid():
            self._bridge()[].set_background(self._host_ctx, color.x, color.y, color.z)

    def use_sky_background(mut self):
        if self._valid():
            self._bridge()[].use_sky_background(self._host_ctx)

    def set_environment_map(mut self, path: String) -> Bool:
        """Light surfaces from a Radiance HDR or OpenEXR panorama."""
        if not self._valid(): return False
        var p = _str_span(path)
        var ok = self._bridge()[].set_environment_map(self._host_ctx,p[0],p[1]) != 0
        keep(path)
        return ok

    def set_environment_intensity(mut self, intensity: Float32):
        if self._valid():
            self._bridge()[].set_environment_intensity(self._host_ctx, intensity)

    def set_exposure(mut self, exposure: Float32):
        if self._valid():
            self._bridge()[].set_exposure(self._host_ctx, exposure)

    def set_bloom(mut self, intensity: Float32, threshold: Float32 = 1.0) -> Bool:
        return self._valid() and self._bridge()[].set_bloom(self._host_ctx, intensity, threshold) != 0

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

    def tweak_color(mut self, name: String, default_rgb: Vec3) -> Int:
        var idx = self.tweak_number(name + ".r", default_rgb.x, Float32(0.0), Float32(1.0), Float32(0.01))
        _ = self.tweak_number(name + ".g", default_rgb.y, Float32(0.0), Float32(1.0), Float32(0.01))
        _ = self.tweak_number(name + ".b", default_rgb.z, Float32(0.0), Float32(1.0), Float32(0.01))
        return idx

    def tweak_vec3(
        mut self,
        name: String,
        default_v3: Vec3,
        min_v: Float32 = -10.0,
        max_v: Float32 = 10.0,
        step: Float32 = 0.0,
    ) -> Int:
        var idx = self.tweak_number(name + ".x", default_v3.x, min_v, max_v, step)
        _ = self.tweak_number(name + ".y", default_v3.y, min_v, max_v, step)
        _ = self.tweak_number(name + ".z", default_v3.z, min_v, max_v, step)
        return idx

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

    def tweak_get_color(self, name: String) -> Vec3:
        return Vec3(
            self.tweak_get(name + ".r"),
            self.tweak_get(name + ".g"),
            self.tweak_get(name + ".b"),
        )

    def tweak_set_color(mut self, name: String, rgb: Vec3) -> Bool:
        var ok_r = self.tweak_set(name + ".r", rgb.x)
        var ok_g = self.tweak_set(name + ".g", rgb.y)
        var ok_b = self.tweak_set(name + ".b", rgb.z)
        return ok_r and ok_g and ok_b

    def tweak_get_vec3(self, name: String) -> Vec3:
        return Vec3(
            self.tweak_get(name + ".x"),
            self.tweak_get(name + ".y"),
            self.tweak_get(name + ".z"),
        )

    def tweak_set_vec3(mut self, name: String, v: Vec3) -> Bool:
        var ok_x = self.tweak_set(name + ".x", v.x)
        var ok_y = self.tweak_set(name + ".y", v.y)
        var ok_z = self.tweak_set(name + ".z", v.z)
        return ok_x and ok_y and ok_z

    def tweak_changed(mut self, name: String) -> Bool:
        if not self._valid():
            return False
        var sp = _str_span(name)
        var changed = self._bridge()[unsafe_offset=0].tweak_changed(self._host_ctx, sp[0], sp[1]) != 0
        keep(name)
        return changed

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

    def step(mut self, dt: Float32 = -1.0) -> Bool:
        """Advances the host stage by one frame and runs the registered `on_frame` callback."""
        if not self._valid():
            return False
        var ok = self._bridge()[unsafe_offset=0].step_frame(self._host_ctx, dt) != 0
        self.time_sec = self._bridge()[unsafe_offset=0].get_time_sec(self._host_ctx)
        self.dt = self._bridge()[unsafe_offset=0].get_dt(self._host_ctx)
        if ok:
            var ctx_addr = _ctx_addr()
            if ctx_addr != 0:
                var ctx = Pointer[Int, MutAnyOrigin](unsafe_from_address=ctx_addr)
                var cb_addr = ctx[unsafe_offset=2]
                if cb_addr != 0 and ctx[unsafe_offset=3] == 0:
                    var cb = _addr_to_fn(cb_addr)
                    ctx[unsafe_offset=3] = 1
                    cb(self, self.dt)
                    ctx[unsafe_offset=3] = 0
        return ok

    def capture_shot(mut self, out_path: String) -> Bool:
        if not self._valid():
            return False
        var sp = _str_span(out_path)
        var ok = self._bridge()[unsafe_offset=0].capture_shot(self._host_ctx, sp[0], sp[1]) != 0
        keep(out_path)
        return ok

    def run(mut self, max_frames: Int = 0):
        """Steps `max_frames` times when explicitly bounded (`max_frames > 0`), then hands off to host."""
        if not self._valid():
            return
        if max_frames > 0:
            for _ in range(max_frames):
                if not self.step(Float32(1.0 / 60.0)):
                    break
        self._bridge()[unsafe_offset=0].finish_run(self._host_ctx)

    # BEGIN GENERATED SKETCH BRIDGE V6 (tools/gen_sketch_bridge.py)
    def set_hdri(
        mut self,
        path: String,
        rotation_deg: Float32 = 0.0,
        intensity: Float32 = 1.0,
        show_background: Bool = True,
    ) -> Bool:
        if not self._valid():
            return False
        var sp = _str_span(path)
        var ok = self._bridge()[unsafe_offset=0].v6_ext.set_hdri(
            self._host_ctx, sp[0], sp[1], rotation_deg, intensity, Int32(1) if show_background else Int32(0)
        ) != 0
        keep(path)
        return ok

    def set_clouds(
        mut self,
        coverage: Float32,
        wind_velocity: Vec3 = Vec3(12.0, 0.0, 4.0),
        altitude_km: Float32 = 1.8,
    ) -> Bool:
        if not self._valid():
            return False
        return (
            self._bridge()[unsafe_offset=0].v6_ext.set_clouds(
                self._host_ctx, coverage, wind_velocity, altitude_km
            )
            != 0
        )

    def set_path_tracer(
        mut self,
        enabled: Bool,
        samples_per_pixel: Int = 16,
        max_bounces: Int = 4,
        aperture_fstop: Float32 = 2.8,
        focus_distance_m: Float32 = 10.0,
        shutter_seconds: Float32 = 0.02,
    ) -> Bool:
        if not self._valid():
            return False
        return (
            self._bridge()[unsafe_offset=0].v6_ext.set_path_tracer(
                self._host_ctx,
                Int32(1) if enabled else Int32(0),
                samples_per_pixel,
                max_bounces,
                aperture_fstop,
                focus_distance_m,
                shutter_seconds,
            )
            != 0
        )

    def add_3dtiles_tileset(
        mut self,
        tileset_path: String,
        sse_threshold_px: Float32 = 16.0,
        max_resident_tiles: Int = 32,
    ) -> Int:
        if not self._valid():
            return -1
        var sp = _str_span(tileset_path)
        var h = self._bridge()[unsafe_offset=0].v6_ext.add_3dtiles_tileset(
            self._host_ctx, sp[0], sp[1], sse_threshold_px, max_resident_tiles
        )
        keep(tileset_path)
        return h

    def add_virtual_mesh(
        mut self,
        flvm_path: String,
        budget_bytes: Int = 64 * 1024 * 1024,
        error_threshold_px: Float32 = 2.0,
    ) -> Int:
        if not self._valid():
            return -1
        var sp = _str_span(flvm_path)
        var h = self._bridge()[unsafe_offset=0].v6_ext.add_virtual_mesh(
            self._host_ctx, sp[0], sp[1], budget_bytes, error_threshold_px
        )
        keep(flvm_path)
        return h

    def streaming_stats(self) -> GuestStreamingStats:
        var out = GuestStreamingStats()
        if not self._valid():
            return out
        self._bridge()[unsafe_offset=0].v6_ext.streaming_stats(
            self._host_ctx, Pointer[GuestStreamingStats, MutAnyOrigin](unsafe_from_address=Int(Pointer(to=out)))
        )
        return out

    def streaming_loaded_mesh_ids(self) -> List[Int]:
        var out = List[Int]()
        if not self._valid():
            return out^
        var buf = List[Int](length=1024, fill=0)
        var n = self._bridge()[unsafe_offset=0].v6_ext.streaming_loaded_mesh_ids(
            self._host_ctx, Pointer[Int, MutAnyOrigin](unsafe_from_address=Int(buf.unsafe_ptr())), len(buf)
        )
        keep(buf)
        if n <= 0:
            return out^
        var lim = min(n, len(buf))
        for i in range(lim):
            out.append(buf[i])
        return out^

    def resident_cluster_ids(self, vm_handle: Int) -> List[Int]:
        var out = List[Int]()
        if not self._valid():
            return out^
        var buf = List[Int](length=1024, fill=0)
        var n = self._bridge()[unsafe_offset=0].v6_ext.resident_cluster_ids(
            self._host_ctx,
            vm_handle,
            Pointer[Int, MutAnyOrigin](unsafe_from_address=Int(buf.unsafe_ptr())),
            len(buf),
        )
        keep(buf)
        if n <= 0:
            return out^
        var lim = min(n, len(buf))
        for i in range(lim):
            out.append(buf[i])
        return out^

    def clear(mut self):
        if self._valid():
            self._bridge()[unsafe_offset=0].v6_ext.clear(self._host_ctx)

    def set_cdl_grade(
        mut self,
        slope: Vec3 = Vec3(1.0, 1.0, 1.0),
        offset: Vec3 = Vec3(0.0, 0.0, 0.0),
        power: Vec3 = Vec3(1.0, 1.0, 1.0),
        enabled: Bool = True,
    ):
        if self._valid():
            self._bridge()[unsafe_offset=0].v6_ext.set_cdl_grade(
                self._host_ctx, slope, offset, power, Int32(1) if enabled else Int32(0)
            )

    def set_lut3d_preset(mut self, preset_name: String, intensity: Float32 = 1.0) -> Int:
        if not self._valid():
            return -1
        var sp = _str_span(preset_name)
        var slot = self._bridge()[unsafe_offset=0].v6_ext.set_lut3d_preset(
            self._host_ctx, sp[0], sp[1], intensity
        )
        keep(preset_name)
        return slot

    def clear_lut3d(mut self):
        if self._valid():
            self._bridge()[unsafe_offset=0].v6_ext.clear_lut3d(self._host_ctx)

    def export_flscn(mut self, path: String) raises -> Bool:
        if not self._valid():
            return False
        var sp = _str_span(path)
        var ok = self._bridge()[unsafe_offset=0].v6_ext.export_flscn(self._host_ctx, sp[0], sp[1]) != 0
        keep(path)
        return ok

    def export_web_tweaks_json(self) -> String:
        if not self._valid():
            return String("[]")
        var buf = List[UInt8](length=16384, fill=0)
        var n = self._bridge()[unsafe_offset=0].v6_ext.export_web_tweaks_json(
            self._host_ctx,
            Pointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(buf.unsafe_ptr())),
            len(buf),
        )
        keep(buf)
        if n <= 0:
            return String("[]")
        buf.resize(min(n, len(buf)), 0)
        return String(unsafe_from_utf8=buf)

    def enable_audio(
        mut self,
        start_rt: Bool = False,
        sample_rate: Int = 48000,
        quantum_frames: Int = 256,
    ) -> Bool:
        if not self._valid():
            return False
        return (
            self._bridge()[unsafe_offset=0].v6_ext.enable_audio(
                self._host_ctx, Int32(1) if start_rt else Int32(0), sample_rate, quantum_frames
            )
            != 0
        )

    def play_cycles(
        mut self,
        code: String,
        gain: Float32 = 0.85,
        bus_id: Int = BUS_MUSIC,
    ) -> Int:
        if not self._valid():
            return -1
        var sp = _str_span(code)
        var h = self._bridge()[unsafe_offset=0].v6_ext.play_cycles(
            self._host_ctx, sp[0], sp[1], gain, bus_id
        )
        keep(code)
        return h

    def set_room_convolution(
        mut self,
        rt60_sec: Float32 = 1.4,
        predelay_ms: Float32 = 12.0,
        wet_mix: Float32 = 0.22,
    ) -> Bool:
        if not self._valid():
            return False
        return (
            self._bridge()[unsafe_offset=0].v6_ext.set_room_convolution(
                self._host_ctx, rt60_sec, predelay_ms, wet_mix
            )
            != 0
        )

    def hotswap_surface_shader_spirv(
        mut self,
        name: String,
        shader_id: Int,
        spv_words: List[UInt32],
        spv_rt_words: List[UInt32] = List[UInt32](),
    ) -> Bool:
        if not self._valid():
            return False
        var sp = _str_span(name)
        var spv_ptr = Pointer[UInt32, ImmutAnyOrigin](
            unsafe_from_address=Int(spv_words.unsafe_ptr()) if len(spv_words) > 0 else 0
        )
        var rt_ptr = Pointer[UInt32, ImmutAnyOrigin](
            unsafe_from_address=Int(spv_rt_words.unsafe_ptr()) if len(spv_rt_words) > 0 else 0
        )
        var ok = self._bridge()[unsafe_offset=0].v6_ext.hotswap_surface_shader_spirv(
            self._host_ctx, sp[0], sp[1], shader_id, spv_ptr, len(spv_words), rt_ptr, len(spv_rt_words)
        ) != 0
        keep(name)
        keep(spv_words)
        keep(spv_rt_words)
        return ok

    def set_surface_shader_params_by_id(mut self, shader_id: Int, params: ShaderParamBlock) -> Bool:
        if not self._valid():
            return False
        var raw = List[Float32](length=16, fill=Float32(0.0))
        for i in range(16):
            raw[i] = params.values[i]
        var ok = self._bridge()[unsafe_offset=0].v6_ext.set_surface_shader_params_by_id(
            self._host_ctx,
            shader_id,
            Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=Int(raw.unsafe_ptr())),
        ) != 0
        keep(raw)
        return ok

    def set_surface_shader_params(mut self, mat: StageMaterial, params: ShaderParamBlock) -> Bool:
        return self.set_surface_shader_params_by_id(mat.shader_id, params)

    def set_foliage_field(mut self, disp: FoliageFieldDispatch, sys: FoliageFieldSystem) -> Int:
        self.clear_foliage_field()
        var total = len(disp.lod0_instances) + len(disp.lod1_instances)
        if total == 0:
            return 0
        self._foliage_blades = List[FoliageInstanceGpu](capacity=total)
        for i in range(len(disp.lod0_instances)):
            self._foliage_blades.append(disp.lod0_instances[i])
        for i in range(len(disp.lod1_instances)):
            self._foliage_blades.append(disp.lod1_instances[i])
        var blade_mesh = _guest_foliage_blade_mesh()
        var blade_mat = StageMaterial.pbr(Vec3(0.26, 0.48, 0.18), roughness=Float32(0.72), metallic=Float32(0.0))
        var uploaded = 0
        var offset = 0
        while offset < len(self._foliage_blades):
            var end = min(len(self._foliage_blades), offset + _GUEST_SCATTER_CHUNK)
            var mats = List[Mat4](capacity=end - offset)
            for i in range(offset, end):
                mats.append(_guest_foliage_blade_mat4(self._foliage_blades[i], sys.trample_stamps))
            var h = self.instances(blade_mesh, blade_mat, mats, cast_shadows=False)
            if h >= 0:
                self._foliage_handles.append(h)
                uploaded += len(mats)
            offset = end
        # Persist guest foliage handles in host StageStateResource across `_borrowed` frame ticks & hot-reloads
        self.state_set_i64("__flint_guest_foliage_n", Int64(len(self._foliage_handles)))
        for hi in range(len(self._foliage_handles)):
            self.state_set_i64("__flint_guest_foliage_h_" + String(hi), Int64(self._foliage_handles[hi]))
        return uploaded if uploaded > 0 else disp.total_visible_blades

    def update_foliage_tramples(mut self, sys: FoliageFieldSystem):
        if len(self._foliage_blades) == 0:
            return
        var bridged_n = Int(self.state_get_i64("__flint_guest_foliage_n", Int64(0)))
        for hi in range(max(0, bridged_n)):
            var bh = Int(self.state_get_i64("__flint_guest_foliage_h_" + String(hi), Int64(-1)))
            if bh >= 0:
                _ = self.remove(bh)
        for i in range(len(self._foliage_handles)):
            _ = self.remove(self._foliage_handles[i])
        self._foliage_handles.clear()
        var blade_mesh = _guest_foliage_blade_mesh()
        var blade_mat = StageMaterial.pbr(Vec3(0.26, 0.48, 0.18), roughness=Float32(0.72), metallic=Float32(0.0))
        var offset = 0
        while offset < len(self._foliage_blades):
            var end = min(len(self._foliage_blades), offset + _GUEST_SCATTER_CHUNK)
            var mats = List[Mat4](capacity=end - offset)
            for i in range(offset, end):
                mats.append(_guest_foliage_blade_mat4(self._foliage_blades[i], sys.trample_stamps))
            var h = self.instances(blade_mesh, blade_mat, mats, cast_shadows=False)
            if h >= 0:
                self._foliage_handles.append(h)
            offset = end
        self.state_set_i64("__flint_guest_foliage_n", Int64(len(self._foliage_handles)))
        for hi in range(len(self._foliage_handles)):
            self.state_set_i64("__flint_guest_foliage_h_" + String(hi), Int64(self._foliage_handles[hi]))

    def clear_foliage_field(mut self):
        var bridged_n = Int(self.state_get_i64("__flint_guest_foliage_n", Int64(0)))
        for hi in range(max(0, bridged_n)):
            var bh = Int(self.state_get_i64("__flint_guest_foliage_h_" + String(hi), Int64(-1)))
            if bh >= 0:
                _ = self.remove(bh)
                self.state_set_i64("__flint_guest_foliage_h_" + String(hi), Int64(-1))
        self.state_set_i64("__flint_guest_foliage_n", Int64(0))
        for i in range(len(self._foliage_handles)):
            _ = self.remove(self._foliage_handles[i])
        self._foliage_handles.clear()
        self._foliage_blades.clear()
        if self._valid():
            self._bridge()[unsafe_offset=0].v6_ext.clear_foliage_field(self._host_ctx)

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

    def scatter_biome(
        mut self,
        graph: BiomeScatterGraph,
        surface_mesh: NativeMesh,
        layer_meshes: List[NativeMesh],
        layer_mats: List[StageMaterial],
        parent: Int = -1,
        cast_shadows: Bool = True,
    ) -> Tuple[List[Int], BiomeScatterResult]:
        var res = graph.evaluate(surface_mesh)
        var roots = List[Int]()
        var n_layers = min(len(graph.layers), min(len(layer_meshes), len(layer_mats)))
        for li in range(n_layers):
            var mats_list = List[Mat4]()
            for ii in range(len(res.instances)):
                if res.instances[ii].layer_id == li:
                    mats_list.append(res.instances[ii].to_mat4())
            if len(mats_list) > 0:
                var h = self.instances(
                    layer_meshes[li], layer_mats[li], mats_list, parent=parent, cast_shadows=cast_shadows
                )
                roots.append(h)
            else:
                roots.append(-1)
        return (roots^, res^)

    def resident_tile_uris(self, tileset_handle: Int) -> List[String]:
        var out = List[String]()
        if not self._valid():
            return out^
        var buf = List[UInt8](length=32768, fill=0)
        var n = self._bridge()[unsafe_offset=0].v6_ext.resident_tile_uris(
            self._host_ctx,
            tileset_handle,
            Pointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(buf.unsafe_ptr())),
            len(buf),
        )
        keep(buf)
        if n <= 0:
            return out^
        var lim = min(n, len(buf))
        var cur = List[UInt8]()
        for i in range(lim):
            if buf[i] == UInt8(10):
                if len(cur) > 0:
                    out.append(String(unsafe_from_utf8=cur))
                    cur.clear()
            else:
                cur.append(buf[i])
        if len(cur) > 0:
            out.append(String(unsafe_from_utf8=cur))
        return out^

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
        if not self._valid():
            return -1
        var mspan = GuestMeshSpan()
        _fill_mesh_span(mesh, mspan)
        var mdesc = GuestMaterialDesc()
        _fill_mat_desc(mat, mdesc)
        var sp = _str_span(name)
        var splat_ptr = Pointer[UInt32, ImmutAnyOrigin](
            unsafe_from_address=Int(splat_weights_u24.unsafe_ptr()) if len(splat_weights_u24) > 0 else 0
        )
        var h = self._bridge()[unsafe_offset=0].v6_ext.add_splat_mesh(
            self._host_ctx,
            Pointer(to=mspan).unsafe_origin_cast[MutAnyOrigin](),
            splat_ptr,
            len(splat_weights_u24),
            Pointer(to=mdesc).unsafe_origin_cast[MutAnyOrigin](),
            pos,
            rot_deg,
            scale,
            parent,
            Int32(1) if cast_shadows else Int32(0),
            sp[0],
            sp[1],
        )
        keep(mspan)
        keep(mdesc)
        keep(mesh)
        keep(splat_weights_u24)
        keep(mat)
        keep(name)
        return h

    def set_stylized_lookdev(mut self, cfg: StylizedLookdevConfig):
        if not self._valid():
            return
        var desc = GuestStylizedLookdevDesc(
            flags=cfg.flags,
            ink_color=cfg.ink_color,
            ink_thickness_px=cfg.ink_thickness_px,
            ink_depth_thresh=cfg.ink_depth_thresh,
            ink_normal_thresh=cfg.ink_normal_thresh,
            ink_strength=cfg.ink_strength,
            ink_use_visbuffer_id=Int32(1) if cfg.ink_use_visbuffer_id else Int32(0),
            kuwahara_radius_px=cfg.kuwahara_radius_px,
            kuwahara_anisotropy=cfg.kuwahara_anisotropy,
            kuwahara_sharpness=cfg.kuwahara_sharpness,
            kuwahara_strength=cfg.kuwahara_strength,
            hatch_density=cfg.hatch_density,
            hatch_strength=cfg.hatch_strength,
            halftone_dot_scale=cfg.halftone_dot_scale,
            halftone_strength=cfg.halftone_strength,
            paper_tint=cfg.paper_tint,
            lut_slot=cfg.lut_slot,
            lut_intensity=cfg.lut_intensity,
        )
        var sp = _str_span(cfg.lut_preset)
        self._bridge()[unsafe_offset=0].v6_ext.set_stylized_lookdev(
            self._host_ctx,
            Pointer[GuestStylizedLookdevDesc, ImmutAnyOrigin](unsafe_from_address=Int(Pointer(to=desc))),
            sp[0],
            sp[1],
        )
        keep(desc)
        keep(cfg)

    def capture_turntable_gif(
        mut self,
        gif_path: String,
        cfg: TurntableConfig = TurntableConfig.default(),
        out_dir: String = "",
    ) -> Bool:
        if not self._valid():
            return False
        var gsp = _str_span(gif_path)
        var osp = _str_span(out_dir)
        var cfg_local = cfg
        var ok = (
            self._bridge()[unsafe_offset=0].v6_ext.capture_turntable_gif(
                self._host_ctx,
                gsp[0],
                gsp[1],
                Pointer[GuestTurntableConfig, ImmutAnyOrigin](unsafe_from_address=Int(Pointer(to=cfg_local))),
                osp[0],
                osp[1],
            )
            != 0
        )
        keep(cfg_local)
        keep(gif_path)
        keep(out_dir)
        return ok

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
        var mesh = contour_sdf(graph, cfg)
        if mesh.vertex_count() < 3 or mesh.triangle_count() <= 0:
            return -1
        if apply_weathering:
            var analysis = analyze_mesh_weathering(mesh, weathering_cfg)
            var splats = analysis.to_splat_weights_u24()
            return self.add_splat_mesh(
                mesh,
                splats,
                mat,
                pos=pos,
                rot_deg=rot_deg,
                scale=scale,
                parent=parent,
                cast_shadows=cast_shadows,
                name=name,
            )
        return self.add(
            mesh, mat, pos=pos, rot_deg=rot_deg, scale=scale, parent=parent, cast_shadows=cast_shadows, name=name
        )

    def add_terrain_field(
        mut self,
        tf: TerrainField,
        mat: StageMaterial,
        pos: Vec3 = Vec3(0.0, 0.0, 0.0),
        name: String = "terrain_field",
    ) -> Int:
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
        var out = recipe.evaluate()
        if out.terrain_mesh.vertex_count() >= 3 and out.terrain_mesh.triangle_count() > 0:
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
                _ = self.add_splat_mesh(
                    out.settlement_mesh, out.settlement_splats, settlement_mat, name="recipe_settlement"
                )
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
                _ = self.add_splat_mesh(
                    out.sdf_prop_mesh, out.sdf_splats, sdf_mat, pos=sdf_pos, name="recipe_sdf_prop"
                )
            else:
                _ = self.add(out.sdf_prop_mesh, sdf_mat, pos=sdf_pos, name="recipe_sdf_prop")
        var eco_scatter = out.scatter_result.copy()
        var eco_biome = out.ecology_result.biome_name if out.ecology_result.biome_name.byte_length() > 0 else String("temperate")
        if len(eco_scatter.instances) == 0 and len(out.ecology_result.plants) > 0:
            eco_scatter = BiomeScatterResult(4)
            for pi in range(len(out.ecology_result.plants)):
                ref p = out.ecology_result.plants[pi]
                eco_scatter.instances.append(
                    BiomeInstance(
                        Vec3(p.x, p.y, p.z),
                        Quat.from_axis_angle(Vec3(0.0, 1.0, 0.0), p.yaw_rad),
                        Vec3(p.scale, p.scale, p.scale),
                        p.species_role,
                        p.species_role,
                        -1,
                        Vec3(1.0, 1.0, 1.0),
                        Vec3(0.0, 1.0, 0.0),
                        p.age_years,
                        p.canopy_radius,
                        p.light_exposure,
                        p.species_role,
                    )
                )
        if len(eco_scatter.instances) > 0:
            var prev_eco_n = Int(self.state_get_i64("__flint_guest_eco_n", Int64(0)))
            for eh in range(max(0, prev_eco_n)):
                var old_h = Int(self.state_get_i64("__flint_guest_eco_h_" + String(eh), Int64(-1)))
                if old_h >= 0:
                    _ = self.remove(old_h)
            var active_cam = self.camera_eye()
            _ = out.ecology_batches.build_batches(
                eco_scatter,
                eco_biome,
                active_cam,
                Float32(80.0),
                Float32(120.0),
                42,
                True,
            )
            var bark_mat = StageMaterial.pbr(Vec3(0.38, 0.29, 0.22), roughness=Float32(0.88), metallic=Float32(0.0))
            if len(out.ecology_batches.cache.bark_rgba_256) >= 256 * 256:
                bark_mat.pending_albedo_px = out.ecology_batches.cache.bark_rgba_256.copy()
                bark_mat.pending_albedo_w = 256
                bark_mat.pending_albedo_h = 256
            if len(out.ecology_batches.cache.bark_normal_rgba_256) >= 256 * 256:
                bark_mat.pending_normal_px = out.ecology_batches.cache.bark_normal_rgba_256.copy()
                bark_mat.pending_normal_w = 256
                bark_mat.pending_normal_h = 256
            var oak_mat = StageMaterial.pbr(Vec3(0.32, 0.50, 0.24), roughness=Float32(0.68), metallic=Float32(0.0))
            if len(out.ecology_batches.cache.oak_sprig_rgba_512) >= 512 * 512:
                oak_mat.pending_albedo_px = out.ecology_batches.cache.oak_sprig_rgba_512.copy()
                oak_mat.pending_albedo_w = 512
                oak_mat.pending_albedo_h = 512
            if len(out.ecology_batches.cache.oak_sprig_normal_rgba_512) >= 512 * 512:
                oak_mat.pending_normal_px = out.ecology_batches.cache.oak_sprig_normal_rgba_512.copy()
                oak_mat.pending_normal_w = 512
                oak_mat.pending_normal_h = 512
            var conifer_mat = StageMaterial.pbr(Vec3(0.22, 0.38, 0.22), roughness=Float32(0.72), metallic=Float32(0.0))
            if len(out.ecology_batches.cache.conifer_sprig_rgba_512) >= 512 * 512:
                conifer_mat.pending_albedo_px = out.ecology_batches.cache.conifer_sprig_rgba_512.copy()
                conifer_mat.pending_albedo_w = 512
                conifer_mat.pending_albedo_h = 512
            if len(out.ecology_batches.cache.conifer_sprig_normal_rgba_512) >= 512 * 512:
                conifer_mat.pending_normal_px = out.ecology_batches.cache.conifer_sprig_normal_rgba_512.copy()
                conifer_mat.pending_normal_w = 512
                conifer_mat.pending_normal_h = 512
            var palm_mat = StageMaterial.pbr(Vec3(0.38, 0.56, 0.24), roughness=Float32(0.62), metallic=Float32(0.0))
            if len(out.ecology_batches.cache.palm_sprig_rgba_512) >= 512 * 512:
                palm_mat.pending_albedo_px = out.ecology_batches.cache.palm_sprig_rgba_512.copy()
                palm_mat.pending_albedo_w = 512
                palm_mat.pending_albedo_h = 512
            if len(out.ecology_batches.cache.palm_sprig_normal_rgba_512) >= 512 * 512:
                palm_mat.pending_normal_px = out.ecology_batches.cache.palm_sprig_normal_rgba_512.copy()
                palm_mat.pending_normal_w = 512
                palm_mat.pending_normal_h = 512
            var spawned_eco = List[Int]()
            for bi in range(len(out.ecology_batches.batches)):
                ref batch = out.ecology_batches.batches[bi]
                if batch.asset_idx < 0 or batch.asset_idx >= len(out.ecology_batches.cache.assets) or len(batch.instances) == 0:
                    continue
                ref asset = out.ecology_batches.cache.assets[batch.asset_idx]
                var mats_list = List[Mat4](capacity=len(batch.instances))
                for ii in range(len(batch.instances)):
                    var tr = batch.instances[ii]
                    var sc = max(Float32(0.25), tr.scale)
                    mats_list.append(
                        trs(
                            Vec3(tr.x, tr.y, tr.z),
                            Quat.from_axis_angle(Vec3(0.0, 1.0, 0.0), tr.yaw_rad),
                            Vec3(sc, sc, sc),
                        )
                    )
                if batch.lod_state == PLANT_LOD_IMPOSTOR:
                    var eff_grid_n = max(2, asset.impostor_grid_n)
                    var ih = self.submit_impostor_visbuffer(
                        mats_list,
                        asset.impostor_radius,
                        eff_grid_n,
                        asset.impostor_rgba,
                        asset.impostor_normal_rgba,
                        asset.impostor_depth_rgba,
                        asset.impostor_dim,
                        asset.impostor_center,
                        batch.asset_idx,
                    )
                    if ih >= 0:
                        spawned_eco.append(ih)
                else:
                    var leaf_mat = oak_mat.copy()
                    if asset.foliage_style == SPECIES_FOLIAGE_CONIFER:
                        leaf_mat = conifer_mat.copy()
                    elif asset.foliage_style == SPECIES_FOLIAGE_PALM:
                        leaf_mat = palm_mat.copy()
                    if asset.trunk_mesh.triangle_count() > 0:
                        var th = self.instances(asset.trunk_mesh, bark_mat, mats_list)
                        if th >= 0:
                            spawned_eco.append(th)
                    if asset.leaf_mesh.triangle_count() > 0:
                        # Propagate `EcologyInstanceTransform.tint` into quantized guest foliage materials (#079)
                        var tint_keys = List[Int]()
                        var tint_rgb = List[Vec3]()
                        var tint_buckets = List[List[Mat4]]()
                        for ii in range(len(batch.instances)):
                            var tr = batch.instances[ii]
                            var t_r = max(Float32(0.05), min(Float32(2.0), tr.tint.x))
                            var t_g = max(Float32(0.05), min(Float32(2.0), tr.tint.y))
                            var t_b = max(Float32(0.05), min(Float32(2.0), tr.tint.z))
                            var rq = Int(t_r * Float32(16.0) + Float32(0.5))
                            var gq = Int(t_g * Float32(16.0) + Float32(0.5))
                            var bq = Int(t_b * Float32(16.0) + Float32(0.5))
                            var tkey = (rq << 16) | (gq << 8) | bq
                            var b_found = -1
                            for ti in range(len(tint_keys)):
                                if tint_keys[ti] == tkey:
                                    b_found = ti
                                    break
                            if b_found < 0:
                                b_found = len(tint_keys)
                                tint_keys.append(tkey)
                                tint_rgb.append(Vec3(t_r, t_g, t_b))
                                tint_buckets.append(List[Mat4]())
                            tint_buckets[b_found].append(mats_list[ii].copy())
                        for ti in range(len(tint_buckets)):
                            var tinted_leaf = leaf_mat.copy()
                            var tcol = tint_rgb[ti]
                            tinted_leaf.base_color = Vec3(
                                min(Float32(4.0), tinted_leaf.base_color.x * tcol.x),
                                min(Float32(4.0), tinted_leaf.base_color.y * tcol.y),
                                min(Float32(4.0), tinted_leaf.base_color.z * tcol.z),
                            )
                            var lh = self.instances(asset.leaf_mesh, tinted_leaf, tint_buckets[ti])
                            if lh >= 0:
                                spawned_eco.append(lh)
            self.state_set_i64("__flint_guest_eco_n", Int64(len(spawned_eco)))
            for eh in range(len(spawned_eco)):
                self.state_set_i64("__flint_guest_eco_h_" + String(eh), Int64(spawned_eco[eh]))
        return out^

    def add_cloth(
        mut self,
        cloth: TearableClothComponent,
        mat: StageMaterial,
        parent: Int = -1,
        cast_shadows: Bool = True,
        name: String = "tearable_cloth",
    ) -> Int:
        if not self._valid() or len(cloth.cloth.position) < 3:
            return -1
        var bw = BlobWriter()
        cloth.write_bin(bw)
        if len(bw.data) == 0:
            return -1
        var mdesc = GuestMaterialDesc()
        _fill_mat_desc(mat, mdesc)
        var sp = _str_span(name)
        var bptr = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=Int(bw.data.unsafe_ptr()))
        var h = self._bridge()[unsafe_offset=0].v6_ext.add_tearable_cloth(
            self._host_ctx,
            bptr,
            len(bw.data),
            Pointer(to=mdesc).unsafe_origin_cast[MutAnyOrigin](),
            parent,
            Int32(1) if cast_shadows else Int32(0),
            sp[0],
            sp[1],
        )
        keep(bw)
        keep(mdesc)
        keep(mat)
        keep(name)
        return h

    def update_cloth(mut self, handle: Int, cloth: TearableClothComponent) -> Bool:
        if not self._valid() or len(cloth.cloth.position) < 3:
            return False
        var bw = BlobWriter()
        cloth.write_bin(bw)
        if len(bw.data) == 0:
            return False
        var bptr = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=Int(bw.data.unsafe_ptr()))
        var ok = (
            self._bridge()[unsafe_offset=0].v6_ext.update_tearable_cloth(
                self._host_ctx,
                handle,
                bptr,
                len(bw.data),
            )
            != 0
        )
        keep(bw)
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
        if not self._valid() or len(rope.rope.position) < 2:
            return -1
        var bw = BlobWriter()
        rope.write_bin(bw)
        if len(bw.data) == 0:
            return -1
        var mdesc = GuestMaterialDesc()
        _fill_mat_desc(mat, mdesc)
        var sp = _str_span(name)
        var bptr = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=Int(bw.data.unsafe_ptr()))
        var h = self._bridge()[unsafe_offset=0].v6_ext.add_tearable_rope(
            self._host_ctx,
            bptr,
            len(bw.data),
            Pointer(to=mdesc).unsafe_origin_cast[MutAnyOrigin](),
            sides,
            parent,
            Int32(1) if cast_shadows else Int32(0),
            sp[0],
            sp[1],
        )
        keep(bw)
        keep(mdesc)
        keep(mat)
        keep(name)
        return h

    def update_rope(mut self, handle: Int, rope: TearableRopeComponent, sides: Int = 6) -> Bool:
        if not self._valid() or len(rope.rope.position) < 2:
            return False
        var bw = BlobWriter()
        rope.write_bin(bw)
        if len(bw.data) == 0:
            return False
        var bptr = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=Int(bw.data.unsafe_ptr()))
        var ok = (
            self._bridge()[unsafe_offset=0].v6_ext.update_tearable_rope(
                self._host_ctx,
                handle,
                bptr,
                len(bw.data),
                sides,
            )
            != 0
        )
        keep(bw)
        return ok

    def add_xpbd_cloth(
        mut self,
        cloth: TearableClothComponent,
        mat: StageMaterial,
        parent: Int = -1,
        cast_shadows: Bool = True,
        name: String = "xpbd_cloth",
    ) -> Int:
        return self.add_cloth(cloth, mat, parent=parent, cast_shadows=cast_shadows, name=name)

    def add_xpbd_cloth(
        mut self,
        cloth: ClothMeshComponent,
        mat: StageMaterial,
        parent: Int = -1,
        cast_shadows: Bool = True,
        name: String = "xpbd_cloth",
    ) -> Int:
        if not self._valid() or len(cloth.mesh.position) < 3:
            return -1
        var mdesc = GuestMaterialDesc()
        _fill_mat_desc(mat, mdesc)
        var sp = _str_span(name)
        var pos_ptr = Pointer[Vec3, ImmutAnyOrigin](unsafe_from_address=Int(cloth.mesh.position.unsafe_ptr()))
        var n_links = min(len(cloth.mesh.link_a), len(cloth.mesh.link_b))
        var la_ptr = Pointer[Int, ImmutAnyOrigin](
            unsafe_from_address=Int(cloth.mesh.link_a.unsafe_ptr()) if n_links > 0 else 0
        )
        var lb_ptr = Pointer[Int, ImmutAnyOrigin](
            unsafe_from_address=Int(cloth.mesh.link_b.unsafe_ptr()) if n_links > 0 else 0
        )
        var h = self._bridge()[unsafe_offset=0].v6_ext.add_xpbd_cloth(
            self._host_ctx,
            pos_ptr,
            len(cloth.mesh.position),
            la_ptr,
            lb_ptr,
            n_links,
            cloth.grid_cols,
            cloth.grid_rows,
            Pointer(to=mdesc).unsafe_origin_cast[MutAnyOrigin](),
            parent,
            Int32(1) if cast_shadows else Int32(0),
            sp[0],
            sp[1],
        )
        keep(mdesc)
        keep(cloth)
        keep(mat)
        keep(name)
        return h

    def update_xpbd_cloth(mut self, handle: Int, cloth: TearableClothComponent) -> Bool:
        return self.update_cloth(handle, cloth)

    def update_xpbd_cloth(mut self, handle: Int, cloth: ClothMeshComponent) -> Bool:
        if not self._valid() or len(cloth.mesh.position) < 3:
            return False
        var pos_ptr = Pointer[Vec3, ImmutAnyOrigin](unsafe_from_address=Int(cloth.mesh.position.unsafe_ptr()))
        var n_links = min(len(cloth.mesh.link_a), len(cloth.mesh.link_b))
        var la_ptr = Pointer[Int, ImmutAnyOrigin](
            unsafe_from_address=Int(cloth.mesh.link_a.unsafe_ptr()) if n_links > 0 else 0
        )
        var lb_ptr = Pointer[Int, ImmutAnyOrigin](
            unsafe_from_address=Int(cloth.mesh.link_b.unsafe_ptr()) if n_links > 0 else 0
        )
        var ok = (
            self._bridge()[unsafe_offset=0].v6_ext.update_xpbd_cloth(
                self._host_ctx,
                handle,
                pos_ptr,
                len(cloth.mesh.position),
                la_ptr,
                lb_ptr,
                n_links,
                cloth.grid_cols,
                cloth.grid_rows,
            )
            != 0
        )
        keep(cloth)
        return ok

    def add_xpbd_rope(
        mut self,
        rope: TearableRopeComponent,
        mat: StageMaterial,
        sides: Int = 6,
        parent: Int = -1,
        cast_shadows: Bool = True,
        name: String = "xpbd_rope",
    ) -> Int:
        return self.add_rope(rope, mat, sides=sides, parent=parent, cast_shadows=cast_shadows, name=name)

    def add_xpbd_rope(
        mut self,
        rope: RopeChainComponent,
        mat: StageMaterial,
        sides: Int = 6,
        parent: Int = -1,
        cast_shadows: Bool = True,
        name: String = "xpbd_rope",
    ) -> Int:
        if not self._valid() or len(rope.chain.position) < 2:
            return -1
        var mdesc = GuestMaterialDesc()
        _fill_mat_desc(mat, mdesc)
        var sp = _str_span(name)
        var pos_ptr = Pointer[Vec3, ImmutAnyOrigin](unsafe_from_address=Int(rope.chain.position.unsafe_ptr()))
        var h = self._bridge()[unsafe_offset=0].v6_ext.add_xpbd_rope(
            self._host_ctx,
            pos_ptr,
            len(rope.chain.position),
            rope.visual_radius,
            Pointer(to=mdesc).unsafe_origin_cast[MutAnyOrigin](),
            sides,
            parent,
            Int32(1) if cast_shadows else Int32(0),
            sp[0],
            sp[1],
        )
        keep(mdesc)
        keep(rope)
        keep(mat)
        keep(name)
        return h

    def update_xpbd_rope(mut self, handle: Int, rope: TearableRopeComponent, sides: Int = 6) -> Bool:
        return self.update_rope(handle, rope, sides=sides)

    def update_xpbd_rope(mut self, handle: Int, rope: RopeChainComponent, sides: Int = 6) -> Bool:
        if not self._valid() or len(rope.chain.position) < 2:
            return False
        var pos_ptr = Pointer[Vec3, ImmutAnyOrigin](unsafe_from_address=Int(rope.chain.position.unsafe_ptr()))
        var ok = (
            self._bridge()[unsafe_offset=0].v6_ext.update_xpbd_rope(
                self._host_ctx,
                handle,
                pos_ptr,
                len(rope.chain.position),
                rope.visual_radius,
                sides,
            )
            != 0
        )
        keep(rope)
        return ok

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
        if not self._valid() or len(transforms) == 0:
            return -1
        var t_ptr = Pointer[Mat4, ImmutAnyOrigin](unsafe_from_address=Int(transforms.unsafe_ptr()))
        var alb_ptr = Pointer[UInt32, ImmutAnyOrigin](
            unsafe_from_address=Int(albedo_px.unsafe_ptr()) if len(albedo_px) > 0 else 0
        )
        var nrm_ptr = Pointer[UInt32, ImmutAnyOrigin](
            unsafe_from_address=Int(normal_px.unsafe_ptr()) if len(normal_px) > 0 else 0
        )
        var dep_ptr = Pointer[UInt32, ImmutAnyOrigin](
            unsafe_from_address=Int(depth_px.unsafe_ptr()) if len(depth_px) > 0 else 0
        )
        var h = self._bridge()[unsafe_offset=0].v6_ext.submit_impostor_visbuffer(
            self._host_ctx,
            t_ptr,
            len(transforms),
            radius,
            grid_n,
            alb_ptr,
            len(albedo_px),
            nrm_ptr,
            len(normal_px),
            dep_ptr,
            len(depth_px),
            atlas_dim,
            center,
            meshlet_id_base,
        )
        keep(transforms)
        keep(albedo_px)
        keep(normal_px)
        keep(depth_px)
        return h
    # END GENERATED SKETCH BRIDGE V6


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
