"""Flint v5 Render Plugin & ECS Component Schemas (`flint.render.plugin`).

Provides:
- `RenderPluginStateResource`: `Resource` owning `RenderExtractor`, `UiDrawList`,
  optional `TerrainClipmapPacket`, and frame render telemetry.
- 5 POD `SerializableComponent` ECS schemas:
  `MeshRendererComponent`, `CameraComponent`, `PointLightComponent`,
  `MaterialOverrideComponent`, and `VatCrowdComponent`.
- `register_render_components(mut world: World)` & `register_render_codecs(mut reg: ComponentRegistry)`.
- `RenderPlugin`: inserts `RenderWorld` directly as a `Resource`, `ScalableRenderer`
  directly as a `Resource`, and `RenderPluginStateResource`; extracts interpolated
  `PrevGlobalTransform -> GlobalTransform` poses, cameras, lights, materials, and
  VAT crowd instances in `STAGE_LAST`, calls `renderer.render_world(...)` and
  clears `ui_draw_list`; calls `renderer.shutdown()` deterministically in `STAGE_SHUTDOWN`.
"""
from std.collections import Dict, List
from std.ffi import external_call
from std.math import isfinite, max, min, sqrt
from std.memory import bitcast
from flint.anim.plugin import AnimAssetCache, SkeletonComponent
from flint.anim.pose import SkeletonInstance
from flint.anim.skinning import (
    PALETTE_FLOATS,
    SKIN_LBS,
    SKIN_DQS,
    SKIN_COR,
    SKIN_MAX_INFLUENCES,
    SKIN_PARALLEL_CHUNK_VERTS,
    SKIN_PARALLEL_MIN_VERTS,
    SkinDraw,
    effective_method,
    fill_palette,
    matrix_rigid,
    skin_mesh_position_exact,
    skin_mesh_to_buffers_exact,
    skin_mesh_vertex_exact,
)
from flint.core.ecs import run_parallel_ctx
from flint.assets.meshlet import AAA_VERTEX_BYTES, AAA_VERTEX_WORDS
from flint.assets.model import NativeMesh, NativeModel, NativeSkin
from flint.app.engine_app import (
    EngineApp,
    EnginePlugin,
    FixedTime,
    FrameTime,
    Resource,
    Resources,
    STAGE_LAST,
    STAGE_SHUTDOWN,
)
from flint.assets.asset_ref import AssetRef
from flint.assets.json import JsonDocument
from flint.assets.server import AssetServer
from flint.core.jobs import JobPool
from flint.core.math import Mat4, Vec3
from flint.core.serial import BlobReader, BlobWriter, fnv64, fourcc
from flint.ecs.world import (
    ComponentBitSet,
    Entity,
    MAX_CHUNK_QUERY_COLS,
    ParallelCommands,
    QueryState,
    STORAGE_TABLE,
    World,
    comp_hash64,
)
from flint.platform.vulkan import (
    ACCESS_AS_READ_KHR,
    ACCESS_AS_WRITE_KHR,
    ACCESS_SHADER_READ,
    ACCESS_SHADER_WRITE,
    ACCESS_TRANSFER_WRITE,
    PIPELINE_AS_BUILD_KHR,
    PIPELINE_COMPUTE,
    PIPELINE_TRANSFER,
    PIPELINE_VERTEX_SHADER,
)
from flint.render.aaa_clustered_lights import AaaClusterLight
from flint.render.aaa_gpu_particles import (
    AaaParticleEmitter,
    GpuMeshParticleInstance,
    GpuRibbonStripDesc,
    GpuSubEmitterRing,
)
from flint.render.aaa_post_tsr import VfxPostFxParams
from flint.render.material_graph import GpuDecalVolume
from flint.render.instance_batch import InstanceBatch
from flint.render.aaa_renderer import AaaSkinnedMeshEntry, FlintAaaVulkanRenderer, zero_push_scratch
from flint.render.aaa_skinning_rt import (
    AAA_GPU_SKIN_MODE_COR,
    AAA_GPU_SKIN_MODE_DQS,
    AAA_GPU_SKIN_MODE_LBS,
    AAA_MAX_SKIN_BONES,
    AAA_SKIN_COR_CENTERS_BASE,
    AAA_SKIN_CUR_BONES_BASE,
    AAA_SKIN_CUR_MORPH_WEIGHTS_BASE,
    AAA_SKIN_CUR_SMEAR_BASE,
    AAA_SKIN_EXTRA4_BASE,
    AAA_SKIN_MAX_MORPH_SLOTS,
    AAA_SKIN_MAX_PACKED_U8_JOINTS,
    AAA_SKIN_PREV_BONES_BASE,
    AAA_SKIN_PREV_MORPH_WEIGHTS_BASE,
    AAA_SKIN_PREV_POS_BASE,
    AAA_SKIN_PREV_SMEAR_BASE,
    AAA_SKIN_WIDE_J03_BASE,
    BoneSmear,
    DualQuat,
    normalize_and_sort_skin_weights_4_wide,
    pack_skin_joints_u16,
)
from flint.render.material_graph import (
    MaterialAsset,
    MAT_DOMAIN_CLEARCOAT,
    MAT_DOMAIN_STANDARD_PBR,
    MAT_DOMAIN_SUBSURFACE_SKIN,
    MAT_FLAG_ALPHA_MASKED,
    MAT_FLAG_CLEARCOAT,
    MAT_FLAG_EMISSIVE_BLOOM,
    MAT_FLAG_SHEEN,
    MAT_FLAG_SUBSURFACE,
)
from flint.render.render_world import (
    RENDER_TIER_2_AAA_VISBUFFER_RT,
    GaussianSplatPacket,
    RenderCameraPacket,
    RenderExtractor,
    RenderPhysicsSyncPlugin,
    RenderWorld,
    ScalableRenderer,
    TerrainClipmapPacket,
)
from flint.scene.scene import ComponentRegistry
from flint.scene.transform_hierarchy import (
    GlobalTransform,
    PrevGlobalTransform,
    SerializableComponent,
    interpolate_global_transform,
)
from flint.ui.draw_list import UiDrawList


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

@always_inline
def _f32_s(v: Float32) -> String:
    return String(Float64(v))


def _vec3_json(v: Vec3) -> String:
    return "[" + _f32_s(v.x) + ", " + _f32_s(v.y) + ", " + _f32_s(v.z) + "]"


def _read_vec3_json(doc: JsonDocument, node: Int, fallback: Vec3 = Vec3()) -> Vec3:
    if doc.array_size(node) < 3:
        return fallback
    return Vec3(
        Float32(doc.number(doc.at(node, 0), Float64(fallback.x))),
        Float32(doc.number(doc.at(node, 1), Float64(fallback.y))),
        Float32(doc.number(doc.at(node, 2), Float64(fallback.z))),
    )


# ---------------------------------------------------------------------------
# Resource & Binary Hook Helpers
# ---------------------------------------------------------------------------

def _render_bin_write[C: SerializableComponent](comp_addr: Int, writer_addr: Int):
    ref comp = Pointer[C, ImmAnyOrigin](unsafe_from_address=comp_addr)[unsafe_offset=0]
    ref out = Pointer[BlobWriter, MutAnyOrigin](unsafe_from_address=writer_addr)[unsafe_offset=0]
    out.begin(C.SCHEMA_FOURCC, C.SCHEMA_VERSION)
    comp.write_bin(out)
    out.end()


def _render_bin_read[C: SerializableComponent](comp_addr: Int, reader_addr: Int) -> Bool:
    ref reader = Pointer[BlobReader, MutAnyOrigin](unsafe_from_address=reader_addr)[unsafe_offset=0]
    try:
        var ver = reader.enter(C.SCHEMA_FOURCC, C.SCHEMA_VERSION)
        var val = C.read_bin(reader, ver)
        reader.leave()
        var dst = Pointer[C, MutAnyOrigin](unsafe_from_address=comp_addr)
        dst.unsafe_write(val^)
        return True
    except:
        return False


def _register_non_trivial_render[C: SerializableComponent](mut world: World):
    var tid = world.register_component[C]()
    comptime is_triv = C.__unsafe_is_trivially_copyable and C.__unsafe_is_trivially_movable and C.__unsafe_is_trivially_deinitable
    if not is_triv and tid >= 0 and not world.components[tid].has_custom_bin:
        world.set_component_binary_hooks(
            tid, _render_bin_write[C], _render_bin_read[C]
        )


struct _OverrideSlotCacheEntry(Copyable, Movable):
    var slot_id: Int
    var base_mat_id: Int
    var last_base_mat_sig: UInt64
    var last_ov: MaterialOverrideComponent
    var last_seen_frame: UInt64

    def __init__(
        out self,
        slot_id: Int,
        base_mat_id: Int,
        last_base_mat_sig: UInt64,
        var last_ov: MaterialOverrideComponent,
        last_seen_frame: UInt64,
    ):
        self.slot_id = slot_id
        self.base_mat_id = base_mat_id
        self.last_base_mat_sig = last_base_mat_sig
        self.last_ov = last_ov^
        self.last_seen_frame = last_seen_frame

    def __init__(out self, *, copy: Self):
        self.slot_id = copy.slot_id
        self.base_mat_id = copy.base_mat_id
        self.last_base_mat_sig = copy.last_base_mat_sig
        self.last_ov = copy.last_ov.copy()
        self.last_seen_frame = copy.last_seen_frame


@fieldwise_init
struct SkinnedPrimitive(Copyable, Movable):
    var node: Int
    var skin: Int
    var owns_material: Bool
    var entry: AaaSkinnedMeshEntry
    var mesh_idx: Int


struct RenderPluginStateResource(Resource, Movable):
    """Owns `RenderExtractor`, `UiDrawList`, optional `TerrainClipmapPacket`, and stats."""
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.render.RenderPluginStateResource")
    var instance_batches: Dict[UInt64, InstanceBatch]
    var extractor: RenderExtractor
    var ui_draw_list: UiDrawList
    var terrain_clipmap: TerrainClipmapPacket
    var rendered_frames: UInt64
    var last_render_ok: Bool
    var extra_lights: List[AaaClusterLight]  # this frame only
    var stage_lights: List[AaaClusterLight]  # every frame until removed (`Stage3D.area_light`)
    var extra_particle_emitters: List[AaaParticleEmitter]
    var extra_decals: List[GpuDecalVolume]
    var extra_ribbon_strips: List[GpuRibbonStripDesc]
    var extra_mesh_particles: List[GpuMeshParticleInstance]
    var extra_sub_emitter_ring: GpuSubEmitterRing
    var extra_vfx_post_fx: VfxPostFxParams
    var override_slots: Dict[UInt64, _OverrideSlotCacheEntry]
    var free_override_slots: List[Int]
    var editor_camera_override: Bool
    var editor_camera: RenderCameraPacket
    var has_editor_camera: Bool
    var studio_override_mat_ids: Dict[UInt64, Int]
    var entity_smear_scales: Dict[UInt64, Vec3]
    var skinned_sync_count: Int
    var skinned_entries: Dict[UInt64, AaaSkinnedMeshEntry]
    var skin_device_generation: Int
    var free_skin_materials: List[Int]
    var skinned_parts: Dict[UInt64, List[SkinnedPrimitive]]
    var preview_skeletons: Dict[UInt64, SkeletonInstance]
    var skinned_model_ids: Dict[UInt64, UInt64]
    var skinned_invalidated: Dict[UInt64, Bool]
    var preview_bone_palettes: Dict[UInt64, List[DualQuat]]
    var preview_prev_bone_palettes: Dict[UInt64, List[DualQuat]]
    var preview_world_transforms: Dict[UInt64, Mat4]

    def __init__(out self):
        self.instance_batches = Dict[UInt64, InstanceBatch]()
        self.extractor = RenderExtractor()
        self.ui_draw_list = UiDrawList()
        self.terrain_clipmap = TerrainClipmapPacket()
        self.rendered_frames = 0
        self.last_render_ok = True
        self.extra_lights = List[AaaClusterLight]()
        self.stage_lights = List[AaaClusterLight]()
        self.extra_particle_emitters = List[AaaParticleEmitter]()
        self.extra_decals = List[GpuDecalVolume]()
        self.extra_ribbon_strips = List[GpuRibbonStripDesc]()
        self.extra_mesh_particles = List[GpuMeshParticleInstance]()
        self.extra_sub_emitter_ring = GpuSubEmitterRing()
        self.extra_vfx_post_fx = VfxPostFxParams()
        self.override_slots = Dict[UInt64, _OverrideSlotCacheEntry]()
        self.free_override_slots = List[Int]()
        self.editor_camera_override = False
        self.editor_camera = RenderCameraPacket()
        self.has_editor_camera = False
        self.studio_override_mat_ids = Dict[UInt64, Int]()
        self.entity_smear_scales = Dict[UInt64, Vec3]()
        self.skinned_sync_count = 0
        self.skinned_entries = Dict[UInt64, AaaSkinnedMeshEntry]()
        self.skin_device_generation = 0
        self.free_skin_materials = List[Int]()
        self.skinned_parts = Dict[UInt64, List[SkinnedPrimitive]]()
        self.preview_skeletons = Dict[UInt64, SkeletonInstance]()
        self.skinned_model_ids = Dict[UInt64, UInt64]()
        self.skinned_invalidated = Dict[UInt64, Bool]()
        self.preview_bone_palettes = Dict[UInt64, List[DualQuat]]()
        self.preview_prev_bone_palettes = Dict[UInt64, List[DualQuat]]()
        self.preview_world_transforms = Dict[UInt64, Mat4]()


# ---------------------------------------------------------------------------
# 5 Serializable ECS Render Components
# ---------------------------------------------------------------------------

struct MeshRendererComponent(SerializableComponent):
    """Renderable mesh instance referencing registered `mesh_id` & `material_id` + `AssetRef`s."""
    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.render.MeshRendererComponent")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    comptime SCHEMA_NAME: StaticString = "MeshRendererComponent"
    comptime SCHEMA_FOURCC: UInt32 = fourcc("RMSH")
    comptime SCHEMA_VERSION: Int = 4

    var mesh_id: Int
    var material_id: Int
    var cast_shadows: Bool
    var visible: Bool
    var mesh_ref: AssetRef
    var material_ref: AssetRef
    var instance_param: Float32
    var instance_tint_rgb: Vec3

    def __init__(
        out self,
        mesh_id: Int = 0,
        material_id: Int = -1,
        cast_shadows: Bool = True,
        visible: Bool = True,
        var mesh_ref: AssetRef = AssetRef(),
        var material_ref: AssetRef = AssetRef(),
        instance_param: Float32 = Float32(0.0),
        instance_tint_rgb: Vec3 = Vec3(1.0, 1.0, 1.0),
    ):
        self.mesh_id = mesh_id
        self.material_id = material_id
        self.cast_shadows = cast_shadows
        self.visible = visible
        self.mesh_ref = mesh_ref^
        self.material_ref = material_ref^
        self.instance_param = instance_param
        self.instance_tint_rgb = instance_tint_rgb

    def __init__(out self, *, copy: Self):
        self.mesh_id = copy.mesh_id
        self.material_id = copy.material_id
        self.cast_shadows = copy.cast_shadows
        self.visible = copy.visible
        self.mesh_ref = copy.mesh_ref.copy()
        self.material_ref = copy.material_ref.copy()
        self.instance_param = copy.instance_param
        self.instance_tint_rgb = copy.instance_tint_rgb

    def write_bin(self, mut out: BlobWriter):
        out.integer(self.mesh_id)
        out.integer(self.material_id)
        out.boolean(self.cast_shadows)
        out.boolean(self.visible)
        self.mesh_ref.write_bin(out)
        self.material_ref.write_bin(out)
        out.f32(self.instance_param)
        out.f32(self.instance_tint_rgb.x)
        out.f32(self.instance_tint_rgb.y)
        out.f32(self.instance_tint_rgb.z)

    @staticmethod
    def read_bin(mut reader: BlobReader, version: Int) raises -> Self:
        var mid = reader.integer()
        var mat = reader.integer()
        var cs = reader.boolean()
        var vis = reader.boolean()
        var mref = AssetRef()
        var matref = AssetRef()
        if version >= 2:
            mref = AssetRef.read_bin(reader, 1)
            matref = AssetRef.read_bin(reader, 1)
        var ip = reader.f32() if version >= 3 else Float32(0.0)
        var tint = Vec3(1.0, 1.0, 1.0)
        if version >= 4:
            var tr = reader.f32()
            var tg = reader.f32()
            var tb = reader.f32()
            tint = Vec3(tr, tg, tb)
        if reader.failed:
            raise Error("MeshRendererComponent: truncated blob")
        return Self(mid, mat, cs, vis, mref^, matref^, ip, tint)

    def write_json(self) -> String:
        return (
            "{\"mesh_id\": " + String(self.mesh_id)
            + ", \"material_id\": " + String(self.material_id)
            + ", \"cast_shadows\": " + ("true" if self.cast_shadows else "false")
            + ", \"visible\": " + ("true" if self.visible else "false")
            + ", \"mesh_ref\": " + self.mesh_ref.write_json()
            + ", \"material_ref\": " + self.material_ref.write_json()
            + ", \"instance_param\": " + String(self.instance_param)
            + ", \"instance_tint_rgb\": ["
            + String(self.instance_tint_rgb.x) + ", "
            + String(self.instance_tint_rgb.y) + ", "
            + String(self.instance_tint_rgb.z) + "]"
            + "}"
        )

    @staticmethod
    def read_json(doc: JsonDocument, node: Int) raises -> Self:
        var mid = doc.integer(doc.object_get(node, "mesh_id"), 0)
        var mat = doc.integer(doc.object_get(node, "material_id"), -1)
        var cs = doc.boolean(doc.object_get(node, "cast_shadows"), True)
        var vis = doc.boolean(doc.object_get(node, "visible"), True)
        var mr_node = doc.object_get(node, "mesh_ref")
        var mref = AssetRef.read_json(doc, mr_node) if mr_node >= 0 else AssetRef()
        var mat_node = doc.object_get(node, "material_ref")
        var matref = AssetRef.read_json(doc, mat_node) if mat_node >= 0 else AssetRef()
        var ip = Float32(doc.number(doc.object_get(node, "instance_param"), 0.0))
        var tint = _read_vec3_json(doc, doc.object_get(node, "instance_tint_rgb"), Vec3(1.0, 1.0, 1.0))
        return Self(mid, mat, cs, vis, mref^, matref^, ip, tint)


struct CameraComponent(SerializableComponent, ImplicitlyCopyable):
    """Perspective camera component driven by entity `GlobalTransform` (`-Z` forward)."""
    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.render.CameraComponent")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    comptime SCHEMA_NAME: StaticString = "CameraComponent"
    comptime SCHEMA_FOURCC: UInt32 = fourcc("RCAM")
    comptime SCHEMA_VERSION: Int = 1

    var fov_y_deg: Float32
    var near_z: Float32
    var far_z: Float32
    var exposure: Float32
    var active: Bool
    var look_target_offset: Vec3

    def __init__(
        out self,
        fov_y_deg: Float32 = 55.0,
        near_z: Float32 = 0.10,
        far_z: Float32 = 1000.0,
        exposure: Float32 = 1.0,
        active: Bool = True,
        look_target_offset: Vec3 = Vec3(0.0, 0.0, -1.0),
    ):
        self.fov_y_deg = fov_y_deg
        self.near_z = near_z
        self.far_z = far_z
        self.exposure = exposure
        self.active = active
        self.look_target_offset = look_target_offset

    def write_bin(self, mut out: BlobWriter):
        out.f32(self.fov_y_deg)
        out.f32(self.near_z)
        out.f32(self.far_z)
        out.f32(self.exposure)
        out.boolean(self.active)
        out.vec3(self.look_target_offset)

    @staticmethod
    def read_bin(mut reader: BlobReader, version: Int) raises -> Self:
        _ = version
        var fov = reader.f32()
        var nz = reader.f32()
        var fz = reader.f32()
        var exp = reader.f32()
        var act = reader.boolean()
        var off = reader.vec3()
        if reader.failed:
            raise Error("CameraComponent: truncated blob")
        return Self(fov, nz, fz, exp, act, off)

    def write_json(self) -> String:
        return (
            "{\"fov_y_deg\": " + _f32_s(self.fov_y_deg)
            + ", \"near_z\": " + _f32_s(self.near_z)
            + ", \"far_z\": " + _f32_s(self.far_z)
            + ", \"exposure\": " + _f32_s(self.exposure)
            + ", \"active\": " + ("true" if self.active else "false")
            + ", \"look_target_offset\": " + _vec3_json(self.look_target_offset)
            + "}"
        )

    @staticmethod
    def read_json(doc: JsonDocument, node: Int) raises -> Self:
        var fov = Float32(doc.number(doc.object_get(node, "fov_y_deg"), 55.0))
        var nz = Float32(doc.number(doc.object_get(node, "near_z"), 0.10))
        var fz = Float32(doc.number(doc.object_get(node, "far_z"), 1000.0))
        var exp = Float32(doc.number(doc.object_get(node, "exposure"), 1.0))
        var act = doc.boolean(doc.object_get(node, "active"), True)
        var off = _read_vec3_json(doc, doc.object_get(node, "look_target_offset"), Vec3(0.0, 0.0, -1.0))
        return Self(fov, nz, fz, exp, act, off)


struct PointLightComponent(SerializableComponent, ImplicitlyCopyable):
    """Clustered point light extracted as `AaaClusterLight.point`."""
    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.render.PointLightComponent")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    comptime SCHEMA_NAME: StaticString = "PointLightComponent"
    comptime SCHEMA_FOURCC: UInt32 = fourcc("RLGT")
    comptime SCHEMA_VERSION: Int = 1

    var radiance: Vec3
    var radius: Float32
    var enabled: Bool

    def __init__(
        out self,
        radiance: Vec3 = Vec3(4.0, 4.0, 4.0),
        radius: Float32 = 12.0,
        enabled: Bool = True,
    ):
        self.radiance = radiance
        self.radius = radius
        self.enabled = enabled

    def write_bin(self, mut out: BlobWriter):
        out.vec3(self.radiance)
        out.f32(self.radius)
        out.boolean(self.enabled)

    @staticmethod
    def read_bin(mut reader: BlobReader, version: Int) raises -> Self:
        _ = version
        var rad = reader.vec3()
        var r = reader.f32()
        var en = reader.boolean()
        if reader.failed:
            raise Error("PointLightComponent: truncated blob")
        return Self(rad, r, en)

    def write_json(self) -> String:
        return (
            "{\"radiance\": " + _vec3_json(self.radiance)
            + ", \"radius\": " + _f32_s(self.radius)
            + ", \"enabled\": " + ("true" if self.enabled else "false")
            + "}"
        )

    @staticmethod
    def read_json(doc: JsonDocument, node: Int) raises -> Self:
        var rad = _read_vec3_json(doc, doc.object_get(node, "radiance"), Vec3(4.0, 4.0, 4.0))
        var r = Float32(doc.number(doc.object_get(node, "radius"), 12.0))
        var en = doc.boolean(doc.object_get(node, "enabled"), True)
        return Self(rad, r, en)


struct MaterialOverrideComponent(SerializableComponent):
    """Per-entity material ID and PBR parameter override."""
    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.render.MaterialOverrideComponent")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    comptime SCHEMA_NAME: StaticString = "MaterialOverrideComponent"
    comptime SCHEMA_FOURCC: UInt32 = fourcc("RMAT")
    comptime SCHEMA_VERSION: Int = 3

    var material_id: Int
    var base_color: Vec3
    var roughness: Float32
    var metallic: Float32
    var emissive: Vec3
    var enabled: Bool
    var opacity: Float32
    var alpha_cutoff: Float32
    var clearcoat: Float32
    var clearcoat_roughness: Float32
    var sheen: Float32
    var subsurface: Float32
    var material_ref: AssetRef

    def __init__(
        out self,
        material_id: Int = -1,
        base_color: Vec3 = Vec3(0.8, 0.8, 0.8),
        roughness: Float32 = 0.35,
        metallic: Float32 = 0.0,
        emissive: Vec3 = Vec3(),
        enabled: Bool = True,
        opacity: Float32 = 1.0,
        alpha_cutoff: Float32 = 0.0,
        clearcoat: Float32 = 0.0,
        clearcoat_roughness: Float32 = 0.08,
        sheen: Float32 = 0.0,
        subsurface: Float32 = 0.0,
        var material_ref: AssetRef = AssetRef(),
    ):
        self.material_id = material_id
        self.base_color = base_color
        self.roughness = roughness
        self.metallic = metallic
        self.emissive = emissive
        self.enabled = enabled
        self.opacity = opacity
        self.alpha_cutoff = alpha_cutoff
        self.clearcoat = clearcoat
        self.clearcoat_roughness = clearcoat_roughness
        self.sheen = sheen
        self.subsurface = subsurface
        self.material_ref = material_ref^

    def __init__(out self, *, copy: Self):
        self.material_id = copy.material_id
        self.base_color = copy.base_color
        self.roughness = copy.roughness
        self.metallic = copy.metallic
        self.emissive = copy.emissive
        self.enabled = copy.enabled
        self.opacity = copy.opacity
        self.alpha_cutoff = copy.alpha_cutoff
        self.clearcoat = copy.clearcoat
        self.clearcoat_roughness = copy.clearcoat_roughness
        self.sheen = copy.sheen
        self.subsurface = copy.subsurface
        self.material_ref = copy.material_ref.copy()

    def write_bin(self, mut out: BlobWriter):
        out.integer(self.material_id)
        out.vec3(self.base_color)
        out.f32(self.roughness)
        out.f32(self.metallic)
        out.vec3(self.emissive)
        out.boolean(self.enabled)
        out.f32(self.opacity)
        out.f32(self.alpha_cutoff)
        out.f32(self.clearcoat)
        out.f32(self.clearcoat_roughness)
        out.f32(self.sheen)
        out.f32(self.subsurface)
        self.material_ref.write_bin(out)

    @staticmethod
    def read_bin(mut reader: BlobReader, version: Int) raises -> Self:
        var mid = reader.integer()
        var bc = reader.vec3()
        var rg = reader.f32()
        var mt = reader.f32()
        var em = reader.vec3()
        var en = reader.boolean()
        var op = Float32(1.0)
        var ac = Float32(0.0)
        var cc = Float32(0.0)
        var ccr = Float32(0.08)
        var sh = Float32(0.0)
        var sss = Float32(0.0)
        var mref = AssetRef()
        if version >= 2:
            op = reader.f32()
            ac = reader.f32()
            cc = reader.f32()
            ccr = reader.f32()
            sh = reader.f32()
            sss = reader.f32()
        if version >= 3:
            mref = AssetRef.read_bin(reader, 1)
        if reader.failed:
            raise Error("MaterialOverrideComponent: truncated blob")
        return Self(mid, bc, rg, mt, em, en, op, ac, cc, ccr, sh, sss, mref^)

    def write_json(self) -> String:
        return (
            "{\"material_id\": " + String(self.material_id)
            + ", \"base_color\": " + _vec3_json(self.base_color)
            + ", \"roughness\": " + _f32_s(self.roughness)
            + ", \"metallic\": " + _f32_s(self.metallic)
            + ", \"emissive\": " + _vec3_json(self.emissive)
            + ", \"enabled\": " + ("true" if self.enabled else "false")
            + ", \"opacity\": " + _f32_s(self.opacity)
            + ", \"alpha_cutoff\": " + _f32_s(self.alpha_cutoff)
            + ", \"clearcoat\": " + _f32_s(self.clearcoat)
            + ", \"clearcoat_roughness\": " + _f32_s(self.clearcoat_roughness)
            + ", \"sheen\": " + _f32_s(self.sheen)
            + ", \"subsurface\": " + _f32_s(self.subsurface)
            + ", \"material_ref\": " + self.material_ref.write_json()
            + "}"
        )

    @staticmethod
    def read_json(doc: JsonDocument, node: Int) raises -> Self:
        var mid = doc.integer(doc.object_get(node, "material_id"), -1)
        var bc = _read_vec3_json(doc, doc.object_get(node, "base_color"), Vec3(0.8, 0.8, 0.8))
        var rg = Float32(doc.number(doc.object_get(node, "roughness"), 0.35))
        var mt = Float32(doc.number(doc.object_get(node, "metallic"), 0.0))
        var em = _read_vec3_json(doc, doc.object_get(node, "emissive"), Vec3())
        var en = doc.boolean(doc.object_get(node, "enabled"), True)
        var op = Float32(doc.number(doc.object_get(node, "opacity"), 1.0))
        var ac = Float32(doc.number(doc.object_get(node, "alpha_cutoff"), 0.0))
        var cc = Float32(doc.number(doc.object_get(node, "clearcoat"), 0.0))
        var ccr = Float32(doc.number(doc.object_get(node, "clearcoat_roughness"), 0.08))
        var sh = Float32(doc.number(doc.object_get(node, "sheen"), 0.0))
        var sss = Float32(doc.number(doc.object_get(node, "subsurface"), 0.0))
        var mat_node = doc.object_get(node, "material_ref")
        var mref = AssetRef.read_json(doc, mat_node) if mat_node >= 0 else AssetRef()
        return Self(mid, bc, rg, mt, em, en, op, ac, cc, ccr, sh, sss, mref^)


struct VatCrowdComponent(SerializableComponent, ImplicitlyCopyable):
    """Baked Vertex-Animation-Texture crowd instance component."""
    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.render.VatCrowdComponent")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    comptime SCHEMA_NAME: StaticString = "VatCrowdComponent"
    comptime SCHEMA_FOURCC: UInt32 = fourcc("RVAT")
    comptime SCHEMA_VERSION: Int = 1

    var clip_id: Int
    var phase_sec: Float32
    var prev_phase_sec: Float32
    var material_id: Int
    var visible: Bool

    def __init__(
        out self,
        clip_id: Int = 0,
        phase_sec: Float32 = 0.0,
        prev_phase_sec: Float32 = 0.0,
        material_id: Int = -1,
        visible: Bool = True,
    ):
        self.clip_id = clip_id
        self.phase_sec = phase_sec
        self.prev_phase_sec = prev_phase_sec
        self.material_id = material_id
        self.visible = visible

    def write_bin(self, mut out: BlobWriter):
        out.integer(self.clip_id)
        out.f32(self.phase_sec)
        out.f32(self.prev_phase_sec)
        out.integer(self.material_id)
        out.boolean(self.visible)

    @staticmethod
    def read_bin(mut reader: BlobReader, version: Int) raises -> Self:
        _ = version
        var cid = reader.integer()
        var ph = reader.f32()
        var pph = reader.f32()
        var mat = reader.integer()
        var vis = reader.boolean()
        if reader.failed:
            raise Error("VatCrowdComponent: truncated blob")
        return Self(cid, ph, pph, mat, vis)

    def write_json(self) -> String:
        return (
            "{\"clip_id\": " + String(self.clip_id)
            + ", \"phase_sec\": " + _f32_s(self.phase_sec)
            + ", \"material_id\": " + String(self.material_id)
            + ", \"visible\": " + ("true" if self.visible else "false")
            + "}"
        )

    @staticmethod
    def read_json(doc: JsonDocument, node: Int) raises -> Self:
        var cid = doc.integer(doc.object_get(node, "clip_id"), 0)
        var ph = Float32(doc.number(doc.object_get(node, "phase_sec"), 0.0))
        var mat = doc.integer(doc.object_get(node, "material_id"), -1)
        var vis = doc.boolean(doc.object_get(node, "visible"), True)
        return Self(cid, ph, ph, mat, vis)


struct EnvironmentComponent(SerializableComponent, ImplicitlyCopyable):
    """Directional sun, atmosphere, IBL intensity, and camera exposure settings."""
    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.render.EnvironmentComponent")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    comptime SCHEMA_NAME: StaticString = "EnvironmentComponent"
    comptime SCHEMA_FOURCC: UInt32 = fourcc("RENV")
    comptime SCHEMA_VERSION: Int = 1

    var sun_dir: Vec3
    var sun_radiance: Vec3
    var exposure: Float32
    var ibl_intensity: Float32
    var turbidity: Float32
    var enabled: Bool

    def __init__(
        out self,
        sun_dir: Vec3 = Vec3(0.378803, 0.797480, -0.458551),
        sun_radiance: Vec3 = Vec3(3.2, 3.0, 2.7),
        exposure: Float32 = 1.0,
        ibl_intensity: Float32 = 1.0,
        turbidity: Float32 = 2.5,
        enabled: Bool = True,
    ):
        self.sun_dir = sun_dir
        self.sun_radiance = sun_radiance
        self.exposure = exposure
        self.ibl_intensity = ibl_intensity
        self.turbidity = turbidity
        self.enabled = enabled

    def write_bin(self, mut out: BlobWriter):
        out.vec3(self.sun_dir)
        out.vec3(self.sun_radiance)
        out.f32(self.exposure)
        out.f32(self.ibl_intensity)
        out.f32(self.turbidity)
        out.boolean(self.enabled)

    @staticmethod
    def read_bin(mut reader: BlobReader, version: Int) raises -> Self:
        _ = version
        var sd = reader.vec3()
        var sr = reader.vec3()
        var exp = reader.f32()
        var ibl = reader.f32()
        var turb = reader.f32()
        var en = reader.boolean()
        if reader.failed:
            raise Error("EnvironmentComponent: truncated blob")
        return Self(sd, sr, exp, ibl, turb, en)

    def write_json(self) -> String:
        return (
            "{\"sun_dir\": " + _vec3_json(self.sun_dir)
            + ", \"sun_radiance\": " + _vec3_json(self.sun_radiance)
            + ", \"exposure\": " + _f32_s(self.exposure)
            + ", \"ibl_intensity\": " + _f32_s(self.ibl_intensity)
            + ", \"turbidity\": " + _f32_s(self.turbidity)
            + ", \"enabled\": " + ("true" if self.enabled else "false")
            + "}"
        )

    @staticmethod
    def read_json(doc: JsonDocument, node: Int) raises -> Self:
        var sd = _read_vec3_json(
            doc, doc.object_get(node, "sun_dir"), Vec3(0.378803, 0.797480, -0.458551)
        )
        var sr = _read_vec3_json(
            doc, doc.object_get(node, "sun_radiance"), Vec3(3.2, 3.0, 2.7)
        )
        var exp = Float32(doc.number(doc.object_get(node, "exposure"), 1.0))
        var ibl = Float32(doc.number(doc.object_get(node, "ibl_intensity"), 1.0))
        var turb = Float32(doc.number(doc.object_get(node, "turbidity"), 2.5))
        var en = doc.boolean(doc.object_get(node, "enabled"), True)
        return Self(sd, sr, exp, ibl, turb, en)


struct SpotLightComponent(SerializableComponent, ImplicitlyCopyable):
    """Clustered spot light extracted as `AaaClusterLight.spot`."""
    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.render.SpotLightComponent")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    comptime SCHEMA_NAME: StaticString = "SpotLightComponent"
    comptime SCHEMA_FOURCC: UInt32 = fourcc("RSPT")
    comptime SCHEMA_VERSION: Int = 1

    var radiance: Vec3
    var range: Float32
    var inner_deg: Float32
    var outer_deg: Float32
    var direction: Vec3
    var enabled: Bool

    def __init__(
        out self,
        radiance: Vec3 = Vec3(8.0, 6.0, 4.0),
        range: Float32 = 18.0,
        inner_deg: Float32 = 18.0,
        outer_deg: Float32 = 35.0,
        direction: Vec3 = Vec3(0.0, 0.0, -1.0),
        enabled: Bool = True,
    ):
        self.radiance = radiance
        self.range = range
        self.inner_deg = inner_deg
        self.outer_deg = outer_deg
        self.direction = direction
        self.enabled = enabled

    def write_bin(self, mut out: BlobWriter):
        out.vec3(self.radiance)
        out.f32(self.range)
        out.f32(self.inner_deg)
        out.f32(self.outer_deg)
        out.vec3(self.direction)
        out.boolean(self.enabled)

    @staticmethod
    def read_bin(mut reader: BlobReader, version: Int) raises -> Self:
        _ = version
        var rad = reader.vec3()
        var rng = reader.f32()
        var inn = reader.f32()
        var out_d = reader.f32()
        var dir = reader.vec3()
        var en = reader.boolean()
        if reader.failed:
            raise Error("SpotLightComponent: truncated blob")
        return Self(rad, rng, inn, out_d, dir, en)

    def write_json(self) -> String:
        return (
            "{\"radiance\": " + _vec3_json(self.radiance)
            + ", \"range\": " + _f32_s(self.range)
            + ", \"inner_deg\": " + _f32_s(self.inner_deg)
            + ", \"outer_deg\": " + _f32_s(self.outer_deg)
            + ", \"direction\": " + _vec3_json(self.direction)
            + ", \"enabled\": " + ("true" if self.enabled else "false")
            + "}"
        )

    @staticmethod
    def read_json(doc: JsonDocument, node: Int) raises -> Self:
        var rad = _read_vec3_json(doc, doc.object_get(node, "radiance"), Vec3(8.0, 6.0, 4.0))
        var rng = Float32(doc.number(doc.object_get(node, "range"), 18.0))
        var inn = Float32(doc.number(doc.object_get(node, "inner_deg"), 18.0))
        var out_d = Float32(doc.number(doc.object_get(node, "outer_deg"), 35.0))
        var dir = _read_vec3_json(doc, doc.object_get(node, "direction"), Vec3(0.0, 0.0, -1.0))
        var en = doc.boolean(doc.object_get(node, "enabled"), True)
        return Self(rad, rng, inn, out_d, dir, en)


struct GaussianSplatComponent(SerializableComponent, ImplicitlyCopyable):
    """3D Gaussian Splatting cloud attachment extracted into `RenderWorld.splat_clouds_3d`."""
    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.render.GaussianSplatComponent")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    comptime SCHEMA_NAME: StaticString = "GaussianSplatComponent"
    comptime SCHEMA_FOURCC: UInt32 = fourcc("R3GS")
    comptime SCHEMA_VERSION: Int = 1

    var cloud_id: Int
    var max_sh_degree: Int
    var visible: Bool

    def __init__(out self, cloud_id: Int = -1, max_sh_degree: Int = 3, visible: Bool = True):
        self.cloud_id = cloud_id
        self.max_sh_degree = max(0, min(3, max_sh_degree))
        self.visible = visible

    def write_bin(self, mut out: BlobWriter):
        out.integer(self.cloud_id)
        out.integer(self.max_sh_degree)
        out.boolean(self.visible)

    @staticmethod
    def read_bin(mut reader: BlobReader, version: Int) raises -> Self:
        _ = version
        var cid = reader.integer()
        var deg = reader.integer()
        var vis = reader.boolean()
        if reader.failed:
            raise Error("GaussianSplatComponent: truncated blob")
        return Self(cid, deg, vis)

    def write_json(self) -> String:
        return (
            "{\"cloud_id\": " + String(self.cloud_id)
            + ", \"max_sh_degree\": " + String(self.max_sh_degree)
            + ", \"visible\": " + ("true" if self.visible else "false")
            + "}"
        )

    @staticmethod
    def read_json(doc: JsonDocument, node: Int) raises -> Self:
        var cid = doc.integer(doc.object_get(node, "cloud_id"), -1)
        var deg = doc.integer(doc.object_get(node, "max_sh_degree"), 3)
        var vis = doc.boolean(doc.object_get(node, "visible"), True)
        return Self(cid, deg, vis)


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------

def register_render_components(mut world: World):
    """Idempotently registers all 8 render components + custom binary hooks on `world`."""
    _register_non_trivial_render[MeshRendererComponent](world)
    _ = world.register_component[CameraComponent]()
    _ = world.register_component[PointLightComponent]()
    _register_non_trivial_render[MaterialOverrideComponent](world)
    _ = world.register_component[VatCrowdComponent]()
    _ = world.register_component[EnvironmentComponent]()
    _ = world.register_component[SpotLightComponent]()
    _ = world.register_component[GaussianSplatComponent]()


def register_render_codecs(mut reg: ComponentRegistry):
    """Registers all 8 render `SerializableComponent` codecs on `ComponentRegistry`."""
    reg.register[MeshRendererComponent]()
    reg.register[CameraComponent]()
    reg.register[PointLightComponent]()
    reg.register[MaterialOverrideComponent]()
    reg.register[VatCrowdComponent]()
    reg.register[EnvironmentComponent]()
    reg.register[SpotLightComponent]()
    reg.register[GaussianSplatComponent]()


# ---------------------------------------------------------------------------
# Systems
# ---------------------------------------------------------------------------

def _interpolated_gt_direct(world: World, entity: Entity, curr: GlobalTransform, alpha: Float32) -> GlobalTransform:
    if alpha < Float32(0.9999):
        var prev_opt = world.get_ptr[PrevGlobalTransform](entity)
        if prev_opt:
            return interpolate_global_transform(prev_opt.value()[unsafe_offset=0].value, curr, alpha)
    return curr.copy()


def _interpolated_gt(world: World, entity: Entity, alpha: Float32) -> GlobalTransform:
    var gt_opt = world.get_ptr[GlobalTransform](entity)
    if not gt_opt:
        return GlobalTransform()
    return _interpolated_gt_direct(world, entity, gt_opt.value()[unsafe_offset=0], alpha)


def _ov_equals(a: MaterialOverrideComponent, b: MaterialOverrideComponent) -> Bool:
    return (
        a.material_id == b.material_id
        and a.base_color.x == b.base_color.x
        and a.base_color.y == b.base_color.y
        and a.base_color.z == b.base_color.z
        and a.roughness == b.roughness
        and a.metallic == b.metallic
        and a.emissive.x == b.emissive.x
        and a.emissive.y == b.emissive.y
        and a.emissive.z == b.emissive.z
        and a.enabled == b.enabled
        and a.opacity == b.opacity
        and a.alpha_cutoff == b.alpha_cutoff
        and a.clearcoat == b.clearcoat
        and a.clearcoat_roughness == b.clearcoat_roughness
        and a.sheen == b.sheen
        and a.subsurface == b.subsurface
        and a.material_ref == b.material_ref
    )


def _material_asset_sig(renderer: ScalableRenderer, base_mat_id: Int) -> UInt64:
    if base_mat_id < 0 or base_mat_id >= len(renderer.materials):
        return 0
    ref m = renderer.materials[base_mat_id]
    var w = BlobWriter()
    w.integer(Int(m.albedo_slot))
    w.integer(Int(m.normal_slot))
    w.integer(Int(m.orm_slot))
    w.integer(Int(m.emissive_slot))
    w.integer(Int(m.detail_normal_slot))
    w.u32(m.domain)
    w.u32(m.flags)
    w.vec3(m.base_color)
    w.f32(m.roughness)
    w.f32(m.metallic)
    w.vec3(m.emissive)
    w.f32(m.opacity)
    w.f32(m.alpha_cutoff)
    w.f32(m.clearcoat)
    w.f32(m.clearcoat_roughness)
    w.vec3(m.sheen_color)
    w.f32(m.subsurface_amount)
    var h = fnv64(w.data)
    return h if h != 0 else UInt64(1)


def build_overridden_material(
    renderer: ScalableRenderer, base_mat_id: Int, ov: MaterialOverrideComponent
) -> MaterialAsset:
    var mat = (
        renderer.materials[base_mat_id].copy()
        if (base_mat_id >= 0 and base_mat_id < len(renderer.materials))
        else MaterialAsset()
    )
    mat.base_color = Vec3(
        ov.base_color.x if isfinite(ov.base_color.x) else mat.base_color.x,
        ov.base_color.y if isfinite(ov.base_color.y) else mat.base_color.y,
        ov.base_color.z if isfinite(ov.base_color.z) else mat.base_color.z,
    )
    if isfinite(ov.roughness):
        mat.roughness = max(Float32(0.04), min(Float32(1.0), ov.roughness))
    if isfinite(ov.metallic):
        mat.metallic = max(Float32(0.0), min(Float32(1.0), ov.metallic))
    mat.emissive = Vec3(
        max(Float32(0.0), ov.emissive.x) if isfinite(ov.emissive.x) else mat.emissive.x,
        max(Float32(0.0), ov.emissive.y) if isfinite(ov.emissive.y) else mat.emissive.y,
        max(Float32(0.0), ov.emissive.z) if isfinite(ov.emissive.z) else mat.emissive.z,
    )
    if isfinite(ov.opacity):
        mat.opacity = max(Float32(0.0), min(Float32(1.0), ov.opacity))
    if isfinite(ov.alpha_cutoff):
        mat.alpha_cutoff = max(Float32(0.0), min(Float32(1.0), ov.alpha_cutoff))
    if isfinite(ov.clearcoat):
        mat.clearcoat = max(Float32(0.0), min(Float32(1.0), ov.clearcoat))
    if isfinite(ov.clearcoat_roughness):
        mat.clearcoat_roughness = max(Float32(0.04), min(Float32(1.0), ov.clearcoat_roughness))
    if isfinite(ov.sheen):
        var sh = max(Float32(0.0), min(Float32(1.0), ov.sheen))
        mat.sheen_color = Vec3(sh, sh, sh)
        if sh > Float32(0.01):
            mat.flags |= MAT_FLAG_SHEEN
        else:
            mat.flags &= ~MAT_FLAG_SHEEN
    if isfinite(ov.subsurface):
        var sss = max(Float32(0.0), min(Float32(1.0), ov.subsurface))
        mat.subsurface_amount = sss
        if sss > Float32(0.01):
            mat.flags |= MAT_FLAG_SUBSURFACE
            if mat.domain == MAT_DOMAIN_STANDARD_PBR:
                mat.domain = MAT_DOMAIN_SUBSURFACE_SKIN
        else:
            mat.flags &= ~MAT_FLAG_SUBSURFACE
    if mat.alpha_cutoff > Float32(0.01):
        mat.flags |= MAT_FLAG_ALPHA_MASKED
    else:
        mat.flags &= ~MAT_FLAG_ALPHA_MASKED
    if mat.clearcoat > Float32(0.01):
        mat.flags |= MAT_FLAG_CLEARCOAT
        if mat.domain == MAT_DOMAIN_STANDARD_PBR:
            mat.domain = MAT_DOMAIN_CLEARCOAT
    else:
        mat.flags &= ~MAT_FLAG_CLEARCOAT
    if mat.emissive.x + mat.emissive.y + mat.emissive.z > Float32(0.01):
        mat.flags |= MAT_FLAG_EMISSIVE_BLOOM
    else:
        mat.flags &= ~MAT_FLAG_EMISSIVE_BLOOM
    return mat^


def _skinned_primitives(model: NativeModel) -> List[Tuple[Int, Int, Int]]:
    var parts = List[Tuple[Int, Int, Int]]()
    for node_index in range(len(model.nodes)):
        ref node = model.nodes[node_index]
        if node.mesh < 0:
            continue
        var n = max(1, len(node.mesh_indices))
        for j in range(n):
            var mi = node.mesh_indices[j] if len(node.mesh_indices) > 0 else node.mesh
            if mi < 0 or mi >= len(model.meshes):
                continue
            ref mesh = model.meshes[mi]
            var verts = mesh.vertex_count()
            if verts == 0 or len(mesh.joints) < 4 * verts or len(mesh.weights) < 4 * verts:
                continue
            var skin = node.skin if node.skin >= 0 else mesh.skin
            if skin < 0 and len(model.skins) == 1:
                skin = 0
            if skin >= 0 and skin < len(model.skins) and len(model.skins[skin].joints) > 0:
                parts.append((mi, skin, node_index))
    return parts^


def _mat4_inverse(m: Mat4) -> Mat4:
    """Invert an affine 4x4 column-major transform matrix via 3x3 cofactor expansion."""
    var c0 = Vec3(m.at(0, 0), m.at(1, 0), m.at(2, 0))
    var c1 = Vec3(m.at(0, 1), m.at(1, 1), m.at(2, 1))
    var c2 = Vec3(m.at(0, 2), m.at(1, 2), m.at(2, 2))
    var t = Vec3(m.at(0, 3), m.at(1, 3), m.at(2, 3))
    var r0 = c1.cross(c2)
    var r1 = c2.cross(c0)
    var r2 = c0.cross(c1)
    var det = c0.dot(r0)
    if abs(det) < Float32(1.0e-12):
        return Mat4()
    var inv_det = Float32(1.0) / det
    var ir0 = r0 * inv_det
    var ir1 = r1 * inv_det
    var ir2 = r2 * inv_det
    var inv = Mat4()
    inv.set(0, 0, ir0.x); inv.set(0, 1, ir0.y); inv.set(0, 2, ir0.z); inv.set(0, 3, -ir0.dot(t))
    inv.set(1, 0, ir1.x); inv.set(1, 1, ir1.y); inv.set(1, 2, ir1.z); inv.set(1, 3, -ir1.dot(t))
    inv.set(2, 0, ir2.x); inv.set(2, 1, ir2.y); inv.set(2, 2, ir2.z); inv.set(2, 3, -ir2.dot(t))
    return inv^


def _decompose_joint_affine(joint: Mat4) -> Tuple[DualQuat, BoneSmear, Bool]:
    """Decomposes an affine joint matrix into `(DualQuat(R, t), BoneSmear(scale, shear), is_rigid)`
    via Gram-Schmidt QR so GPU `BoneSmear` skinning preserves non-uniform bone scale & shear."""
    if matrix_rigid(joint):
        return (DualQuat.from_mat4(joint), BoneSmear(), True)
    var c0 = Vec3(joint.at(0, 0), joint.at(1, 0), joint.at(2, 0))
    var c1 = Vec3(joint.at(0, 1), joint.at(1, 1), joint.at(2, 1))
    var c2 = Vec3(joint.at(0, 2), joint.at(1, 2), joint.at(2, 2))
    var sx = c0.length()
    var r0 = c0 * (Float32(1.0) / sx) if sx > Float32(1.0e-6) else Vec3(1.0, 0.0, 0.0)
    var sh_xy = r0.dot(c1)
    var u1 = c1 - r0 * sh_xy
    var sy = u1.length()
    var r1 = u1 * (Float32(1.0) / sy) if sy > Float32(1.0e-6) else Vec3(0.0, 1.0, 0.0)
    var sh_xz = r0.dot(c2)
    var u2 = c2 - r0 * sh_xz - r1 * r1.dot(c2)
    var sz = u2.length()
    var r2 = u2 * (Float32(1.0) / sz) if sz > Float32(1.0e-6) else r0.cross(r1).normalized()
    # Ensure proper right-handed rotation matrix R (det(R) = +1) for DualQuat.
    if r0.cross(r1).dot(r2) < Float32(0.0):
        r2 = -r2
    var r_mat = Mat4()
    r_mat.values[0] = r0.x; r_mat.values[1] = r0.y; r_mat.values[2] = r0.z; r_mat.values[3] = Float32(0.0)
    r_mat.values[4] = r1.x; r_mat.values[5] = r1.y; r_mat.values[6] = r1.z; r_mat.values[7] = Float32(0.0)
    r_mat.values[8] = r2.x; r_mat.values[9] = r2.y; r_mat.values[10] = r2.z; r_mat.values[11] = Float32(0.0)
    r_mat.values[12] = joint.at(0, 3)
    r_mat.values[13] = joint.at(1, 3)
    r_mat.values[14] = joint.at(2, 3)
    r_mat.values[15] = Float32(1.0)
    var dq = DualQuat.from_mat4(r_mat)
    var smear = BoneSmear(Vec3(sx, sy, sz), sh_xy, Vec3(0.0, 0.0, 0.0), sh_xz)
    return (dq, smear, False)


def _skin_palette_affine(
    skin: NativeSkin,
    matrices: List[Mat4],
    mesh_inverse: Optional[Mat4],
    mut out_dq: List[DualQuat],
    mut out_smears: List[BoneSmear],
) -> Bool:
    """Builds `(DualQuat, BoneSmear)` palettes applying glTF 2.0 `mesh_inverse * world[j] * IBM[j]`.
    Returns True if all joints are rigid."""
    out_dq.clear()
    out_smears.clear()
    var n_joints = len(skin.joints)
    out_dq.reserve(n_joints)
    out_smears.reserve(n_joints)
    var all_rigid = True
    for j in range(n_joints):
        var node = skin.joints[j]
        if node < 0 or node >= len(matrices):
            out_dq.append(DualQuat())
            out_smears.append(BoneSmear())
            continue
        var ibm = Mat4()
        if (j + 1) * 16 <= len(skin.inverse_bind):
            for k in range(16):
                ibm.values[k] = skin.inverse_bind[j * 16 + k]
        var joint = matrices[node].multiply(ibm)
        if mesh_inverse:
            joint = mesh_inverse.value().multiply(joint)
        var dec = _decompose_joint_affine(joint)
        out_dq.append(dec[0])
        out_smears.append(dec[1])
        all_rigid = all_rigid and dec[2]
    return all_rigid


def _skin_palette(
    skin: NativeSkin, matrices: List[Mat4], mesh_inverse: Optional[Mat4] = None,
) -> List[DualQuat]:
    var palette = List[DualQuat](capacity=len(skin.joints))
    var smears = List[BoneSmear](capacity=len(skin.joints))
    _ = _skin_palette_affine(skin, matrices, mesh_inverse, palette, smears)
    return palette^


def _skin_cpu_mesh_with_palette(
    mut renderer: ScalableRenderer,
    skin_entry: AaaSkinnedMeshEntry,
    bind_mesh: NativeMesh,
    skin: NativeSkin,
    matrices: List[Mat4],
    mesh_inverse: Optional[Mat4],
    method: Int,
    morph_weights: List[Float32],
    pool_opt: Optional[Pointer[JobPool, MutAnyOrigin]] = None,
):
    """Exact 8-influence + morph-tangent parallel CPU skinning path for Tier 0 (`#046`)."""
    var mid = skin_entry.mesh_entry.mesh_id
    if mid < 0 or mid >= len(renderer.cpu_meshes) or len(skin.joints) == 0:
        return
    var bind_opt = renderer.cpu_skin_bind_positions.get(mid)
    if not bind_opt:
        return
    ref bind_pos = bind_opt.value()
    ref m = renderer.cpu_meshes[mid]
    var vc = len(bind_pos) // 3
    if vc <= 0 or len(m.positions) < vc * 3:
        return
    if len(m.tangents) >= vc * 4:
        skin_mesh_to_buffers_exact(
            bind_mesh,
            skin,
            matrices,
            mesh_inverse,
            method,
            morph_weights,
            m.positions,
            m.normals,
            m.tangents,
            pool_opt=pool_opt,
        )
    else:
        var out_tan = List[Float32]()
        skin_mesh_to_buffers_exact(
            bind_mesh,
            skin,
            matrices,
            mesh_inverse,
            method,
            morph_weights,
            m.positions,
            m.normals,
            out_tan,
            pool_opt=pool_opt,
        )


def _pack_mesh_extra4_words(bind_mesh: NativeMesh) -> List[UInt32]:
    """Packs influences 4..7 (`joints_extra`, `weights_extra`) into 6 UInt32 words per vertex
    for Vulkan compute `Push[13]` (`extra4_base`): `[j4|(j5<<16), j6|(j7<<16), w4, w5, w6, w7]`."""
    var vc = bind_mesh.vertex_count()
    if not bind_mesh.has_extra_influences():
        return List[UInt32]()
    var out = List[UInt32](length=vc * 6, fill=UInt32(0))
    for v in range(vc):
        var j4 = UInt32(bind_mesh.joints_extra[v * 4 + 0]) & UInt32(0xFFFF)
        var j5 = UInt32(bind_mesh.joints_extra[v * 4 + 1]) & UInt32(0xFFFF)
        var j6 = UInt32(bind_mesh.joints_extra[v * 4 + 2]) & UInt32(0xFFFF)
        var j7 = UInt32(bind_mesh.joints_extra[v * 4 + 3]) & UInt32(0xFFFF)
        var w_tot = Float32(0.0)
        for k in range(4):
            if v * 4 + k < len(bind_mesh.weights):
                w_tot += max(Float32(0.0), bind_mesh.weights[v * 4 + k])
            w_tot += max(Float32(0.0), bind_mesh.weights_extra[v * 4 + k])
        var inv_w = (Float32(1.0) / w_tot) if w_tot > Float32(1.0e-6) else Float32(1.0)
        out[v * 6 + 0] = j4 | (j5 << UInt32(16))
        out[v * 6 + 1] = j6 | (j7 << UInt32(16))
        out[v * 6 + 2] = bitcast[DType.uint32](max(Float32(0.0), bind_mesh.weights_extra[v * 4 + 0]) * inv_w)
        out[v * 6 + 3] = bitcast[DType.uint32](max(Float32(0.0), bind_mesh.weights_extra[v * 4 + 1]) * inv_w)
        out[v * 6 + 4] = bitcast[DType.uint32](max(Float32(0.0), bind_mesh.weights_extra[v * 4 + 2]) * inv_w)
        out[v * 6 + 5] = bitcast[DType.uint32](max(Float32(0.0), bind_mesh.weights_extra[v * 4 + 3]) * inv_w)
    return out^


def _pack_mesh_wide_joints_u16(bind_mesh: NativeMesh) -> List[UInt32]:
    var vc = bind_mesh.vertex_count()
    var out = List[UInt32](length=vc * 2, fill=UInt32(0))
    for v in range(vc):
        var j0 = Int(bind_mesh.joints[v * 4 + 0]) if v * 4 + 0 < len(bind_mesh.joints) else 0
        var j1 = Int(bind_mesh.joints[v * 4 + 1]) if v * 4 + 1 < len(bind_mesh.joints) else 0
        var j2 = Int(bind_mesh.joints[v * 4 + 2]) if v * 4 + 2 < len(bind_mesh.joints) else 0
        var j3 = Int(bind_mesh.joints[v * 4 + 3]) if v * 4 + 3 < len(bind_mesh.joints) else 0
        var w0 = bind_mesh.weights[v * 4 + 0] if v * 4 + 0 < len(bind_mesh.weights) else Float32(1.0)
        var w1 = bind_mesh.weights[v * 4 + 1] if v * 4 + 1 < len(bind_mesh.weights) else Float32(0.0)
        var w2 = bind_mesh.weights[v * 4 + 2] if v * 4 + 2 < len(bind_mesh.weights) else Float32(0.0)
        var w3 = bind_mesh.weights[v * 4 + 3] if v * 4 + 3 < len(bind_mesh.weights) else Float32(0.0)
        var ns = normalize_and_sort_skin_weights_4_wide(j0, j1, j2, j3, w0, w1, w2, w3)
        var p = pack_skin_joints_u16(ns[0], ns[1], ns[2], ns[3])
        out[v * 2 + 0] = p[0]
        out[v * 2 + 1] = p[1]
    return out^


def _dispatch_gpu_skinning_mode(
    mut gpu: FlintAaaVulkanRenderer,
    skin_entry: AaaSkinnedMeshEntry,
    cur_bones: List[DualQuat],
    prev_bones: List[DualQuat],
    cur_morphs: List[Float32],
    prev_morphs: List[Float32],
    skin_mode: UInt32,
    cor_centers: List[Float32] = List[Float32](),
    wide_joints_u16: List[UInt32] = List[UInt32](),
    extra4_words: List[UInt32] = List[UInt32](),
):
    """Dispatches `pipe_dq_skinning` on Vulkan compute for `DQS`, `LBS`, or `SKIN_COR`
    (with optional Le-Hodgins CoR pivots, wide UInt16 joints >256, 8-influence extra4 weights,
    and pre-skinning morph targets — eliminating CPU skinning fallback!)."""
    if not gpu.active or skin_entry.vertex_count <= 0:
        return
    gpu._remove_pending_skin_update(skin_entry)

    var pal_off = max(0, skin_entry.bone_palette_offset)
    var max_avail = min(skin_entry.bone_count, max(0, gpu.skin_max_bones - (pal_off // 8)))
    var cur_base = gpu.skin_layout.cur_bones_base + pal_off
    var prev_base = gpu.skin_layout.prev_bones_base + pal_off
    var n_cur = min(max_avail, len(cur_bones))
    var cur_w = List[UInt32](length=n_cur * 8, fill=0)
    for b in range(n_cur):
        cur_bones[b].write_words(cur_w, b * 8)
    var n_prev = min(max_avail, len(prev_bones))
    var prev_w = List[UInt32](length=n_prev * 8, fill=0)
    for b in range(n_prev):
        prev_bones[b].write_words(prev_w, b * 8)

    var m_first = max(0, skin_entry.morph_weight_first_slot)
    var max_m = 0
    if skin_entry.morph_count > 0 and len(cur_morphs) > 0:
        max_m = min(skin_entry.morph_count, max(0, AAA_SKIN_MAX_MORPH_SLOTS - m_first))
    var cw_words = List[UInt32](length=max_m, fill=0)
    var pw_words = List[UInt32](length=max_m, fill=0)
    if max_m > 0:
        var has_pm = len(prev_morphs) > 0
        for mi in range(max_m):
            var cw = cur_morphs[mi] if mi < len(cur_morphs) else Float32(0.0)
            var pw = (prev_morphs[mi] if mi < len(prev_morphs) else Float32(0.0)) if has_pm else cw
            cw_words[mi] = bitcast[DType.uint32](cw)
            pw_words[mi] = bitcast[DType.uint32](pw)

    var has_cor = skin_mode == AAA_GPU_SKIN_MODE_COR and len(cor_centers) >= skin_entry.vertex_count * 3
    var cor_words = List[UInt32]()
    if has_cor:
        cor_words = List[UInt32](length=skin_entry.vertex_count * 3, fill=0)
        for ci in range(skin_entry.vertex_count * 3):
            cor_words[ci] = bitcast[DType.uint32](cor_centers[ci])

    var has_wide_j = len(wide_joints_u16) >= skin_entry.vertex_count * 2
    var has_extra4 = len(extra4_words) >= skin_entry.vertex_count * 6

    var n_clr = max(n_cur, n_prev)
    var cor_dst_words = gpu.skin_layout.cor_centers_base + skin_entry.skin_bind_first_slot * 3
    var wj_dst_words = gpu.skin_layout.wide_j03_base + skin_entry.skin_bind_first_slot * 2
    var ex_dst_words = gpu.skin_layout.extra4_base + skin_entry.skin_bind_first_slot * 6

    # Flint v14 (#005): Zero-stall staging_ring + pending_skin_updates path (no `_wait_all_in_flight()` / `submit(0)` / `wait`!)
    if len(cur_w) > 0:
        gpu.pending_skin_copies.append((cur_base, cur_w^))
    if len(prev_w) > 0:
        gpu.pending_skin_copies.append((prev_base, prev_w^))
    if max_m > 0:
        gpu.pending_skin_copies.append((gpu.skin_layout.cur_morph_weights_base + m_first, cw_words^))
        gpu.pending_skin_copies.append((gpu.skin_layout.prev_morph_weights_base + m_first, pw_words^))
    if has_cor and len(cor_words) > 0:
        gpu.pending_skin_copies.append((cor_dst_words, cor_words^))
    if has_wide_j:
        var wj_copy = List[UInt32](capacity=skin_entry.vertex_count * 2)
        for wi in range(skin_entry.vertex_count * 2):
            wj_copy.append(wide_joints_u16[wi])
        gpu.pending_skin_copies.append((wj_dst_words, wj_copy^))
    if has_extra4:
        var ex_copy = List[UInt32](capacity=skin_entry.vertex_count * 6)
        for ei in range(skin_entry.vertex_count * 6):
            ex_copy.append(extra4_words[ei])
        gpu.pending_skin_copies.append((ex_dst_words, ex_copy^))
    if n_clr > 0:
        gpu.pending_skin_copies.append((gpu.skin_layout.cur_smear_base + pal_off, List[UInt32](length=n_clr * 8, fill=0)))
        gpu.pending_skin_copies.append((gpu.skin_layout.prev_smear_base + pal_off, List[UInt32](length=n_clr * 8, fill=0)))

    gpu._enqueue_pending_skin_update_ex(
        skin_entry,
        skin_mode=Int(skin_mode),
        wide_joints_word_off=wj_dst_words if has_wide_j else 0,
        cor_word_off=cor_dst_words if has_cor else 0,
        extra4_word_off=ex_dst_words if has_extra4 else 0,
        cpu_upload_only=False,
    )


def _dispatch_gpu_lbs_skinning(
    mut gpu: FlintAaaVulkanRenderer,
    skin_entry: AaaSkinnedMeshEntry,
    cur_bones: List[DualQuat],
    prev_bones: List[DualQuat],
    cur_morphs: List[Float32],
    prev_morphs: List[Float32],
):
    """Dispatches `pipe_dq_skinning` on Vulkan with `Push[10] = AAA_GPU_SKIN_MODE_LBS` for rigid `SKIN_LBS` meshes."""
    _dispatch_gpu_skinning_mode(gpu, skin_entry, cur_bones, prev_bones, cur_morphs, prev_morphs, AAA_GPU_SKIN_MODE_LBS)


@fieldwise_init
struct _SkinVulkanExactChunkCtx(Copyable, Movable):
    var bind_mesh_addr: Int
    var cur_morphs_addr: Int
    var prev_morphs_addr: Int
    var vtx_words_addr: Int
    var prev_pos_words_addr: Int
    var cpu_pos_addr: Int
    var cpu_nrm_addr: Int
    var cpu_tan_addr: Int
    var cur_draw: SkinDraw
    var prev_draw: SkinDraw
    var vc: Int
    var first_v: Int
    var chunk_size: Int
    var has_prev: Bool
    var use_prev_m: Bool
    var has_extra: Bool
    var has_centers: Bool
    var has_cpu_mirror: Bool
    var has_cpu_nrm: Bool
    var has_cpu_tan: Bool
    var has_bind_tan4: Bool


def _skin_vulkan_exact_chunk_worker(ctx_addr: Int, chunk_idx: Int):
    """Parallel CPU skinning chunk worker for `_skin_and_upload_vulkan_exact` (#046).
    Deforms disjoint vertex ranges bit-identically into `vertex_words`, `prev_pos_words`, and CPU mirror."""
    ref ctx = Pointer[_SkinVulkanExactChunkCtx, ImmAnyOrigin](unsafe_from_address=ctx_addr)[unsafe_offset=0]
    var v_start = chunk_idx * ctx.chunk_size
    if v_start >= ctx.vc:
        return
    var v_end = min(ctx.vc, v_start + ctx.chunk_size)
    ref bind_mesh = Pointer[NativeMesh, ImmAnyOrigin](unsafe_from_address=ctx.bind_mesh_addr)[unsafe_offset=0]
    ref cur_morphs = Pointer[List[Float32], ImmAnyOrigin](unsafe_from_address=ctx.cur_morphs_addr)[unsafe_offset=0]
    ref prev_morphs_eff = Pointer[List[Float32], ImmAnyOrigin](
        unsafe_from_address=ctx.prev_morphs_addr if ctx.use_prev_m else ctx.cur_morphs_addr
    )[unsafe_offset=0]
    var vtx_words = Pointer[UInt32, MutAnyOrigin](unsafe_from_address=ctx.vtx_words_addr)
    var prev_pos_words = Pointer[UInt32, MutAnyOrigin](unsafe_from_address=ctx.prev_pos_words_addr)
    var cpu_pos = Pointer[Float32, MutAnyOrigin](unsafe_from_address=ctx.cpu_pos_addr)
    var cpu_nrm = Pointer[Float32, MutAnyOrigin](unsafe_from_address=ctx.cpu_nrm_addr)
    var cpu_tan = Pointer[Float32, MutAnyOrigin](unsafe_from_address=ctx.cpu_tan_addr)
    var j8_tmp = List[UInt16](length=SKIN_MAX_INFLUENCES, fill=UInt16(0))
    var w8_tmp = List[Float32](length=SKIN_MAX_INFLUENCES, fill=Float32(0.0))
    for vi in range(v_start, v_end):
        var cur_res = skin_mesh_vertex_exact(
            bind_mesh, vi, ctx.vc, ctx.cur_draw, cur_morphs, ctx.has_extra, ctx.has_centers, j8_tmp, w8_tmp
        )
        var out_p = cur_res[0]
        var out_n = cur_res[1]
        var out_t = cur_res[2]
        var out_pp = (
            skin_mesh_position_exact(
                bind_mesh,
                vi,
                ctx.vc,
                ctx.prev_draw,
                prev_morphs_eff,
                ctx.has_extra,
                ctx.has_centers,
                j8_tmp,
                w8_tmp,
            )
            if ctx.has_prev
            else out_p
        )
        var dst_w = (ctx.first_v + vi) * AAA_VERTEX_WORDS
        vtx_words[unsafe_offset=dst_w + 0] = bitcast[DType.uint32](out_p.x)
        vtx_words[unsafe_offset=dst_w + 1] = bitcast[DType.uint32](out_p.y)
        vtx_words[unsafe_offset=dst_w + 2] = bitcast[DType.uint32](out_p.z)
        vtx_words[unsafe_offset=dst_w + 3] = bitcast[DType.uint32](out_n.x)
        vtx_words[unsafe_offset=dst_w + 4] = bitcast[DType.uint32](out_n.y)
        vtx_words[unsafe_offset=dst_w + 5] = bitcast[DType.uint32](out_n.z)
        vtx_words[unsafe_offset=dst_w + 6] = bitcast[DType.uint32](out_t.x)
        vtx_words[unsafe_offset=dst_w + 7] = bitcast[DType.uint32](out_t.y)
        vtx_words[unsafe_offset=dst_w + 8] = bitcast[DType.uint32](out_t.z)

        prev_pos_words[unsafe_offset=vi * 3 + 0] = bitcast[DType.uint32](out_pp.x)
        prev_pos_words[unsafe_offset=vi * 3 + 1] = bitcast[DType.uint32](out_pp.y)
        prev_pos_words[unsafe_offset=vi * 3 + 2] = bitcast[DType.uint32](out_pp.z)

        if ctx.has_cpu_mirror:
            cpu_pos[unsafe_offset=vi * 3 + 0] = out_p.x
            cpu_pos[unsafe_offset=vi * 3 + 1] = out_p.y
            cpu_pos[unsafe_offset=vi * 3 + 2] = out_p.z
            if ctx.has_cpu_nrm:
                cpu_nrm[unsafe_offset=vi * 3 + 0] = out_n.x
                cpu_nrm[unsafe_offset=vi * 3 + 1] = out_n.y
                cpu_nrm[unsafe_offset=vi * 3 + 2] = out_n.z
            if ctx.has_cpu_tan:
                cpu_tan[unsafe_offset=vi * 4 + 0] = out_t.x
                cpu_tan[unsafe_offset=vi * 4 + 1] = out_t.y
                cpu_tan[unsafe_offset=vi * 4 + 2] = out_t.z
                cpu_tan[unsafe_offset=vi * 4 + 3] = (
                    bind_mesh.tangents[vi * 4 + 3] if ctx.has_bind_tan4 else Float32(1.0)
                )
    _ = len(j8_tmp) + len(w8_tmp)


def _skin_and_upload_vulkan_exact(
    mut renderer: ScalableRenderer,
    skin_entry: AaaSkinnedMeshEntry,
    bind_mesh: NativeMesh,
    skin: NativeSkin,
    cur_matrices: List[Mat4],
    cur_mesh_inv: Optional[Mat4],
    prev_matrices: List[Mat4],
    prev_mesh_inv: Optional[Mat4],
    has_prev: Bool,
    method: Int,
    cur_morphs: List[Float32],
    prev_morphs: List[Float32],
    pool_opt: Optional[Pointer[JobPool, MutAnyOrigin]] = None,
):
    """Evaluates exact `SKIN_COR`, non-rigid `SKIN_LBS`, or >256-joint (`UInt16`) skinning for current & previous
    frames (parallelized across `JobPool` when `vc >= SKIN_PARALLEL_MIN_VERTS`), uploads deformed `(pos, nrm, tan)`
    into `buf_vertices` and `prev_pos` into `buf_skinning`, and refits BLAS (#046)."""
    ref gpu = renderer.gpu_slot[0]
    var mid = skin_entry.mesh_entry.mesh_id
    var vc = skin_entry.vertex_count
    if not gpu.active or vc <= 0 or mid < 0 or not gpu.geom.is_mesh_live(mid) or len(skin.joints) == 0:
        return
    if len(bind_mesh.positions) < vc * 3:
        return

    gpu._remove_pending_skin_update(skin_entry)

    var cur_palette = List[Float32](length=len(skin.joints) * PALETTE_FLOATS, fill=Float32(0.0))
    var cur_draw = SkinDraw()
    cur_draw.palette = Int(cur_palette.unsafe_ptr())
    cur_draw.joint_count = len(skin.joints)
    var cur_rigid = fill_palette(cur_draw.palette, skin, cur_matrices, cur_mesh_inv)
    var has_centers = len(bind_mesh.centers) == vc * 3
    cur_draw.method = effective_method(method, cur_rigid, has_centers)

    var prev_palette = List[Float32]()
    var prev_draw = SkinDraw()
    if has_prev:
        prev_palette = List[Float32](length=len(skin.joints) * PALETTE_FLOATS, fill=Float32(0.0))
        prev_draw.palette = Int(prev_palette.unsafe_ptr())
        prev_draw.joint_count = len(skin.joints)
        var prev_rigid = fill_palette(prev_draw.palette, skin, prev_matrices, prev_mesh_inv)
        prev_draw.method = effective_method(method, prev_rigid, has_centers)

    var use_prev_m = len(prev_morphs) > 0
    var has_extra = bind_mesh.has_extra_influences()
    var first_v = skin_entry.mesh_entry.first_vertex
    var prev_pos_words = List[UInt32](length=vc * 3, fill=0)
    var has_cpu_mirror = mid < len(renderer.cpu_meshes) and len(renderer.cpu_meshes[mid].positions) >= vc * 3
    var has_cpu_nrm = has_cpu_mirror and len(renderer.cpu_meshes[mid].normals) >= vc * 3
    var has_cpu_tan = has_cpu_mirror and len(renderer.cpu_meshes[mid].tangents) >= vc * 4
    var has_bind_tan4 = len(bind_mesh.tangents) >= vc * 4

    var use_parallel = False
    if vc >= SKIN_PARALLEL_MIN_VERTS and pool_opt:
        if pool_opt.value()[].ready():
            use_parallel = True

    if use_parallel:
        var chunk_size = max(SKIN_PARALLEL_CHUNK_VERTS, (vc + 63) // 64)
        var n_chunks = (vc + chunk_size - 1) // chunk_size
        var ctx = _SkinVulkanExactChunkCtx(
            Int(Pointer(to=bind_mesh)),
            Int(Pointer(to=cur_morphs)),
            Int(Pointer(to=prev_morphs)),
            Int(gpu.geom.vertex_words.unsafe_ptr()),
            Int(prev_pos_words.unsafe_ptr()),
            Int(renderer.cpu_meshes[mid].positions.unsafe_ptr()) if has_cpu_mirror else 0,
            Int(renderer.cpu_meshes[mid].normals.unsafe_ptr()) if has_cpu_nrm else 0,
            Int(renderer.cpu_meshes[mid].tangents.unsafe_ptr()) if has_cpu_tan else 0,
            cur_draw,
            prev_draw,
            vc,
            first_v,
            chunk_size,
            has_prev,
            use_prev_m,
            has_extra,
            has_centers,
            has_cpu_mirror,
            has_cpu_nrm,
            has_cpu_tan,
            has_bind_tan4,
        )
        run_parallel_ctx(pool_opt.value()[], n_chunks, ctx, _skin_vulkan_exact_chunk_worker)
        _ = (
            len(cur_palette)
            + len(prev_palette)
            + len(cur_morphs)
            + len(prev_morphs)
            + len(prev_pos_words)
            + len(gpu.geom.vertex_words)
            + bind_mesh.vertex_count()
        )
    else:
        var j8_tmp = List[UInt16](length=SKIN_MAX_INFLUENCES, fill=UInt16(0))
        var w8_tmp = List[Float32](length=SKIN_MAX_INFLUENCES, fill=Float32(0.0))
        for vi in range(vc):
            var cur_res = skin_mesh_vertex_exact(
                bind_mesh, vi, vc, cur_draw, cur_morphs, has_extra, has_centers, j8_tmp, w8_tmp
            )
            var out_p = cur_res[0]
            var out_n = cur_res[1]
            var out_t = cur_res[2]
            var out_pp = (
                skin_mesh_position_exact(
                    bind_mesh,
                    vi,
                    vc,
                    prev_draw,
                    prev_morphs if use_prev_m else cur_morphs,
                    has_extra,
                    has_centers,
                    j8_tmp,
                    w8_tmp,
                )
                if has_prev
                else out_p
            )

            var dst_w = (first_v + vi) * AAA_VERTEX_WORDS
            gpu.geom.vertex_words[dst_w + 0] = bitcast[DType.uint32](out_p.x)
            gpu.geom.vertex_words[dst_w + 1] = bitcast[DType.uint32](out_p.y)
            gpu.geom.vertex_words[dst_w + 2] = bitcast[DType.uint32](out_p.z)
            gpu.geom.vertex_words[dst_w + 3] = bitcast[DType.uint32](out_n.x)
            gpu.geom.vertex_words[dst_w + 4] = bitcast[DType.uint32](out_n.y)
            gpu.geom.vertex_words[dst_w + 5] = bitcast[DType.uint32](out_n.z)
            gpu.geom.vertex_words[dst_w + 6] = bitcast[DType.uint32](out_t.x)
            gpu.geom.vertex_words[dst_w + 7] = bitcast[DType.uint32](out_t.y)
            gpu.geom.vertex_words[dst_w + 8] = bitcast[DType.uint32](out_t.z)

            prev_pos_words[vi * 3 + 0] = bitcast[DType.uint32](out_pp.x)
            prev_pos_words[vi * 3 + 1] = bitcast[DType.uint32](out_pp.y)
            prev_pos_words[vi * 3 + 2] = bitcast[DType.uint32](out_pp.z)

            if has_cpu_mirror:
                renderer.cpu_meshes[mid].positions[vi * 3 + 0] = out_p.x
                renderer.cpu_meshes[mid].positions[vi * 3 + 1] = out_p.y
                renderer.cpu_meshes[mid].positions[vi * 3 + 2] = out_p.z
                if has_cpu_nrm:
                    renderer.cpu_meshes[mid].normals[vi * 3 + 0] = out_n.x
                    renderer.cpu_meshes[mid].normals[vi * 3 + 1] = out_n.y
                    renderer.cpu_meshes[mid].normals[vi * 3 + 2] = out_n.z
                if has_cpu_tan:
                    renderer.cpu_meshes[mid].tangents[vi * 4 + 0] = out_t.x
                    renderer.cpu_meshes[mid].tangents[vi * 4 + 1] = out_t.y
                    renderer.cpu_meshes[mid].tangents[vi * 4 + 2] = out_t.z
                    renderer.cpu_meshes[mid].tangents[vi * 4 + 3] = (
                        bind_mesh.tangents[vi * 4 + 3] if has_bind_tan4 else Float32(1.0)
                    )
        _ = len(cur_palette) + len(prev_palette) + len(j8_tmp) + len(w8_tmp)

    # Flint v14 (#005): Zero-stall staging_ring upload + batched frame-graph BLAS refit (zero `_wait_all_in_flight()`!)
    var vb_start = first_v * AAA_VERTEX_BYTES
    var vtx_words = List[UInt32](capacity=vc * AAA_VERTEX_WORDS)
    var v_base_w = first_v * AAA_VERTEX_WORDS
    for wi in range(vc * AAA_VERTEX_WORDS):
        vtx_words.append(gpu.geom.vertex_words[v_base_w + wi])
    gpu.pending_vertex_copies.append((vb_start, vtx_words^))
    gpu.pending_skin_copies.append((gpu.skin_layout.prev_pos_base + skin_entry.skin_bind_first_slot * 3, prev_pos_words^))
    gpu._enqueue_pending_skin_update_ex(skin_entry, cpu_upload_only=True)


def _sync_skin_parts(
    parts: List[SkinnedPrimitive],
    model: NativeModel,
    skel: SkeletonInstance,
    key: UInt64,
    mut state: RenderPluginStateResource,
    mut renderer: ScalableRenderer,
    pool_opt: Optional[Pointer[JobPool, MutAnyOrigin]] = None,
):
    var preview = state.preview_bone_palettes.get(key)
    var has_prev_mats = len(skel.prev_world_matrices) == len(skel.world_matrices)
    var cur_dq = List[DualQuat]()
    var cur_smears = List[BoneSmear]()
    var prev_dq = List[DualQuat]()
    var prev_smears = List[BoneSmear]()

    for part in parts:
        var skin_id = part.skin
        if skin_id < 0 or skin_id >= len(model.skins):
            continue
        if part.mesh_idx < 0 or part.mesh_idx >= len(model.meshes):
            continue
        ref bind_mesh = model.meshes[part.mesh_idx]
        var morphs_opt = skel.pose.morphs.get(part.node)
        var prev_morphs_opt = skel.prev_morphs.get(part.node)
        var has_cur_morphs = Bool(morphs_opt)
        var has_prev_morphs = Bool(prev_morphs_opt)
        var cur_morphs = morphs_opt.value().copy() if has_cur_morphs else List[Float32]()
        var prev_morphs = (
            prev_morphs_opt.value().copy()
            if (has_cur_morphs and has_prev_morphs and skel.has_prev)
            else List[Float32]()
        )

        if skin_id == 0 and preview:
            var cur = preview.value().copy()
            var previous = state.preview_prev_bone_palettes.get(key)
            var prev = previous.value().copy() if previous else cur.copy()
            if renderer.uses_vulkan() and model.skin_method == SKIN_LBS and len(cur) <= AAA_SKIN_MAX_PACKED_U8_JOINTS:
                _dispatch_gpu_lbs_skinning(renderer.gpu_slot[0], part.entry, cur, prev, cur_morphs, prev_morphs)
            elif len(cur_morphs) > 0:
                if len(prev_morphs) > 0:
                    renderer.update_skinned_mesh_bones(part.entry, cur, prev, True, cur_morphs, prev_morphs)
                else:
                    renderer.update_skinned_mesh_bones(part.entry, cur, prev, True, cur_morphs)
            else:
                renderer.update_skinned_mesh_bones(part.entry, cur, prev, defer_to_frame=True)
            state.skinned_sync_count += 1
            continue

        ref skin = model.skins[skin_id]
        # glTF 2.0 §3.7.3.2: jointMatrix(j) = inverse(globalTransformOfMeshNode) * globalTransform(j) * IBM(j)
        var mesh_inv: Optional[Mat4] = None
        if part.node >= 0 and part.node < len(skel.world_matrices):
            mesh_inv = _mat4_inverse(skel.world_matrices[part.node])
        var prev_mesh_inv: Optional[Mat4] = None
        if has_prev_mats and part.node >= 0 and part.node < len(skel.prev_world_matrices):
            prev_mesh_inv = _mat4_inverse(skel.prev_world_matrices[part.node])

        var cur_rigid = _skin_palette_affine(skin, skel.world_matrices, mesh_inv, cur_dq, cur_smears)
        var prev_rigid = cur_rigid
        if has_prev_mats:
            prev_rigid = _skin_palette_affine(skin, skel.prev_world_matrices, prev_mesh_inv, prev_dq, prev_smears)
        else:
            prev_dq = cur_dq.copy()
            prev_smears = cur_smears.copy()

        var all_rigid = cur_rigid and prev_rigid
        var needs_wide_joints = len(skin.joints) > AAA_SKIN_MAX_PACKED_U8_JOINTS
        var has_extra4 = bind_mesh.has_extra_influences()
        var has_gpu_cor = model.skin_method == SKIN_COR and all_rigid and len(bind_mesh.centers) >= bind_mesh.vertex_count() * 3
        if renderer.uses_vulkan():
            if has_gpu_cor:
                var wide_j = _pack_mesh_wide_joints_u16(bind_mesh) if needs_wide_joints else List[UInt32]()
                var ex4 = _pack_mesh_extra4_words(bind_mesh) if has_extra4 else List[UInt32]()
                _dispatch_gpu_skinning_mode(
                    renderer.gpu_slot[0],
                    part.entry,
                    cur_dq,
                    prev_dq,
                    cur_morphs,
                    prev_morphs,
                    AAA_GPU_SKIN_MODE_COR,
                    bind_mesh.centers,
                    wide_j,
                    ex4,
                )
            elif (needs_wide_joints or has_extra4) and all_rigid:
                var wide_j = _pack_mesh_wide_joints_u16(bind_mesh) if needs_wide_joints else List[UInt32]()
                var ex4 = _pack_mesh_extra4_words(bind_mesh) if has_extra4 else List[UInt32]()
                var gpu_mode = AAA_GPU_SKIN_MODE_LBS if model.skin_method == SKIN_LBS else AAA_GPU_SKIN_MODE_DQS
                _dispatch_gpu_skinning_mode(
                    renderer.gpu_slot[0],
                    part.entry,
                    cur_dq,
                    prev_dq,
                    cur_morphs,
                    prev_morphs,
                    gpu_mode,
                    List[Float32](),
                    wide_j,
                    ex4,
                )
            elif (model.skin_method == SKIN_COR and not has_gpu_cor) or (model.skin_method == SKIN_LBS and not all_rigid) or needs_wide_joints:
                var exact_method = model.skin_method if model.skin_method >= 0 else SKIN_DQS
                _skin_and_upload_vulkan_exact(
                    renderer,
                    part.entry,
                    bind_mesh,
                    skin,
                    skel.world_matrices,
                    mesh_inv,
                    skel.prev_world_matrices,
                    prev_mesh_inv,
                    has_prev_mats,
                    exact_method,
                    cur_morphs,
                    prev_morphs,
                    pool_opt=pool_opt,
                )
            elif model.skin_method == SKIN_LBS:
                _dispatch_gpu_lbs_skinning(
                    renderer.gpu_slot[0], part.entry, cur_dq, prev_dq, cur_morphs, prev_morphs
                )
            else:
                if len(cur_morphs) > 0:
                    renderer.gpu_slot[0].update_skinned_mesh_morphs(part.entry, cur_morphs, prev_morphs)
                if all_rigid:
                    _ = renderer.gpu_slot[0].update_skinned_mesh_bones(
                        part.entry, cur_dq, prev_dq, invalidate_vsm=False, defer_to_frame=True
                    )
                else:
                    # Non-uniform bone scale / shear path: upload BoneSmear affine frames + J^-T normals!
                    _ = renderer.gpu_slot[0].update_skinned_mesh_smear(
                        part.entry, cur_dq, prev_dq, cur_smears, prev_smears, invalidate_vsm=False, defer_to_frame=True
                    )
        elif (
            (not cur_rigid)
            or model.skin_method == SKIN_LBS
            or model.skin_method == SKIN_DQS
            or model.skin_method == SKIN_COR
        ):
            _skin_cpu_mesh_with_palette(
                renderer,
                part.entry,
                bind_mesh,
                skin,
                skel.world_matrices,
                mesh_inv,
                model.skin_method,
                cur_morphs,
                pool_opt=pool_opt,
            )
        else:
            if len(cur_morphs) > 0:
                if len(prev_morphs) > 0:
                    renderer.update_skinned_mesh_bones(part.entry, cur_dq, prev_dq, True, cur_morphs, prev_morphs)
                else:
                    renderer.update_skinned_mesh_bones(part.entry, cur_dq, prev_dq, True, cur_morphs)
            else:
                renderer.update_skinned_mesh_bones(part.entry, cur_dq, prev_dq, defer_to_frame=True)
        state.skinned_sync_count += 1


def _fits_skin_parts(renderer: ScalableRenderer, model: NativeModel, sources: List[Tuple[Int, Int, Int]]) -> Bool:
    if not renderer.uses_vulkan():
        return True
    var arena = renderer.gpu_slot[0].skin_arena.copy()
    for source in sources:
        ref mesh = model.meshes[source[0]]
        var vertices = mesh.vertex_count()
        if arena.alloc_vertices(vertices)[1] != vertices:
            return False
        if arena.alloc_bone_palette(len(model.skins[source[1]].joints)) < 0:
            return False
        if mesh.morph_count > 0 and arena.alloc_morph_targets(mesh.morph_count, vertices)[2] != mesh.morph_count:
            return False
    return True


def release_scene_skin(mut state: RenderPluginStateResource, mut renderer: ScalableRenderer, key: UInt64):
    var parts = state.skinned_parts.pop(key, List[SkinnedPrimitive]())
    for part in parts:
        renderer.remove_skinned_mesh(part.entry)
        if part.owns_material and part.entry.mesh_entry.material_id >= 0:
            state.free_skin_materials.append(part.entry.mesh_entry.material_id)
    _ = state.skinned_entries.pop(key, AaaSkinnedMeshEntry())
    _ = state.skinned_model_ids.pop(key, UInt64(0))
    _ = state.skinned_invalidated.pop(key, False)


def _extract_one_skinned_mesh(
    se: Entity,
    sk_ptr: Pointer[SkeletonComponent, MutAnyOrigin],
    mut world: World,
    anim_cache: AnimAssetCache,
    mut renderer: ScalableRenderer,
    mut state: RenderPluginStateResource,
    pool_opt: Optional[Pointer[JobPool, MutAnyOrigin]] = None,
):
    ref sk = sk_ptr[unsafe_offset=0]
    var skey = se.to_bits()
    var m_idx = anim_cache.find_model(sk.model_id)
    if sk.model_id == 0 or m_idx < 0:
        return
    ref model = anim_cache.models[m_idx]
    if len(model.skins) == 0 or len(model.meshes) == 0:
        return
    var invalid = state.skinned_invalidated.get(skey)
    var needs_reload = Bool(invalid) and invalid.value()
    var old_id = state.skinned_model_ids.get(skey)
    var mc = world.get_ptr_mut[MeshRendererComponent](se)
    if (
        not old_id
        or old_id.value() != sk.model_id
        or needs_reload
        or skey not in state.skinned_parts
    ):
        release_scene_skin(state, renderer, skey)
        var parts = List[SkinnedPrimitive]()
        var sources = _skinned_primitives(model)
        if not _fits_skin_parts(renderer, model, sources):
            if mc:
                mc.value()[].mesh_id = -1
            return
        for source in sources:
            var mi = source[0]
            var skin = source[1]
            var mat = -1
            if mc and (
                len(parts) == 0
                or not mc.value()[].material_ref.is_empty()
                or mc.value()[].mesh_ref.is_empty()
            ):
                mat = mc.value()[].material_id
            var owns_material = mat < 0
            if owns_material:
                var material = renderer.build_native_mesh_material(model.meshes[mi], model)
                if len(state.free_skin_materials) > 0:
                    mat = state.free_skin_materials.pop()
                    renderer.update_material_asset_deferred(mat, material)
                else:
                    mat = renderer.register_material(material)
            var entry = renderer.add_skinned_mesh(model.meshes[mi], mat, len(model.skins[skin].joints))
            if entry.mesh_entry.mesh_id >= 0:
                parts.append(SkinnedPrimitive(source[2], skin, owns_material, entry^, mi))
        if len(parts) > 0:
            state.skinned_entries[skey] = parts[0].entry.copy()
        state.skinned_parts[skey] = parts^
        state.skinned_model_ids[skey] = sk.model_id
        state.skinned_invalidated[skey] = False
    var bound_parts = state.skinned_parts.get(skey)
    if not bound_parts:
        return
    ref parts = bound_parts.value()
    if len(parts) == 0:
        if mc:
            mc.value()[].mesh_id = -1
        return
    if mc:
        mc.value()[].mesh_id = parts[0].entry.mesh_entry.mesh_id
    var preview_skel = state.preview_skeletons.get(skey)
    if preview_skel:
        _sync_skin_parts(parts, model, preview_skel.value(), skey, state, renderer, pool_opt=pool_opt)
    elif len(sk.skeleton.world_matrices) == 0 and sk.skeleton.node_count > 0:
        var tmp = sk.skeleton.copy()
        tmp.ensure_topology(model)
        tmp.update_matrices(model)
        tmp.snapshot_prev_matrices()
        _sync_skin_parts(parts, model, tmp, skey, state, renderer, pool_opt=pool_opt)
    else:
        _sync_skin_parts(parts, model, sk.skeleton, skey, state, renderer, pool_opt=pool_opt)


def _extract_one_scene_mesh(
    e: Entity,
    mc_ptr: Pointer[MeshRendererComponent, MutAnyOrigin],
    gt_ptr: Pointer[GlobalTransform, MutAnyOrigin],
    world: World,
    mut render_world: RenderWorld,
    mut renderer: ScalableRenderer,
    mut state: RenderPluginStateResource,
    frame_tag: UInt64,
    alpha: Float32,
):
    ref mc = mc_ptr[unsafe_offset=0]
    if not mc.visible or mc.mesh_id < 0:
        return
    var key = e.to_bits()
    var eff_mat = mc.material_id
    var override_all_parts = not mc.material_ref.is_empty() or mc.mesh_ref.is_empty()
    var studio_mat_opt = state.studio_override_mat_ids.get(key)
    if studio_mat_opt:
        override_all_parts = True
        eff_mat = studio_mat_opt.value()
    else:
        var ov_opt = world.get_ptr[MaterialOverrideComponent](e)
        if ov_opt and ov_opt.value()[unsafe_offset=0].enabled:
            override_all_parts = True
            ref ov = ov_opt.value()[unsafe_offset=0]
            var base_mat_id = ov.material_id if ov.material_id >= 0 else mc.material_id
            if base_mat_id < 0 and mc.mesh_id >= 0 and mc.mesh_id < len(renderer.cpu_mesh_materials):
                base_mat_id = renderer.cpu_mesh_materials[mc.mesh_id]
            var base_mat_sig = _material_asset_sig(renderer, base_mat_id)
            var cached_opt = state.override_slots.get(key)
            if (
                cached_opt
                and cached_opt.value().slot_id >= 0
                and cached_opt.value().slot_id < len(renderer.materials)
            ):
                var entry = cached_opt.value().copy()
                entry.last_seen_frame = frame_tag
                if (
                    entry.base_mat_id != base_mat_id
                    or entry.last_base_mat_sig != base_mat_sig
                    or not _ov_equals(entry.last_ov, ov)
                ):
                    var mat = build_overridden_material(renderer, base_mat_id, ov)
                    renderer.update_material_asset_deferred(entry.slot_id, mat)
                    entry.base_mat_id = base_mat_id
                    entry.last_base_mat_sig = base_mat_sig
                    entry.last_ov = ov.copy()
                eff_mat = entry.slot_id
                state.override_slots[key] = entry^
            else:
                var mat = build_overridden_material(renderer, base_mat_id, ov)
                var slot_id = -1
                while len(state.free_override_slots) > 0:
                    var cand = state.free_override_slots.pop()
                    if cand >= 0 and cand < len(renderer.materials):
                        slot_id = cand
                        renderer.update_material_asset_deferred(slot_id, mat)
                        break
                if slot_id < 0:
                    slot_id = renderer.register_material(mat)
                if slot_id >= 0:
                    state.override_slots[key] = _OverrideSlotCacheEntry(
                        slot_id, base_mat_id, base_mat_sig, ov.copy(), frame_tag
                    )
                    eff_mat = slot_id

    var gt = _interpolated_gt_direct(world, e, gt_ptr[unsafe_offset=0], alpha)
    var prev_wm_opt = state.preview_world_transforms.get(key)
    var world_mat = prev_wm_opt.value().copy() if prev_wm_opt else gt.matrix.copy()
    var sm_opt = state.entity_smear_scales.get(key)
    if sm_opt:
        var sm = sm_opt.value()
        var sm_mat = Mat4()
        sm_mat.set(0, 0, sm.x)
        sm_mat.set(1, 1, sm.y)
        sm_mat.set(2, 2, sm.z)
        world_mat = world_mat.multiply(sm_mat)
    if key in state.instance_batches:
        try:
            state.instance_batches[key].extract(render_world, key, world_mat, mc.mesh_id, eff_mat, mc.cast_shadows)
        except:
            pass
        return
    state.extractor.extract_entity(
        render_world,
        key,
        mc.mesh_id,
        world_mat,
        eff_mat,
        mc.cast_shadows,
        instance_param=mc.instance_param,
        instance_tint_rgb=mc.instance_tint_rgb,
    )

    # Sibling primitives share the entity transform, including its previous
    # matrix. Recording that transform again would erase its motion vector.
    var extra = state.skinned_parts.get(key)
    if extra and len(extra.value()) > 1 and extra.value()[0].entry.mesh_entry.mesh_id == mc.mesh_id:
        var first = len(render_world.instances) - 1
        for pi in range(1, len(extra.value())):
            ref entry = extra.value()[pi].entry.mesh_entry
            var packet = render_world.instances[first].copy()
            packet.mesh_id = entry.mesh_id
            if not override_all_parts:
                packet.material_id = entry.material_id
            render_world.instances.append(packet^)


def extract_scene_meshes(
    mut world: World,
    mut resources: Resources,
    mut render_world: RenderWorld,
    mut renderer: ScalableRenderer,
    mut state: RenderPluginStateResource,
    alpha: Float32,
    pool_opt: Optional[Pointer[JobPool, MutAnyOrigin]] = None,
):
    """Extract visible meshes and synchronize their material and skeleton state for this frame."""
    if renderer.uses_vulkan():
        var generation = renderer.gpu_slot[0].device_generation()
        if generation != state.skin_device_generation:
            for key in state.skinned_parts.keys():
                state.skinned_invalidated[key] = True
            state.skin_device_generation = generation
    var stale_skins = List[UInt64]()
    for key in state.skinned_parts.keys():
        var entity = Entity.from_bits(key)
        var sk = world.get_ptr[SkeletonComponent](entity)
        if not sk or sk.value()[].model_id == 0:
            stale_skins.append(key)
    for key in stale_skins:
        var entity = Entity.from_bits(key)
        var mc = world.get_ptr_mut[MeshRendererComponent](entity)
        var previous = state.skinned_entries.get(key)
        if mc and previous and mc.value()[].mesh_id == previous.value().mesh_entry.mesh_id:
            mc.value()[].mesh_id = -1
        release_scene_skin(state, renderer, key)
    # 1.5 Sync Skinned Meshes (SkeletonComponent -> per-entity DualQuat bone palette, zero-alloc QueryCache)
    var sk_tid = world.find_component_by_hash(SkeletonComponent.COMPONENT_ID)
    if sk_tid >= 0:
        var anim_cache_opt = resources.get_ptr[AnimAssetCache]()
        if anim_cache_opt:
            var sk_req = Array[Int, MAX_CHUNK_QUERY_COLS](fill=-1)
            sk_req[0] = sk_tid
            var sk_qs = QueryState()
            var sk_idx = world.query_cache.checkout_into(sk_qs, sk_req, 1, ComponentBitSet())
            _ = world._build_query_chunk_views(sk_qs, ComponentBitSet(), 0)
            for si in range(len(sk_qs._chunk_scratch)):
                ref view = sk_qs._chunk_scratch[si]
                var n = view.len()
                var ents_p = Pointer[Entity, ImmAnyOrigin](unsafe_from_address=view.entities_ptr)
                var sk_is_sparse = view.is_sparse_col(0)
                var sk_base = view.col_ptrs[0]
                var sk_stride = view.col_strides[0]
                for r in range(n):
                    var se = ents_p[unsafe_offset=r]
                    var sk_ptr = (
                        view.cell_ptr[SkeletonComponent](0, r)
                        if sk_is_sparse
                        else Pointer[SkeletonComponent, MutAnyOrigin](unsafe_from_address=sk_base + r * sk_stride)
                    )
                    _extract_one_skinned_mesh(
                        se,
                        sk_ptr,
                        world,
                        anim_cache_opt.value()[unsafe_offset=0],
                        renderer,
                        state,
                        pool_opt=pool_opt,
                    )
            world.query_cache.checkin(sk_idx, sk_qs^)

    # 2. Extract MeshRendererComponents (+ isolated per-entity MaterialOverrideComponent slots, zero-alloc QueryCache)
    var frame_tag = state.rendered_frames + 1
    var mc_tid = world.find_component_by_hash(MeshRendererComponent.COMPONENT_ID)
    var gt_tid = world.find_component_by_hash(GlobalTransform.COMPONENT_ID)
    if mc_tid >= 0 and gt_tid >= 0:
        var m_req = Array[Int, MAX_CHUNK_QUERY_COLS](fill=-1)
        m_req[0] = mc_tid
        m_req[1] = gt_tid
        var m_qs = QueryState()
        var m_idx = world.query_cache.checkout_into(m_qs, m_req, 2, ComponentBitSet())
        _ = world._build_query_chunk_views(m_qs, ComponentBitSet(), 0)
        for si in range(len(m_qs._chunk_scratch)):
            ref view = m_qs._chunk_scratch[si]
            var n = view.len()
            var ents_p = Pointer[Entity, ImmAnyOrigin](unsafe_from_address=view.entities_ptr)
            var mc_is_sparse = view.is_sparse_col(0)
            var gt_is_sparse = view.is_sparse_col(1)
            var mc_base = view.col_ptrs[0]
            var mc_stride = view.col_strides[0]
            var gt_base = view.col_ptrs[1]
            var gt_stride = view.col_strides[1]
            for r in range(n):
                var e = ents_p[unsafe_offset=r]
                var mc_ptr = (
                    view.cell_ptr[MeshRendererComponent](0, r)
                    if mc_is_sparse
                    else Pointer[MeshRendererComponent, MutAnyOrigin](unsafe_from_address=mc_base + r * mc_stride)
                )
                var gt_ptr = (
                    view.cell_ptr[GlobalTransform](1, r)
                    if gt_is_sparse
                    else Pointer[GlobalTransform, MutAnyOrigin](unsafe_from_address=gt_base + r * gt_stride)
                )
                _extract_one_scene_mesh(
                    e,
                    mc_ptr,
                    gt_ptr,
                    world,
                    render_world,
                    renderer,
                    state,
                    frame_tag,
                    alpha,
                )
        world.query_cache.checkin(m_idx, m_qs^)

    var stale_ov_keys = List[UInt64]()
    for item in state.override_slots.items():
        if item.value.last_seen_frame != frame_tag:
            stale_ov_keys.append(item.key)
    for ki in range(len(stale_ov_keys)):
        var popped = state.override_slots.pop(
            stale_ov_keys[ki], _OverrideSlotCacheEntry(-1, -1, 0, MaterialOverrideComponent(), 0)
        )
        if popped.slot_id >= 0:
            state.free_override_slots.append(popped.slot_id)

def _sys_render_extract_and_draw(
    world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    ref world = world_ptr[unsafe_offset=0]
    ref resources = res_ptr[unsafe_offset=0]
    var rw_opt = resources.get_ptr_mut[RenderWorld]()
    var rend_opt = resources.get_ptr_mut[ScalableRenderer]()
    var st_opt = resources.get_ptr_mut[RenderPluginStateResource]()
    if not rw_opt or not rend_opt or not st_opt:
        return

    ref render_world = rw_opt.value()[unsafe_offset=0]
    ref renderer = rend_opt.value()[unsafe_offset=0]
    ref state = st_opt.value()[unsafe_offset=0]

    var frame_idx = UInt64(0)
    var frame_dt = Float32(1.0 / 60.0)
    var ft_opt = resources.get_ptr[FrameTime]()
    if ft_opt:
        frame_idx = ft_opt.value()[unsafe_offset=0].frame_index
        frame_dt = ft_opt.value()[unsafe_offset=0].delta_seconds

    var alpha = Float32(1.0)
    var fix_opt = resources.get_ptr[FixedTime]()
    if fix_opt:
        alpha = fix_opt.value()[unsafe_offset=0].overstep_alpha

    state.extractor.begin_extraction(render_world, frame_idx, frame_dt)
    if state.terrain_clipmap.active:
        render_world.terrain_clipmap = state.terrain_clipmap.copy()

    # 1. Extract active CameraComponent (unless Edit-mode camera override is active; zero-alloc `for_each2`)
    var sys_world_addr = Int(world_ptr)
    if state.editor_camera_override:
        if state.has_editor_camera:
            render_world.camera = state.editor_camera
    else:
        var cam_found = False

        def _visit_cam(
            e: Entity,
            cam_ptr: Pointer[CameraComponent, MutAnyOrigin],
            gt_ptr: Pointer[GlobalTransform, MutAnyOrigin],
        ) {ref}:
            if cam_found:
                return
            ref cam = cam_ptr[unsafe_offset=0]
            if not cam.active:
                return
            ref w_ref = Pointer[World, MutAnyOrigin](unsafe_from_address=sys_world_addr)[unsafe_offset=0]
            var gt = _interpolated_gt_direct(w_ref, e, gt_ptr[unsafe_offset=0], alpha)
            var eye = gt.translation
            var off = cam.look_target_offset
            if off.length_squared() <= Float32(1.0e-8):
                off = Vec3(0.0, 0.0, -1.0)
            var target = eye + gt.rotation.rotate(off)
            var up = gt.rotation.rotate(Vec3(0.0, 1.0, 0.0)).normalized()
            render_world.camera = RenderCameraPacket(
                eye, target, up, cam.fov_y_deg, cam.near_z, cam.far_z, cam.exposure
            )
            cam_found = True

        _ = world.for_each2[CameraComponent, GlobalTransform](_visit_cam, read_only=True)

    var pool_opt: Optional[Pointer[JobPool, MutAnyOrigin]] = (
        Optional[Pointer[JobPool, MutAnyOrigin]](_pool_ptr) if Int(_pool_ptr) != 0 else None
    )
    extract_scene_meshes(world, resources, render_world, renderer, state, alpha, pool_opt=pool_opt)

    # 3. Extract VatCrowdComponents (zero-alloc `for_each2`)
    def _visit_vat(
        e: Entity,
        vc_ptr: Pointer[VatCrowdComponent, MutAnyOrigin],
        gt_ptr: Pointer[GlobalTransform, MutAnyOrigin],
    ) {ref}:
        ref vc = vc_ptr[unsafe_offset=0]
        if not vc.visible:
            return
        ref w_ref = Pointer[World, MutAnyOrigin](unsafe_from_address=sys_world_addr)[unsafe_offset=0]
        var gt = _interpolated_gt_direct(w_ref, e, gt_ptr[unsafe_offset=0], alpha)
        state.extractor.extract_vat_crowd_entity(
            render_world,
            e.to_bits(),
            vc.clip_id,
            vc.phase_sec,
            vc.prev_phase_sec,
            gt.matrix.copy(),
            vc.material_id,
        )

    _ = world.for_each2[VatCrowdComponent, GlobalTransform](_visit_vat, read_only=True)

    # 3b. Extract GaussianSplatComponents (zero-alloc `for_each2`)
    def _visit_gs(
        e: Entity,
        gs_ptr: Pointer[GaussianSplatComponent, MutAnyOrigin],
        gt_ptr: Pointer[GlobalTransform, MutAnyOrigin],
    ) {ref}:
        ref gs = gs_ptr[unsafe_offset=0]
        if not gs.visible or gs.cloud_id < 0:
            return
        ref w_ref = Pointer[World, MutAnyOrigin](unsafe_from_address=sys_world_addr)[unsafe_offset=0]
        var gt = _interpolated_gt_direct(w_ref, e, gt_ptr[unsafe_offset=0], alpha)
        render_world.splat_clouds_3d.append(
            GaussianSplatPacket(e.to_bits(), gs.cloud_id, gt.matrix.copy(), gs.max_sh_degree)
        )

    _ = world.for_each2[GaussianSplatComponent, GlobalTransform](_visit_gs, read_only=True)

    # 4. Extract PointLightComponents, SpotLightComponents & EnvironmentComponent (zero-alloc `for_each1/2`)
    var env_found = False

    def _visit_env(_e: Entity, ec_ptr: Pointer[EnvironmentComponent, MutAnyOrigin]) {ref}:
        if env_found:
            return
        ref ec = ec_ptr[unsafe_offset=0]
        if not ec.enabled:
            return
        if ec.sun_dir.length_squared() > Float32(1.0e-8):
            render_world.sun_dir = ec.sun_dir.normalized()
        render_world.sun_radiance = Vec3(
            max(Float32(0.0), ec.sun_radiance.x) if isfinite(ec.sun_radiance.x) else render_world.sun_radiance.x,
            max(Float32(0.0), ec.sun_radiance.y) if isfinite(ec.sun_radiance.y) else render_world.sun_radiance.y,
            max(Float32(0.0), ec.sun_radiance.z) if isfinite(ec.sun_radiance.z) else render_world.sun_radiance.z,
        )
        if isfinite(ec.ibl_intensity):
            render_world.ibl_intensity = max(Float32(0.0), ec.ibl_intensity)
        if isfinite(ec.exposure):
            render_world.camera.exposure = max(Float32(0.01), ec.exposure)
        env_found = True

    _ = world.for_each1[EnvironmentComponent](_visit_env, read_only=True)

    def _visit_point_light(
        e: Entity,
        lc_ptr: Pointer[PointLightComponent, MutAnyOrigin],
        gt_ptr: Pointer[GlobalTransform, MutAnyOrigin],
    ) {ref}:
        ref lc = lc_ptr[unsafe_offset=0]
        if not lc.enabled:
            return
        ref w_ref = Pointer[World, MutAnyOrigin](unsafe_from_address=sys_world_addr)[unsafe_offset=0]
        var gt = _interpolated_gt_direct(w_ref, e, gt_ptr[unsafe_offset=0], alpha)
        render_world.cluster_lights.append(
            AaaClusterLight.point(gt.translation, lc.radiance, lc.radius)
        )

    _ = world.for_each2[PointLightComponent, GlobalTransform](_visit_point_light, read_only=True)

    def _visit_spot_light(
        e: Entity,
        sc_ptr: Pointer[SpotLightComponent, MutAnyOrigin],
        gt_ptr: Pointer[GlobalTransform, MutAnyOrigin],
    ) {ref}:
        ref sc = sc_ptr[unsafe_offset=0]
        if not sc.enabled:
            return
        ref w_ref = Pointer[World, MutAnyOrigin](unsafe_from_address=sys_world_addr)[unsafe_offset=0]
        var gt = _interpolated_gt_direct(w_ref, e, gt_ptr[unsafe_offset=0], alpha)
        var local_dir = (
            sc.direction if sc.direction.length_squared() > Float32(1.0e-8) else Vec3(0.0, 0.0, -1.0)
        )
        var world_dir = gt.rotation.rotate(local_dir).normalized()
        render_world.cluster_lights.append(
            AaaClusterLight.spot(
                gt.translation,
                world_dir,
                sc.radiance,
                sc.range,
                sc.inner_deg,
                sc.outer_deg,
            )
        )

    _ = world.for_each2[SpotLightComponent, GlobalTransform](_visit_spot_light, read_only=True)

    for li in range(len(state.extra_lights)):
        render_world.cluster_lights.append(state.extra_lights[li].copy())
    for li in range(len(state.stage_lights)):
        render_world.cluster_lights.append(state.stage_lights[li].copy())
    for pi in range(len(state.extra_particle_emitters)):
        render_world.particle_emitters.append(state.extra_particle_emitters[pi].copy())
    for di in range(len(state.extra_decals)):
        render_world.decals.append(state.extra_decals[di].copy())
    for ri in range(len(state.extra_ribbon_strips)):
        render_world.ribbon_strips.append(state.extra_ribbon_strips[ri].copy())
    for mi in range(len(state.extra_mesh_particles)):
        render_world.mesh_particles.append(state.extra_mesh_particles[mi].copy())
    for si in range(len(state.extra_sub_emitter_ring.items)):
        render_world.sub_emitter_ring.push(state.extra_sub_emitter_ring.items[si])
    render_world.vfx_post_fx = state.extra_vfx_post_fx

    state.extractor.end_extraction()
    var srv_opt = resources.get_ptr_mut[AssetServer]()
    if srv_opt:
        _ = flush_asset_vram_mip_releases_for_renderer(srv_opt.value()[unsafe_offset=0], renderer)
    state.last_render_ok = renderer.render_world(render_world, state.ui_draw_list)
    state.rendered_frames += 1
    state.ui_draw_list.clear()
    state.extra_lights.clear()
    state.extra_particle_emitters.clear()
    state.extra_decals.clear()
    state.extra_ribbon_strips.clear()
    state.extra_mesh_particles.clear()
    state.extra_sub_emitter_ring = GpuSubEmitterRing()
    state.extra_vfx_post_fx = VfxPostFxParams()
    state.studio_override_mat_ids.clear()
    state.entity_smear_scales.clear()
    state.preview_skeletons.clear()
    state.preview_bone_palettes.clear()
    state.preview_prev_bone_palettes.clear()
    state.preview_world_transforms.clear()
    render_world.overlay_lines.clear()


def flush_asset_vram_mip_releases_for_renderer(
    mut srv: AssetServer,
    mut renderer: ScalableRenderer,
) -> Int:
    """Flushes any queued `AssetServer` VRAM mip releases into `renderer`'s active GPU slot."""
    if len(renderer.gpu_slot) > 0 and renderer.gpu_slot[0].active:
        if srv.renderer_ptr == 0 or srv.renderer_generation != renderer.gpu_slot[0].device_generation():
            srv.attach_renderer_residency_bridge(renderer.gpu_slot[0])
    if srv.pending_vram_mip_release_count() > 0:
        return srv.flush_pending_vram_mip_releases_to_renderer()
    return 0


def flush_asset_vram_mip_releases(mut resources: Resources) -> Int:
    """RenderPlugin entrypoint flushing `AssetServer.pending_vram_mip_releases` into `ScalableRenderer`."""
    var srv_opt = resources.get_ptr_mut[AssetServer]()
    var rend_opt = resources.get_ptr_mut[ScalableRenderer]()
    if not srv_opt or not rend_opt:
        return 0
    return flush_asset_vram_mip_releases_for_renderer(
        srv_opt.value()[unsafe_offset=0],
        rend_opt.value()[unsafe_offset=0],
    )


def _sys_render_shutdown(
    _world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    ref resources = res_ptr[unsafe_offset=0]
    var rend_opt = resources.get_ptr_mut[ScalableRenderer]()
    if rend_opt:
        rend_opt.value()[unsafe_offset=0].shutdown()


def _has_render_system(app: EngineApp, stage: Int, name: StaticString) -> Bool:
    ref sys = app.schedule.stages[stage].systems
    for i in range(len(sys)):
        if sys[i].name == name:
            return True
    return False


struct RenderPlugin(EnginePlugin, Copyable, ImplicitlyCopyable, Movable):
    """Registers `RenderWorld`, `ScalableRenderer`, render ECS schemas, and `STAGE_LAST` drawing."""
    var tier: UInt32
    var width: Int
    var height: Int
    var tsr_scale: Float32

    def __init__(
        out self,
        tier: UInt32 = RENDER_TIER_2_AAA_VISBUFFER_RT,
        width: Int = 640,
        height: Int = 360,
        tsr_scale: Float32 = 1.0,
    ):
        self.tier = tier
        self.width = width
        self.height = height
        self.tsr_scale = tsr_scale

    def build(self, mut app: EngineApp):
        register_render_components(app.world)
        if not app.resources.has[RenderWorld]():
            app.insert_resource[RenderWorld](RenderWorld())
        if not app.resources.has[ScalableRenderer]():
            app.insert_resource[ScalableRenderer](
                ScalableRenderer(
                    tier=self.tier,
                    width=self.width,
                    height=self.height,
                    tsr_scale=self.tsr_scale,
                )
            )
        if not app.resources.has[RenderPluginStateResource]():
            app.insert_resource[RenderPluginStateResource](RenderPluginStateResource())
        # v12 (#044): Auto-register live physics shallow-water & wind-mirror sync hook with RenderPlugin.
        RenderPhysicsSyncPlugin().build(app)

        var b_gt = app.world.bit_for[GlobalTransform]()
        var b_prev = app.world.bit_for[PrevGlobalTransform]()
        var b_mesh = app.world.bit_for[MeshRendererComponent]()
        var b_cam = app.world.bit_for[CameraComponent]()
        var b_lgt = app.world.bit_for[PointLightComponent]()
        var b_spot = app.world.bit_for[SpotLightComponent]()
        var b_env = app.world.bit_for[EnvironmentComponent]()
        var b_mat = app.world.bit_for[MaterialOverrideComponent]()
        var b_vat = app.world.bit_for[VatCrowdComponent]()
        var b_3dgs = app.world.bit_for[GaussianSplatComponent]()
        var all_reads = (
            b_gt.union(b_prev).union(b_mesh).union(b_cam)
            .union(b_lgt).union(b_spot).union(b_env).union(b_mat).union(b_vat).union(b_3dgs)
        )

        if not _has_render_system(app, STAGE_LAST, "flint.render.extract_and_draw"):
            _ = app.add_system(
                STAGE_LAST,
                "flint.render.extract_and_draw",
                _sys_render_extract_and_draw,
                reads=all_reads,
                exclusive=True,
            )
        if not _has_render_system(app, STAGE_SHUTDOWN, "flint.render.shutdown"):
            var render_shutdown = app.add_system(
                STAGE_SHUTDOWN,
                "flint.render.shutdown",
                _sys_render_shutdown,
                exclusive=True,
            )
            # WSI needs a live wl_surface while it releases the swapchain and device.
            # Exclusive systems run in registration order unless ordered explicitly.
            ref stage = app.schedule.stages[STAGE_SHUTDOWN]
            var last = len(stage.systems)-1
            for i in range(last):
                if stage.systems[i].name == "flint.app.window_shutdown":
                    var system = stage.systems[last].copy()
                    for k in range(last, i, -1):
                        stage.systems[k] = stage.systems[k-1].copy()
                    stage.systems[i] = system^
                    stage.systems[i+1].explicit_after.append(render_shutdown)
                    stage.dirty = True
                    break
