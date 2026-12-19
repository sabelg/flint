"""Flint Studio ECS Components, Compat View Sync, Inspector Write-Back, Pre-Render Sync & Raycast
(`flint.studio.studio_ecs_sync`).

Extracted out of `studio_app.mojo` (`#100`, `#101`) to cleanly separate Studio ECS data models,
view synchronization, world-state hashing, GPU material/overlay sync, scene raycasting,
procedural Studio meshes, and spatial semantic health auditing from `FlintStudioState`.
"""
from std.collections import Dict, List, Optional
from std.math import abs, acos, asin, cos, isfinite, isinf, isnan, max, min, sin, sqrt, tan
from std.memory import bitcast
from flint.ai.behavior_tree import BehaviorTreeComponent
from flint.anim.flanim_ecs import SteppedAnimClock, compute_volume_preserving_smear_scale
from flint.anim.plugin import AnimAssetCache, AnimatorComponent, BoneSocketComponent, RigComponent, SkeletonComponent
from flint.anim.pose import sample_pose
from flint.anim.procedural import Placement
from flint.anim.sync import wrap_time
from flint.app.engine_app import Resource, Resources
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
from flint.assets.asset_plugin import SceneAssetResolver
from flint.assets.asset_ref import AssetRef, normalize_asset_rel_path
from flint.assets.flmat import (
    FlmatAsset,
    MAT_SHADING_NPR_CEL,
    MAT_SHADING_PBR,
    MAT_SHADING_STYLIZED_VFX,
    load_flmat_bytes,
    load_flmat_file,
)
from flint.assets.flpk_v3 import UntypedHandle
from flint.assets.glb_writer import encode_native_glb, write_native_glb
from flint.assets.json import JsonDocument, parse_json
from flint.assets.json_write import json_quote
from flint.assets.mesh_builder import MeshBuilder
from flint.assets.model import NativeMesh, NativeModel
from flint.assets.server import AssetServer
from flint.audio.plugin import AudioEmitterComponent
from flint.camera.plugin import VirtualCameraComponent
from flint.core.detmath import PI, det_atan2
from flint.core.jobs import JobPool
from flint.core.math import Quat, Vec3
from flint.core.serial import BlobReader, BlobWriter, fnv64, fourcc
from flint.core.transform import Mat4, trs
from flint.ecs.world import Entity, ParallelCommands, STORAGE_TABLE, World, comp_hash64
from flint.nav.plugin import NavPluginStateResource
from flint.physics.bvh import Bvh8MeshCollider
from flint.physics.filter import CollisionFilter
from flint.physics.plugin import ColliderComponent, PhysicsSyncStateResource, RigidBodyComponent
from flint.physics.world import (
    BODY_MOTION_DYNAMIC,
    BODY_MOTION_KINEMATIC,
    BODY_MOTION_STATIC,
    BODY_SHAPE_BOX,
    BODY_SHAPE_CAPSULE,
    BODY_SHAPE_CONVEX_HULL,
    BODY_SHAPE_SPHERE,
    PhysicsWorld,
)
from flint.platform.os import file_size, make_dirs, parent_directory
from flint.procedural.arch_kit import build_colonnade_arcade_bay, build_street_bollard_and_grate
from flint.procedural.foliage import build_botanical_oak, build_botanical_pine
from flint.procedural.subd import SubdCage, subdivide_to_mesh
from flint.render.aaa_clustered_lights import AaaClusterLight
from flint.render.aaa_npr_cel import AaaCelParams
from flint.render.aaa_npr_vfx import AaaImpactFrameParams, AaaShockwaveRing, AaaStylizedVfxParams
from flint.render.aaa_skinning_rt import DualQuat
from flint.render.font import SdfFont
from flint.render.material_graph import (
    MAT_DOMAIN_CLEARCOAT,
    MAT_DOMAIN_STANDARD_PBR,
    MAT_FLAG_CLEARCOAT,
    MaterialAsset,
)
from flint.render.aaa_ibl import SkyDomeParams, bake_bc6h_ibl_cubemap_and_sh9
from flint.render.aaa_sky_atmosphere import BrunetonAtmosphereParams
from flint.render.stage_material import STAGE_MAT_GLASS, StageMaterial
from flint.render.plugin import (
    CameraComponent,
    EnvironmentComponent,
    MaterialOverrideComponent,
    MeshRendererComponent,
    PointLightComponent,
    RenderPluginStateResource,
    SpotLightComponent,
    build_overridden_material,
)
from flint.render.render_world import RenderWorld, ScalableRenderer
from flint.scene.scene import ComponentRegistry, PrefabInstanceComponent, Scene, UnknownComponentsComponent
from flint.scene.transform_hierarchy import (
    GlobalTransform,
    LocalTransform,
    Parent,
    PrevGlobalTransform,
    SerializableComponent,
    clear_parent,
    set_parent,
)
from flint.studio.gizmo import snap_scalar
from flint.studio.model_source import StudioModelSource
from flint.studio.studio_scene_io import StudioArtEnvState, _write_filter_canon

comptime COLLIDER_NONE: Int = 0
comptime COLLIDER_SPHERE: Int = 1
comptime COLLIDER_BOX: Int = 2
comptime COLLIDER_CAPSULE: Int = 3
comptime COLLIDER_STATIC_MESH: Int = 4

# `spawn_card_entity` kinds (Scene menu, Quick Spawn palette, spawn cards).

comptime SHADING_PBR: Int = 0
comptime SHADING_NPR_CEL: Int = 1
comptime SHADING_STYLIZED_VFX: Int = 2


comptime FIELD_BOOL: Int = 1
comptime FIELD_INT: Int = 2
comptime FIELD_F32: Int = 3
comptime FIELD_STRING: Int = 4
comptime FIELD_VEC3: Int = 5
comptime FIELD_QUAT: Int = 6
comptime FIELD_COLOR_RGB: Int = 7

comptime STUDIO_CHECKPOINT_FOURCC: UInt32 = fourcc("STDV")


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



def _ecs_ascii_lower(s: String) -> String:
    var b = s.as_bytes()
    var out = List[UInt8](capacity=len(b))
    for i in range(len(b)):
        var c = b[i]
        if c >= UInt8(65) and c <= UInt8(90):
            out.append(c + UInt8(32))
        else:
            out.append(c)
    return String(unsafe_from_utf8=out)


def _ecs_editor_id_of(world: World, entity_id: Int) -> UInt64:
    if entity_id < 0 or entity_id >= len(world.entities) or not world.entities[entity_id].alive:
        return UInt64(0)
    var e = Entity(UInt32(entity_id), world.entities[entity_id].generation)
    var ep = world.get_ptr[StudioEditorIdComponent](e)
    return ep.value()[unsafe_offset=0].editor_id if ep else UInt64(0)

struct InspectedField(Copyable, Movable):
    var name: String
    var kind: Int
    var b_val: Bool
    var i_val: Int
    var f_val: Float32
    var s_val: String
    var v3_val: Vec3
    var q_val: Quat

    def __init__(out self, name: String = "", kind: Int = FIELD_F32):
        self.name = name
        self.kind = kind
        self.b_val = False
        self.i_val = 0
        self.f_val = 0.0
        self.s_val = String()
        self.v3_val = Vec3()
        self.q_val = Quat()


struct FieldVisitor(Movable):
    """Bidirectional property visitor: collects fields for the Studio Inspector UI or mutates a named field."""
    var fields: List[InspectedField]
    var mutate_target: String
    var mutate_field: InspectedField
    var mutated: Bool

    def __init__(out self):
        self.fields = List[InspectedField]()
        self.mutate_target = String()
        self.mutate_field = InspectedField()
        self.mutated = False

    @staticmethod
    def for_patch(field_name: String, new_val: InspectedField) -> Self:
        var v = Self()
        v.mutate_target = field_name
        v.mutate_field = new_val.copy()
        return v^

    def visit_bool(mut self, name: String, mut value: Bool):
        if self.mutate_target.byte_length() > 0:
            if self.mutate_target == name and self.mutate_field.kind == FIELD_BOOL:
                value = self.mutate_field.b_val
                self.mutated = True
            return
        var f = InspectedField(name, FIELD_BOOL)
        f.b_val = value
        self.fields.append(f^)

    def visit_int(mut self, name: String, mut value: Int):
        if self.mutate_target.byte_length() > 0:
            if self.mutate_target == name and self.mutate_field.kind == FIELD_INT:
                value = self.mutate_field.i_val
                self.mutated = True
            return
        var f = InspectedField(name, FIELD_INT)
        f.i_val = value
        self.fields.append(f^)

    def visit_f32(mut self, name: String, mut value: Float32):
        if self.mutate_target.byte_length() > 0:
            if self.mutate_target == name and self.mutate_field.kind == FIELD_F32:
                value = self.mutate_field.f_val
                self.mutated = True
            return
        var f = InspectedField(name, FIELD_F32)
        f.f_val = value
        self.fields.append(f^)

    def visit_string(mut self, name: String, mut value: String):
        if self.mutate_target.byte_length() > 0:
            if self.mutate_target == name and self.mutate_field.kind == FIELD_STRING:
                value = self.mutate_field.s_val
                self.mutated = True
            return
        var f = InspectedField(name, FIELD_STRING)
        f.s_val = value
        self.fields.append(f^)

    def visit_vec3(mut self, name: String, mut value: Vec3, is_color: Bool = False):
        var k = FIELD_COLOR_RGB if is_color else FIELD_VEC3
        if self.mutate_target.byte_length() > 0:
            if self.mutate_target == name and (self.mutate_field.kind == FIELD_VEC3 or self.mutate_field.kind == FIELD_COLOR_RGB):
                value = self.mutate_field.v3_val
                self.mutated = True
            return
        var f = InspectedField(name, k)
        f.v3_val = value
        self.fields.append(f^)

    def visit_quat(mut self, name: String, mut value: Quat):
        if self.mutate_target.byte_length() > 0:
            if self.mutate_target == name and self.mutate_field.kind == FIELD_QUAT:
                value = self.mutate_field.q_val.normalized()
                self.mutated = True
            return
        var f = InspectedField(name, FIELD_QUAT)
        f.q_val = value
        self.fields.append(f^)


trait Inspectable:
    def inspect_fields(mut self, mut visitor: FieldVisitor):
        ...


# ============================================================================
# 2. Studio ECS Components (`SerializableComponent`) & Derived Compat View
# ============================================================================

struct StudioEntityMetaComponent(SerializableComponent):
    """Authoritative Studio editor metadata stored in `flint.ecs.World`."""
    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.studio.StudioEntityMetaComponent")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    comptime SCHEMA_NAME: StaticString = "StudioEntityMetaComponent"
    comptime SCHEMA_FOURCC: UInt32 = fourcc("SMET")
    # v2 adds `enabled`; v3 adds `visible` (the user's Visible switch, kept apart from `enabled`).
    comptime SCHEMA_VERSION: Int = 3

    var name: String
    var locked: Bool
    var enabled: Bool
    var visible: Bool
    var mesh_handle_packed: UInt64
    var material_handle_packed: UInt64
    var collider_kind: Int
    var collider_half_extents: Vec3
    var restitution: Float32
    var friction: Float32
    var bvh_slot: Int

    def __init__(
        out self,
        name: String = "Entity",
        locked: Bool = False,
        mesh_handle_packed: UInt64 = 0,
        material_handle_packed: UInt64 = 0,
        collider_kind: Int = COLLIDER_BOX,
        collider_half_extents: Vec3 = Vec3(0.5, 0.5, 0.5),
        restitution: Float32 = 0.32,
        friction: Float32 = 0.55,
        bvh_slot: Int = -1,
        enabled: Bool = True,
        visible: Bool = True,
    ):
        self.name = name
        self.locked = locked
        self.enabled = enabled
        self.visible = visible
        self.mesh_handle_packed = mesh_handle_packed
        self.material_handle_packed = material_handle_packed
        self.collider_kind = collider_kind
        self.collider_half_extents = collider_half_extents
        self.restitution = restitution
        self.friction = friction
        self.bvh_slot = bvh_slot

    def write_bin(self, mut out: BlobWriter):
        out.text(self.name)
        out.boolean(self.locked)
        out.u64(self.mesh_handle_packed)
        out.u64(self.material_handle_packed)
        out.integer(self.collider_kind)
        out.vec3(self.collider_half_extents)
        out.f32(self.restitution)
        out.f32(self.friction)
        out.integer(self.bvh_slot)
        out.boolean(self.enabled)
        out.boolean(self.visible)

    @staticmethod
    def read_bin(mut reader: BlobReader, version: Int) raises -> Self:
        var nm = reader.text()
        var lk = reader.boolean()
        var mh = reader.u64()
        var mat_h = reader.u64()
        var ck = reader.integer()
        var che = reader.vec3()
        var rest = reader.f32()
        var fric = reader.f32()
        var bvh = reader.integer()
        var en = reader.boolean() if version >= 2 else True
        # Pre-v3 files have no Visible flag: True, and `_sync_compat_view` takes an enabled
        # entity's Visible from its mesh renderer (which those files did store).
        var vis = reader.boolean() if version >= 3 else True
        if reader.failed:
            raise Error("Truncated StudioEntityMetaComponent")
        return Self(nm, lk, mh, mat_h, ck, che, rest, fric, bvh, en, vis)

    def write_json(self) -> String:
        return (
            "{\"name\": " + json_quote(self.name)
            + ", \"locked\": " + ("true" if self.locked else "false")
            + ", \"mesh_handle_packed\": " + String(self.mesh_handle_packed)
            + ", \"material_handle_packed\": " + String(self.material_handle_packed)
            + ", \"collider_kind\": " + String(self.collider_kind)
            + ", \"collider_half_extents\": " + _vec3_json(self.collider_half_extents)
            + ", \"restitution\": " + _f32_s(self.restitution)
            + ", \"friction\": " + _f32_s(self.friction)
            + ", \"bvh_slot\": " + String(self.bvh_slot)
            + ", \"enabled\": " + ("true" if self.enabled else "false")
            + ", \"visible\": " + ("true" if self.visible else "false")
            + "}"
        )

    @staticmethod
    def read_json(doc: JsonDocument, node: Int) raises -> Self:
        var nm = doc.text(doc.object_get(node, "name"), "Entity")
        var lk = doc.boolean(doc.object_get(node, "locked"), False)
        var mh = doc.u64(doc.object_get(node, "mesh_handle_packed"), 0)
        var mat_h = doc.u64(doc.object_get(node, "material_handle_packed"), 0)
        var ck = doc.integer(doc.object_get(node, "collider_kind"), COLLIDER_BOX)
        var che = _read_vec3_json(doc, doc.object_get(node, "collider_half_extents"), Vec3(0.5, 0.5, 0.5))
        var rest = Float32(doc.number(doc.object_get(node, "restitution"), 0.32))
        var fric = Float32(doc.number(doc.object_get(node, "friction"), 0.55))
        var bvh = doc.integer(doc.object_get(node, "bvh_slot"), -1)
        var en = doc.boolean(doc.object_get(node, "enabled"), True)
        var vis = doc.boolean(doc.object_get(node, "visible"), True)  # absent in pre-v3 scenes
        return Self(nm, lk, mh, mat_h, ck, che, rest, fric, bvh, en, vis)


struct StudioStyleComponent(SerializableComponent, ImplicitlyCopyable):
    """Authoritative Studio NPR Cel / Stylized VFX / Clearcoat / Stepped-Anim parameters in `World`."""
    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.studio.StudioStyleComponent")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    comptime SCHEMA_NAME: StaticString = "StudioStyleComponent"
    comptime SCHEMA_FOURCC: UInt32 = fourcc("SSTY")
    comptime SCHEMA_VERSION: Int = 1

    var shading_mode: Int
    var cel_shadow_tint: Vec3
    var cel_outline_width_px: Float32
    var cel_outline_color: Vec3
    var cel_rim_color: Vec3
    var cel_hair_halo: Float32
    var vfx_erosion: Float32
    var vfx_scroll_speed: Float32
    var vfx_core_color: Vec3
    var vfx_edge_color: Vec3
    var anim_step_hz: Float32
    var smear_stretch: Float32
    var clearcoat: Float32
    var clearcoat_roughness: Float32

    def __init__(out self):
        self.shading_mode = SHADING_PBR
        self.cel_shadow_tint = Vec3(0.55, 0.38, 0.44)
        self.cel_outline_width_px = Float32(2.0)
        self.cel_outline_color = Vec3(0.015, 0.012, 0.018)
        self.cel_rim_color = Vec3(0.45, 0.52, 0.68)
        self.cel_hair_halo = Float32(0.0)
        self.vfx_erosion = Float32(0.35)
        self.vfx_scroll_speed = Float32(3.2)
        self.vfx_core_color = Vec3(8.5, 6.2, 2.2)
        self.vfx_edge_color = Vec3(4.2, 0.30, 0.04)
        self.anim_step_hz = Float32(0.0)
        self.smear_stretch = Float32(1.0)
        self.clearcoat = Float32(0.0)
        self.clearcoat_roughness = Float32(0.05)

    def write_bin(self, mut out: BlobWriter):
        out.integer(self.shading_mode)
        out.vec3(self.cel_shadow_tint)
        out.f32(self.cel_outline_width_px)
        out.vec3(self.cel_outline_color)
        out.vec3(self.cel_rim_color)
        out.f32(self.cel_hair_halo)
        out.f32(self.vfx_erosion)
        out.f32(self.vfx_scroll_speed)
        out.vec3(self.vfx_core_color)
        out.vec3(self.vfx_edge_color)
        out.f32(self.anim_step_hz)
        out.f32(self.smear_stretch)
        out.f32(self.clearcoat)
        out.f32(self.clearcoat_roughness)

    @staticmethod
    def read_bin(mut reader: BlobReader, version: Int) raises -> Self:
        _ = version
        var s = Self()
        s.shading_mode = reader.integer()
        s.cel_shadow_tint = reader.vec3()
        s.cel_outline_width_px = reader.f32()
        s.cel_outline_color = reader.vec3()
        s.cel_rim_color = reader.vec3()
        s.cel_hair_halo = reader.f32()
        s.vfx_erosion = reader.f32()
        s.vfx_scroll_speed = reader.f32()
        s.vfx_core_color = reader.vec3()
        s.vfx_edge_color = reader.vec3()
        s.anim_step_hz = reader.f32()
        s.smear_stretch = reader.f32()
        s.clearcoat = reader.f32()
        s.clearcoat_roughness = reader.f32()
        if reader.failed:
            raise Error("Truncated StudioStyleComponent")
        return s^

    def write_json(self) -> String:
        return (
            "{\"shading_mode\": " + String(self.shading_mode)
            + ", \"cel_shadow_tint\": " + _vec3_json(self.cel_shadow_tint)
            + ", \"cel_outline_width_px\": " + _f32_s(self.cel_outline_width_px)
            + ", \"cel_outline_color\": " + _vec3_json(self.cel_outline_color)
            + ", \"cel_rim_color\": " + _vec3_json(self.cel_rim_color)
            + ", \"cel_hair_halo\": " + _f32_s(self.cel_hair_halo)
            + ", \"vfx_erosion\": " + _f32_s(self.vfx_erosion)
            + ", \"vfx_scroll_speed\": " + _f32_s(self.vfx_scroll_speed)
            + ", \"vfx_core_color\": " + _vec3_json(self.vfx_core_color)
            + ", \"vfx_edge_color\": " + _vec3_json(self.vfx_edge_color)
            + ", \"anim_step_hz\": " + _f32_s(self.anim_step_hz)
            + ", \"smear_stretch\": " + _f32_s(self.smear_stretch)
            + ", \"clearcoat\": " + _f32_s(self.clearcoat)
            + ", \"clearcoat_roughness\": " + _f32_s(self.clearcoat_roughness)
            + "}"
        )

    @staticmethod
    def read_json(doc: JsonDocument, node: Int) raises -> Self:
        var s = Self()
        s.shading_mode = doc.integer(doc.object_get(node, "shading_mode"), SHADING_PBR)
        s.cel_shadow_tint = _read_vec3_json(doc, doc.object_get(node, "cel_shadow_tint"), s.cel_shadow_tint)
        s.cel_outline_width_px = Float32(doc.number(doc.object_get(node, "cel_outline_width_px"), Float64(s.cel_outline_width_px)))
        s.cel_outline_color = _read_vec3_json(doc, doc.object_get(node, "cel_outline_color"), s.cel_outline_color)
        s.cel_rim_color = _read_vec3_json(doc, doc.object_get(node, "cel_rim_color"), s.cel_rim_color)
        s.cel_hair_halo = Float32(doc.number(doc.object_get(node, "cel_hair_halo"), Float64(s.cel_hair_halo)))
        s.vfx_erosion = Float32(doc.number(doc.object_get(node, "vfx_erosion"), Float64(s.vfx_erosion)))
        s.vfx_scroll_speed = Float32(doc.number(doc.object_get(node, "vfx_scroll_speed"), Float64(s.vfx_scroll_speed)))
        s.vfx_core_color = _read_vec3_json(doc, doc.object_get(node, "vfx_core_color"), s.vfx_core_color)
        s.vfx_edge_color = _read_vec3_json(doc, doc.object_get(node, "vfx_edge_color"), s.vfx_edge_color)
        s.anim_step_hz = Float32(doc.number(doc.object_get(node, "anim_step_hz"), Float64(s.anim_step_hz)))
        s.smear_stretch = Float32(doc.number(doc.object_get(node, "smear_stretch"), Float64(s.smear_stretch)))
        s.clearcoat = Float32(doc.number(doc.object_get(node, "clearcoat"), Float64(s.clearcoat)))
        s.clearcoat_roughness = Float32(doc.number(doc.object_get(node, "clearcoat_roughness"), Float64(s.clearcoat_roughness)))
        return s


struct StudioEditorIdComponent(SerializableComponent, ImplicitlyCopyable):
    """Stable editor identity for an entity (`editor_id`), saved with the scene and with undo blobs.

    ECS slot indices are reused after a despawn, so a slot remembered by a deferred action (an agent
    approval, an MCP client, a pending inspector edit) can silently point at a different entity later.
    `editor_id` is never reused within a scene: references hold it (see `EntityRef`) and resolve it
    back to the current slot through `FlintStudioState.slot_for_editor_id`."""
    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.studio.StudioEditorIdComponent")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    comptime SCHEMA_NAME: StaticString = "StudioEditorIdComponent"
    comptime SCHEMA_FOURCC: UInt32 = fourcc("SEID")
    comptime SCHEMA_VERSION: Int = 1

    var editor_id: UInt64

    def __init__(out self, editor_id: UInt64 = 0):
        self.editor_id = editor_id

    def write_bin(self, mut out: BlobWriter):
        out.u64(self.editor_id)

    @staticmethod
    def read_bin(mut reader: BlobReader, version: Int) raises -> Self:
        var v = reader.u64()
        if reader.failed:
            raise Error("Truncated StudioEditorIdComponent")
        return Self(v)

    def write_json(self) -> String:
        return "{\"editor_id\": " + String(self.editor_id) + "}"

    @staticmethod
    def read_json(doc: JsonDocument, node: Int) raises -> Self:
        return Self(doc.u64(doc.object_get(node, "editor_id"), 0))


@fieldwise_init
struct EntityRef(Copyable, ImplicitlyCopyable, Movable):
    """A reference to an entity that survives slot reuse: the stable `editor_id` plus the slot and
    generation it had when the reference was taken (a fast path, re-checked on resolve)."""
    var editor_id: UInt64
    var slot: Int
    var generation: UInt32

    @staticmethod
    def null() -> Self:
        return Self(UInt64(0), -1, UInt32(0))

    @always_inline
    def is_null(self) -> Bool:
        return self.editor_id == 0 and self.slot < 0


struct StudioEntityView(Copyable, Movable, Inspectable):
    """Derived non-authoritative ECS projection view for Inspector / MCP / compat access."""
    var entity_id: Int
    var alive: Bool
    var name: String
    var parent_id: Int
    var translation: Vec3
    var rotation: Quat
    var scale: Vec3
    var linear_velocity: Vec3
    var angular_velocity: Vec3
    var mesh_handle: UntypedHandle
    var mesh_id: Int
    var material_handle: UntypedHandle
    var material_id: Int
    var base_color: Vec3
    var roughness: Float32
    var metallic: Float32
    var emissive: Vec3
    var opacity: Float32
    var alpha_cutoff: Float32
    var clearcoat: Float32
    var clearcoat_roughness: Float32
    var sheen: Float32
    var subsurface: Float32
    var collider_kind: Int
    var collider_half_extents: Vec3
    var is_trigger: Bool
    var mass: Float32
    var restitution: Float32
    var friction: Float32
    var visible: Bool
    var enabled: Bool
    var locked: Bool
    var shading_mode: Int
    var cel_shadow_tint: Vec3
    var cel_outline_width_px: Float32
    var cel_outline_color: Vec3
    var cel_rim_color: Vec3
    var cel_hair_halo: Float32
    var vfx_erosion: Float32
    var vfx_scroll_speed: Float32
    var vfx_core_color: Vec3
    var vfx_edge_color: Vec3
    var anim_step_hz: Float32
    var smear_stretch: Float32
    var material_override_enabled: Bool
    var has_mesh_renderer: Bool
    var mesh_ref: AssetRef
    var material_ref: AssetRef
    var override_material_ref: AssetRef
    var has_rig: Bool
    var rig_ref: AssetRef
    var rig_bound: Bool
    var rig_joint_count: Int
    var has_skeleton: Bool
    var skeleton_node_count: Int
    var skeleton_model_id: UInt64
    var has_animator: Bool
    var graph_ref: AssetRef
    var clip_index: Int
    var clip_name: String
    var anim_playing: Bool
    var anim_loop: Bool
    var anim_speed: Float32
    var has_bone_socket: Bool
    var socket_name: String
    var socket_bone_node: Int
    var has_audio: Bool
    var audio_ref: AssetRef
    var audio_playing: Bool
    var has_prefab: Bool
    var prefab_ref: AssetRef
    var prefab_name: String

    def __init__(out self, entity_id: Int = 0, name: String = "Entity", alive: Bool = True):
        self.entity_id = entity_id
        self.alive = alive
        self.name = name
        self.parent_id = -1
        self.translation = Vec3(0.0, 0.0, 0.0)
        self.rotation = Quat(0.0, 0.0, 0.0, 1.0)
        self.scale = Vec3(1.0, 1.0, 1.0)
        self.linear_velocity = Vec3(0.0, 0.0, 0.0)
        self.angular_velocity = Vec3(0.0, 0.0, 0.0)
        self.mesh_handle = UntypedHandle()
        self.mesh_id = 0
        self.material_handle = UntypedHandle()
        self.material_id = 0
        self.base_color = Vec3(0.82, 0.84, 0.88)
        self.roughness = Float32(0.38)
        self.metallic = Float32(0.10)
        self.emissive = Vec3(0.0, 0.0, 0.0)
        self.opacity = Float32(1.0)
        self.alpha_cutoff = Float32(0.0)
        self.clearcoat = Float32(0.0)
        self.clearcoat_roughness = Float32(0.08)
        self.sheen = Float32(0.0)
        self.subsurface = Float32(0.0)
        self.collider_kind = COLLIDER_BOX
        self.collider_half_extents = Vec3(0.5, 0.5, 0.5)
        self.is_trigger = False
        self.mass = Float32(0.0)
        self.restitution = Float32(0.32)
        self.friction = Float32(0.55)
        self.visible = True
        self.enabled = True
        self.locked = False
        self.shading_mode = SHADING_PBR
        self.cel_shadow_tint = Vec3(0.55, 0.38, 0.44)
        self.cel_outline_width_px = Float32(2.0)
        self.cel_outline_color = Vec3(0.015, 0.012, 0.018)
        self.cel_rim_color = Vec3(0.45, 0.52, 0.68)
        self.cel_hair_halo = Float32(0.0)
        self.vfx_erosion = Float32(0.35)
        self.vfx_scroll_speed = Float32(3.2)
        self.vfx_core_color = Vec3(8.5, 6.2, 2.2)
        self.vfx_edge_color = Vec3(4.2, 0.30, 0.04)
        self.anim_step_hz = Float32(0.0)
        self.smear_stretch = Float32(1.0)
        self.material_override_enabled = True
        self.has_mesh_renderer = False
        self.mesh_ref = AssetRef()
        self.material_ref = AssetRef()
        self.override_material_ref = AssetRef()
        self.has_rig = False
        self.rig_ref = AssetRef()
        self.rig_bound = False
        self.rig_joint_count = 0
        self.has_skeleton = False
        self.skeleton_node_count = 0
        self.skeleton_model_id = 0
        self.has_animator = False
        self.graph_ref = AssetRef()
        self.clip_index = -1
        self.clip_name = ""
        self.anim_playing = True
        self.anim_loop = True
        self.anim_speed = Float32(1.0)
        self.has_bone_socket = False
        self.socket_name = ""
        self.socket_bone_node = -1
        self.has_audio = False
        self.audio_ref = AssetRef()
        self.audio_playing = False
        self.has_prefab = False
        self.prefab_ref = AssetRef()
        self.prefab_name = ""

    def local_matrix(self) -> Mat4:
        return trs(self.translation, self.rotation, self.scale)

    def inspect_fields(mut self, mut visitor: FieldVisitor):
        visitor.visit_string("name", self.name)
        visitor.visit_int("parent_id", self.parent_id)
        visitor.visit_vec3("translation", self.translation)
        visitor.visit_quat("rotation", self.rotation)
        visitor.visit_vec3("scale", self.scale)
        visitor.visit_vec3("base_color", self.base_color, is_color=True)
        visitor.visit_f32("roughness", self.roughness)
        visitor.visit_f32("metallic", self.metallic)
        visitor.visit_vec3("emissive", self.emissive, is_color=True)
        visitor.visit_f32("opacity", self.opacity)
        visitor.visit_f32("alpha_cutoff", self.alpha_cutoff)
        visitor.visit_f32("clearcoat", self.clearcoat)
        visitor.visit_f32("clearcoat_roughness", self.clearcoat_roughness)
        visitor.visit_f32("sheen", self.sheen)
        visitor.visit_f32("subsurface", self.subsurface)
        visitor.visit_int("collider_kind", self.collider_kind)
        visitor.visit_vec3("collider_half_extents", self.collider_half_extents)
        visitor.visit_bool("is_trigger", self.is_trigger)
        visitor.visit_f32("mass", self.mass)
        visitor.visit_f32("restitution", self.restitution)
        visitor.visit_f32("friction", self.friction)
        visitor.visit_bool("visible", self.visible)
        visitor.visit_bool("enabled", self.enabled)
        visitor.visit_bool("locked", self.locked)
        visitor.visit_int("shading_mode", self.shading_mode)
        visitor.visit_vec3("cel_shadow_tint", self.cel_shadow_tint, is_color=True)
        visitor.visit_f32("cel_outline_width_px", self.cel_outline_width_px)
        visitor.visit_vec3("cel_outline_color", self.cel_outline_color, is_color=True)
        visitor.visit_vec3("cel_rim_color", self.cel_rim_color, is_color=True)
        visitor.visit_f32("cel_hair_halo", self.cel_hair_halo)
        visitor.visit_f32("vfx_erosion", self.vfx_erosion)
        visitor.visit_f32("vfx_scroll_speed", self.vfx_scroll_speed)
        visitor.visit_vec3("vfx_core_color", self.vfx_core_color, is_color=True)
        visitor.visit_vec3("vfx_edge_color", self.vfx_edge_color, is_color=True)
        visitor.visit_f32("anim_step_hz", self.anim_step_hz)
        visitor.visit_f32("smear_stretch", self.smear_stretch)

    def inspect(mut self, mut v: FieldVisitor):
        self.inspect_fields(v)


@fieldwise_init
struct HierarchyRow(Copyable, ImplicitlyCopyable, Movable):
    var entity_id: Int
    var parent_id: Int
    var depth: Int
    var has_children: Bool
    var expanded: Bool


struct HierarchyRowCache(Copyable, Movable):
    """Flattened Outliner rows, rebuilt only when their key changes: the Studio `scene_version`
    (spawn / despawn / reparent / rename / flag edits, undo / redo / load), the expand-collapse
    version, the search query, and the ECS world's restore epoch / slot count / live count (a
    safety net for out-of-band world changes)."""
    var rows: List[HierarchyRow]
    var valid: Bool
    var scene_version: UInt64
    var expand_version: UInt64
    var restore_epoch: UInt64
    var world_slots: Int
    var world_live: Int
    var query: String
    var rebuild_count: Int
    """How many times the rows were rebuilt (for tests and profiling)."""

    def __init__(out self):
        self.rows = List[HierarchyRow]()
        self.valid = False
        self.scene_version = UInt64(0)
        self.expand_version = UInt64(0)
        self.restore_epoch = UInt64(0)
        self.world_slots = 0
        self.world_live = 0
        self.query = ""
        self.rebuild_count = 0

    def invalidate(mut self):
        self.valid = False


# `SelectedTransformSnap` is owned by `flint.studio.viewport_controller` and re-exported here.
# Persistent GPU `KimodoWorker` (`#054`) replaces the per-prompt `_StudioKimodoJob` CPU loader.


# ============================================================================
# 3. Reversible Coalesced `EditorTransaction` & `PieSession`
# ============================================================================

def _copy_u64_style_epoch_dict(
    src: Dict[UInt64, Tuple[String, UInt64]]
) -> Dict[UInt64, Tuple[String, UInt64]]:
    var dst = Dict[UInt64, Tuple[String, UInt64]]()
    for item in src.items():
        dst[item.key] = item.value
    return dst^


@always_inline
def studio_signed_scale(value: Float32, fallback: Float32, snap_step: Float32 = 0.0) -> Float32:
    """`sign(v) * max(0.01, |v|)`, optionally snapping `|v|` to `snap_step` first. Non-finite `value`
    falls back to `fallback` (then to 1). Unlike `max(0.01, v)` it keeps negative (mirrored) scale."""
    var v = value if isfinite(value) else fallback
    if not isfinite(v):
        v = Float32(1.0)
    var sgn = Float32(-1.0) if v < Float32(0.0) else Float32(1.0)
    var a = abs(v)
    if isfinite(snap_step) and snap_step > Float32(1.0e-6):
        a = max(snap_step, snap_scalar(a, snap_step))
    return sgn * max(Float32(0.01), a)


@always_inline
def studio_signed_recip(s: Float32) -> Float32:
    """Sign-preserving reciprocal guarded on `|s|` (`1/max(1e-4, s)` turned negative scale into 1e4)."""
    if not isfinite(s):
        return Float32(1.0)
    var a = max(Float32(1.0e-4), abs(s))
    return (Float32(-1.0) if s < Float32(0.0) else Float32(1.0)) / a


def studio_wheel_dolly_factor(wheel: Float32) -> Float32:
    """Arm-length factor for a wheel delta: `0.88^wheel`, clamped to +-10 notches; fractional deltas
    from smooth-scrolling wheels and touchpads dolly proportionally instead of being dropped."""
    if not isfinite(wheel):
        return Float32(1.0)
    var w = max(Float32(-10.0), min(Float32(10.0), wheel))
    return Float32(0.88) ** w


def studio_pan_world_per_px(arm: Float32, fov_y_deg: Float32, proj_h_phys: Float32) -> Float32:
    """World units per physical pixel at distance `arm`: `arm * 2 tan(fov/2) / H`, H the height of the
    render target the projection spans. Middle-drag pan with this factor keeps the grabbed point
    under the cursor at any FOV, window size or UI scale."""
    var h = max(Float32(1.0), proj_h_phys) if isfinite(proj_h_phys) else Float32(1.0)
    var fov = fov_y_deg if isfinite(fov_y_deg) else Float32(55.0)
    fov = max(Float32(1.0), min(Float32(179.0), fov))
    return max(Float32(0.0), arm) * Float32(2.0) * tan(fov * Float32(3.14159265358979 / 360.0)) / h


def _studio_mat_ref_key(aref: AssetRef) -> String:
    if aref.rel_path.byte_length() > 0:
        var norm = normalize_asset_rel_path(aref.rel_path)
        return norm[1] if norm[0] else aref.rel_path
    if not aref.uuid.is_nil():
        return String(aref.uuid.hi) + ":" + String(aref.uuid.lo)
    return String()


def _apply_flmat_to_studio_style(mut st: StudioStyleComponent, flmat: FlmatAsset):
    st.shading_mode = flmat.shading_mode
    st.clearcoat = flmat.clearcoat
    st.clearcoat_roughness = flmat.clearcoat_roughness
    st.cel_shadow_tint = flmat.cel_params.sss_shadow_tint
    st.cel_outline_width_px = flmat.cel_params.outline_width_px
    st.cel_outline_color = flmat.cel_params.outline_color
    st.cel_rim_color = flmat.cel_params.rim_color
    st.cel_hair_halo = flmat.cel_params.hair_halo_strength
    st.vfx_erosion = flmat.vfx_params.erosion
    st.vfx_scroll_speed = flmat.vfx_params.uv_scroll_v
    st.vfx_core_color = flmat.vfx_params.core_color
    st.vfx_edge_color = flmat.vfx_params.edge_color


struct StudioFlmatStyleSyncResource(Resource, Movable):
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.studio.StudioFlmatStyleSyncResource")

    var synced_entity_epochs: Dict[UInt64, Tuple[String, UInt64]]
    var known_internal_mat_epochs: Dict[String, UInt64]
    var external_mat_reload_epochs: Dict[String, UInt64]

    def __init__(out self):
        self.synced_entity_epochs = Dict[UInt64, Tuple[String, UInt64]]()
        self.known_internal_mat_epochs = Dict[String, UInt64]()
        self.external_mat_reload_epochs = Dict[String, UInt64]()


def _sync_studio_flmat_styles(mut world: World, mut resources: Resources):
    var srv_opt = resources.get_ptr_mut[AssetServer]()
    var res_opt = resources.get_ptr[SceneAssetResolver]()
    var sync_opt = resources.get_ptr_mut[StudioFlmatStyleSyncResource]()
    if (not srv_opt) or (not res_opt) or (not sync_opt):
        return
    ref srv = srv_opt.value()[unsafe_offset=0]
    ref res = res_opt.value()[unsafe_offset=0]
    ref sync = sync_opt.value()[unsafe_offset=0]

    for item in res.mat_epochs.items():
        var k = item.key
        var ep = item.value
        if ep == 0:
            continue
        var ki = sync.known_internal_mat_epochs.get(k)
        if not ki:
            if ep == UInt64(1):
                sync.known_internal_mat_epochs[k] = ep
            else:
                sync.external_mat_reload_epochs[k] = ep
        elif ki.value() != ep:
            sync.external_mat_reload_epochs[k] = ep

    if world.component_id[StudioStyleComponent]() < 0:
        return
    var has_mo = world.component_id[MaterialOverrideComponent]() >= 0
    var has_mr = world.component_id[MeshRendererComponent]() >= 0
    if (not has_mo) and (not has_mr):
        return
    var st_ents = world.query_entities(world.bit_for[StudioStyleComponent]())
    for i in range(len(st_ents)):
        var e = st_ents[i]
        var ebits = e.to_bits()
        var mat_ref = AssetRef()
        if has_mo:
            var mo_p = world.get_ptr[MaterialOverrideComponent](e)
            if mo_p and not mo_p.value()[].material_ref.is_empty():
                mat_ref = mo_p.value()[].material_ref.copy()
        if mat_ref.is_empty() and has_mr:
            var mr_p = world.get_ptr[MeshRendererComponent](e)
            if mr_p and not mr_p.value()[].material_ref.is_empty():
                mat_ref = mr_p.value()[].material_ref.copy()
        if mat_ref.is_empty():
            _ = sync.synced_entity_epochs.pop(ebits, (String(), UInt64(0)))
            continue
        var key = _studio_mat_ref_key(mat_ref)
        var ep_opt = res.mat_epochs.get(key)
        if (not ep_opt) or ep_opt.value() == 0:
            continue
        var cur_ep = ep_opt.value()
        var prev_opt = sync.synced_entity_epochs.get(ebits)
        var needs_sync = (
            (not prev_opt)
            or prev_opt.value()[0] != key
            or prev_opt.value()[1] != cur_ep
        )
        if not needs_sync:
            continue
        var rh = srv.resolve_raw(mat_ref)
        if not srv.raws.is_loaded(rh):
            continue
        var rptr = srv.raws.get_ptr(rh)
        if not rptr:
            continue
        try:
            var flmat = load_flmat_bytes(rptr.value()[].bytes)
            var st_p = world.get_ptr_mut[StudioStyleComponent](e)
            if st_p:
                _apply_flmat_to_studio_style(st_p.value()[unsafe_offset=0], flmat)
            sync.synced_entity_epochs[ebits] = (key, cur_ep)
        except:
            pass


def _sys_studio_sync_flmat_styles(
    world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    pool_ptr: Pointer[JobPool, MutAnyOrigin],
    cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    ctx: Int,
):
    _ = pool_ptr
    _ = cmds_ptr
    _ = ctx
    _sync_studio_flmat_styles(world_ptr[], res_ptr[])


struct StudioCachedProcMaterial(Copyable, Movable):
    """Named procedural material cached in `FlintStudioState` for `procedural.create_mesh` & lazy GPU upload."""
    var name: String
    var preset: String
    var mat_id: Int
    var stage_mat: StageMaterial
    var textures_uploaded_gpu: Bool

    def __init__(
        out self,
        name: String = "",
        preset: String = "",
        mat_id: Int = -1,
        stage_mat: StageMaterial = StageMaterial(),
        textures_uploaded_gpu: Bool = False,
    ):
        self.name = name
        self.preset = preset
        self.mat_id = mat_id
        self.stage_mat = stage_mat.copy()
        self.textures_uploaded_gpu = textures_uploaded_gpu


def _copy_proc_mat_dict(
    src: Dict[String, StudioCachedProcMaterial]
) -> Dict[String, StudioCachedProcMaterial]:
    var dst = Dict[String, StudioCachedProcMaterial]()
    for item in src.items():
        dst[item.key] = item.value.copy()
    return dst^



struct StudioRaycastHit(Copyable, ImplicitlyCopyable, Movable):
    var hit: Bool
    var entity_id: Int
    var distance: Float32
    var point: Vec3
    var normal: Vec3

    def __init__(out self):
        self.hit = False
        self.entity_id = -1
        self.distance = Float32(1.0e30)
        self.point = Vec3()
        self.normal = Vec3(0.0, 1.0, 0.0)


def _push_unique_free_slot(mut pool: List[Int], slot_id: Int):
    if slot_id < 0:
        return
    for i in range(len(pool)):
        if pool[i] == slot_id:
            return
    pool.append(slot_id)


struct StudioGpuMaterials(Movable):
    """Cached GPU PBR/NPR-Cel/VFX material slot mappings per Studio entity slot."""
    var grid_mesh_id: Int
    var cube_mesh_id: Int  # unit cube for spawned boxes; registered on first use (-1 = not yet)
    var orb_mesh_id: Int
    var hero_orb_mesh_id: Int  # dedicated SubD material preview orb for CC0 Hero Library (-1 = lazy)
    var torus_mesh_id: Int
    var colonnade_mesh_id: Int
    var foliage_trunk_id: Int
    var foliage_canopy_id: Int
    var mat_trunk_id: Int
    var mat_foliage_id: Int
    var entity_pbr_mat_ids: List[Int]
    var entity_cel_mat_ids: List[Int]
    var entity_vfx_mat_ids: List[Int]
    var entity_generations: List[UInt32]
    var entity_style_hashes: List[UInt64]
    var free_pbr_mat_ids: List[Int]
    var free_cel_mat_ids: List[Int]
    var free_vfx_mat_ids: List[Int]
    var uploaded: Bool

    def __init__(out self):
        self.grid_mesh_id = 0
        self.cube_mesh_id = -1
        self.orb_mesh_id = 0
        self.hero_orb_mesh_id = -1
        self.torus_mesh_id = 0
        self.colonnade_mesh_id = 0
        self.foliage_trunk_id = 0
        self.foliage_canopy_id = 0
        self.mat_trunk_id = 0
        self.mat_foliage_id = 0
        self.entity_pbr_mat_ids = List[Int]()
        self.entity_cel_mat_ids = List[Int]()
        self.entity_vfx_mat_ids = List[Int]()
        self.entity_generations = List[UInt32]()
        self.entity_style_hashes = List[UInt64]()
        self.free_pbr_mat_ids = List[Int]()
        self.free_cel_mat_ids = List[Int]()
        self.free_vfx_mat_ids = List[Int]()
        self.uploaded = False

    def release_pbr_slot(mut self, index: Int):
        if index >= 0 and index < len(self.entity_pbr_mat_ids):
            _push_unique_free_slot(self.free_pbr_mat_ids, self.entity_pbr_mat_ids[index])
            self.entity_pbr_mat_ids[index] = -1

    def release_cel_slot(mut self, index: Int):
        if index >= 0 and index < len(self.entity_cel_mat_ids):
            _push_unique_free_slot(self.free_cel_mat_ids, self.entity_cel_mat_ids[index])
            self.entity_cel_mat_ids[index] = -1

    def release_vfx_slot(mut self, index: Int):
        if index >= 0 and index < len(self.entity_vfx_mat_ids):
            _push_unique_free_slot(self.free_vfx_mat_ids, self.entity_vfx_mat_ids[index])
            self.entity_vfx_mat_ids[index] = -1

    def clear_entity_slots(mut self):
        for i in range(len(self.entity_pbr_mat_ids) - 1, -1, -1):
            _push_unique_free_slot(self.free_pbr_mat_ids, self.entity_pbr_mat_ids[i])
        for i in range(len(self.entity_cel_mat_ids) - 1, -1, -1):
            _push_unique_free_slot(self.free_cel_mat_ids, self.entity_cel_mat_ids[i])
        for i in range(len(self.entity_vfx_mat_ids) - 1, -1, -1):
            _push_unique_free_slot(self.free_vfx_mat_ids, self.entity_vfx_mat_ids[i])
        self.entity_pbr_mat_ids.clear()
        self.entity_cel_mat_ids.clear()
        self.entity_vfx_mat_ids.clear()
        self.entity_generations.clear()
        self.entity_style_hashes.clear()

    def invalidate_entity(mut self, index: Int):
        if index < 0:
            return
        self.release_pbr_slot(index)
        self.release_cel_slot(index)
        self.release_vfx_slot(index)
        if index < len(self.entity_generations):
            self.entity_generations[index] = 0
        if index < len(self.entity_style_hashes):
            self.entity_style_hashes[index] = 0


def _studio_mat_hash(
    st: StudioStyleComponent,
    mo: MaterialOverrideComponent,
    base_mat_id: Int,
    renderer: ScalableRenderer,
) -> UInt64:
    var w = BlobWriter()
    w.integer(st.shading_mode)
    w.vec3(st.cel_shadow_tint)
    w.f32(st.cel_outline_width_px)
    w.vec3(st.cel_outline_color)
    w.vec3(st.cel_rim_color)
    w.f32(st.cel_hair_halo)
    w.f32(st.vfx_erosion)
    w.f32(st.vfx_scroll_speed)
    w.vec3(st.vfx_core_color)
    w.vec3(st.vfx_edge_color)
    w.f32(st.clearcoat)
    w.f32(st.clearcoat_roughness)
    w.boolean(mo.enabled)
    w.integer(base_mat_id)
    if base_mat_id >= 0 and base_mat_id < len(renderer.materials):
        ref bm = renderer.materials[base_mat_id]
        w.integer(Int(bm.albedo_slot))
        w.integer(Int(bm.normal_slot))
        w.integer(Int(bm.orm_slot))
        w.integer(Int(bm.emissive_slot))
        w.u32(bm.domain)
        w.u32(bm.flags)
        w.vec3(bm.base_color)
        w.f32(bm.roughness)
        w.f32(bm.metallic)
        w.vec3(bm.emissive)
    w.vec3(mo.base_color)
    w.f32(mo.roughness)
    w.f32(mo.metallic)
    w.vec3(mo.emissive)
    w.f32(mo.opacity)
    w.f32(mo.alpha_cutoff)
    w.f32(mo.clearcoat)
    w.f32(mo.clearcoat_roughness)
    w.f32(mo.sheen)
    w.f32(mo.subsurface)
    var h = fnv64(w.data)
    return h if h != 0 else UInt64(1)


def _build_studio_material_asset(
    renderer: ScalableRenderer,
    base_mat_id: Int,
    mo: MaterialOverrideComponent,
    eff_ov: MaterialOverrideComponent,
    st: StudioStyleComponent,
) -> MaterialAsset:
    if mo.enabled:
        return build_overridden_material(renderer, base_mat_id, eff_ov)
    var ma = (
        renderer.materials[base_mat_id].copy()
        if (base_mat_id >= 0 and base_mat_id < len(renderer.materials))
        else MaterialAsset()
    )
    if isfinite(st.clearcoat) and st.clearcoat > Float32(0.01):
        ma.clearcoat = max(Float32(0.0), min(Float32(1.0), st.clearcoat))
        if isfinite(st.clearcoat_roughness):
            ma.clearcoat_roughness = max(
                Float32(0.04), min(Float32(1.0), st.clearcoat_roughness)
            )
        ma.flags |= MAT_FLAG_CLEARCOAT
        if ma.domain == MAT_DOMAIN_STANDARD_PBR:
            ma.domain = MAT_DOMAIN_CLEARCOAT
    return ma^



def ecs_sync_compat_view_slot(
    world: World,
    resources: Resources,
    mut entities: List[StudioEntityView],
    i: Int,
    new_parent: Int,
) -> Bool:
    """O(1) refresh of a single slot `i` in `entities`; returns True if outliner metadata changed."""
    if not world.entities[i].alive:
        var outline_changed = entities[i].alive
        entities[i].entity_id = i
        entities[i].alive = False
        entities[i].parent_id = -1
        entities[i].visible = True  # a recycled slot never inherits a hidden flag
        return outline_changed

    var outline_changed = False
    var e = Entity(UInt32(i), world.entities[i].generation)
    ref v = entities[i]
    if not v.alive or v.parent_id != new_parent:
        outline_changed = True
    var prev_name = v.name
    var prev_locked = v.locked
    var prev_enabled = v.enabled
    v.entity_id = i
    v.alive = True
    v.parent_id = new_parent
    var prev_visible = v.visible

    var lt_opt = world.get_ptr[LocalTransform](e)
    if lt_opt:
        ref lt = lt_opt.value()[unsafe_offset=0]
        v.translation = lt.translation
        v.rotation = lt.rotation
        v.scale = lt.scale
    else:
        v.translation = Vec3()
        v.rotation = Quat()
        v.scale = Vec3(1.0, 1.0, 1.0)

    var mr_opt = world.get_ptr[MeshRendererComponent](e)
    if mr_opt:
        ref mr = mr_opt.value()[unsafe_offset=0]
        v.has_mesh_renderer = True
        v.mesh_id = mr.mesh_id
        v.material_id = mr.material_id
        v.visible = mr.visible
        v.mesh_ref = mr.mesh_ref.copy()
        v.material_ref = mr.material_ref.copy()
    else:
        v.has_mesh_renderer = False
        v.mesh_id = -1
        v.material_id = 0
        v.visible = prev_visible  # nothing to hide: keep the editor flag as the user set it
        v.mesh_ref = AssetRef()
        v.material_ref = AssetRef()

    var mo_opt = world.get_ptr[MaterialOverrideComponent](e)
    if mo_opt:
        ref mo = mo_opt.value()[unsafe_offset=0]
        if mo.enabled and mo.material_id >= 0:
            v.material_id = mo.material_id
        v.material_override_enabled = mo.enabled
        v.override_material_ref = mo.material_ref.copy()
        v.base_color = mo.base_color
        v.roughness = mo.roughness
        v.metallic = mo.metallic
        v.emissive = mo.emissive
        v.opacity = mo.opacity
        v.alpha_cutoff = mo.alpha_cutoff
        v.clearcoat = mo.clearcoat
        v.clearcoat_roughness = mo.clearcoat_roughness
        v.sheen = mo.sheen
        v.subsurface = mo.subsurface
    else:
        v.material_override_enabled = True
        if mr_opt and world.has[StudioModelSource](e):
            var renderer = resources.get_ptr[ScalableRenderer]()
            if renderer and v.material_id >= 0 and v.material_id < len(renderer.value()[].materials):
                ref baked = renderer.value()[].materials[v.material_id]
                v.base_color = baked.base_color
                v.roughness = baked.roughness
                v.metallic = baked.metallic
                v.emissive = baked.emissive
        v.override_material_ref = AssetRef()
        v.opacity = Float32(1.0)
        v.alpha_cutoff = Float32(0.0)
        v.clearcoat = Float32(0.0)
        v.clearcoat_roughness = Float32(0.08)
        v.sheen = Float32(0.0)
        v.subsurface = Float32(0.0)

    var meta_opt = world.get_ptr[StudioEntityMetaComponent](e)
    if meta_opt:
        ref meta = meta_opt.value()[unsafe_offset=0]
        v.name = meta.name
        v.locked = meta.locked
        v.enabled = meta.enabled
        if not meta.enabled or not v.has_mesh_renderer:
            v.visible = meta.visible
        v.mesh_handle = UntypedHandle(meta.mesh_handle_packed)
        v.material_handle = UntypedHandle(meta.material_handle_packed)
        v.collider_kind = meta.collider_kind
        v.collider_half_extents = meta.collider_half_extents
        v.restitution = meta.restitution
        v.friction = meta.friction
    else:
        v.name = "Entity_" + String(i)
        v.locked = False
        v.enabled = True
        v.collider_kind = COLLIDER_NONE
    if (
        v.name != prev_name or v.locked != prev_locked or v.enabled != prev_enabled
        or v.visible != prev_visible
    ):
        outline_changed = True

    var col_opt = world.get_ptr[ColliderComponent](e)
    if col_opt:
        v.collider_half_extents = col_opt.value()[unsafe_offset=0].half_extents
        v.is_trigger = col_opt.value()[unsafe_offset=0].is_trigger
    else:
        v.is_trigger = False

    var rb_opt = world.get_ptr[RigidBodyComponent](e)
    if rb_opt:
        ref rb = rb_opt.value()[unsafe_offset=0]
        v.linear_velocity = rb.linear_vel
        v.angular_velocity = rb.angular_vel
        v.mass = rb.mass if rb.motion_mode == BODY_MOTION_DYNAMIC else Float32(0.0)
        v.restitution = rb.restitution
        v.friction = rb.friction
    else:
        v.linear_velocity = Vec3()
        v.angular_velocity = Vec3()
        v.mass = Float32(0.0)

    var st_opt = world.get_ptr[StudioStyleComponent](e)
    if st_opt:
        ref st = st_opt.value()[unsafe_offset=0]
        v.shading_mode = st.shading_mode
        v.cel_shadow_tint = st.cel_shadow_tint
        v.cel_outline_width_px = st.cel_outline_width_px
        v.cel_outline_color = st.cel_outline_color
        v.cel_rim_color = st.cel_rim_color
        v.cel_hair_halo = st.cel_hair_halo
        v.vfx_erosion = st.vfx_erosion
        v.vfx_scroll_speed = st.vfx_scroll_speed
        v.vfx_core_color = st.vfx_core_color
        v.vfx_edge_color = st.vfx_edge_color
        v.anim_step_hz = st.anim_step_hz
        v.smear_stretch = st.smear_stretch

    var rig_opt = world.get_ptr[RigComponent](e)
    if rig_opt:
        ref rc = rig_opt.value()[unsafe_offset=0]
        v.has_rig = True
        v.rig_ref = rc.rig_ref.copy()
        v.rig_bound = rc.bound
        v.rig_joint_count = rc.joint_count
    else:
        v.has_rig = False
        v.rig_ref = AssetRef()
        v.rig_bound = False
        v.rig_joint_count = 0

    var sk_opt = world.get_ptr[SkeletonComponent](e)
    if sk_opt:
        ref sk = sk_opt.value()[unsafe_offset=0]
        v.has_skeleton = True
        v.skeleton_node_count = sk.skeleton.node_count
        v.skeleton_model_id = sk.model_id
        if v.rig_ref.is_empty() and not sk.rig_ref.is_empty():
            v.rig_ref = sk.rig_ref.copy()
    else:
        v.has_skeleton = False
        v.skeleton_node_count = 0
        v.skeleton_model_id = 0

    var ac_opt = world.get_ptr[AnimatorComponent](e)
    if ac_opt:
        ref ac = ac_opt.value()[unsafe_offset=0]
        v.has_animator = True
        v.graph_ref = ac.graph_ref.copy()
        v.clip_index = ac.clip_index
        v.clip_name = ac.clip_name
        v.anim_playing = ac.playing
        v.anim_loop = ac.loop
        v.anim_speed = ac.speed
    else:
        v.has_animator = False
        v.graph_ref = AssetRef()
        v.clip_index = -1
        v.clip_name = ""
        v.anim_playing = True
        v.anim_loop = True
        v.anim_speed = Float32(1.0)

    var bs_opt = world.get_ptr[BoneSocketComponent](e)
    if bs_opt:
        ref bs = bs_opt.value()[unsafe_offset=0]
        v.has_bone_socket = True
        v.socket_name = bs.attachment.name
        v.socket_bone_node = bs.attachment.bone_node
    else:
        v.has_bone_socket = False
        v.socket_name = ""
        v.socket_bone_node = -1

    var au_opt = world.get_ptr[AudioEmitterComponent](e)
    if au_opt:
        ref au = au_opt.value()[unsafe_offset=0]
        v.has_audio = True
        v.audio_ref = au.audio_ref.copy()
        v.audio_playing = au.playing
    else:
        v.has_audio = False
        v.audio_ref = AssetRef()
        v.audio_playing = False

    var pf_opt = world.get_ptr[PrefabInstanceComponent](e)
    if pf_opt:
        ref pf = pf_opt.value()[unsafe_offset=0]
        v.has_prefab = True
        v.prefab_ref = pf.prefab_ref.copy()
        v.prefab_name = pf.prefab_name
    else:
        v.has_prefab = False
        v.prefab_ref = AssetRef()
        v.prefab_name = ""
    return outline_changed


def ecs_apply_coop_component_patch(
    mut world: World, e: Entity, comp_name: String, patch_json: String
) -> Bool:
    """Applies an inbound remote `EDLT_OP_PATCH_COMPONENT` JSON patch directly onto live ECS components."""
    if not e.valid() or not world.is_alive(e) or patch_json.byte_length() == 0:
        return False
    var pb = patch_json.as_bytes()
    var pbytes = List[UInt8](capacity=len(pb))
    for i in range(len(pb)):
        pbytes.append(pb[i])
    var doc = parse_json(pbytes)
    if not doc.valid or doc.root < 0:
        return False
    var root = doc.root
    if comp_name == "LightComponent" or comp_name == "PointLightComponent":
        var lp = world.get_ptr_mut[PointLightComponent](e)
        var lc = lp.value()[unsafe_offset=0] if lp else PointLightComponent()
        var ni = doc.object_get(root, "intensity")
        if ni >= 0:
            var inten = Float32(doc.number(ni, 1.0))
            if isfinite(inten) and inten >= Float32(0.0):
                lc.radiance = Vec3(inten, inten, inten)
        var nr = doc.object_get(root, "radius")
        if nr >= 0:
            var rad = Float32(doc.number(nr, 10.0))
            if isfinite(rad) and rad > Float32(0.0):
                lc.radius = rad
        var ne = doc.object_get(root, "enabled")
        if ne >= 0:
            lc.enabled = doc.boolean(ne, True)
        var nc_r = doc.object_get(root, "r")
        var nc_g = doc.object_get(root, "g")
        var nc_b = doc.object_get(root, "b")
        if nc_r >= 0 and nc_g >= 0 and nc_b >= 0:
            lc.radiance = Vec3(
                Float32(doc.number(nc_r, 1.0)),
                Float32(doc.number(nc_g, 1.0)),
                Float32(doc.number(nc_b, 1.0)),
            )
        _ = world.insert[PointLightComponent](e, lc)
        return True
    if comp_name == "CameraComponent":
        var cp = world.get_ptr_mut[CameraComponent](e)
        var cc = cp.value()[unsafe_offset=0] if cp else CameraComponent()
        var nf = doc.object_get(root, "fov_y_deg")
        if nf >= 0:
            cc.fov_y_deg = max(Float32(15.0), min(Float32(140.0), Float32(doc.number(nf, 60.0))))
        var nn = doc.object_get(root, "near_z")
        if nn >= 0:
            cc.near_z = max(Float32(0.01), Float32(doc.number(nn, 0.1)))
        var nfar = doc.object_get(root, "far_z")
        if nfar >= 0:
            cc.far_z = max(cc.near_z + Float32(1.0), Float32(doc.number(nfar, 500.0)))
        var na = doc.object_get(root, "active")
        if na >= 0:
            cc.active = doc.boolean(na, False)
        _ = world.insert[CameraComponent](e, cc)
        return True
    if comp_name == "StudioStyleComponent":
        var sp = world.get_ptr_mut[StudioStyleComponent](e)
        var sc = sp.value()[unsafe_offset=0] if sp else StudioStyleComponent()
        var nsm = doc.object_get(root, "shading_mode")
        if nsm >= 0:
            sc.shading_mode = Int(doc.integer(nsm, 0))
        var ncc = doc.object_get(root, "clearcoat")
        if ncc >= 0:
            sc.clearcoat = max(Float32(0.0), min(Float32(1.0), Float32(doc.number(ncc, 0.0))))
        var ncr = doc.object_get(root, "clearcoat_roughness")
        if ncr >= 0:
            sc.clearcoat_roughness = max(Float32(0.04), min(Float32(1.0), Float32(doc.number(ncr, 0.1))))
        var now = doc.object_get(root, "cel_outline_width_px")
        if now >= 0:
            sc.cel_outline_width_px = max(Float32(0.0), Float32(doc.number(now, 0.0)))
        var nev = doc.object_get(root, "vfx_erosion")
        if nev >= 0:
            sc.vfx_erosion = max(Float32(0.0), min(Float32(1.0), Float32(doc.number(nev, 0.0))))
        _ = world.insert[StudioStyleComponent](e, sc)
        return True
    if comp_name == "RigidBodyComponent":
        var rbp = world.get_ptr_mut[RigidBodyComponent](e)
        if rbp:
            ref rb = rbp.value()[unsafe_offset=0]
            var nm = doc.object_get(root, "mass")
            if nm >= 0:
                var m = Float32(doc.number(nm, 0.0))
                rb.mass = max(Float32(0.0), m)
                rb.motion_mode = BODY_MOTION_DYNAMIC if m > Float32(0.0) else BODY_MOTION_STATIC
            var nfr = doc.object_get(root, "friction")
            if nfr >= 0:
                rb.friction = max(Float32(0.0), Float32(doc.number(nfr, 0.5)))
            var nrs = doc.object_get(root, "restitution")
            if nrs >= 0:
                rb.restitution = max(Float32(0.0), min(Float32(1.0), Float32(doc.number(nrs, 0.1))))
            return True
    if comp_name == "ColliderComponent":
        var col_p = world.get_ptr_mut[ColliderComponent](e)
        if col_p:
            ref col = col_p.value()[unsafe_offset=0]
            var nhx = doc.object_get(root, "hx")
            var nhy = doc.object_get(root, "hy")
            var nhz = doc.object_get(root, "hz")
            if nhx >= 0 and nhy >= 0 and nhz >= 0:
                col.half_extents = Vec3(
                    max(Float32(0.01), Float32(doc.number(nhx, 0.5))),
                    max(Float32(0.01), Float32(doc.number(nhy, 0.5))),
                    max(Float32(0.01), Float32(doc.number(nhz, 0.5))),
                )
            var ntr = doc.object_get(root, "is_trigger")
            if ntr >= 0:
                col.is_trigger = doc.boolean(ntr, False)
            return True
    return False


def ecs_compute_world_state_hash(
    registry: ComponentRegistry,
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
    """Computes bit-exact `fnv64` digest over canonical authored ECS/Scene + Studio sim state
    for an arbitrary `World` instance (strictly invariant to ephemeral `PhysicsWorld` runtime IDs)."""
    var w = BlobWriter()
    w.begin(fourcc("SHSH"), 1)
    w.integer(sim_tick)
    w.vec3(gravity)
    w.f32(ground_plane_y)
    w.boolean(has_ground_plane)
    w.f32(stepped_clock.raw_time_sec)
    w.f32(stepped_clock.stepped_time_sec)
    w.f32(stepped_clock.step_hz)
    w.f32(stepped_clock.hitstop_remaining_sec)
    w.boolean(stepped_clock.pose_changed_this_tick)
    w.f32(preview_impact_blend)
    w.boolean(preview_impact_invert)
    w.boolean(preview_shockwave_active)
    w.f32(preview_shockwave_radius)

    # Canonical sorted entities (excluding ephemeral runtime body_id/trigger_id/runtime_index)
    var ents = List[Entity]()
    var ent_to_slot = List[Int](length=max(1, len(world.entities)), fill=-1)
    for idx in range(len(world.entities)):
        if world.entities[idx].alive:
            ent_to_slot[idx] = len(ents)
            ents.append(Entity(UInt32(idx), world.entities[idx].generation))

    w.integer(len(ents))
    var sorted_codecs = registry.sorted_entry_indices()
    var rb_hash = RigidBodyComponent.COMPONENT_ID
    var col_hash = ColliderComponent.COMPONENT_ID
    var mr_hash = MeshRendererComponent.COMPONENT_ID
    var mo_hash = MaterialOverrideComponent.COMPONENT_ID
    var sk_hash = SkeletonComponent.COMPONENT_ID
    var ae_hash = AudioEmitterComponent.COMPONENT_ID
    var prev_gt_hash = PrevGlobalTransform.COMPONENT_ID
    var gt_hash = GlobalTransform.COMPONENT_ID
    # Editor identity is metadata, not scene state: ids are assigned lazily (load, restore, sync),
    # and that must not change the hash PIE and replay checks compare.
    var edid_hash = StudioEditorIdComponent.COMPONENT_ID

    for slot in range(len(ents)):
        var e = ents[slot]
        var p_slot = -1
        var p_opt = world.get_ptr[Parent](e)
        if p_opt:
            var pe = p_opt.value()[unsafe_offset=0].entity
            if world.is_alive(pe) and Int(pe.index) < len(ent_to_slot):
                p_slot = ent_to_slot[Int(pe.index)]
        w.integer(p_slot)

        var has_local_tf = world.has[LocalTransform](e)
        for ci in range(len(sorted_codecs)):
            var cidx = sorted_codecs[ci]
            var chash = registry.entries[cidx].component_hash
            if chash == prev_gt_hash or chash == edid_hash or (has_local_tf and chash == gt_hash):
                continue
            if not registry.has_on_entity(cidx, world, e):
                continue
            w.u64(chash)
            if chash == rb_hash:
                var rb_opt = world.get_ptr[RigidBodyComponent](e)
                if rb_opt:
                    ref rb = rb_opt.value()[unsafe_offset=0]
                    w.u8(rb.motion_mode)
                    w.f32(rb.mass)
                    w.vec3(rb.linear_vel)
                    w.vec3(rb.angular_vel)
                    w.f32(rb.friction)
                    w.f32(rb.restitution)
                    w.f32(rb.rolling_resistance)
                    w.f32(rb.linear_damping)
                    w.f32(rb.angular_damping)
                    w.f32(rb.gravity_scale)
                    _write_filter_canon(w, rb.filter)
                    w.boolean(rb.can_sleep)
                    w.boolean(rb.enable_ccd)
                    w.integer(rb.material)
                    w.boolean(rb.active)
            elif chash == col_hash:
                var c_opt = world.get_ptr[ColliderComponent](e)
                if c_opt:
                    ref c = c_opt.value()[unsafe_offset=0]
                    w.integer(c.shape)
                    w.f32(c.radius)
                    w.f32(c.half_height)
                    w.vec3(c.half_extents)
                    w.vec3(c.local_offset)
                    w.quat(c.local_rot)
                    w.boolean(c.is_trigger)
                    _write_filter_canon(w, c.filter)
                    w.integer(len(c.points))
                    for pi in range(len(c.points)):
                        w.vec3(c.points[pi])
            elif chash == mr_hash:
                var mr_opt = world.get_ptr[MeshRendererComponent](e)
                if mr_opt:
                    ref mr = mr_opt.value()[unsafe_offset=0]
                    w.begin(MeshRendererComponent.SCHEMA_FOURCC, MeshRendererComponent.SCHEMA_VERSION)
                    var generated = world.has[StudioModelSource](e)
                    w.integer(mr.mesh_id if mr.mesh_ref.is_empty() and not generated else -1)
                    w.integer(
                        mr.material_id
                        if (mr.material_ref.is_empty() and mr.mesh_ref.is_empty() and not generated)
                        else -1
                    )
                    w.boolean(mr.cast_shadows)
                    w.boolean(mr.visible)
                    mr.mesh_ref.write_bin(w)
                    mr.material_ref.write_bin(w)
                    w.end()
            elif chash == mo_hash:
                var mo_opt = world.get_ptr[MaterialOverrideComponent](e)
                if mo_opt:
                    ref mo = mo_opt.value()[unsafe_offset=0]
                    w.begin(MaterialOverrideComponent.SCHEMA_FOURCC, MaterialOverrideComponent.SCHEMA_VERSION)
                    w.integer(mo.material_id if mo.material_ref.is_empty() else -1)
                    w.vec3(mo.base_color)
                    w.f32(mo.roughness)
                    w.f32(mo.metallic)
                    w.vec3(mo.emissive)
                    w.boolean(mo.enabled)
                    w.f32(mo.opacity)
                    w.f32(mo.alpha_cutoff)
                    w.f32(mo.clearcoat)
                    w.f32(mo.clearcoat_roughness)
                    w.f32(mo.sheen)
                    w.f32(mo.subsurface)
                    mo.material_ref.write_bin(w)
                    w.end()
            elif chash == sk_hash:
                var sk_opt = world.get_ptr[SkeletonComponent](e)
                if sk_opt:
                    ref sk = sk_opt.value()[unsafe_offset=0]
                    w.begin(SkeletonComponent.SCHEMA_FOURCC, SkeletonComponent.SCHEMA_VERSION)
                    w.u64(sk.model_id)
                    w.boolean(False)  # dirty_topology is ephemeral runtime state
                    var n_pose = sk.skeleton.pose.count()
                    w.integer(n_pose)
                    for pi in range(n_pose):
                        w.vec3(sk.skeleton.pose.t[pi])
                        w.quat(sk.skeleton.pose.r[pi])
                        w.vec3(sk.skeleton.pose.s[pi])
                    sk.rig_ref.write_bin(w)
                    var par_n = min(n_pose, len(sk.skeleton.parents))
                    for pi in range(n_pose):
                        w.integer(sk.skeleton.parents[pi] if pi < par_n else -1)
                    w.end()
            elif chash == ae_hash:
                var ae_opt = world.get_ptr[AudioEmitterComponent](e)
                if ae_opt:
                    ref ae = ae_opt.value()[unsafe_offset=0]
                    w.begin(AudioEmitterComponent.SCHEMA_FOURCC, AudioEmitterComponent.SCHEMA_VERSION)
                    w.integer(ae.asset_id if ae.audio_ref.is_empty() else -1)
                    w.text(ae.asset_path)
                    w.f32(ae.volume)
                    w.f32(ae.pitch)
                    w.integer(ae.bus_id)
                    w.boolean(ae.looping)
                    w.boolean(ae.spatial)
                    w.integer(ae.priority)
                    w.f32(ae.ref_dist)
                    w.f32(ae.max_dist)
                    w.boolean(ae.play_on_spawn)
                    w.boolean(ae.playing)
                    w.boolean(ae.auto_play_pending)
                    w.boolean(ae.enable_occlusion)
                    w.f32(ae.occlusion_gain)
                    w.f32(ae.cutoff_hz)
                    w.f32(ae.obstruction)
                    w.vec3(ae.prev_pos)
                    w.boolean(ae.has_prev_pos)
                    ae.audio_ref.write_bin(w)
                    w.end()
            else:
                _ = registry.write_entity_bin_slots(cidx, world, e, ent_to_slot, w)
        var unk_opt = world.get_ptr[UnknownComponentsComponent](e)
        if unk_opt:
            w.u64(UnknownComponentsComponent.COMPONENT_ID)
            unk_opt.value()[unsafe_offset=0].write_bin(w)
    w.end()
    return fnv64(w.data)


def ecs_apply_collider_and_rb(
    mut world: World,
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
    var he = Vec3(
        max(Float32(0.01), collider_half_extents.x),
        max(Float32(0.01), collider_half_extents.y),
        max(Float32(0.01), collider_half_extents.z),
    )
    var m = max(Float32(0.0), mass)

    if collider_kind != COLLIDER_NONE:
        var existing_col = world.get_ptr[ColliderComponent](e)
        var target_shape = BODY_SHAPE_BOX
        if collider_kind == COLLIDER_SPHERE:
            target_shape = BODY_SHAPE_SPHERE
        elif collider_kind == COLLIDER_CAPSULE:
            target_shape = BODY_SHAPE_CAPSULE
        elif (
            collider_kind == COLLIDER_STATIC_MESH
            and existing_col
            and existing_col.value()[unsafe_offset=0].shape == BODY_SHAPE_CONVEX_HULL
        ):
            target_shape = BODY_SHAPE_CONVEX_HULL

        var col: ColliderComponent
        if existing_col:
            col = existing_col.value()[unsafe_offset=0].copy()
            if col.shape != target_shape:
                col.shape = target_shape
                if target_shape != BODY_SHAPE_CONVEX_HULL:
                    col.points.clear()
            col.half_extents = he
            if target_shape == BODY_SHAPE_SPHERE:
                col.radius = he.x
            elif target_shape == BODY_SHAPE_CAPSULE:
                col.radius = he.x
                col.half_height = he.y
            else:
                col.radius = he.length()
        else:
            if target_shape == BODY_SHAPE_SPHERE:
                col = ColliderComponent.sphere(he.x)
                col.half_extents = he
            elif target_shape == BODY_SHAPE_CAPSULE:
                col = ColliderComponent.capsule(he.x, he.y)
                col.half_extents = he
            else:
                col = ColliderComponent.box(he)
        if update_trigger:
            col.is_trigger = is_trigger
        _ = world.insert[ColliderComponent](e, col^)
    else:
        if world.has[ColliderComponent](e):
            _ = world.remove[ColliderComponent](e)

    if collider_kind != COLLIDER_NONE or m > Float32(0.0):
        var existing_rb = world.get_ptr[RigidBodyComponent](e)
        var rb: RigidBodyComponent
        if existing_rb:
            rb = existing_rb.value()[unsafe_offset=0].copy()
            if m <= Float32(0.0):
                if rb.motion_mode != BODY_MOTION_KINEMATIC:
                    rb.motion_mode = BODY_MOTION_STATIC
                rb.mass = Float32(0.0)
            else:
                rb.motion_mode = BODY_MOTION_DYNAMIC
                rb.mass = m
            rb.restitution = restitution
            rb.friction = friction
            rb.linear_vel = lin_vel
            rb.angular_vel = ang_vel
            if collider_kind == COLLIDER_NONE:
                rb.filter = CollisionFilter(0, 0, 0)
        else:
            rb = RigidBodyComponent.static_body() if m <= Float32(0.0) else RigidBodyComponent.dynamic(m)
            rb.restitution = restitution
            rb.friction = friction
            rb.linear_vel = lin_vel
            rb.angular_vel = ang_vel
            rb.linear_damping = Float32(0.04)
            if collider_kind == COLLIDER_NONE:
                rb.filter = CollisionFilter(0, 0, 0)
        _ = world.insert[RigidBodyComponent](e, rb)
    else:
        if world.has[RigidBodyComponent](e):
            _ = world.remove[RigidBodyComponent](e)


def ecs_apply_view_to_world(
    mut world: World,
    e: Entity,
    cur_par: Int,
    target_parent_e: Entity,
    updated: StudioEntityView,
    prev_view: StudioEntityView,
    has_prev_view: Bool,
    skip_collider_rb: Bool = False,
) -> Bool:
    if not e.valid():
        return False

    if updated.parent_id != cur_par:
        if updated.parent_id < 0:
            _ = clear_parent(world, e)
        else:
            var pe = target_parent_e
            if not pe.valid() or not set_parent(world, e, pe):
                return False

    var safe_tr = Vec3(
        updated.translation.x if isfinite(updated.translation.x) else Float32(0.0),
        updated.translation.y if isfinite(updated.translation.y) else Float32(0.0),
        updated.translation.z if isfinite(updated.translation.z) else Float32(0.0),
    )
    var safe_rot = Quat.identity()
    if (
        isfinite(updated.rotation.x)
        and isfinite(updated.rotation.y)
        and isfinite(updated.rotation.z)
        and isfinite(updated.rotation.w)
    ):
        var rn = updated.rotation.normalized()
        if isfinite(rn.x) and isfinite(rn.y) and isfinite(rn.z) and isfinite(rn.w):
            safe_rot = rn
    var safe_scl = Vec3(
        updated.scale.x if isfinite(updated.scale.x) else Float32(1.0),
        updated.scale.y if isfinite(updated.scale.y) else Float32(1.0),
        updated.scale.z if isfinite(updated.scale.z) else Float32(1.0),
    )
    var prev_trig = prev_view.is_trigger if has_prev_view else False
    # `enabled` (gameplay/colliders, on the meta component) and `visible` (editor visibility) are
    # independent; the mesh only draws when the entity is both.
    var eff_en = updated.enabled
    var eff_vis = updated.visible and updated.enabled

    _ = world.insert[LocalTransform](
        e, LocalTransform(safe_tr, safe_rot, safe_scl)
    )
    if world.has[MeshRendererComponent](e) or updated.mesh_id >= 0:
        var new_mr = MeshRendererComponent(updated.mesh_id, updated.material_id, True, eff_vis)
        var old_mr = world.get_ptr[MeshRendererComponent](e)
        if old_mr:
            new_mr.mesh_ref = old_mr.value()[].mesh_ref.copy()
            new_mr.material_ref = old_mr.value()[].material_ref.copy()
        _ = world.insert[MeshRendererComponent](e, new_mr^)
    var safe_r = updated.roughness if isfinite(updated.roughness) else Float32(0.38)
    var safe_m = updated.metallic if isfinite(updated.metallic) else Float32(0.10)
    var clamp_r = max(Float32(0.04), min(Float32(1.0), safe_r))
    var clamp_m = max(Float32(0.0), min(Float32(1.0), safe_m))
    var safe_col = Vec3(
        updated.base_color.x if isfinite(updated.base_color.x) else Float32(0.82),
        updated.base_color.y if isfinite(updated.base_color.y) else Float32(0.84),
        updated.base_color.z if isfinite(updated.base_color.z) else Float32(0.88),
    )
    var safe_em = Vec3(
        updated.emissive.x if isfinite(updated.emissive.x) else Float32(0.0),
        updated.emissive.y if isfinite(updated.emissive.y) else Float32(0.0),
        updated.emissive.z if isfinite(updated.emissive.z) else Float32(0.0),
    )
    var safe_op = max(Float32(0.0), min(Float32(1.0), updated.opacity)) if isfinite(updated.opacity) else Float32(1.0)
    var safe_ac = max(Float32(0.0), min(Float32(1.0), updated.alpha_cutoff)) if isfinite(updated.alpha_cutoff) else Float32(0.0)
    var safe_cc = max(Float32(0.0), min(Float32(1.0), updated.clearcoat)) if isfinite(updated.clearcoat) else Float32(0.0)
    var safe_ccr = max(Float32(0.04), min(Float32(1.0), updated.clearcoat_roughness)) if isfinite(updated.clearcoat_roughness) else Float32(0.08)
    var safe_sh = max(Float32(0.0), min(Float32(1.0), updated.sheen)) if isfinite(updated.sheen) else Float32(0.0)
    var safe_sss = max(Float32(0.0), min(Float32(1.0), updated.subsurface)) if isfinite(updated.subsurface) else Float32(0.0)
    var new_mo = MaterialOverrideComponent(
        updated.material_id,
        safe_col,
        clamp_r,
        clamp_m,
        safe_em,
        enabled=updated.material_override_enabled,
        opacity=safe_op,
        alpha_cutoff=safe_ac,
        clearcoat=safe_cc,
        clearcoat_roughness=safe_ccr,
        sheen=safe_sh,
        subsurface=safe_sss,
    )
    var old_mo = world.get_ptr[MaterialOverrideComponent](e)
    if old_mo:
        new_mo.material_ref = old_mo.value()[].material_ref.copy()
    var write_override = True
    if world.has[StudioModelSource](e):
        # Editing a name or transform must not turn a renderer-local material index
        # into an authored override. A numeric style edit inherits the model's base.
        ref previous = prev_view
        write_override = (
            Bool(old_mo) or updated.material_id != previous.material_id
            or (updated.base_color - previous.base_color).length_squared() > 0
            or (updated.emissive - previous.emissive).length_squared() > 0
            or updated.roughness != previous.roughness or updated.metallic != previous.metallic
            or updated.opacity != previous.opacity or updated.alpha_cutoff != previous.alpha_cutoff
            or updated.clearcoat != previous.clearcoat or updated.clearcoat_roughness != previous.clearcoat_roughness
            or updated.sheen != previous.sheen or updated.subsurface != previous.subsurface
            or updated.material_override_enabled != previous.material_override_enabled
        )
        if updated.material_id == previous.material_id and (not old_mo or old_mo.value()[].material_id < 0):
            new_mo.material_id = -1
    if write_override:
        _ = world.insert[MaterialOverrideComponent](e, new_mo^)

    var bvh_s = -1
    var old_meta = world.get_ptr[StudioEntityMetaComponent](e)
    if old_meta:
        bvh_s = old_meta.value()[unsafe_offset=0].bvh_slot
    _ = world.insert[StudioEntityMetaComponent](
        e,
        StudioEntityMetaComponent(
            updated.name,
            updated.locked,
            updated.mesh_handle.packed,
            updated.material_handle.packed,
            updated.collider_kind,
            updated.collider_half_extents,
            updated.restitution,
            updated.friction,
            bvh_s,
            eff_en,
            updated.visible,
        ),
    )

    var st = StudioStyleComponent()
    var old_st = world.get_ptr[StudioStyleComponent](e)
    if old_st:
        st = old_st.value()[unsafe_offset=0]
    st.clearcoat = safe_cc
    st.clearcoat_roughness = safe_ccr
    st.shading_mode = updated.shading_mode
    st.cel_shadow_tint = updated.cel_shadow_tint
    st.cel_outline_width_px = updated.cel_outline_width_px
    st.cel_outline_color = updated.cel_outline_color
    st.cel_rim_color = updated.cel_rim_color
    st.cel_hair_halo = updated.cel_hair_halo
    st.vfx_erosion = updated.vfx_erosion
    st.vfx_scroll_speed = updated.vfx_scroll_speed
    st.vfx_core_color = updated.vfx_core_color
    st.vfx_edge_color = updated.vfx_edge_color
    st.anim_step_hz = updated.anim_step_hz
    st.smear_stretch = updated.smear_stretch
    _ = world.insert[StudioStyleComponent](e, st)

    if not skip_collider_rb:
        ecs_apply_collider_and_rb(
            world,
            e,
            updated.collider_kind,
            updated.collider_half_extents,
            updated.mass,
            updated.restitution,
            updated.friction,
            updated.linear_velocity,
            updated.angular_velocity,
            update_trigger=(updated.is_trigger != prev_trig),
            is_trigger=updated.is_trigger,
        )
    return True


def ecs_sync_gpu_materials_pre_render(
    world: World,
    mut renderer: ScalableRenderer,
    mut gpu_materials: StudioGpuMaterials,
    mut rps_cam_opt: Optional[Pointer[RenderPluginStateResource, MutAnyOrigin]],
    mut font_slot: Int,
    mut font_copy: SdfFont,
    ui_font_valid: Bool,
    preview_shockwave_active: Bool,
    preview_shockwave_radius: Float32,
    preview_impact_blend: Float32,
    preview_impact_invert: Bool,
):
    var n_ents = len(world.entities)
    while len(gpu_materials.entity_pbr_mat_ids) < n_ents:
        gpu_materials.entity_pbr_mat_ids.append(-1)
        gpu_materials.entity_cel_mat_ids.append(-1)
        gpu_materials.entity_vfx_mat_ids.append(-1)
        gpu_materials.entity_generations.append(0)
        gpu_materials.entity_style_hashes.append(0)

    for i in range(n_ents):
        if not world.entities[i].alive:
            gpu_materials.invalidate_entity(i)
        else:
            var gen = world.entities[i].generation
            if gpu_materials.entity_generations[i] != gen:
                gpu_materials.invalidate_entity(i)
                gpu_materials.entity_generations[i] = gen

    if renderer.uses_vulkan():
        if font_slot < 0:
            font_slot = renderer.gpu_slot[0].ui_font_atlas_slot
            # `emit_studio_ui_draw_list` only reads this font until `ui_ctx.font` is set, so copy the
            # multi-MB SdfFont (atlas, glyph/kerning tables, TTF source) once instead of every frame.
            if not ui_font_valid:
                font_copy = renderer.gpu_slot[0].ui_font.copy()

        if preview_shockwave_active:
            renderer.gpu_slot[0].submit_shockwave(
                AaaShockwaveRing(
                    center_u=Float32(0.5),
                    center_v=Float32(0.5),
                    radius_uv=preview_shockwave_radius,
                )
            )
        if preview_impact_blend > Float32(0.0):
            renderer.gpu_slot[0].set_impact_frame(
                AaaImpactFrameParams(
                    blend=preview_impact_blend,
                    invert_polarity=preview_impact_invert,
                )
            )
        else:
            renderer.gpu_slot[0].clear_impact_frame()

        for i in range(n_ents):
            if not world.entities[i].alive:
                continue
            var e = Entity(UInt32(i), world.entities[i].generation)
            var mr_opt = world.get_ptr[MeshRendererComponent](e)
            var mo_opt = world.get_ptr[MaterialOverrideComponent](e)
            var st_opt = world.get_ptr[StudioStyleComponent](e)
            if not mr_opt or not mo_opt or not st_opt:
                gpu_materials.release_pbr_slot(i)
                gpu_materials.release_cel_slot(i)
                gpu_materials.release_vfx_slot(i)
                gpu_materials.entity_style_hashes[i] = 0
                continue
            ref mr = mr_opt.value()[unsafe_offset=0]
            ref mo = mo_opt.value()[unsafe_offset=0]
            ref st = st_opt.value()[unsafe_offset=0]

            var base_mat_id = (
                mo.material_id
                if (mo.enabled and mo.material_id >= 0)
                else mr.material_id
            )
            if base_mat_id < 0 and mr.mesh_id >= 0 and mr.mesh_id < len(renderer.cpu_mesh_materials):
                base_mat_id = renderer.cpu_mesh_materials[mr.mesh_id]

            var eff_ov = mo.copy()
            if st.clearcoat > mo.clearcoat:
                eff_ov.clearcoat = st.clearcoat
                eff_ov.clearcoat_roughness = st.clearcoat_roughness

            var style_hash = _studio_mat_hash(st, mo, base_mat_id, renderer)
            var dirty = gpu_materials.entity_style_hashes[i] != style_hash

            if st.shading_mode == SHADING_NPR_CEL:
                gpu_materials.release_pbr_slot(i)
                gpu_materials.release_vfx_slot(i)
                var ma = _build_studio_material_asset(
                    renderer, base_mat_id, mo, eff_ov, st
                )
                var mat = ma.to_aaa_material()
                var cel = AaaCelParams(
                    sss_shadow_tint=st.cel_shadow_tint,
                    rim_color=st.cel_rim_color,
                    hair_halo_strength=st.cel_hair_halo,
                    outline_width_px=st.cel_outline_width_px,
                    outline_color=st.cel_outline_color,
                )
                if gpu_materials.entity_cel_mat_ids[i] < 0:
                    var recycled_cel = False
                    while len(gpu_materials.free_cel_mat_ids) > 0:
                        var cand = gpu_materials.free_cel_mat_ids.pop()
                        if cand >= 0 and cand < len(renderer.gpu_slot[0].materials) and renderer.gpu_slot[0].update_cel_material(cand, cel):
                            gpu_materials.entity_cel_mat_ids[i] = cand
                            renderer.gpu_slot[0].queue_material_update(cand, mat)
                            recycled_cel = True
                            dirty = False
                            break
                    if not recycled_cel:
                        gpu_materials.entity_cel_mat_ids[i] = renderer.gpu_slot[0].add_cel_material(mat, cel)
                        dirty = False
                elif dirty:
                    renderer.gpu_slot[0].queue_material_update(gpu_materials.entity_cel_mat_ids[i], mat)
                    _ = renderer.gpu_slot[0].update_cel_material(gpu_materials.entity_cel_mat_ids[i], cel)
                gpu_materials.entity_style_hashes[i] = style_hash
                if rps_cam_opt and gpu_materials.entity_cel_mat_ids[i] >= 0:
                    rps_cam_opt.value()[unsafe_offset=0].studio_override_mat_ids[e.to_bits()] = (
                        gpu_materials.entity_cel_mat_ids[i]
                    )
            elif st.shading_mode == SHADING_STYLIZED_VFX:
                gpu_materials.release_pbr_slot(i)
                gpu_materials.release_cel_slot(i)
                var ma = _build_studio_material_asset(
                    renderer, base_mat_id, mo, eff_ov, st
                )
                var vfx_mat = ma.to_aaa_material()
                if vfx_mat.alpha_cutoff <= Float32(0.001):
                    vfx_mat.alpha_cutoff = Float32(0.48)
                var vfx = AaaStylizedVfxParams.anime_flame(
                    core_color=st.vfx_core_color,
                    edge_color=st.vfx_edge_color,
                    erosion=st.vfx_erosion,
                    scroll_speed=st.vfx_scroll_speed,
                )
                if gpu_materials.entity_vfx_mat_ids[i] < 0:
                    var recycled_vfx = False
                    while len(gpu_materials.free_vfx_mat_ids) > 0:
                        var cand = gpu_materials.free_vfx_mat_ids.pop()
                        if cand >= 0 and cand < len(renderer.gpu_slot[0].materials) and renderer.gpu_slot[0].update_vfx_material(cand, vfx):
                            gpu_materials.entity_vfx_mat_ids[i] = cand
                            renderer.gpu_slot[0].queue_material_update(cand, vfx_mat)
                            recycled_vfx = True
                            dirty = False
                            break
                    if not recycled_vfx:
                        gpu_materials.entity_vfx_mat_ids[i] = renderer.gpu_slot[0].add_vfx_material(vfx_mat, vfx)
                        dirty = False
                elif dirty:
                    renderer.gpu_slot[0].queue_material_update(gpu_materials.entity_vfx_mat_ids[i], vfx_mat)
                    _ = renderer.gpu_slot[0].update_vfx_material(gpu_materials.entity_vfx_mat_ids[i], vfx)
                gpu_materials.entity_style_hashes[i] = style_hash
                if rps_cam_opt and gpu_materials.entity_vfx_mat_ids[i] >= 0:
                    rps_cam_opt.value()[unsafe_offset=0].studio_override_mat_ids[e.to_bits()] = (
                        gpu_materials.entity_vfx_mat_ids[i]
                    )
            else:
                gpu_materials.release_cel_slot(i)
                gpu_materials.release_vfx_slot(i)
                if (not mo.enabled) and st.clearcoat <= Float32(0.01):
                    gpu_materials.release_pbr_slot(i)
                    gpu_materials.entity_style_hashes[i] = 0
                    continue
                var ma = _build_studio_material_asset(
                    renderer, base_mat_id, mo, eff_ov, st
                )
                var just_alloc = False
                var recycled_pbr = False
                if gpu_materials.entity_pbr_mat_ids[i] < 0:
                    while len(gpu_materials.free_pbr_mat_ids) > 0:
                        var cand = gpu_materials.free_pbr_mat_ids.pop()
                        if cand >= 0 and cand < len(renderer.materials):
                            gpu_materials.entity_pbr_mat_ids[i] = cand
                            recycled_pbr = True
                            break
                    if gpu_materials.entity_pbr_mat_ids[i] < 0:
                        # Allocate an isolated slot rather than reusing `mr.material_id` in-place
                        # so shared base materials (e.g. `mat0` on non-Studio entities/meshes) are never clobbered.
                        gpu_materials.entity_pbr_mat_ids[i] = renderer.register_material(ma)
                        just_alloc = True
                var pbr_id = gpu_materials.entity_pbr_mat_ids[i]
                if pbr_id >= 0 and (recycled_pbr or (dirty and not just_alloc)):
                    renderer.update_material_asset_deferred(pbr_id, ma)
                gpu_materials.entity_style_hashes[i] = style_hash
                if rps_cam_opt and pbr_id >= 0:
                    rps_cam_opt.value()[unsafe_offset=0].studio_override_mat_ids[e.to_bits()] = pbr_id


def ecs_sync_smear_and_preview_anim(
    mut world: World,
    resources: Resources,
    mut rps_cam_opt: Optional[Pointer[RenderPluginStateResource, MutAnyOrigin]],
    pie_is_stopped: Bool,
    viewport_anim_preview: Bool,
    mut preview_anim_time: Float32,
    mut last_preview_anim_time: Float32,
    dt: Float32,
):
    # Populate non-destructive smear scales for both Tier-0 and Vulkan extraction
    if rps_cam_opt:
        ref rps_sm = rps_cam_opt.value()[unsafe_offset=0]
        var sm_mask = world.bit_for[StudioStyleComponent]().union(
            world.bit_for[MeshRendererComponent]()
        )
        var sm_ents = world.query_entities(sm_mask)
        for si in range(len(sm_ents)):
            var se = sm_ents[si]
            var st_opt = world.get_ptr[StudioStyleComponent](se)
            if st_opt and st_opt.value()[unsafe_offset=0].smear_stretch != Float32(1.0):
                rps_sm.entity_smear_scales[se.to_bits()] = compute_volume_preserving_smear_scale(
                    st_opt.value()[unsafe_offset=0].smear_stretch
                )

    # Edit-mode viewport idle animation preview (strictly read-only to ECS components & state_hash)
    if pie_is_stopped and viewport_anim_preview and rps_cam_opt:
        var prev_t = preview_anim_time
        var step_dt = max(Float32(0.0), dt)
        last_preview_anim_time = prev_t
        preview_anim_time = prev_t + step_dt
        var anim_cache_opt = resources.get_ptr[AnimAssetCache]()
        if anim_cache_opt and world.component_id[SkeletonComponent]() >= 0:
            ref anim_cache = anim_cache_opt.value()[unsafe_offset=0]
            ref rps_anim = rps_cam_opt.value()[unsafe_offset=0]
            var sk_ents = world.query_entities(world.bit_for[SkeletonComponent]())
            var has_sock_comp = world.component_id[BoneSocketComponent]() >= 0
            var sock_ents = (
                world.query_entities(world.bit_for[BoneSocketComponent]())
                if has_sock_comp
                else List[Entity]()
            )
            for si in range(len(sk_ents)):
                var se = sk_ents[si]
                var sk_opt = world.get_ptr[SkeletonComponent](se)
                if not sk_opt:
                    continue
                ref sk = sk_opt.value()[unsafe_offset=0]
                if sk.model_id == 0:
                    continue
                var m_idx = anim_cache.find_model(sk.model_id)
                if m_idx < 0:
                    continue
                ref model = anim_cache.models[m_idx]
                if len(model.skins) == 0 or len(model.meshes) == 0:
                    continue
                ref skin = model.skins[0]
                var nj = len(skin.joints)
                if nj == 0:
                    continue

                var clip_idx = 0 if len(model.animations) > 0 else -1
                var anim_spd = Float32(1.0)
                var anim_loop = True
                var anim_playing = True
                var ac_opt = world.get_ptr[AnimatorComponent](se)
                if ac_opt:
                    ref ac = ac_opt.value()[unsafe_offset=0]
                    anim_playing = ac.playing
                    anim_loop = ac.loop
                    anim_spd = ac.speed
                    if ac.clip_index >= 0 and ac.clip_index < len(model.animations):
                        clip_idx = ac.clip_index
                    elif ac.clip_name.byte_length() > 0 and len(model.animations) > 0:
                        var tlow = _ecs_ascii_lower(ac.clip_name)
                        for ci in range(len(model.animations)):
                            if model.animations[ci].name == ac.clip_name or _ecs_ascii_lower(model.animations[ci].name) == tlow:
                                clip_idx = ci
                                break
                    elif ac.graph_id != 0:
                        var g_idx = anim_cache.find_graph(ac.graph_id)
                        if g_idx >= 0 and len(anim_cache.graphs[g_idx].states) > 0 and len(model.animations) > 0:
                            var st_idx = max(0, min(len(anim_cache.graphs[g_idx].states) - 1, ac.animator.state if ac.animator.state >= 0 else 0))
                            var g_clip = anim_cache.graphs[g_idx].states[st_idx].clip
                            if g_clip >= 0 and g_clip < len(model.animations):
                                clip_idx = g_clip

                var tmp_skel = sk.skeleton.copy()
                tmp_skel.ensure_topology(model)
                var tmp_pose = tmp_skel.pose.copy()
                if clip_idx >= 0 and clip_idx < len(model.animations):
                    var dur = model.animations[clip_idx].duration
                    var t_prev = (prev_t * anim_spd) if anim_playing else Float32(0.0)
                    var t_cur = (preview_anim_time * anim_spd) if anim_playing else Float32(0.0)
                    if ac_opt and not anim_playing:
                        t_prev = ac_opt.value()[unsafe_offset=0].time
                        t_cur = t_prev
                    if anim_loop and dur > Float32(1.0e-5):
                        t_prev = wrap_time(t_prev, dur)
                        t_cur = wrap_time(t_cur, dur)
                    elif dur > Float32(0.0):
                        t_prev = max(Float32(0.0), min(dur, t_prev))
                        t_cur = max(Float32(0.0), min(dur, t_cur))
                    sample_pose(model, clip_idx, t_prev, tmp_pose)
                    tmp_skel.apply_pose(tmp_pose, model)
                    tmp_skel.update_matrices(model)
                    tmp_skel.snapshot_prev_matrices()
                    sample_pose(model, clip_idx, t_cur, tmp_pose)
                    tmp_skel.apply_pose(tmp_pose, model)
                    tmp_skel.update_matrices(model)
                else:
                    tmp_skel.update_matrices(model)
                    tmp_skel.snapshot_prev_matrices()

                var cur_bones = List[DualQuat](capacity=nj)
                var prev_bones = List[DualQuat](capacity=nj)
                var n_wm = len(tmp_skel.world_matrices)
                var has_prev_wm = len(tmp_skel.prev_world_matrices) == n_wm
                for j in range(nj):
                    var jn = skin.joints[j]
                    var wm = tmp_skel.world_matrices[jn].copy() if (jn >= 0 and jn < n_wm) else Mat4()
                    var pm = (
                        tmp_skel.prev_world_matrices[jn].copy()
                        if (has_prev_wm and jn >= 0 and jn < n_wm)
                        else wm.copy()
                    )
                    var ibm = Mat4()
                    if (j + 1) * 16 <= len(skin.inverse_bind):
                        for k in range(16):
                            ibm.values[k] = skin.inverse_bind[j * 16 + k]
                    cur_bones.append(DualQuat.from_mat4(wm.multiply(ibm)))
                    prev_bones.append(DualQuat.from_mat4(pm.multiply(ibm)))
                if len(model.skins) > 1:
                    rps_anim.preview_skeletons[se.to_bits()] = tmp_skel.copy()
                rps_anim.preview_bone_palettes[se.to_bits()] = cur_bones^
                rps_anim.preview_prev_bone_palettes[se.to_bits()] = prev_bones^

                var sk_place = Placement()
                var lt_sk = world.get_ptr[LocalTransform](se)
                var gt_sk = world.get_ptr[GlobalTransform](se)
                if gt_sk:
                    ref g = gt_sk.value()[unsafe_offset=0]
                    var yrad = det_atan2(
                        Float32(2.0) * (g.rotation.w * g.rotation.y + g.rotation.x * g.rotation.z),
                        Float32(1.0) - Float32(2.0) * (g.rotation.y * g.rotation.y + g.rotation.z * g.rotation.z),
                    )
                    sk_place = Placement(g.translation, g.scale, yrad * (Float32(180.0) / PI))
                elif lt_sk:
                    ref l = lt_sk.value()[unsafe_offset=0]
                    var yrad = det_atan2(
                        Float32(2.0) * (l.rotation.w * l.rotation.y + l.rotation.x * l.rotation.z),
                        Float32(1.0) - Float32(2.0) * (l.rotation.y * l.rotation.y + l.rotation.z * l.rotation.z),
                    )
                    sk_place = Placement(l.translation, l.scale, yrad * (Float32(180.0) / PI))

                for bsi in range(len(sock_ents)):
                    var sock_e = sock_ents[bsi]
                    var bs_opt = world.get_ptr[BoneSocketComponent](sock_e)
                    if bs_opt and bs_opt.value()[unsafe_offset=0].skeleton_entity == se:
                        var tmp_att = bs_opt.value()[unsafe_offset=0].attachment.copy()
                        tmp_att.update(tmp_skel, sk_place)
                        rps_anim.preview_world_transforms[sock_e.to_bits()] = tmp_att.world_matrix.copy()


def ecs_emit_collider_overlay_and_check_lights(
    mut world: World,
    mut resources: Resources,
    emit_ui: Bool,
    show_collider_overlay: Bool,
) -> Bool:
    if emit_ui:
        if show_collider_overlay:
            var rw_col = resources.get_ptr_mut[RenderWorld]()
            if rw_col:
                ref ol = rw_col.value()[unsafe_offset=0].overlay_lines
                var col_line_color = UInt32(0xFF40D8FF)
                var col_mask = world.bit_for[ColliderComponent]()
                var col_ents = world.query_entities(col_mask)
                for ci in range(len(col_ents)):
                    var ce = col_ents[ci]
                    var meta_c = world.get_ptr[StudioEntityMetaComponent](ce)
                    if meta_c and not meta_c.value()[unsafe_offset=0].enabled:
                        continue
                    var c_opt = world.get_ptr[ColliderComponent](ce)
                    if not c_opt:
                        continue
                    ref col = c_opt.value()[unsafe_offset=0]
                    var wpos = Vec3()
                    var wrot = Quat.identity()
                    var gt_c = world.get_ptr[GlobalTransform](ce)
                    if gt_c:
                        wpos = gt_c.value()[unsafe_offset=0].translation
                        wrot = gt_c.value()[unsafe_offset=0].rotation
                    else:
                        var lt_c = world.get_ptr[LocalTransform](ce)
                        if lt_c:
                            wpos = lt_c.value()[unsafe_offset=0].translation
                            wrot = lt_c.value()[unsafe_offset=0].rotation
                    var center = wpos + wrot.rotate(col.local_offset)
                    var rot = (wrot * col.local_rot).normalized()
                    var he = col.half_extents
                    if col.shape == BODY_SHAPE_SPHERE:
                        var r = max(Float32(0.05), col.radius)
                        he = Vec3(r, r, r)
                    elif col.shape == BODY_SHAPE_CAPSULE:
                        var r = max(Float32(0.05), col.radius)
                        he = Vec3(r, max(r, col.half_height + r), r)
                    var c0 = center + rot.rotate(Vec3(-he.x, -he.y, -he.z))
                    var c1 = center + rot.rotate(Vec3( he.x, -he.y, -he.z))
                    var c2 = center + rot.rotate(Vec3( he.x, -he.y,  he.z))
                    var c3 = center + rot.rotate(Vec3(-he.x, -he.y,  he.z))
                    var c4 = center + rot.rotate(Vec3(-he.x,  he.y, -he.z))
                    var c5 = center + rot.rotate(Vec3( he.x,  he.y, -he.z))
                    var c6 = center + rot.rotate(Vec3( he.x,  he.y,  he.z))
                    var c7 = center + rot.rotate(Vec3(-he.x,  he.y,  he.z))
                    ol.add_line(c0, c1, col_line_color, Float32(1.5))
                    ol.add_line(c1, c2, col_line_color, Float32(1.5))
                    ol.add_line(c2, c3, col_line_color, Float32(1.5))
                    ol.add_line(c3, c0, col_line_color, Float32(1.5))
                    ol.add_line(c4, c5, col_line_color, Float32(1.5))
                    ol.add_line(c5, c6, col_line_color, Float32(1.5))
                    ol.add_line(c6, c7, col_line_color, Float32(1.5))
                    ol.add_line(c7, c4, col_line_color, Float32(1.5))
                    ol.add_line(c0, c4, col_line_color, Float32(1.5))
                    ol.add_line(c1, c5, col_line_color, Float32(1.5))
                    ol.add_line(c2, c6, col_line_color, Float32(1.5))
                    ol.add_line(c3, c7, col_line_color, Float32(1.5))

    var has_point_light = False
    var pl_mask = world.bit_for[PointLightComponent]()
    var pl_ents = world.query_entities(pl_mask)
    for i in range(len(pl_ents)):
        var pl_opt = world.get_ptr[PointLightComponent](pl_ents[i])
        if pl_opt and pl_opt.value()[unsafe_offset=0].enabled:
            has_point_light = True
            break
    if not has_point_light:
        var sl_mask = world.bit_for[SpotLightComponent]()
        var sl_ents = world.query_entities(sl_mask)
        for i in range(len(sl_ents)):
            var sl_opt = world.get_ptr[SpotLightComponent](sl_ents[i])
            if sl_opt and sl_opt.value()[unsafe_offset=0].enabled:
                has_point_light = True
                break

    return has_point_light

def ecs_raycast_scene(
    world: World,
    resources: Resources,
    static_bvh_colliders: List[Bvh8MeshCollider],
    has_ground_plane: Bool,
    ground_plane_y: Float32,
    ground_body_id: Int,
    origin: Vec3,
    direction: Vec3,
    max_distance: Float32 = 1000.0,
) -> StudioRaycastHit:
    var best = StudioRaycastHit()
    var d_len = direction.length()
    if d_len <= Float32(1.0e-7) or max_distance <= Float32(0.0):
        return best
    var dir = direction * (Float32(1.0) / d_len)
    best.distance = max_distance

    var phys_opt = resources.get_ptr[PhysicsWorld]()
    var sync_opt = resources.get_ptr[PhysicsSyncStateResource]()
    if phys_opt and sync_opt:
        ref physics = phys_opt.value()[unsafe_offset=0]
        ref sync = sync_opt.value()[unsafe_offset=0]
        var hits = physics.raycast_all(origin, dir, max_distance, ignore_body_id=ground_body_id)
        for hi in range(len(hits)):
            ref h = hits[hi]
            var ent_bits_opt = sync.body_to_entity.get(h.body_id)
            if not ent_bits_opt:
                continue
            var e = Entity.from_bits(ent_bits_opt.value())
            if not world.is_alive(e):
                continue
            var mr_opt = world.get_ptr[MeshRendererComponent](e)
            if mr_opt and not mr_opt.value()[unsafe_offset=0].visible:
                continue
            if h.distance < best.distance:
                best.hit = True
                best.entity_id = Int(e.index)
                best.distance = h.distance
                best.point = h.point
                best.normal = h.normal
            break

    # Also check attached static BVH8 mesh colliders
    for i in range(len(world.entities)):
        if not world.entities[i].alive:
            continue
        var e = Entity(UInt32(i), world.entities[i].generation)
        var meta_opt = world.get_ptr[StudioEntityMetaComponent](e)
        if not meta_opt:
            continue
        ref meta = meta_opt.value()[unsafe_offset=0]
        if meta.collider_kind != COLLIDER_STATIC_MESH or meta.bvh_slot < 0 or meta.bvh_slot >= len(static_bvh_colliders):
            continue
        var mr_opt = world.get_ptr[MeshRendererComponent](e)
        if mr_opt and not mr_opt.value()[unsafe_offset=0].visible:
            continue
        var w_pos = Vec3()
        var w_rot = Quat()
        var w_scl = Vec3(1.0, 1.0, 1.0)
        var gt_opt = world.get_ptr[GlobalTransform](e)
        if gt_opt:
            w_pos = gt_opt.value()[unsafe_offset=0].translation
            w_rot = gt_opt.value()[unsafe_offset=0].rotation
            w_scl = gt_opt.value()[unsafe_offset=0].scale
        var inv_q = w_rot.conjugate()
        var inv_s = Vec3(studio_signed_recip(w_scl.x), studio_signed_recip(w_scl.y), studio_signed_recip(w_scl.z))
        var loc_o_raw = inv_q.rotate(origin - w_pos)
        var loc_o = Vec3(loc_o_raw.x * inv_s.x, loc_o_raw.y * inv_s.y, loc_o_raw.z * inv_s.z)
        var loc_d_raw = inv_q.rotate(dir)
        var loc_d_scaled = Vec3(loc_d_raw.x * inv_s.x, loc_d_raw.y * inv_s.y, loc_d_raw.z * inv_s.z)
        var d_scale = loc_d_scaled.length()
        if d_scale > Float32(1.0e-7):
            var loc_d_u = loc_d_scaled * (Float32(1.0) / d_scale)
            var bhit = static_bvh_colliders[meta.bvh_slot].raycast(loc_o, loc_d_u, best.distance * d_scale)
            if bhit.hit:
                var world_t = bhit.t / d_scale
                if world_t >= Float32(0.0) and world_t < best.distance:
                    best.hit = True
                    best.entity_id = i
                    best.distance = world_t
                    best.point = origin + dir * world_t
                    # Normals transform by the inverse transpose: divide by the (signed) scale.
                    var n_l = Vec3(bhit.normal.x * inv_s.x, bhit.normal.y * inv_s.y, bhit.normal.z * inv_s.z)
                    best.normal = w_rot.rotate(n_l).normalized()

    if has_ground_plane and abs(dir.y) > Float32(1.0e-6):
        var tg = (ground_plane_y - origin.y) / dir.y
        if tg >= Float32(0.0) and tg < best.distance:
            best.hit = True
            best.entity_id = -2
            best.distance = tg
            best.point = origin + dir * tg
            best.normal = Vec3(0.0, 1.0, 0.0)

    return best


def ecs_fill_render_instance_entity_maps(
    resources: Resources,
    mut out_inst_to_entity: List[Int],
    mut out_inst_to_bits: List[UInt64],
):
    """Populates `out_inst_to_entity` / `out_inst_to_bits` matching `FlintAaaVulkanRenderer.draw_instance`
    and Tier-0 `_render_tier0_simd` filtering (`mesh_id >= 0 and mesh_id < mesh_count`, `max_instances`)."""
    out_inst_to_entity.clear()
    out_inst_to_bits.clear()
    var rw_opt = resources.get_ptr[RenderWorld]()
    if not rw_opt:
        return
    ref rw = rw_opt.value()[unsafe_offset=0]
    var rend_opt = resources.get_ptr[ScalableRenderer]()
    var mesh_count = -1
    var max_inst = -1
    if rend_opt and rend_opt.value()[unsafe_offset=0].uses_vulkan():
        ref gpu = rend_opt.value()[unsafe_offset=0].gpu_slot[0]
        mesh_count = len(gpu.geom.meshes)
        max_inst = gpu.max_instances
    elif rend_opt:
        mesh_count = len(rend_opt.value()[unsafe_offset=0].cpu_meshes)
    for i in range(len(rw.instances)):
        if max_inst >= 0 and len(out_inst_to_entity) >= max_inst:
            break
        var mid = rw.instances[i].mesh_id
        if mesh_count >= 0 and (mid < 0 or mid >= mesh_count):
            continue
        var bits = rw.instances[i].entity_id
        var e = Entity.from_bits(bits)
        var count = max(1, rw.instances[i].batch_count)
        if max_inst >= 0:
            count = min(count, max_inst - len(out_inst_to_entity))
        for _ in range(count):
            out_inst_to_entity.append(Int(e.index))
            out_inst_to_bits.append(bits)



def _make_beveled_unit_box_mesh() -> NativeMesh:
    var mb = MeshBuilder(base_color=0xFFE0E6F0, roughness=0.35, metallic=0.15)
    var faces = [
        (Vec3(0, 0, 1), Vec3(1, 0, 0), Vec3(0, 1, 0)),
        (Vec3(0, 0, -1), Vec3(-1, 0, 0), Vec3(0, 1, 0)),
        (Vec3(1, 0, 0), Vec3(0, 0, -1), Vec3(0, 1, 0)),
        (Vec3(-1, 0, 0), Vec3(0, 0, 1), Vec3(0, 1, 0)),
        (Vec3(0, 1, 0), Vec3(1, 0, 0), Vec3(0, 0, -1)),
        (Vec3(0, -1, 0), Vec3(1, 0, 0), Vec3(0, 0, 1)),
    ]
    for fi in range(6):
        var n = faces[fi][0]
        var u = faces[fi][1]
        var v = faces[fi][2]
        var c = n * Float32(0.5)
        var i0 = mb.add_vertex(c - u * Float32(0.5) - v * Float32(0.5), n, 0.0, 1.0)
        var i1 = mb.add_vertex(c + u * Float32(0.5) - v * Float32(0.5), n, 1.0, 1.0)
        var i2 = mb.add_vertex(c + u * Float32(0.5) + v * Float32(0.5), n, 1.0, 0.0)
        var i3 = mb.add_vertex(c - u * Float32(0.5) + v * Float32(0.5), n, 0.0, 0.0)
        mb.add_tri(i0, i1, i2)
        mb.add_tri(i0, i2, i3)
    return mb^.finish()


def build_studio_unit_cube_mesh() -> NativeMesh:
    """A 1 m unit cube centred on the origin (24 vertices, flat per-face normals), so an
    entity's scale is its size and the default 0.5 m box collider matches it."""
    var mb = MeshBuilder(base_color=0xFFFFFFFF, roughness=0.38, metallic=0.10)
    var normals = List[Vec3]()
    normals.append(Vec3(1.0, 0.0, 0.0))
    normals.append(Vec3(-1.0, 0.0, 0.0))
    normals.append(Vec3(0.0, 1.0, 0.0))
    normals.append(Vec3(0.0, -1.0, 0.0))
    normals.append(Vec3(0.0, 0.0, 1.0))
    normals.append(Vec3(0.0, 0.0, -1.0))
    for fi in range(6):
        var n = normals[fi]
        var u = Vec3(0.0, 0.0, 1.0) if abs(n.x) > Float32(0.5) else Vec3(1.0, 0.0, 0.0)
        var v = n.cross(u)  # u x v == n, so (q1 - q0) x (q2 - q0) faces outward
        var c = n * Float32(0.5)
        var hu = u * Float32(0.5)
        var hv = v * Float32(0.5)
        var q0 = mb.add_vertex(c - hu - hv, n, 0.0, 0.0)
        var q1 = mb.add_vertex(c + hu - hv, n, 1.0, 0.0)
        var q2 = mb.add_vertex(c + hu + hv, n, 1.0, 1.0)
        var q3 = mb.add_vertex(c - hu + hv, n, 0.0, 1.0)
        mb.add_tri(q0, q1, q2)
        mb.add_tri(q0, q2, q3)
    return mb^.finish()


def build_studio_reference_grid_mesh(span: Float32 = 36.0, divisions: Int = 24) -> NativeMesh:
    """Builds an engine-neutral architectural slate reference grid floor (`Studio_ReferenceGrid`)."""
    var n = max(4, divisions + 1)
    var step = span / Float32(n - 1)
    var half = span * Float32(0.5)
    var mb = MeshBuilder(base_color=0xFFFFFFFF, roughness=0.58, metallic=0.06)
    for iz in range(n):
        var wz = -half + Float32(iz) * step
        for ix in range(n):
            var wx = -half + Float32(ix) * step
            var checker = ((ix + iz) & 1) == 0
            var col: UInt32 = 0xFF3E4A5C if checker else 0xFF2B3544
            _ = mb.add_vertex(
                Vec3(wx, 0.0, wz),
                Vec3(0.0, 1.0, 0.0),
                Float32(ix) * Float32(0.25),
                Float32(iz) * Float32(0.25),
                col,
            )
    for iz in range(n - 1):
        for ix in range(n - 1):
            var i00 = iz * n + ix
            var i10 = i00 + 1
            var i01 = (iz + 1) * n + ix
            var i11 = i01 + 1
            mb.add_tri(i00, i01, i10)
            mb.add_tri(i10, i01, i11)
    return mb^.finish()


def build_subd_material_orb(radius: Float32 = 0.88, levels: Int = 3) -> NativeMesh:
    """Builds an engine-neutral Catmull-Clark Subdivision PBR Material Preview Orb (`SubD_MaterialOrb`)
    with semi-sharp equatorial & base-pedestal studio creases."""
    var cage = SubdCage()
    var s = radius * Float32(1.18)
    var v0 = cage.add_vert(Vec3(-s, -s * Float32(0.92),  s))
    var v1 = cage.add_vert(Vec3( s, -s * Float32(0.92),  s))
    var v2 = cage.add_vert(Vec3( s,  s,  s))
    var v3 = cage.add_vert(Vec3(-s,  s,  s))
    var v4 = cage.add_vert(Vec3(-s, -s * Float32(0.92), -s))
    var v5 = cage.add_vert(Vec3( s, -s * Float32(0.92), -s))
    var v6 = cage.add_vert(Vec3( s,  s, -s))
    var v7 = cage.add_vert(Vec3(-s,  s, -s))

    cage.add_quad(v0, v1, v2, v3)
    cage.add_quad(v5, v4, v7, v6)
    cage.add_quad(v1, v5, v6, v2)
    cage.add_quad(v4, v0, v3, v7)
    cage.add_quad(v3, v2, v6, v7)
    cage.add_quad(v4, v5, v1, v0)

    cage.set_edge_sharpness(v4, v5, Float32(2.2))
    cage.set_edge_sharpness(v5, v1, Float32(2.2))
    cage.set_edge_sharpness(v1, v0, Float32(2.2))
    cage.set_edge_sharpness(v0, v4, Float32(2.2))
    return subdivide_to_mesh(cage, levels=max(2, min(4, levels)), split_sharp_threshold=Float32(1.6))


def build_subd_catmull_torus(
    major_r: Float32 = 0.82,
    minor_r: Float32 = 0.30,
    levels: Int = 2,
) -> NativeMesh:
    """Builds an engine-neutral `12x8` Catmull-Clark Subdivision Torus (`SubD_CatmullTorus`)."""
    comptime NU: Int = 12
    comptime NV: Int = 8
    var cage = SubdCage()
    var two_pi = Float32(6.28318530718)
    for iu in range(NU):
        var u = Float32(iu) * two_pi / Float32(NU)
        var cu = cos(u)
        var su = sin(u)
        for iv in range(NV):
            var v = Float32(iv) * two_pi / Float32(NV)
            var rr = major_r + minor_r * cos(v)
            var yy = minor_r * sin(v)
            _ = cage.add_vert(Vec3(rr * cu, yy, rr * su))

    for iu in range(NU):
        var iu1 = (iu + 1) % NU
        for iv in range(NV):
            var iv1 = (iv + 1) % NV
            var a = iu * NV + iv
            var b = iu * NV + iv1
            var c = iu1 * NV + iv1
            var d = iu1 * NV + iv
            cage.add_quad(a, b, c, d)
            if iv == 0 or iv == (NV // 2):
                cage.set_edge_sharpness(a, d, Float32(1.35))
    return subdivide_to_mesh(cage, levels=max(1, min(3, levels)), split_sharp_threshold=Float32(1.8))


def generate_procedural_forge_model(preset: String, seed: Int = 1) -> NativeModel:
    """Generates an engine-neutral `NativeModel` via `flint.procedural` (`subd`, `arch_kit`, `foliage`)."""
    var mdl = NativeModel()
    if preset == "material_orb" or preset == "orb" or preset == "SubD_MaterialOrb":
        mdl.meshes.append(build_subd_material_orb())
    elif preset == "catmull_torus" or preset == "torus" or preset == "SubD_CatmullTorus":
        mdl.meshes.append(build_subd_catmull_torus())
    elif preset == "arch_bay" or preset == "colonnade" or preset == "ArchKit_Colonnade":
        mdl.meshes.append(build_colonnade_arcade_bay(6.0, 4.8, 2.4))
    elif preset == "reference_grid" or preset == "grid" or preset == "Studio_ReferenceGrid":
        mdl.meshes.append(build_studio_reference_grid_mesh())
    elif preset == "foliage_sample" or preset == "pine" or preset == "Botanical_FoliageSample":
        var tree = build_botanical_pine(max(1, seed), 5.4)
        mdl.meshes.append(tree[0].copy())
        mdl.meshes.append(tree[1].copy())
    elif preset == "oak":
        var tree = build_botanical_oak(max(1, seed), 6.0)
        mdl.meshes.append(tree[0].copy())
        mdl.meshes.append(tree[1].copy())
    elif preset == "bollard":
        mdl.meshes.append(build_street_bollard_and_grate())
    else:
        mdl.meshes.append(_make_beveled_unit_box_mesh())
    return mdl^


def bake_procedural_to_glb(preset: String, output_glb_path: String, seed: Int = 1) -> Tuple[Bool, Int, Int, Int]:
    """Generates `preset` via Procedural Forge and serializes a binary glTF 2.0 `.glb` to `output_glb_path`.
    Returns `(ok, vertex_count, triangle_count, glb_byte_size)`."""
    var mdl = generate_procedural_forge_model(preset, seed)
    var v_sum = 0
    var t_sum = 0
    for i in range(len(mdl.meshes)):
        v_sum += mdl.meshes[i].vertex_count()
        t_sum += len(mdl.meshes[i].indices) // 3
    var glb_bytes = encode_native_glb(mdl)
    var ok = True
    if output_glb_path.byte_length() > 0:
        ok = write_native_glb(output_glb_path, mdl)
    return (ok, v_sum, t_sum, len(glb_bytes))


# ============================================================================
# 6. Docked `Flint Studio` Editor UI (`UiContext` + `DockSpace` -> `UiDrawList`)
# ============================================================================

def _fmt_f32_2dp(v: Float32) -> String:
    if isnan(v):
        return "nan"
    if isinf(v):
        return "-inf" if v < Float32(0.0) else "inf"
    var neg = v < Float32(0.0)
    var av = -v if neg else v
    if abs(Float64(av)) >= 1.0e15:
        return ("-" if neg else "") + String(av)
    var scaled = Int(av * Float32(100.0) + Float32(0.5))
    if scaled == 0:
        neg = False
    var whole = scaled // 100
    var frac = scaled % 100
    var sign = "-" if neg else ""
    var fstr = ("0" + String(frac)) if frac < 10 else String(frac)
    return sign + String(whole) + "." + fstr


def _quat_to_euler_deg(q_in: Quat) -> Vec3:
    var q = q_in.normalized()
    var rad_to_deg = Float32(180.0) / PI
    var sinr_cosp = Float32(2.0) * (q.w * q.x + q.y * q.z)
    var cosr_cosp = Float32(1.0) - Float32(2.0) * (q.x * q.x + q.y * q.y)
    var rx = det_atan2(sinr_cosp, cosr_cosp) * rad_to_deg

    var sinp = max(Float32(-1.0), min(Float32(1.0), Float32(2.0) * (q.w * q.y - q.z * q.x)))
    var ry = asin(sinp) * rad_to_deg

    var siny_cosp = Float32(2.0) * (q.w * q.z + q.x * q.y)
    var cosy_cosp = Float32(1.0) - Float32(2.0) * (q.y * q.y + q.z * q.z)
    var rz = det_atan2(siny_cosp, cosy_cosp) * rad_to_deg
    return Vec3(rx, ry, rz)


def _euler_deg_to_quat(deg: Vec3) -> Quat:
    var half_d2r = (PI / Float32(180.0)) * Float32(0.5)
    var cx = cos(deg.x * half_d2r)
    var sx = sin(deg.x * half_d2r)
    var cy = cos(deg.y * half_d2r)
    var sy = sin(deg.y * half_d2r)
    var cz = cos(deg.z * half_d2r)
    var sz = sin(deg.z * half_d2r)
    return Quat(
        sx * cy * cz - cx * sy * sz,
        cx * sy * cz + sx * cy * sz,
        cx * cy * sz - sx * sy * cz,
        cx * cy * cz + sx * sy * sz,
    ).normalized()



struct StudioSemanticHealth(Copyable, Movable):
    """Live spatial health audit shared between `scene.inspect_semantic`, `AgentCritic`, and `studio.ratchet_verify`."""
    var entity_count: Int
    var floating_count: Int
    var buried_count: Int
    var penetration_count: Int
    var nav_walkable_count: Int
    var nav_walkable_ratio: Float32
    var offending_editor_ids: List[UInt64]
    var offending_reasons: List[String]

    def __init__(out self):
        self.entity_count = 0
        self.floating_count = 0
        self.buried_count = 0
        self.penetration_count = 0
        self.nav_walkable_count = 0
        self.nav_walkable_ratio = Float32(1.0)
        self.offending_editor_ids = List[UInt64]()
        self.offending_reasons = List[String]()

    def __init__(out self, *, copy: Self):
        self.entity_count = copy.entity_count
        self.floating_count = copy.floating_count
        self.buried_count = copy.buried_count
        self.penetration_count = copy.penetration_count
        self.nav_walkable_count = copy.nav_walkable_count
        self.nav_walkable_ratio = copy.nav_walkable_ratio
        self.offending_editor_ids = copy.offending_editor_ids.copy()
        self.offending_reasons = copy.offending_reasons.copy()


def ecs_entity_world_aabb(entities: List[StudioEntityView], eid: Int) -> Tuple[Vec3, Vec3]:
    ref e = entities[eid]
    var hx = max(Float32(0.01), abs(e.collider_half_extents.x * e.scale.x))
    var hy = max(Float32(0.01), abs(e.collider_half_extents.y * e.scale.y))
    var hz = max(Float32(0.01), abs(e.collider_half_extents.z * e.scale.z))
    var he = Vec3(hx, hy, hz)
    return (e.translation - he, e.translation + he)


@no_inline
def ecs_compute_semantic_health(
    world: World,
    resources: Resources,
    entities: List[StudioEntityView],
    has_ground_plane: Bool,
    ground_plane_y: Float32,
) -> StudioSemanticHealth:
    """Computes live floating, penetration, buried, and NavMesh walkability counts directly from Studio entities."""
    var out = StudioSemanticHealth()
    var phys_opt = resources.get_ptr[PhysicsWorld]()
    var sync_opt = resources.get_ptr[PhysicsSyncStateResource]()
    var nav_opt = resources.get_ptr[NavPluginStateResource]()
    var has_nav = Bool(nav_opt) and nav_opt.value()[unsafe_offset=0].navmesh.poly_count() > 0

    var eids = List[Int]()
    var aabb_mins = List[Vec3]()
    var aabb_maxs = List[Vec3]()
    var body_ids = List[Int]()
    var is_trig = List[Bool]()

    for i in range(len(entities)):
        ref e = entities[i]
        if not e.alive or not e.enabled:
            continue
        var ent_h = (Entity(UInt32(i), world.entities[i].generation) if (i >= 0 and i < len(world.entities) and world.entities[i].alive) else Entity())
        var is_light = ent_h.valid() and (
            world.has[PointLightComponent](ent_h) or world.has[SpotLightComponent](ent_h)
        )
        if is_light:
            continue
        var ab = ecs_entity_world_aabb(entities, i)
        var bid = -1
        if sync_opt and ent_h.valid():
            var s_opt = sync_opt.value()[unsafe_offset=0].entity_to_slot.get(ent_h.to_bits())
            if s_opt and s_opt.value() >= 0 and s_opt.value() < len(sync_opt.value()[unsafe_offset=0].tracked):
                bid = sync_opt.value()[unsafe_offset=0].tracked[s_opt.value()].body_id
        var trig = e.is_trigger
        if not trig and ent_h.valid():
            var col_p = world.get_ptr[ColliderComponent](ent_h)
            if col_p and col_p.value()[unsafe_offset=0].is_trigger:
                trig = True
        eids.append(i)
        aabb_mins.append(ab[0])
        aabb_maxs.append(ab[1])
        body_ids.append(bid)
        is_trig.append(trig)

    out.entity_count = len(eids)
    for k in range(len(eids)):
        var eid = eids[k]
        ref e = entities[eid]
        var lo = aabb_mins[k]
        var hi = aabb_maxs[k]
        var ctr = (lo + hi) * Float32(0.5)
        var best_gap = Float32(1.0e9)
        if phys_opt:
            var phit = phys_opt.value()[unsafe_offset=0].raycast(
                Vec3(ctr.x, lo.y + Float32(0.02), ctr.z),
                Vec3(0.0, -1.0, 0.0),
                Float32(500.0),
                ignore_body_id=body_ids[k],
            )
            if phit.hit:
                var g = max(Float32(0.0), phit.distance - Float32(0.02))
                if g < best_gap:
                    best_gap = g
        for j in range(len(eids)):
            if j == k or is_trig[j]:
                continue
            var olo = aabb_mins[j]
            var ohi = aabb_maxs[j]
            if ctr.x >= olo.x and ctr.x <= ohi.x and ctr.z >= olo.z and ctr.z <= ohi.z:
                if ohi.y <= lo.y + Float32(0.025):
                    var g = max(Float32(0.0), lo.y - ohi.y)
                    if g < best_gap:
                        best_gap = g
        if has_ground_plane and ground_plane_y <= lo.y + Float32(0.025):
            var gg = max(Float32(0.0), lo.y - ground_plane_y)
            if gg < best_gap:
                best_gap = gg
        if not is_trig[k]:
            var has_support = best_gap < Float32(1.0e8)
            if (not has_support) or best_gap > Float32(0.02):
                out.floating_count += 1
                out.offending_editor_ids.append(_ecs_editor_id_of(world, eid))
                out.offending_reasons.append(e.name + " floating above support")
            if has_ground_plane and lo.y < ground_plane_y - Float32(0.02):
                out.buried_count += 1
        if has_nav:
            var np = nav_opt.value()[unsafe_offset=0].navmesh.find_nearest_poly(Vec3(ctr.x, lo.y, ctr.z), Float32(2.5))
            if np[0] >= 0:
                out.nav_walkable_count += 1

    if has_nav and len(eids) > 0:
        out.nav_walkable_ratio = Float32(out.nav_walkable_count) / Float32(len(eids))
    else:
        out.nav_walkable_ratio = Float32(1.0)

    for i in range(len(eids)):
        if is_trig[i]:
            continue
        for j in range(i + 1, len(eids)):
            if is_trig[j]:
                continue
            var ox = min(aabb_maxs[i].x, aabb_maxs[j].x) - max(aabb_mins[i].x, aabb_mins[j].x)
            var oy = min(aabb_maxs[i].y, aabb_maxs[j].y) - max(aabb_mins[i].y, aabb_mins[j].y)
            var oz = min(aabb_maxs[i].z, aabb_maxs[j].z) - max(aabb_mins[i].z, aabb_mins[j].z)
            if ox > Float32(0.005) and oy > Float32(0.005) and oz > Float32(0.005):
                out.penetration_count += 1
                out.offending_editor_ids.append(_ecs_editor_id_of(world, eids[i]))
                out.offending_reasons.append(
                    entities[eids[i]].name + " penetrates " + entities[eids[j]].name
                )
    return out^

def ecs_apply_art_env_to_renderer(mut resources: Resources, art_env: StudioArtEnvState):
    var rend_opt = resources.get_ptr_mut[ScalableRenderer]()
    if not rend_opt:
        return
    ref ren = rend_opt.value()[unsafe_offset=0]
    if not art_env.has_override:
        ren.sky_top_rgb = UInt32(0x101828)
        ren.sky_bottom_rgb = UInt32(0x1E2D46)
        if ren.uses_vulkan():
            ref gpu = ren.gpu_slot[0]
            gpu.upload_ibl_environment(
                bake_bc6h_ibl_cubemap_and_sh9(
                    SkyDomeParams(uniform_furnace=False),
                    base_dim=gpu.env_cube_dim,
                    mip_levels=gpu.env_mip_levels,
                )
            )
            # The upload replaced the atmosphere's cubemap. A rollback can
            # restore the same sun direction, so the angle test alone cannot
            # detect that the default sky lighting must be baked again.
            gpu.sota_atmo.ibl_valid = False
            gpu.enable_aerial_perspective = False
            gpu.aerial_sigma_ext = Vec3()
            gpu.aerial_r_term = Vec3()
            gpu.aerial_m_term = Vec3()
            gpu.aerial_mie_g = Float32(0.80)
            gpu.enable_froxel_fog = False
            gpu.fog_density = Float32(0.008)
            gpu.fog_height_falloff = Float32(0.08)
            gpu.fog_anisotropy_g = Float32(0.72)
            gpu.fog_base_height_y = Float32(0.0)
            gpu.fog_albedo = Vec3(0.88, 0.91, 0.96)
            gpu.froxel_far_z = Float32(180.0)
            gpu.enable_gpu_rain = False
            gpu.rain_intensity = Float32(0.0)
            gpu.weather_wetness = Float32(0.0)
            gpu.wind_velocity = Vec3(2.2, -0.4, 1.3)
            gpu.bloom_intensity = Float32(0.0)
            gpu.bloom_threshold = Float32(0.0)
            gpu.glare_streak_strength = Float32(0.0)
            gpu.grade_saturation = Float32(1.0)
            gpu.grade_contrast = Float32(1.0)
            gpu.camera_lens.vignette_strength = Float32(0.0)
            gpu.sun_shadow_softness = Float32(0.005)
            gpu.exposure = Float32(1.0)
            gpu.ibl_intensity = Float32(1.0)
            gpu.sun_dir = Vec3(0.38, 0.80, -0.46).normalized()
            gpu.sun_radiance = Vec3(3.2, 3.0, 2.75)
            gpu.cloud_coverage = Float32(0.0)
            gpu.star_intensity = Float32(0.0)
            gpu.sky_zenith_clear = Vec3(0.0, 0.0, 0.0)
            gpu.sky_horizon_clear = Vec3(0.0, 0.0, 0.0)
        var rw_def = resources.get_ptr_mut[RenderWorld]()
        if rw_def:
            rw_def.value()[unsafe_offset=0].sun_dir = Vec3(0.38, 0.80, -0.46).normalized()
            rw_def.value()[unsafe_offset=0].sun_radiance = Vec3(3.2, 3.0, 2.75)
            rw_def.value()[unsafe_offset=0].ibl_intensity = Float32(1.0)
            rw_def.value()[unsafe_offset=0].camera.exposure = Float32(1.08)
        return

    ref ae = art_env
    if ae.use_custom_sky_dome:
        if ren.uses_vulkan():
            ref gpu = ren.gpu_slot[0]
            var dome = SkyDomeParams()
            dome.zenith_rgb = ae.sky_zenith_rgb
            dome.horizon_rgb = ae.sky_horizon_rgb
            dome.ground_rgb = ae.sky_ground_rgb
            dome.sun_dir = ae.sun_dir
            dome.sun_lobe_rgb = ae.sky_sun_lobe_rgb
            var ibl = bake_bc6h_ibl_cubemap_and_sh9(
                dome, base_dim=gpu.env_cube_dim, mip_levels=gpu.env_mip_levels
            )
            gpu.upload_ibl_environment(ibl)
            gpu.enable_aerial_perspective = ae.enable_aerial
            gpu.sky_zenith_clear = ae.sky_zenith_rgb
            gpu.sky_horizon_clear = ae.sky_horizon_rgb
            gpu.cloud_coverage = ae.cloud_coverage
            gpu.star_intensity = ae.star_intensity
    else:
        var atmo = BrunetonAtmosphereParams(
            sun_dir=ae.sun_dir,
            turbidity=ae.turbidity,
            solar_intensity=ae.solar_intensity,
            aerial_km_per_unit=ae.aerial_km_per_unit,
            cloud_coverage=ae.cloud_coverage,
            star_intensity=ae.star_intensity,
        )
        atmo.ground_albedo = ae.ground_albedo
        ren.set_bruneton_atmosphere(atmo, enable_aerial=ae.enable_aerial)

    ren.sky_top_rgb = ae.sky_top_rgb
    ren.sky_bottom_rgb = ae.sky_bottom_rgb
    if ren.uses_vulkan():
        ref gpu = ren.gpu_slot[0]
        if ae.mood_name == "moonlit_fog":
            gpu.sky_zenith_clear = ae.sky_zenith_rgb
            gpu.sky_horizon_clear = ae.sky_horizon_rgb
        gpu.enable_froxel_fog = ae.enable_froxel_fog
        gpu.fog_density = ae.fog_density
        gpu.fog_height_falloff = ae.fog_height_falloff
        gpu.fog_anisotropy_g = ae.fog_anisotropy_g
        gpu.fog_base_height_y = ae.fog_base_height_y
        gpu.fog_albedo = ae.fog_albedo
        gpu.froxel_far_z = ae.froxel_far_z
        gpu.enable_gpu_rain = ae.enable_gpu_rain
        gpu.rain_intensity = ae.rain_intensity
        gpu.weather_wetness = ae.weather_wetness
        gpu.wind_velocity = ae.wind_velocity
        gpu.bloom_intensity = ae.bloom_intensity
        gpu.bloom_threshold = ae.bloom_threshold
        gpu.glare_streak_strength = ae.glare_streak_strength
        gpu.grade_saturation = ae.grade_saturation
        gpu.grade_contrast = ae.grade_contrast
        gpu.camera_lens.vignette_strength = ae.vignette_strength
        gpu.sun_shadow_softness = ae.sun_shadow_softness
        gpu.sun_dir = ae.sun_dir
        gpu.sun_radiance = ae.sun_radiance
        gpu.ibl_intensity = ae.ibl_intensity
        gpu.exposure = ae.exposure
        gpu.cloud_coverage = ae.cloud_coverage
        gpu.star_intensity = ae.star_intensity
    var rw_opt = resources.get_ptr_mut[RenderWorld]()
    if rw_opt:
        rw_opt.value()[unsafe_offset=0].sun_dir = ae.sun_dir
        rw_opt.value()[unsafe_offset=0].sun_radiance = ae.sun_radiance
        rw_opt.value()[unsafe_offset=0].ibl_intensity = ae.ibl_intensity
        rw_opt.value()[unsafe_offset=0].camera.exposure = ae.exposure

def ecs_build_mood_preset(preset: String) -> Tuple[Bool, StudioArtEnvState]:
    """Applies one of the 6 Creative 3D mood presets (`golden_hour`, `overcast_studio`, `neon_rain`,
    `moonlit_fog`, `stylized_meadow`, `void_gallery`), matching `Stage3D.mood`."""
    var eff = String(preset.strip()).lower()
    if (
        eff != "golden_hour"
        and eff != "overcast_studio"
        and eff != "neon_rain"
        and eff != "moonlit_fog"
        and eff != "stylized_meadow"
        and eff != "void_gallery"
    ):
        return (False, StudioArtEnvState())

    var ae = StudioArtEnvState()
    ae.has_override = True
    ae.mood_name = eff
    if eff == "overcast_studio":
        ae.sun_dir = Vec3(0.28, 0.88, -0.38).normalized()
        ae.turbidity = Float32(2.2)
        ae.solar_intensity = Float32(2.4)
        ae.aerial_km_per_unit = Float32(0.004)
        ae.cloud_coverage = Float32(0.88)
        ae.star_intensity = Float32(0.0)
        ae.ground_albedo = Vec3(0.22, 0.22, 0.23)
        ae.enable_aerial = True
        ae.use_custom_sky_dome = False
        ae.sky_top_rgb = UInt32(0x7A8794)
        ae.sky_bottom_rgb = UInt32(0xBAC4CE)
        ae.enable_froxel_fog = True
        ae.fog_density = Float32(0.004)
        ae.fog_height_falloff = Float32(0.04)
        ae.fog_anisotropy_g = Float32(0.35)
        ae.fog_base_height_y = Float32(0.0)
        ae.fog_albedo = Vec3(0.76, 0.80, 0.85)
        ae.froxel_far_z = Float32(140.0)
        ae.enable_gpu_rain = False
        ae.rain_intensity = Float32(0.0)
        ae.weather_wetness = Float32(0.0)
        ae.wind_velocity = Vec3(0.0, 0.0, 0.0)
        ae.bloom_intensity = Float32(0.04)
        ae.bloom_threshold = Float32(1.10)
        ae.glare_streak_strength = Float32(0.0)
        ae.grade_saturation = Float32(0.95)
        ae.grade_contrast = Float32(0.98)
        ae.vignette_strength = Float32(0.08)
        ae.sun_shadow_softness = Float32(0.045)
        ae.sun_radiance = Vec3(1.35, 1.38, 1.42)
        ae.ibl_intensity = Float32(1.35)
        ae.exposure = Float32(1.00)
    elif eff == "neon_rain":
        ae.sun_dir = Vec3(-0.32, 0.35, -0.88).normalized()
        ae.turbidity = Float32(1.6)
        ae.solar_intensity = Float32(0.45)
        ae.aerial_km_per_unit = Float32(0.005)
        ae.cloud_coverage = Float32(0.55)
        ae.star_intensity = Float32(0.0)
        ae.ground_albedo = Vec3(0.02, 0.02, 0.03)
        ae.enable_aerial = False
        ae.use_custom_sky_dome = True
        ae.sky_zenith_rgb = Vec3(0.025, 0.035, 0.085)
        ae.sky_horizon_rgb = Vec3(0.08, 0.055, 0.14)
        ae.sky_ground_rgb = Vec3(0.02, 0.02, 0.03)
        ae.sky_sun_lobe_rgb = Vec3(0.4, 0.5, 0.9)
        ae.sky_top_rgb = UInt32(0x0B1024)
        ae.sky_bottom_rgb = UInt32(0x221638)
        ae.enable_froxel_fog = True
        ae.fog_density = Float32(0.014)
        ae.fog_height_falloff = Float32(0.09)
        ae.fog_anisotropy_g = Float32(0.68)
        ae.fog_base_height_y = Float32(0.0)
        ae.fog_albedo = Vec3(0.22, 0.28, 0.42)
        ae.froxel_far_z = Float32(120.0)
        ae.enable_gpu_rain = True
        ae.rain_intensity = Float32(0.85)
        ae.weather_wetness = Float32(0.92)
        ae.wind_velocity = Vec3(1.8, -0.6, 0.9)
        ae.bloom_intensity = Float32(0.28)
        ae.bloom_threshold = Float32(0.65)
        ae.glare_streak_strength = Float32(0.22)
        ae.grade_saturation = Float32(1.18)
        ae.grade_contrast = Float32(1.12)
        ae.vignette_strength = Float32(0.28)
        ae.sun_shadow_softness = Float32(0.020)
        ae.sun_radiance = Vec3(0.28, 0.38, 0.68)
        ae.ibl_intensity = Float32(0.48)
        ae.exposure = Float32(1.18)
    elif eff == "moonlit_fog":
        ae.sun_dir = Vec3(-0.28, 0.44, -0.85).normalized()
        ae.turbidity = Float32(1.10)
        ae.solar_intensity = Float32(0.85)
        ae.aerial_km_per_unit = Float32(0.006)
        ae.cloud_coverage = Float32(0.22)
        ae.star_intensity = Float32(1.25)
        ae.ground_albedo = Vec3(0.04, 0.05, 0.08)
        ae.enable_aerial = True
        ae.use_custom_sky_dome = False
        ae.sky_zenith_rgb = Vec3(0.012, 0.020, 0.055)
        ae.sky_horizon_rgb = Vec3(0.045, 0.065, 0.125)
        ae.sky_top_rgb = UInt32(0x081126)
        ae.sky_bottom_rgb = UInt32(0x1D2E4D)
        ae.enable_froxel_fog = True
        ae.fog_density = Float32(0.022)
        ae.fog_height_falloff = Float32(0.14)
        ae.fog_anisotropy_g = Float32(0.76)
        ae.fog_base_height_y = Float32(0.0)
        ae.fog_albedo = Vec3(0.42, 0.54, 0.78)
        ae.froxel_far_z = Float32(110.0)
        ae.enable_gpu_rain = False
        ae.rain_intensity = Float32(0.0)
        ae.weather_wetness = Float32(0.15)
        ae.wind_velocity = Vec3(0.0, 0.0, 0.0)
        ae.bloom_intensity = Float32(0.16)
        ae.bloom_threshold = Float32(0.75)
        ae.glare_streak_strength = Float32(0.06)
        ae.grade_saturation = Float32(0.88)
        ae.grade_contrast = Float32(1.08)
        ae.vignette_strength = Float32(0.26)
        ae.sun_shadow_softness = Float32(0.015)
        ae.sun_radiance = Vec3(0.42, 0.55, 0.92)
        ae.ibl_intensity = Float32(0.42)
        ae.exposure = Float32(1.22)
    elif eff == "stylized_meadow":
        ae.sun_dir = Vec3(0.38, 0.76, 0.52).normalized()
        ae.turbidity = Float32(0.85)
        ae.solar_intensity = Float32(6.2)
        ae.aerial_km_per_unit = Float32(0.0035)
        ae.cloud_coverage = Float32(0.42)
        ae.star_intensity = Float32(0.0)
        ae.ground_albedo = Vec3(0.16, 0.24, 0.12)
        ae.enable_aerial = True
        ae.use_custom_sky_dome = False
        ae.sky_top_rgb = UInt32(0x3478C6)
        ae.sky_bottom_rgb = UInt32(0xA8D4F5)
        ae.enable_froxel_fog = True
        ae.fog_density = Float32(0.0025)
        ae.fog_height_falloff = Float32(0.05)
        ae.fog_anisotropy_g = Float32(0.65)
        ae.fog_base_height_y = Float32(0.0)
        ae.fog_albedo = Vec3(0.75, 0.88, 1.0)
        ae.froxel_far_z = Float32(220.0)
        ae.enable_gpu_rain = False
        ae.rain_intensity = Float32(0.0)
        ae.weather_wetness = Float32(0.0)
        ae.wind_velocity = Vec3(0.0, 0.0, 0.0)
        ae.bloom_intensity = Float32(0.08)
        ae.bloom_threshold = Float32(0.95)
        ae.glare_streak_strength = Float32(0.0)
        ae.grade_saturation = Float32(1.20)
        ae.grade_contrast = Float32(1.04)
        ae.vignette_strength = Float32(0.10)
        ae.sun_shadow_softness = Float32(0.008)
        ae.sun_radiance = Vec3(3.8, 3.65, 3.35)
        ae.ibl_intensity = Float32(1.18)
        ae.exposure = Float32(1.02)
    elif eff == "void_gallery":
        ae.sun_dir = Vec3(0.42, 0.74, -0.52).normalized()
        ae.turbidity = Float32(1.0)
        ae.solar_intensity = Float32(2.8)
        ae.cloud_coverage = Float32(0.0)
        ae.star_intensity = Float32(0.0)
        ae.enable_aerial = False
        ae.use_custom_sky_dome = True
        ae.sky_zenith_rgb = Vec3(0.035, 0.038, 0.045)
        ae.sky_horizon_rgb = Vec3(0.065, 0.070, 0.082)
        ae.sky_ground_rgb = Vec3(0.025, 0.025, 0.028)
        ae.sky_sun_lobe_rgb = Vec3(1.8, 1.75, 1.65)
        ae.sky_top_rgb = UInt32(0x14161B)
        ae.sky_bottom_rgb = UInt32(0x22262E)
        ae.enable_froxel_fog = False
        ae.fog_density = Float32(0.0)
        ae.enable_gpu_rain = False
        ae.rain_intensity = Float32(0.0)
        ae.weather_wetness = Float32(0.0)
        ae.wind_velocity = Vec3(0.0, 0.0, 0.0)
        ae.bloom_intensity = Float32(0.05)
        ae.bloom_threshold = Float32(1.05)
        ae.glare_streak_strength = Float32(0.0)
        ae.grade_saturation = Float32(1.00)
        ae.grade_contrast = Float32(1.05)
        ae.vignette_strength = Float32(0.22)
        ae.sun_shadow_softness = Float32(0.010)
        ae.sun_radiance = Vec3(2.8, 2.75, 2.65)
        ae.ibl_intensity = Float32(0.62)
        ae.exposure = Float32(1.00)
    else:
        # golden_hour
        ae.sun_dir = Vec3(0.45, 0.22, 0.87).normalized()
        ae.turbidity = Float32(1.35)
        ae.solar_intensity = Float32(7.5)
        ae.aerial_km_per_unit = Float32(0.008)
        ae.cloud_coverage = Float32(0.35)
        ae.star_intensity = Float32(0.0)
        ae.ground_albedo = Vec3(0.20, 0.14, 0.09)
        ae.enable_aerial = True
        ae.use_custom_sky_dome = False
        ae.sky_top_rgb = UInt32(0x2B4878)
        ae.sky_bottom_rgb = UInt32(0xF29F58)
        ae.enable_froxel_fog = True
        ae.fog_density = Float32(0.0022)
        ae.fog_height_falloff = Float32(0.12)
        ae.fog_anisotropy_g = Float32(0.78)
        ae.fog_base_height_y = Float32(-0.5)
        ae.fog_albedo = Vec3(1.0, 0.78, 0.55)
        ae.froxel_far_z = Float32(180.0)
        ae.enable_gpu_rain = False
        ae.rain_intensity = Float32(0.0)
        ae.weather_wetness = Float32(0.0)
        ae.wind_velocity = Vec3(0.0, 0.0, 0.0)
        ae.bloom_intensity = Float32(0.14)
        ae.bloom_threshold = Float32(0.85)
        ae.glare_streak_strength = Float32(0.08)
        ae.grade_saturation = Float32(1.10)
        ae.grade_contrast = Float32(1.06)
        ae.vignette_strength = Float32(0.18)
        ae.sun_shadow_softness = Float32(0.012)
        ae.sun_radiance = Vec3(4.8, 2.55, 0.95)
        ae.ibl_intensity = Float32(1.10)
        ae.exposure = Float32(1.05)

    return (True, ae^)

def ecs_sync_proc_materials_to_gpu(
    mut resources: Resources,
    mut proc_materials: Dict[String, StudioCachedProcMaterial],
):
    var rend_opt = resources.get_ptr_mut[ScalableRenderer]()
    if not rend_opt:
        return
    ref renderer = rend_opt.value()[unsafe_offset=0]
    if not renderer.uses_vulkan():
        return
    var keys = List[String]()
    for item in proc_materials.items():
        if not item.value.textures_uploaded_gpu:
            keys.append(item.key)
    for ki in range(len(keys)):
        var k = keys[ki]
        var entry_opt = proc_materials.get(k)
        if not entry_opt:
            continue
        var entry = entry_opt.value().copy()
        var mid = entry.mat_id
        if mid < 0 or mid >= len(renderer.materials):
            continue
        ref sm = entry.stage_mat
        var ma = sm.asset.copy()
        var uploaded_cc0_tex = False
        if sm.pending_albedo_w > 0 and sm.pending_albedo_h > 0 and len(sm.pending_albedo_px) >= sm.pending_albedo_w * sm.pending_albedo_h:
            var slot = renderer.upload_procedural_texture(
                sm.pending_albedo_px, sm.pending_albedo_w, sm.pending_albedo_h, 0, srgb=True, generate_mips=True
            )
            if slot >= 0:
                ma.set_albedo_slot(slot)
                uploaded_cc0_tex = True
        if sm.pending_normal_w > 0 and sm.pending_normal_h > 0 and len(sm.pending_normal_px) >= sm.pending_normal_w * sm.pending_normal_h:
            var slot = renderer.upload_procedural_texture(
                sm.pending_normal_px, sm.pending_normal_w, sm.pending_normal_h, 1, srgb=False, generate_mips=True
            )
            if slot >= 0:
                ma.set_normal_slot(slot)
        if sm.pending_orm_w > 0 and sm.pending_orm_h > 0 and len(sm.pending_orm_px) >= sm.pending_orm_w * sm.pending_orm_h:
            var slot = renderer.upload_procedural_texture(
                sm.pending_orm_px, sm.pending_orm_w, sm.pending_orm_h, 2, srgb=False, generate_mips=True
            )
            if slot >= 0:
                ma.set_orm_slot(slot)
        if uploaded_cc0_tex and k.startswith("cc0://material/"):
            ma.base_color = Vec3(1.0, 1.0, 1.0)
            ma.roughness = Float32(1.0)
            ma.metallic = Float32(1.0)
        if sm.kind == STAGE_MAT_GLASS:
            var g = sm.glass_params.copy()
            g.material_id = mid
            ma.base_color = Vec3(g.tint.x * g.opacity, g.tint.y * g.opacity, g.tint.z * g.opacity)
            ma.roughness = g.roughness
            ma.metallic = Float32(0.0)
            ma.opacity = max(Float32(0.25), min(Float32(1.0), g.opacity))
        renderer.update_material_asset_deferred(mid, ma)
        entry.stage_mat.asset = ma^
        entry.textures_uploaded_gpu = True
        proc_materials[k] = entry^

